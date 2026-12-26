"""The production engine: every format that ``libbioimage`` (``libimgcnv.so``) decodes.

It builds read pipelines with :mod:`~ultra_deepagents.imaging.pipelines` and encodes the results
as PNG. The binding serializes on a global lock, so each worker process has one engine (see the
process pool).
"""

from __future__ import annotations

import io
import math
import operator
import os
from collections.abc import Sequence
from typing import Any

from ultra_deepagents.imaging import fusion, pipelines, viewerinfo
from ultra_deepagents.imaging.constants import (
    MAX_COMPOSITE_CHANNELS,
    MAX_VIEWERINFO_SIGNAL_CHANNELS,
    is_ultra_owned_pyramid,
)
from ultra_deepagents.imaging.engine_api import (
    SCRUB_MAX_DIMENSION,
    EngineUnavailable,
    _BoundedDict,
    _engine_cache_entries,
    _Hdf5EngineMixin,
    _robust_window,
    _window_to_uint8,
)
from ultra_deepagents.imaging.errors import (
    EmptyRegionError,
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
    decoding,
)
from ultra_deepagents.imaging.viewerinfo_cache import (
    read_viewerinfo_sidecar,
    write_viewerinfo_sidecar,
)

__all__ = ["LibBioImageEngine"]

# The native binding has no region-read primitive for semantic scalar planes.
# Bound both a single float32 source plane and the full source work before decode;
# the delivery planner alone cannot prevent an oversized native allocation.
_NATIVE_SEMANTIC_SOURCE_PLANE_MAX_BYTES = 64 * 1024 * 1024
_NATIVE_SEMANTIC_SOURCE_WORK_MAX_BYTES = 512 * 1024 * 1024 + 4 * 1024 * 1024


def _exact_semantic_index(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ImageRequestError(f"{field} index must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ImageRequestError(f"{field} index must be an integer") from exc


def _native_scene_count(meta: dict[str, Any]) -> int:
    return max(1, _meta_int(meta, "image_num_scenes"), _meta_int(meta, "image_num_series"))


def _native_axis_count(meta: dict[str, Any], field: str) -> int:
    key = {"time": "image_num_t", "channel": "image_num_c", "z": "image_num_z"}[field]
    if field == "z":
        return max(1, int(viewerinfo.paged_depth(meta) or _meta_int(meta, key) or 1))
    return max(1, _meta_int(meta, key) or 1)


def _validate_native_axis(value: Any, field: str, count: int) -> int:
    index = _exact_semantic_index(value, field)
    if index < 0 or index >= count:
        raise ImageRequestError(
            f"{field} index {index} is out of range for {field.upper()}={count}"
        )
    return index


def _native_level_plane_bytes(meta: dict[str, Any], level: int, channels: int = 1) -> int:
    width = max(0, _meta_int(meta, "image_num_x"))
    height = max(0, _meta_int(meta, "image_num_y"))
    scales = _resolution_scales(meta)
    scale = scales[level] if 0 <= level < len(scales) else (1.0 / (2**level))
    delivered_width = max(1, int(math.ceil(width * scale)))
    delivered_height = max(1, int(math.ceil(height * scale)))
    return delivered_width * delivered_height * max(1, channels) * 4


def _require_native_volume_source(meta: dict[str, Any]) -> None:
    if _native_scene_count(meta) != 1:
        raise ImageRequestError(
            "multiple scenes require an explicit scene identity for volume preview"
        )
    plane_bytes = _native_level_plane_bytes(meta, 0)
    if plane_bytes > _NATIVE_SEMANTIC_SOURCE_PLANE_MAX_BYTES:
        raise SourceTooLargeError(
            "source plane input exceeds the bounded native semantic limit; preview is unsupported"
        )
    if plane_bytes * _native_axis_count(meta, "z") > _NATIVE_SEMANTIC_SOURCE_WORK_MAX_BYTES:
        raise SourceTooLargeError(
            "native semantic source work exceeds the bounded per-channel limit"
        )


def _meta_int(meta: dict[str, Any], key: str) -> int:
    try:
        return int(float(meta.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def _resolution_level_count(meta: dict[str, Any]) -> int:
    return _meta_int(meta, "image_num_resolution_levels_actual") or _meta_int(
        meta, "image_num_resolution_levels"
    )


def _resolution_scales(meta: dict[str, Any]) -> list[float]:
    raw = (
        meta.get("image_resolution_level_scales_actual")
        or meta.get("image_res_l_scales_actual")
        or meta.get("image_resolution_level_scales")
        or meta.get("image_res_l_scales")
    )
    if isinstance(raw, str):
        values = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = []
    scales: list[float] = []
    for value in values:
        try:
            scale = float(value)
        except (TypeError, ValueError):
            continue
        if scale > 0:
            scales.append(scale)
    levels = _resolution_level_count(meta)
    if levels > 0 and len(scales) > levels:
        return scales[:levels]
    return scales


def _thumbnail_level_for_meta(meta: dict[str, Any], max_size: int) -> int | None:
    max_dim = max(_meta_int(meta, "image_num_x"), _meta_int(meta, "image_num_y"))
    if max_dim <= max(1, int(max_size)):
        return None

    scales = _resolution_scales(meta)
    if scales:
        best = 0
        for index, scale in enumerate(scales):
            if max_dim * scale >= max_size:
                best = index
            else:
                break
        return best if best > 0 else None

    levels = _resolution_level_count(meta)
    if levels <= 1:
        return None
    level = 0
    scaled_dim = float(max_dim)
    while level + 1 < levels and scaled_dim / 2 >= max_size:
        scaled_dim /= 2
        level += 1
    return level if level > 0 else None


def _histogram_level_for_meta(meta: dict[str, Any]) -> int | None:
    return _thumbnail_level_for_meta(meta, 1024)


class LibBioImageEngine(_Hdf5EngineMixin):
    """Real engine over the ``libbioimage`` binding.

    One instance per worker process. Construction fails with
    :class:`EngineUnavailable` if the native library or numpy/Pillow are missing,
    so callers can fall back to :class:`StubEngine` cleanly.
    """

    def __init__(self, *, cache_size: int = 4) -> None:
        try:  # lazy, so importing this module never requires the native stack
            import libbioimage.libbioimage as bim
            import numpy  # noqa: F401
            from PIL import Image  # noqa: F401
        except Exception as exc:  # pragma: no cover - exercised only without the lib
            raise EngineUnavailable(
                "libbioimage engine unavailable: install libimgcnv.so + the "
                "libbioimage wheel (and numpy, Pillow). See "
                "planning/2026-06-11-libbioimage-engine-understanding.md."
            ) from exc
        self._np = numpy
        self._Image = Image
        self._bim = bim
        self._cache = bim.Cache(size=cache_size)
        # Per-worker metadata caches keyed by (path, mtime, channels). Bounded so a
        # long-lived worker that has served many DISTINCT files cannot grow its RSS
        # without limit (insertion-order eviction; the working set is tiny per file).
        self._signal_score_cache = _BoundedDict(_engine_cache_entries())
        # One robust global display window per (path, mtime, channels) so tiled scalar
        # reads share a single mapping instead of auto-scaling per tile (checkerboard).
        self._display_window_cache = _BoundedDict(_engine_cache_entries())
        # TIFF containers have an authoritative T/C/Z axis model that the native
        # compatibility layer can flatten or reinterpret. Keep the native engine
        # for tiled pyramids and other formats, but use tifffile for TIFF semantic
        # pixel operations so channel/time/plane identity remains exact.
        self._semantic_tiff_engine: Any | None = None

    def _tiff_scalar_engine(self, path: str):
        """Return the semantic TIFF decoder for TIFF sources, otherwise ``None``."""
        from ultra_deepagents.imaging.bioio_engine import TIFF_EXTENSIONS, BioioEngine, _lower_ext

        if _lower_ext(path) not in TIFF_EXTENSIONS:
            return None
        if is_ultra_owned_pyramid(path):
            return None
        if self._semantic_tiff_engine is None:
            self._semantic_tiff_engine = BioioEngine()
        return self._semantic_tiff_engine

    # -- public API -----------------------------------------------------------------
    def meta(self, path: str) -> dict[str, Any]:
        with decoding(path):
            return dict(self._bim.meta(path, self._cache))

    def _read(self, path: str, pipeline: str):
        with decoding(path):
            return self._bim.read(path, pipeline, self._cache)

    def _bounded_default_channels(self, path: str, channels: Sequence[int] | None):
        """Cap omitted scientific selections before constructing a pixel-read pipeline.

        Explicit selections were already validated by the service. Omitted
        scientific selections render source channel zero; authoritatively native
        RGB(A) photos retain the engine's untouched display pipeline.
        """
        if channels is not None:
            if len(channels) > MAX_COMPOSITE_CHANNELS:
                raise ImageRequestError(
                    f"channel selection supports at most {MAX_COMPOSITE_CHANNELS} channels"
                )
            return channels
        meta = self.meta(path)
        if int(meta.get("image_num_c", 1) or 1) <= 1:
            return None
        if self._is_display_photo(path):
            return None
        return [1]

    def _is_display_photo(self, path: str) -> bool:
        """True for an 8-bit RGB(A) PHOTO (orthomosaic, slide): already display-ready,
        so it uses FULL type-range (data-range would collapse a constant fully-opaque
        alpha channel to 0 and render a native tile blank). Everything else is
        scientific scalar data (>8-bit / float / single-channel) that needs a consistent
        GLOBAL window — letting libbioimage data-range each TILE independently is what
        checkerboards a tiled scalar image. Best-effort: a meta failure is treated as
        scalar (the safe, windowed path)."""
        try:
            meta = self.meta(path)
        except Exception:  # noqa: BLE001
            return False
        pf = str(meta.get("image_pixel_format", "")).lower()
        depth = int(meta.get("image_pixel_depth", 8) or 8)
        c = int(meta.get("image_num_c", 1) or 1)
        mode = (
            str(meta.get("image_mode") or meta.get("ColorProfile/color_space") or "")
            .strip()
            .lower()
        )
        names = [str(meta.get(f"channels/channel:{i}/name", "")).strip().lower() for i in range(3)]
        rgb_named = names == ["red", "green", "blue"]
        return (
            ("unsigned" in pf or pf == "")
            and depth <= 8
            and c in (3, 4)
            and (mode.startswith("rgb") or rgb_named)
        )

    def _display_out_depth(self, path: str) -> str:
        """The display ``-depth`` for a non-fused read: FULL type-range for an 8-bit RGB
        photo, else data-range. (Tiled scalar reads no longer use this — they go through
        the global-window path; this remains for the full-extent slice/thumbnail reads,
        where a single read already data-ranges over the whole image.)"""
        return (
            pipelines.DEPTH_DISPLAY_8U_FULLRANGE
            if self._is_display_photo(path)
            else pipelines.DEPTH_DISPLAY_8U
        )

    def _display_global_windows(self, path: str, channels=None) -> list[tuple[float, float]]:
        """One robust [p1,p99] window per (read) channel, sampled over a downsampled
        level of the WHOLE image, cached per (path, mtime, channels). Applied to every
        tile/region so a tiled scalar image shares a single mapping instead of
        auto-scaling per tile."""
        np = self._np
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        key = (path, mtime, tuple(channels) if channels else None)
        cached = self._display_window_cache.get(key)
        if cached is not None:
            return cached
        try:
            level = _histogram_level_for_meta(self.meta(path))
        except Exception:  # noqa: BLE001 - bounded fallback, mirrors histogram()
            level = 2
        pipeline = pipelines.build(
            pipelines.res_level(level) if level is not None else None,
            pipelines.remap(channels) if channels else None,
            pipelines.depth(32, "D", "F"),
        )
        arr = self._read(path, pipeline)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        windows = [_robust_window(arr[c].ravel(), np) for c in range(arr.shape[0])]
        self._display_window_cache[key] = windows
        return windows

    def tile(
        self,
        path,
        *,
        level,
        col,
        row,
        tile_size=512,
        t=0,
        z=0,
        channels=None,
        colors=None,
    ) -> bytes:
        meta = self.meta(path)
        time_index = _validate_native_axis(t, "time", _native_axis_count(meta, "time"))
        depth_index = _validate_native_axis(z, "z", _native_axis_count(meta, "z"))
        if time_index != 0 or depth_index != 0:
            raise ImageRequestError(
                "native embedded tile decoder cannot truthfully select nonzero time/z planes"
            )
        channels = self._bounded_default_channels(path, channels)
        try:
            if colors:
                return self._render_fused(
                    path,
                    pipelines.tile(
                        tile_size,
                        col,
                        row,
                        level,
                        channels=channels,
                        out_depth=pipelines.DEPTH_SCALAR_F32,
                    ),
                    colors,
                )
            if not self._is_display_photo(path):
                # Scalar/scientific: apply ONE global window to every tile (per-tile
                # data-range would checkerboard the image).
                return self._render_windowed(
                    path,
                    pipelines.tile(
                        tile_size,
                        col,
                        row,
                        level,
                        channels=channels,
                        out_depth=pipelines.DEPTH_SCALAR_F32,
                    ),
                    self._display_global_windows(path, channels),
                )
            return self._render(
                path,
                pipelines.tile(
                    tile_size,
                    col,
                    row,
                    level,
                    channels=channels,
                    out_depth=self._display_out_depth(path),
                ),
            )
        except EmptyRegionError as exc:
            # Level-0 fallback for planar multi-page SubIFD pyramids (LIF -> bioio ->
            # OME-TIFF -> imgcnv): the engine's embedded -tile AND -tile-roi readers
            # both return an empty (0,0,0) region for the BASE level of that layout
            # (sub-levels read fine), while native full-plane reads work — verified
            # against the real engine on the affected prod pyramids. Serve the tile by
            # decoding the native plane and cropping. Genuine out-of-grid tiles and
            # non-level-0 errors keep the original empty-region error.
            if level != 0:
                raise
            return self._tile_base_fallback(
                path,
                col=col,
                row=row,
                tile_size=tile_size,
                channels=channels,
                colors=colors,
                original=exc,
            )

    # Full-plane decode is only sane for stack-sized planes (the planar-SubIFD class the
    # fallback exists for: microscopy z/c stacks, a few thousand px per side). A gigapixel
    # base that unexpectedly reads empty must keep its honest error, never a 9GB decode.
    _TILE_FALLBACK_MAX_PIXELS = 64 * 1024 * 1024  # 64 MP (e.g. 8k x 8k)

    def _tile_base_fallback(
        self, path, *, col, row, tile_size, channels, colors, original
    ) -> bytes:
        """Serve a level-0 tile by reading the NATIVE full plane and cropping.

        Mirrors the three tile() render branches so pixels match what a working
        embedded-tile read would produce: the scalar branch's global window is
        per-whole-image (crop-then-window == window-then-crop); the fused branch
        auto-percentiles over the crop — the SAME pixel set an embedded tile read
        returns, so its per-tile windowing is unchanged; the photo branch's
        full-range depth is extent-independent. The full-plane decode is amortized
        across a viewport's tiles by the engine's per-worker read cache. Raises the
        ORIGINAL empty-region error for out-of-grid coordinates, missing geometry,
        or an over-budget plane, so real edge tiles stay 422."""
        np = self._np
        try:
            meta = self.meta(path)
            width = int(meta.get("image_num_x") or 0)
            height = int(meta.get("image_num_y") or 0)
            num_c = int(meta.get("image_num_c") or 1)
        except Exception:  # noqa: BLE001 - no geometry -> keep the honest original error
            raise original
        x1, y1 = col * tile_size, row * tile_size
        if width <= 0 or height <= 0 or x1 >= width or y1 >= height:
            raise original  # genuinely out of the tile grid
        # Channel-aware budget: the plane decodes as float32 x C in the worst branch,
        # so bound SAMPLES (w*h*C), not just pixels — a 64MP 7-channel plane would
        # otherwise allocate ~1.8GB per request under concurrent load.
        if width * height * max(1, num_c) > self._TILE_FALLBACK_MAX_PIXELS:
            raise original
        x2, y2 = min(x1 + tile_size, width), min(y1 + tile_size, height)

        def _plane(out_depth: str):
            arr = self._read(path, pipelines.slice_plane(out_depth=out_depth, channels=channels))
            if 0 in getattr(arr, "shape", ()):
                raise original  # native plane ALSO empty: nothing more we can do
            crop = np.ascontiguousarray(arr[..., y1:y2, x1:x2])
            if 0 in crop.shape:
                raise original  # meta overstated the geometry: keep the honest 422
            return crop

        if colors:
            rgb = fusion.composite_channels(_plane(pipelines.DEPTH_SCALAR_F32), colors, np=np)
            buf = io.BytesIO()
            self._Image.fromarray(rgb).save(buf, format="PNG")
            return buf.getvalue()
        if not self._is_display_photo(path):
            return self._encode_png(
                _window_to_uint8(
                    _plane(pipelines.DEPTH_SCALAR_F32),
                    self._display_global_windows(path, channels),
                    np,
                )
            )
        return self._encode_png(_plane(self._display_out_depth(path)))

    def slice_plane(
        self,
        path,
        *,
        z=None,
        t=None,
        level=None,
        channels=None,
        colors=None,
        full_resolution=True,
        scalar_render_mode="intensity",
        scalar_threshold_value=None,
        scalar_threshold_foreground="above",
    ) -> bytes:
        hdf5_png = self._maybe_hdf5_slice(path, z)
        if hdf5_png is not None:
            return hdf5_png
        if os.path.isfile(path) and (semantic_tiff := self._tiff_scalar_engine(path)):
            return semantic_tiff.slice_plane(
                path,
                z=z,
                t=t,
                level=level,
                channels=channels,
                colors=colors,
                full_resolution=full_resolution,
                scalar_render_mode=scalar_render_mode,
                scalar_threshold_value=scalar_threshold_value,
                scalar_threshold_foreground=scalar_threshold_foreground,
            )
        if str(scalar_render_mode).strip().lower() == "mask":
            raise ImageRequestError("unsupported mask slice for this source decoder")
        meta = self.meta(path)
        channels = self._bounded_default_channels(path, channels)
        paged = z is not None and t is None and viewerinfo.paged_depth(meta)
        # A transient z-scrub frame (full_resolution=False) only needs to fill the
        # viewport. Two complementary bounds keep it fast: read a bounded pyramid
        # level when one exists, AND cap the long edge. The level alone is a no-op on
        # a non-pyramidal source (a flat z-stack stays at level 0, so the full plane
        # is decoded/encoded/transferred — measured no faster than full_resolution);
        # the long-edge cap makes scrub fast for *any* source (a 2048² plane drops
        # from ~4MB/0.47s to ~0.8MB/0.13s). The settled view (full_resolution=True)
        # reads native, so measurements/pixel readouts stay on the true plane grid.
        scrub_max_dim = None
        if not full_resolution:
            if level is None:
                try:
                    level = _thumbnail_level_for_meta(dict(meta), SCRUB_MAX_DIMENSION)
                except Exception:  # noqa: BLE001 - level selection is best-effort; native is the safe fallback
                    level = None
            scrub_max_dim = SCRUB_MAX_DIMENSION
        out_depth = pipelines.DEPTH_SCALAR_F32 if colors else self._display_out_depth(path)
        # A paged z-stack (plain multi-page TIFF, etc.) addresses planes by page,
        # not by -slice z:N (which would return the first plane every time). When a
        # bare z is requested and the file is page-based, read that page directly.
        if paged:
            pipeline = pipelines.page_plane(
                z,
                level=level,
                channels=channels,
                out_depth=out_depth,
                max_dim=scrub_max_dim,
            )
        else:
            pipeline = pipelines.slice_plane(
                z=z,
                t=t,
                level=level,
                channels=channels,
                out_depth=out_depth,
                max_dim=scrub_max_dim,
            )
        if colors:
            return self._render_fused(path, pipeline, colors)
        return self._render(path, pipeline)

    def thumbnail(
        self,
        path,
        *,
        max_size=256,
        z=None,
        t=None,
        level=None,
        channels=None,
        colors=None,
    ) -> bytes:
        hdf5_png = self._maybe_hdf5_thumbnail(path, max_size)
        if hdf5_png is not None:
            return hdf5_png
        if os.path.isfile(path) and (semantic_tiff := self._tiff_scalar_engine(path)):
            return semantic_tiff.thumbnail(
                path,
                max_size=max_size,
                z=z,
                t=t,
                level=level,
                channels=channels,
                colors=colors,
            )
        channels = self._bounded_default_channels(path, channels)
        if level is None:
            try:
                level = _thumbnail_level_for_meta(self.meta(path), max_size)
            except Exception:  # noqa: BLE001 - metadata failure falls back to direct thumbnail behavior
                level = None
        # A thumbnail of a valid image always has content, so an empty (0,0,0) region is
        # a transient engine hiccup (observed on large pyramids under concurrent mixed
        # load), never a real out-of-range edge tile. Retry the read a bounded number of
        # times before surfacing the error, and on the last attempt drop the computed
        # level so a bad level selection also self-heals — otherwise one decode glitch
        # leaves a broken thumbnail in the Resources grid.
        attempts = [level, level, None] if level is not None else [None, None]
        while True:
            lv = attempts.pop(0)
            try:
                if colors:
                    return self._render_fused(
                        path,
                        pipelines.thumbnail(
                            max_size,
                            z=z,
                            level=lv,
                            channels=channels,
                            out_depth=pipelines.DEPTH_SCALAR_F32,
                        ),
                        colors,
                    )
                return self._render(
                    path,
                    pipelines.thumbnail(
                        max_size,
                        z=z,
                        level=lv,
                        channels=channels,
                        out_depth=self._display_out_depth(path),
                    ),
                )
            except EmptyRegionError:
                if not attempts:
                    raise

    def atlas(
        self,
        path,
        *,
        level=None,
        channels=None,
        colors=None,
        t=0,
    ) -> bytes:
        """Assemble a z-stack texture atlas (the 3D slice_stack volume source).

        The libbioimage ``read()`` binding ignores the write-time ``-textureatlas``
        directive and returns a single decoded plane, so the grid is assembled
        here from per-plane reads. Layout matches :func:`viewerinfo.atlas_layout`
        (and the ``atlas_scheme`` the frontend decodes): a ``columns x rows`` grid
        of ``cell_w x cell_h`` cells, plane ``z`` at ``(col=z%cols, row=z//cols)``,
        row-major. Planes are read at a bounded pyramid level for speed and a
        single global per-channel window is applied to every plane so brightness
        is consistent through depth (no per-slice flicker).
        """
        # Sequential reference: build the plan + cells with the SAME helpers the parallel
        # orchestrator (imaging/atlas.py) uses, so both produce byte-identical output.
        from ultra_deepagents.imaging.atlas import compose_atlas_png

        plan = self.atlas_plan(path, channels=channels, colors=colors, level=level, t=t)
        windows = self.atlas_windows(
            path,
            depth=plan["depth"],
            level=plan["read_level"],
            channels=plan["read_channels"],
            paged=plan["paged"],
            t=plan["t"],
        )
        cells = [
            self.atlas_cell(
                path,
                z=z,
                level=plan["read_level"],
                channels=plan["read_channels"],
                colors=plan["cell_colors"],
                windows=windows,
                cell_w=plan["cell_w"],
                cell_h=plan["cell_h"],
                paged=plan["paged"],
                t=plan["t"],
            )
            for z in range(plan["depth"])
        ]
        return compose_atlas_png(cells, plan)

    def atlas_plan(self, path, *, channels=None, colors=None, level=None, t=0) -> dict:
        """Layout + channel/level decisions for an atlas — the serializable plan the
        parallel orchestrator fans out from (one engine.meta read; no decode)."""
        meta = self.meta(path)
        time_index = _validate_native_axis(t, "time", _native_axis_count(meta, "time"))
        paged = bool(viewerinfo.paged_depth(meta))
        depth = viewerinfo.paged_depth(meta) or int(meta.get("image_num_z", 1) or 1)
        width = int(meta.get("image_num_x", 0) or 0)
        height = int(meta.get("image_num_y", 0) or 0)
        lay = viewerinfo.atlas_layout(width, height, depth)
        # Channels are 1-based (the service shifts the 0-based request via -remap).
        # Fusion needs >=1 selected channel + a color; otherwise render channel 0 as
        # grayscale (white LUT) so a single-channel z-stack still volumes.
        if colors and channels:
            read_channels = list(channels)
            # Preserve None entries (a selected channel with no assigned LUT color
            # contributes nothing in composite_channels) — do NOT tuple(None).
            cell_colors = [tuple(c) if c is not None else None for c in colors]
        else:
            read_channels = [channels[0]] if channels else [1]
            cell_colors = [(1.0, 1.0, 1.0)]
        read_level = level if level is not None else self._atlas_read_level(meta, lay["downsample"])
        return {
            "depth": depth,
            "columns": lay["columns"],
            "rows": lay["rows"],
            "cell_w": lay["cell_w"],
            "cell_h": lay["cell_h"],
            "read_level": read_level,
            "read_channels": read_channels,
            "cell_colors": cell_colors,
            "paged": paged,
            "t": time_index,
        }

    def atlas_windows(self, path, *, depth, level, channels, paged, t=0):
        """The one global per-channel window for the whole stack (see _atlas_global_windows)."""
        return self._atlas_global_windows(path, depth, level, channels, paged, t=t)

    def atlas_cell(self, path, *, z, level, channels, colors, windows, cell_w, cell_h, paged, t=0):
        """Render one atlas cell: read plane z's channels (float), composite with the global
        windows, resize to the cell size. Returns a (cell_h, cell_w, 3) uint8 array."""
        plane = self._atlas_plane_float(path, z, level, channels, paged, t=t)
        cell = fusion.composite_channels(plane, colors, np=self._np, windows=windows)
        return self._resize_cell(cell, cell_w, cell_h)

    def atlas_cells(
        self, path, *, zs, level, channels, colors, windows, cell_w, cell_h, paged, t=0
    ):
        """Render a contiguous range of atlas cells in one task — the unit of parallelism
        (one worker reads its chunk of planes sequentially; chunks run across workers)."""
        return [
            self.atlas_cell(
                path,
                z=z,
                level=level,
                channels=channels,
                colors=colors,
                windows=windows,
                cell_w=cell_w,
                cell_h=cell_h,
                paged=paged,
                t=t,
            )
            for z in zs
        ]

    def _atlas_read_level(self, meta, downsample) -> int:
        """Largest pyramid level whose ~2^L downsample does not exceed the atlas
        cell downsample, so per-plane reads are cheap yet still >= the cell size."""
        levels = int(meta.get("image_num_resolution_levels", 1) or 1)
        if levels <= 1 or downsample <= 1:
            return 0
        return max(0, min(levels - 1, int(math.floor(math.log2(downsample)))))

    def _atlas_plane_float(self, path, z, level, channels, paged, t=0):
        """Read one z-plane's selected channels as float (C, H, W)."""
        np = self._np
        if paged:
            pipeline = pipelines.page_plane(
                z, level=level, channels=channels, out_depth=pipelines.DEPTH_SCALAR_F32
            )
        else:
            pipeline = pipelines.slice_plane(
                z=z,
                t=t,
                level=level,
                channels=channels,
                out_depth=pipelines.DEPTH_SCALAR_F32,
            )
        arr = self._read(path, pipeline)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        return np.ascontiguousarray(arr, dtype="float32")

    def _atlas_global_windows(self, path, depth, level, channels, paged, t=0):
        """One robust [p1, p99] window per channel, sampled across depth, so the
        whole volume shares a window (per-plane auto-scaling would flicker in z)."""
        np = self._np
        fractions = (0.2, 0.5, 0.8) if depth >= 3 else (0.0,)
        sample_zs = sorted({max(0, min(depth - 1, int(round(depth * f)))) for f in fractions})
        per_channel: list[list] = []
        for z in sample_zs:
            plane = self._atlas_plane_float(path, z, level, channels, paged, t=t)
            if not per_channel:
                per_channel = [[] for _ in range(plane.shape[0])]
            for ci in range(plane.shape[0]):
                per_channel[ci].append(plane[ci].ravel())
        windows = []
        for chunks in per_channel:
            values = np.concatenate(chunks) if chunks else np.zeros(1, dtype="float32")
            lo, hi = (float(v) for v in np.percentile(values, (1.0, 99.0)))
            if not hi > lo:
                hi = lo + 1.0
            windows.append((lo, hi))
        return windows

    def _resize_cell(self, cell, cell_w, cell_h):
        """Force a composited cell to the exact atlas cell size (so cells tile
        seamlessly and match the atlas_scheme the frontend decodes with)."""
        if cell.shape[0] == cell_h and cell.shape[1] == cell_w:
            return cell
        resized = self._Image.fromarray(cell).resize((cell_w, cell_h), self._Image.BILINEAR)
        return self._np.asarray(resized, dtype="uint8")

    def histogram(self, path, *, bins=256, channels=None, t=0, scope="volume") -> dict[str, Any]:
        if semantic_tiff := self._tiff_scalar_engine(path):
            return semantic_tiff.histogram(path, bins=bins, channels=channels, t=t, scope=scope)
        normalized_scope = str(scope).strip().lower()
        if normalized_scope not in {"display", "volume"}:
            raise ImageRequestError("unsupported histogram scope")
        np = self._np
        from ultra_deepagents.imaging import scalar_semantics

        meta = self.meta(path)
        if _native_scene_count(meta) != 1:
            raise ImageRequestError(
                "multiple scenes require an explicit scene identity for histogram preview"
            )
        channel_count = _native_axis_count(meta, "channel")
        time_count = _native_axis_count(meta, "time")
        time_index = _validate_native_axis(t, "time", time_count)
        if channels is None:
            selected_channels = list(range(channel_count))
        else:
            selected_channels = [
                _validate_native_axis(
                    _exact_semantic_index(channel, "channel") - 1,
                    "channel",
                    channel_count,
                )
                for channel in channels
            ]
            if len(set(selected_channels)) != len(selected_channels):
                raise ImageRequestError("duplicate channel indices are not allowed")
        pages = int(viewerinfo.paged_depth(meta) or 0)
        depth = pages or _native_axis_count(meta, "z")
        if normalized_scope == "display":
            z_index = max(0, depth // 2)
            level = _histogram_level_for_meta(meta)
            delivered_bytes = _native_level_plane_bytes(meta, level or 0, len(selected_channels))
            if delivered_bytes > scalar_semantics.MAX_PROFILE_DECODE_WORK_BYTES:
                raise SourceTooLargeError(
                    "display histogram decode work exceeds its bounded envelope"
                )
            samples: list[tuple[int, Any]] = []
            for channel_index in selected_channels:
                pipeline = (
                    pipelines.page_plane(
                        z_index,
                        level=level,
                        channels=[channel_index + 1],
                        out_depth=pipelines.DEPTH_SCALAR_F32,
                        max_dim=SCRUB_MAX_DIMENSION,
                    )
                    if pages
                    else pipelines.slice_plane(
                        z=z_index,
                        t=time_index,
                        level=level,
                        channels=[channel_index + 1],
                        out_depth=pipelines.DEPTH_SCALAR_F32,
                        max_dim=SCRUB_MAX_DIMENSION,
                    )
                )
                plane = np.asarray(
                    self._read(path, pipeline),
                    dtype="float32",
                )
                if plane.ndim == 3 and plane.shape[0] == 1:
                    plane = plane[0]
                if plane.ndim != 2:
                    raise SourceDecodeError(
                        "native display histogram plane has unexpected channel geometry"
                    )
                samples.append((channel_index, plane))
            return scalar_semantics.display_histogram(
                samples,
                dtype=np.dtype("float32"),
                bins=int(bins),
                t=time_index,
                algorithm="native-bounded-center-plane-v1",
            )

        _require_native_volume_source(meta)
        source_samples = (
            max(1, _meta_int(meta, "image_num_x")) * max(1, _meta_int(meta, "image_num_y")) * depth
        )
        # Native histograms require a min/max pass and a binning pass. Admit the
        # complete two-pass float32 work before the first plane is decoded.
        if source_samples * 4 * 2 > _NATIVE_SEMANTIC_SOURCE_WORK_MAX_BYTES:
            raise SourceTooLargeError("histogram source work exceeds the exact native envelope")

        def read_plane(channel: int, z: int):
            pipeline = (
                pipelines.page_plane(
                    z,
                    channels=[channel + 1],
                    out_depth=pipelines.DEPTH_SCALAR_F32,
                )
                if pages
                else pipelines.scalar_volume_plane(
                    z,
                    t=time_index,
                    channel=channel,
                )
            )
            plane = np.asarray(self._read(path, pipeline), dtype="float32")
            if plane.ndim == 3 and plane.shape[0] == 1:
                plane = plane[0]
            if plane.ndim != 2:
                raise SourceDecodeError("native histogram plane has unexpected channel geometry")
            if plane.nbytes > _NATIVE_SEMANTIC_SOURCE_PLANE_MAX_BYTES:
                raise SourceDecodeError("native histogram plane exceeds the exact read envelope")
            return plane

        entries: list[dict[str, Any]] = []
        threshold: dict[str, Any] | None = None
        data_semantics: dict[str, Any] | None = None
        for channel_index in selected_channels:
            minimum = math.inf
            maximum = -math.inf
            sample_count = 0
            for z_index in range(depth):
                plane = read_plane(channel_index, z_index)
                finite = plane[np.isfinite(plane)]
                if finite.size == 0:
                    continue
                minimum = min(minimum, float(finite.min()))
                maximum = max(maximum, float(finite.max()))
                sample_count += int(finite.size)
            if sample_count <= 0 or not math.isfinite(minimum) or not math.isfinite(maximum):
                raise ImageRequestError("native histogram source contains no finite samples")
            edges = (
                np.linspace(minimum - 0.5, maximum + 0.5, int(bins) + 1)
                if maximum <= minimum
                else np.linspace(minimum, maximum, int(bins) + 1)
            )
            counts = np.zeros(int(bins), dtype="int64")
            for z_index in range(depth):
                plane = read_plane(channel_index, z_index)
                finite = plane[np.isfinite(plane)]
                if finite.size:
                    counts += np.histogram(finite, bins=edges)[0]
            threshold_index = scalar_semantics.imagej_otsu_first_max(counts)
            threshold_value = scalar_semantics.strict_above_threshold(
                edges,
                threshold_index,
                np.dtype("float32"),
            )
            channel_threshold = {
                "method": "otsu-256-v1",
                "value": threshold_value,
                "domain": "raw",
                "foreground": "above",
                "sample_scope": "volume",
                "sample_count": sample_count,
                "z_samples": list(range(depth)),
                "channel": channel_index,
                "t": time_index,
                "sampling_algorithm": "native-exact-planes-v1",
            }
            if threshold is None:
                threshold = channel_threshold
                data_semantics = {
                    "kind": "intensity",
                    "basis": "exact_volume_histogram",
                    "strength": "unknown",
                    "supported_modes": ["intensity"],
                    "recommended_view": "intensity",
                    "threshold": channel_threshold,
                }
            entries.append(
                {
                    "index": channel_index,
                    "counts": [int(value) for value in counts],
                    "edges": [float(value) for value in edges],
                    "min": minimum,
                    "max": maximum,
                }
            )
        total_samples = sum(sum(entry["counts"]) for entry in entries)
        return {
            "bins": int(bins),
            "dtype": "float32",
            "channels": entries,
            "channel": selected_channels[0],
            "t": time_index,
            "scope": "volume",
            "sample_count": total_samples,
            "sampling": {
                "algorithm": "native-exact-planes-v1",
                "scope": "volume",
                "strategy": "exact",
                "sample_count": total_samples,
                "read_count": depth * len(selected_channels) * 2,
                "returned_bytes": total_samples * 4 * 2,
            },
            "threshold": threshold,
            "data_semantics": data_semantics,
        }

    def viewer_info(self, path, name=None) -> dict[str, Any]:
        # HDF5-data files (.h5/.hdf5/.hdf/.dream3d) are a different viewer entirely —
        # detect BEFORE the libbioimage decode path so a data file never enters the
        # image pipeline. Gated by extension (never magic-byte sniffing) so .ims/.mat
        # v7.3/NetCDF4 (HDF5-based but images/non-images) stay on their own routes.
        hdf5_info = self._maybe_hdf5_viewer_info(path, name)
        if hdf5_info is not None:
            return hdf5_info
        if os.path.isfile(path) and (semantic_tiff := self._tiff_scalar_engine(path)):
            return semantic_tiff.viewer_info(path, name=name)
        cached = read_viewerinfo_sidecar(path)
        if cached is not None:
            return cached
        meta = self.meta(path)
        info = viewerinfo.build_viewer_info(
            meta, signal_scores=self._channel_signal_scores(path, meta)
        )
        write_viewerinfo_sidecar(path, info)
        return info

    def _channel_signal_scores(self, path, meta) -> list[float] | None:
        """Per-channel spatial-structure score (lag-1 horizontal autocorrelation of
        one mid-z plane). Real imagery scores ~0.9+ (neighbouring pixels correlate);
        pure noise scores ~0. Lets the viewer default to channels that actually
        contain structure instead of dead/noise/segmentation channels (e.g. the
        ``_1`` noise variants in AICS OME-TIFFs). Multichannel only; returns ``None``
        on any failure so the caller falls back to the metadata-only default.

        Reads ALL channels in ONE multi-channel decode (the decode dominates cost, so
        one read of N channels ~= one channel; reading them separately was N× slower
        and timed out ``/viewerinfo`` on a non-pyramidal source). Result is cached per
        (path, mtime) so repeated opens are instant.
        """
        try:
            c = int(meta.get("image_num_c", 1) or 1)
            if c <= 1:
                return None
            if c > MAX_VIEWERINFO_SIGNAL_CHANNELS:
                return None
            try:
                cache_key = (path, os.path.getmtime(path), c)
            except OSError:
                cache_key = (path, None, c)
            if cache_key in self._signal_score_cache:
                return self._signal_score_cache[cache_key]
            # Guard: scoring decodes one full mid-z plane of all channels. On a
            # non-pyramidal source that is a full decode, so cap the work to keep
            # /viewerinfo well under its client timeout — for very large multichannel
            # planes, skip scoring (caller falls back to the metadata-only default)
            # rather than risk a slow open.
            x = int(meta.get("image_num_x", 0) or 0)
            y = int(meta.get("image_num_y", 0) or 0)
            if x * y * c > 12_000_000:
                self._signal_score_cache[cache_key] = None
                return None
            np = self._np
            pages = viewerinfo.paged_depth(meta)
            depth = pages or int(meta.get("image_num_z", 1) or 1)
            mid = max(0, depth // 2)
            chans = list(range(1, c + 1))  # -remap is 1-based
            if pages:
                pipeline = pipelines.page_plane(
                    mid, channels=chans, out_depth=pipelines.DEPTH_SCALAR_F32
                )
            else:
                pipeline = pipelines.slice_plane(
                    z=mid, channels=chans, out_depth=pipelines.DEPTH_SCALAR_F32
                )
            arr = np.asarray(self._read(path, pipeline), dtype="float32")
            if arr.ndim == 2:  # single plane came back without a channel axis
                arr = arr[None]
            scores: list[float] = []
            for ci in range(min(c, arr.shape[0])):
                s = arr[ci]
                if s.ndim != 2 or min(s.shape) < 4:
                    scores.append(1.0)  # too small to judge -> assume real
                    continue
                m = float(s.mean())
                var = float(((s - m) ** 2).mean())
                if var <= 1e-9:
                    scores.append(0.0)  # flat -> no structure
                    continue
                cov = float(((s[:, :-1] - m) * (s[:, 1:] - m)).mean())
                scores.append(max(0.0, min(1.0, cov / var)))
            while len(scores) < c:  # engine returned fewer channels than expected
                scores.append(1.0)
            self._signal_score_cache[cache_key] = scores
            return scores
        except Exception:
            return None

    def scalar_volume(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        # Sequential reference, sharing scalar_planes + build_scalar_volume_dict with the
        # parallel orchestrator (imaging/atlas.py) so both produce identical bytes.
        from ultra_deepagents.imaging.atlas import build_scalar_volume_dict, validate_scalar_plan

        plan = self.scalar_plan(path, channel=channel, t=t, sampling=sampling)
        validate_scalar_plan(plan)
        planes = self.scalar_planes(
            path,
            zs=list(range(plan["depth"])),
            channel=plan["channel"],
            t=plan["t"],
            pages=plan["pages"],
            sampling=plan.get("sampling", "box"),
            plan=(plan if plan.get("preview_policy") == "mask-native-integer-v1" else None),
        )
        return build_scalar_volume_dict(planes, plan["channel"], plan)

    def scalar_plan(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        """Depth + addressing for a scalar volume (one engine.meta read; no decode)."""
        sampling_mode = str(sampling or "box").strip().lower()
        if sampling_mode not in {"box", "nearest"}:
            raise ImageRequestError("unsupported scalar volume sampling")
        if semantic_tiff := self._tiff_scalar_engine(path):
            return semantic_tiff.scalar_plan(path, channel=channel, t=t, sampling=sampling_mode)
        if sampling_mode == "nearest":
            raise ImageRequestError(
                "unsupported nearest scalar sampling: exact Mask source required"
            )
        from ultra_deepagents.imaging.atlas import plan_scalar_preview

        meta = self.meta(path)
        _require_native_volume_source(meta)
        pages = viewerinfo.paged_depth(meta)  # paged z-stack -> planes are pages
        depth = pages or int(meta.get("image_num_z", 1) or 1)
        channel_index = _validate_native_axis(
            0 if channel is None else channel,
            "channel",
            max(1, int(meta.get("image_num_c", 1) or 1)),
        )
        time_index = _validate_native_axis(
            0 if t is None else t,
            "time",
            max(1, int(meta.get("image_num_t", 1) or 1)),
        )
        preview = plan_scalar_preview(
            int(meta.get("image_num_x", 0) or 0),
            int(meta.get("image_num_y", 0) or 0),
            depth,
            spacing=(
                float(meta.get("pixel_resolution_x", 1.0) or 1.0),
                float(meta.get("pixel_resolution_y", 1.0) or 1.0),
                float(meta.get("pixel_resolution_z", 1.0) or 1.0),
            ),
        )
        return {
            **preview,
            "dtype": "float32",
            "bytes_per_voxel": 4,
            "pages": int(pages),
            "channel": channel_index,
            "t": time_index,
            "sampling": sampling_mode,
            "preview_policy": preview["preview_policy"],
        }

    def scalar_planes(
        self,
        path,
        *,
        zs,
        channel,
        t,
        pages,
        sampling="box",
        plan=None,
    ):
        """Read a contiguous range of single-channel float planes (the unit of parallelism)."""
        if semantic_tiff := self._tiff_scalar_engine(path):
            return semantic_tiff.scalar_planes(
                path,
                zs=zs,
                channel=channel,
                t=t,
                pages=pages,
                sampling=sampling,
                plan=plan,
            )
        if plan is not None:
            raise ValueError("validated exact Mask plans require the semantic TIFF decoder")
        np = self._np
        plan = self.scalar_plan(path, channel=channel, t=t, sampling=sampling)
        factor_x = int(plan["downsample_x"])
        factor_y = int(plan["downsample_y"])
        factor_z = int(plan["downsample_z"])
        out = []
        for output_z in zs:
            output_index = _validate_native_axis(output_z, "z", int(plan["depth"]))
            source_start = output_index * factor_z
            source_end = min(int(plan["source_depth"]), source_start + factor_z)
            expected_shape = (int(plan["source_height"]), int(plan["source_width"]))
            accumulator = np.zeros(expected_shape, dtype="float32")
            source_count = 0
            source_zs = (
                [min(source_end - 1, source_start + factor_z // 2)]
                if plan.get("sampling") == "nearest"
                else range(source_start, source_end)
            )
            for source_z in source_zs:
                if pages:
                    pipeline = pipelines.page_plane(
                        source_z,
                        out_depth=pipelines.DEPTH_SCALAR_F32,
                        channels=[channel + 1],
                    )
                else:
                    pipeline = pipelines.scalar_volume_plane(
                        source_z, t=(t or None), channel=channel
                    )
                arr = self._read(path, pipeline)
                if arr.ndim == 3:
                    arr = arr[0]
                plane_array = np.asarray(arr, dtype="float32")
                if plane_array.shape != expected_shape:
                    raise SourceDecodeError(
                        "cannot decode native scalar plane with the advertised source geometry"
                    )
                np.add(accumulator, plane_array, out=accumulator)
                source_count += 1
            if source_count <= 0:
                raise SourceDecodeError("cannot decode native scalar preview with an empty z bin")
            plane = accumulator if source_count == 1 else accumulator / float(source_count)
            if factor_x > 1 or factor_y > 1:
                plane = np.asarray(
                    self._Image.fromarray(plane, mode="F").resize(
                        (int(plan["width"]), int(plan["height"])),
                        (
                            self._Image.Resampling.NEAREST
                            if plan.get("sampling") == "nearest"
                            else self._Image.Resampling.BOX
                        ),
                    ),
                    dtype="float32",
                )
            out.append(np.ascontiguousarray(plane, dtype="float32"))
        return out

    # -- internals ------------------------------------------------------------------
    def _render(self, path: str, pipeline: str) -> bytes:
        arr = self._read(path, pipeline)
        return self._encode_png(arr)

    def _render_windowed(self, path: str, pipeline: str, windows) -> bytes:
        # Read raw float (the pipeline carries -depth 32,D,F) and apply ONE global
        # per-channel window -> 8-bit, so every tile of a scalar image maps identically.
        # This replaces imgcnv's per-tile -depth 8,D,U, which auto-scales each tile to
        # its own range and checkerboards the image.
        arr = self._read(path, pipeline)
        return self._encode_png(_window_to_uint8(arr, windows, self._np))

    def _render_fused(self, path: str, pipeline: str, colors) -> bytes:
        # Read the selected channels as raw float (the pipeline carries
        # -depth 32,D,F) and additively composite them with their LUT colors,
        # each channel windowed on its own robust percentile range.
        arr = self._read(path, pipeline)
        # Same empty-region guard as _encode_png: no cryptic fusion/Pillow error, and
        # tile()'s level-0 base fallback engages for fused reads too.
        if 0 in getattr(arr, "shape", ()):
            raise EmptyRegionError(
                f"engine returned an empty region (shape {getattr(arr, 'shape', None)})"
            )
        rgb = fusion.composite_channels(arr, colors, np=self._np)
        buf = io.BytesIO()
        self._Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()

    def _encode_png(self, arr) -> bytes:
        np = self._np
        a = arr
        # An out-of-range/edge tile or empty region comes back with a zero-size
        # axis; surface a clear error instead of a cryptic Pillow type error.
        # (Found via real-engine validation: a level-0 tile past the grid edge.)
        if 0 in getattr(a, "shape", ()):
            raise EmptyRegionError(
                f"engine returned an empty region (shape {getattr(a, 'shape', None)})"
            )
        if a.ndim == 3:  # (C, H, W) -> (H, W, C)
            a = np.transpose(a, (1, 2, 0))
            if a.shape[2] == 1:
                a = a[:, :, 0]
            elif a.shape[2] > 4:  # keep first three channels for display
                a = a[:, :, :3]
        elif a.ndim != 2:
            raise SourceDecodeError(f"cannot encode array with ndim={a.ndim}")
        if a.dtype != np.uint8:  # display pipelines emit 8-bit; guard anyway
            mx = float(a.max()) or 1.0
            a = (a.astype("float32") / mx * 255.0).clip(0, 255).astype("uint8")
        buf = io.BytesIO()
        self._Image.fromarray(a).save(buf, format="PNG")
        return buf.getvalue()
