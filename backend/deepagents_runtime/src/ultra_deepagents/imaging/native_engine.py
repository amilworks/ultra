"""The production reader: every format that ``libbioimage`` (``libimgcnv.so``) decodes.

The library does one call at a time in a process, so every worker process has its own engine.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from PIL import Image

from ultra_deepagents.imaging import fusion, pipelines, scalar_semantics, viewerinfo
from ultra_deepagents.imaging.atlas import (
    SCALAR_DECODE_WORK_MAX_BYTES,
    atlas_cell,
    plan_atlas,
    plan_scalar_preview,
)
from ultra_deepagents.imaging.constants import MAX_VIEWERINFO_SIGNAL_CHANNELS
from ultra_deepagents.imaging.engine_api import (
    SCRUB_MAX_DIMENSION,
    XYZ,
    AtlasPlan,
    Engine,
    EngineUnavailable,
    ScalarPlan,
    View,
    _BoundedDict,
    _engine_cache_entries,
    check_view,
)
from ultra_deepagents.imaging.errors import (
    EmptyRegionError,
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
    decoding,
)
from ultra_deepagents.imaging.pixels import Window, encode_png, robust_window, window_to_uint8
from ultra_deepagents.imaging.viewerinfo_cache import (
    read_viewerinfo_sidecar,
    write_viewerinfo_sidecar,
)

__all__ = ["LibBioImageEngine"]

# The library reads whole planes only, so a volume is refused by the size of its planes.
_SOURCE_PLANE_MAX_BYTES = 64 * 1024 * 1024
# Width x height x channels of a plane that may be read for one tile (see _cut_tile).
_TILE_FALLBACK_MAX_SAMPLES = 64 * 1024 * 1024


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


def _level_for_size(meta: dict[str, Any], max_size: int) -> int | None:
    """The smallest pyramid level with ``max_size`` pixels or more along its long edge; None is the
    full size."""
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


def _depth(meta: dict[str, Any]) -> int:
    """How many planes a stack has. The pages of a plain document are planes too."""
    return viewerinfo.paged_depth(meta) or max(1, _meta_int(meta, "image_num_z"))


def _channel_count(meta: dict[str, Any]) -> int:
    return max(1, _meta_int(meta, "image_num_c"))


def _check_view(meta: dict[str, Any], view: View) -> None:
    times = max(1, _meta_int(meta, "image_num_t"))
    check_view(view, z=_depth(meta), t=times, channels=_channel_count(meta))


def _require_one_scene(meta: dict[str, Any]) -> None:
    if max(_meta_int(meta, "image_num_scenes"), _meta_int(meta, "image_num_series")) > 1:
        raise ImageRequestError("multiple scenes require an explicit scene identity")


def _require_volume_source(meta: dict[str, Any]) -> None:
    _require_one_scene(meta)
    plane_bytes = _level_bytes(meta, None)
    if plane_bytes > _SOURCE_PLANE_MAX_BYTES:
        raise SourceTooLargeError(
            f"a plane has {plane_bytes} bytes; this decoder reads at most "
            f"{_SOURCE_PLANE_MAX_BYTES} of a volume at once"
        )
    source_bytes = plane_bytes * _depth(meta)
    if source_bytes > SCALAR_DECODE_WORK_MAX_BYTES:
        raise SourceTooLargeError(
            f"the volume has {source_bytes} bytes; the limit is {SCALAR_DECODE_WORK_MAX_BYTES}"
        )


def _level_bytes(meta: dict[str, Any], level: int | None) -> int:
    """The size of one channel of a plane in float32."""
    level = level or 0
    scales = _resolution_scales(meta)
    scale = scales[level] if level < len(scales) else 0.5**level
    width = max(1, math.ceil(_meta_int(meta, "image_num_x") * scale))
    height = max(1, math.ceil(_meta_int(meta, "image_num_y") * scale))
    return width * height * 4


def _is_photo(meta: dict[str, Any]) -> bool:
    """Whether this is a colour picture in 8 bits, such as a photo, an orthomosaic or a slide. It
    is shown as it is; the values of everything else have to be stretched to be seen."""
    pixel_format = str(meta.get("image_pixel_format", "")).lower()
    mode = str(meta.get("image_mode") or meta.get("ColorProfile/color_space") or "")
    names = [str(meta.get(f"channels/channel:{i}/name", "")).strip().lower() for i in range(3)]
    return (
        (not pixel_format or "unsigned" in pixel_format)
        and (_meta_int(meta, "image_pixel_depth") or 8) <= 8
        and _channel_count(meta) in (3, 4)
        and (mode.strip().lower().startswith("rgb") or names == ["red", "green", "blue"])
    )


def _channels(meta: dict[str, Any], view: View) -> list[int] | None:
    """The channels to read; None is all of them, which only a photo needs."""
    if view.channels is None and _channel_count(meta) > 1 and not _is_photo(meta):
        return [0]
    return view.channels


def _plane_pipeline(
    meta: dict[str, Any],
    *,
    out_depth: str,
    z: int | None = None,
    t: int | None = None,
    level: int | None = None,
    channels: list[int] | None = None,
    max_dim: int | None = None,
) -> str:
    paged = z is not None and viewerinfo.paged_depth(meta)
    return pipelines.plane(
        out_depth=out_depth,
        z=None if paged else z,
        t=None if paged else t,
        page=z if paged else None,
        level=level,
        channels=channels,
        max_dim=max_dim,
    )


def _atlas_level(meta: dict[str, Any], downsample: int) -> int:
    """The smallest pyramid level that still has as many pixels as an atlas cell."""
    levels = _meta_int(meta, "image_num_resolution_levels")
    if levels <= 1 or downsample <= 1:
        return 0
    return min(levels - 1, int(math.log2(downsample)))


def _draw(
    read: Callable[[str], Any],
    meta: dict[str, Any],
    view: View,
    windows: Callable[[], list[Window]] | None = None,
) -> bytes:
    """What ``read(out_depth)`` gives as PNG: an overlay of coloured channels, a photo as it is,
    or grey values stretched over what is read.

    A tile has to give the ``windows`` of the whole image for grey values. Stretched on its own,
    each tile would have another contrast than its neighbours.
    """
    if view.colors is not None:
        planes = read(pipelines.DEPTH_SCALAR_F32)
        return encode_png(fusion.composite_channels(planes, view.colors))
    if _is_photo(meta):
        planes = read(pipelines.DEPTH_DISPLAY_8U_FULLRANGE)
    elif windows is None:
        planes = read(pipelines.DEPTH_DISPLAY_8U)
    else:
        shared = windows()
        planes = window_to_uint8(read(pipelines.DEPTH_SCALAR_F32), shared)
    if planes.dtype != np.uint8:  # not what was asked for, but better scaled than refused
        scale = 255.0 / (float(planes.max()) or 1.0)
        planes = (planes.astype("float32") * scale).clip(0, 255).astype("uint8")
    if len(planes) == 1:
        return encode_png(planes[0])
    return encode_png(np.moveaxis(planes if len(planes) <= 4 else planes[:3], 0, -1))


class LibBioImageEngine(Engine):
    """Reads through the ``libbioimage`` binding."""

    def __init__(self, *, cache_size: int = 4) -> None:
        try:  # lazy, so importing this module never requires the native library
            import libbioimage.libbioimage as bim
        except Exception as exc:  # pragma: no cover - exercised only without the lib
            raise EngineUnavailable(
                "libbioimage is not installed (libimgcnv.so and its Python wheel)"
            ) from exc
        self._bim = bim
        self._cache = bim.Cache(size=cache_size)
        # Per-worker metadata caches keyed by (path, mtime, channels). Bounded so a
        # long-lived worker that has served many DISTINCT files cannot grow its RSS
        # without limit (insertion-order eviction; the working set is tiny per file).
        self._signal_score_cache = _BoundedDict(_engine_cache_entries())
        self._display_window_cache = _BoundedDict(_engine_cache_entries())

    def meta(self, path: str) -> dict[str, Any]:
        with decoding(path):
            return dict(self._bim.meta(path, self._cache))

    def _read(self, path: str, pipeline: str) -> Any:
        """The planes that the pipeline selects, as (C, H, W)."""
        with decoding(path):
            pixels = self._bim.read(path, pipeline, self._cache)
        # Tiles beyond the edge come back like this, and so do whole planes when a read fails
        # without an error. No route may take it for a picture.
        if 0 in pixels.shape:
            raise EmptyRegionError(f"engine returned an empty region (shape {pixels.shape})")
        return pixels[np.newaxis] if pixels.ndim == 2 else pixels

    def _values(self, path: str, meta: dict[str, Any], **selection: Any) -> Any:
        """The stored values of the selected planes, as (C, H, W) in float32."""
        pipeline = _plane_pipeline(meta, out_depth=pipelines.DEPTH_SCALAR_F32, **selection)
        return np.asarray(self._read(path, pipeline), dtype="float32")

    def _channel(self, path: str, meta: dict[str, Any], channel: int, **selection: Any) -> Any:
        """The stored values of one channel of one plane, as (H, W) in float32."""
        planes = self._values(path, meta, channels=[channel], **selection)
        if len(planes) != 1 or planes.nbytes > _SOURCE_PLANE_MAX_BYTES:
            raise SourceDecodeError("the decoder delivered another plane than the image announces")
        return planes[0]

    def _display_windows(
        self, path: str, meta: dict[str, Any], channels: list[int] | None
    ) -> list[Window]:
        """One window per channel for all tiles, from a small version of the whole image."""
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        key = (path, mtime, None if channels is None else tuple(channels))
        windows = self._display_window_cache.get(key)
        if windows is None:
            level = _level_for_size(meta, SCRUB_MAX_DIMENSION)
            planes = self._values(path, meta, level=level, channels=channels)
            windows = self._display_window_cache[key] = [robust_window(plane) for plane in planes]
        return windows

    def tile(self, path: str, view: View, *, col: int, row: int, size: int) -> bytes:
        meta = self.meta(path)
        _check_view(meta, view)
        if view.t or view.z:
            raise ImageRequestError(
                "native embedded tile decoder cannot truthfully select nonzero time/z planes"
            )
        level = view.level or 0
        channels = _channels(meta, view)

        def embedded(out_depth: str) -> Any:
            return self._read(
                path,
                pipelines.tile(size, col, row, level, channels=channels, out_depth=out_depth),
            )

        def cut(out_depth: str) -> Any:
            return self._cut_tile(path, meta, channels, out_depth, col=col, row=row, size=size)

        def windows() -> list[Window]:
            return self._display_windows(path, meta, channels)

        try:
            return _draw(embedded, meta, view, windows)
        except EmptyRegionError:
            if level != 0:
                raise
            return _draw(cut, meta, view, windows)

    def _cut_tile(
        self,
        path: str,
        meta: dict[str, Any],
        channels: list[int] | None,
        out_depth: str,
        *,
        col: int,
        row: int,
        size: int,
    ) -> Any:
        """A tile of the full size, cut out of the whole plane.

        In pyramids with planar SubIFDs (LIF files converted through bioio), both tile readers
        of the library find nothing at level 0, though the other levels and whole planes can be
        read. The library keeps the plane, so its next tiles are cheap. A plane that is far
        larger than those of microscopy stacks is not read for one tile.
        """
        width, height = _meta_int(meta, "image_num_x"), _meta_int(meta, "image_num_y")
        left, top = col * size, row * size
        if left >= width or top >= height:
            raise EmptyRegionError(f"tile {col},{row} lies outside the image")
        if width * height * _channel_count(meta) > _TILE_FALLBACK_MAX_SAMPLES:
            raise EmptyRegionError(f"tile {col},{row} is empty, and the plane is too large to cut")
        planes = self._read(path, pipelines.plane(channels=channels, out_depth=out_depth))
        tile = planes[:, top : min(top + size, height), left : min(left + size, width)]
        if 0 in tile.shape:
            raise EmptyRegionError(f"tile {col},{row} lies outside the plane that was read")
        return tile

    def slice_plane(
        self,
        path: str,
        view: View,
        *,
        full_resolution: bool = True,
        mask_above: float | None = None,
    ) -> bytes:
        if mask_above is not None:
            raise ImageRequestError("unsupported mask slice for this source decoder")
        meta = self.meta(path)
        _check_view(meta, view)
        level, max_dim = view.level, None
        if not full_resolution:
            # The level makes it cheap to read; the limit of its long edge makes it small to
            # send, also for a stack without a pyramid.
            max_dim = SCRUB_MAX_DIMENSION
            level = _level_for_size(meta, max_dim) if level is None else level
        return self._plane_png(path, meta, view, level=level, max_dim=max_dim)

    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        meta = self.meta(path)
        _check_view(meta, view)
        level = _level_for_size(meta, max_size) if view.level is None else view.level
        # A large pyramid can come back empty while the library is busy with other reads. So ask
        # again, and at last without the level, in case that was the reason.
        retries: list[int | None] = [None] if level is None else [level, None]
        while True:
            try:
                return self._plane_png(path, meta, view, level=level, max_dim=max_size)
            except EmptyRegionError:
                if not retries:
                    raise
                level = retries.pop(0)

    def _plane_png(
        self, path: str, meta: dict[str, Any], view: View, *, level: int | None, max_dim: int | None
    ) -> bytes:
        channels = _channels(meta, view)

        def read(out_depth: str) -> Any:
            pipeline = _plane_pipeline(
                meta,
                out_depth=out_depth,
                z=view.z,
                t=view.t,
                level=level,
                channels=channels,
                max_dim=max_dim,
            )
            return self._read(path, pipeline)

        return _draw(read, meta, view)

    def atlas_plan(self, path: str, view: View) -> AtlasPlan:
        meta = self.meta(path)
        _check_view(meta, view)
        depth = _depth(meta)
        layout = viewerinfo.atlas_layout(
            _meta_int(meta, "image_num_x"), _meta_int(meta, "image_num_y"), depth
        )
        level = _atlas_level(meta, layout["downsample"]) if view.level is None else view.level
        return plan_atlas(layout, view, depth=depth, level=level)

    def atlas_windows(self, path: str, plan: AtlasPlan) -> list[Window]:
        meta = self.meta(path)
        heights = (0.2, 0.5, 0.8) if plan.depth >= 3 else (0.0,)
        zs = sorted({min(plan.depth - 1, round(plan.depth * height)) for height in heights})
        samples = [self._atlas_plane(path, meta, plan, z) for z in zs]
        return [
            robust_window(np.concatenate([planes[index].ravel() for planes in samples]))
            for index in range(len(plan.channels))
        ]

    def atlas_cells(
        self, path: str, plan: AtlasPlan, windows: Sequence[Window], zs: Sequence[int]
    ) -> list[Any]:
        meta = self.meta(path)
        return [atlas_cell(self._atlas_plane(path, meta, plan, z), plan, windows) for z in zs]

    def _atlas_plane(self, path: str, meta: dict[str, Any], plan: AtlasPlan, z: int) -> Any:
        return self._values(path, meta, z=z, t=plan.t, level=plan.level, channels=plan.channels)

    def display_histogram(
        self, path: str, *, channels: list[int], t: int, bins: int
    ) -> dict[str, Any]:
        meta = self.meta(path)
        _require_one_scene(meta)
        _check_view(meta, View(t=t, channels=channels))
        level = _level_for_size(meta, SCRUB_MAX_DIMENSION)
        limit = scalar_semantics.MAX_PROFILE_DECODE_WORK_BYTES
        if _level_bytes(meta, level) * len(channels) > limit:
            raise SourceTooLargeError(f"the display histogram has to read more than {limit} bytes")
        z = _depth(meta) // 2
        samples = [
            (
                channel,
                self._channel(
                    path, meta, channel, z=z, t=t, level=level, max_dim=SCRUB_MAX_DIMENSION
                ),
            )
            for channel in channels
        ]
        return scalar_semantics.display_histogram(
            samples, dtype="float32", bins=bins, t=t, algorithm="native-bounded-center-plane-v1"
        )

    def volume_histogram(self, path: str, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        meta = self.meta(path)
        _check_view(meta, View(t=t, channels=[channel]))
        _require_volume_source(meta)
        depth = _depth(meta)
        if 2 * _level_bytes(meta, None) * depth > SCALAR_DECODE_WORK_MAX_BYTES:
            raise SourceTooLargeError("the volume is too large to be read twice for its histogram")

        def planes() -> Iterator[Any]:
            for z in range(depth):
                yield self._channel(path, meta, channel, z=z, t=t)

        return scalar_semantics.exact_volume_histogram(
            planes, depth=depth, channel=channel, t=t, bins=bins
        )

    def scalar_plan(self, path: str, *, channel: int, t: int, sampling: str) -> ScalarPlan:
        if sampling == "nearest":
            raise ImageRequestError(
                "unsupported nearest scalar sampling: exact Mask source required"
            )
        meta = self.meta(path)
        _require_volume_source(meta)
        _check_view(meta, View(t=t, channels=[channel]))
        return plan_scalar_preview(
            XYZ(
                _meta_int(meta, "image_num_x"),
                _meta_int(meta, "image_num_y"),
                _depth(meta),
            ),
            spacing=[float(meta.get(f"pixel_resolution_{axis}") or 1.0) for axis in "xyz"],
            channel=channel,
            t=t,
            dtype="float32",
        )

    def scalar_planes(self, path: str, plan: ScalarPlan, zs: Sequence[int]) -> list[Any]:
        meta = self.meta(path)
        planes = []
        for z in zs:
            plane = self._mean_plane(path, meta, plan, z)
            if plane.shape != (plan.size.y, plan.size.x):
                picture = Image.fromarray(plane)
                size = (plan.size.x, plan.size.y)
                plane = np.asarray(picture.resize(size, Image.Resampling.BOX))
            planes.append(plane)
        return planes

    def _mean_plane(self, path: str, meta: dict[str, Any], plan: ScalarPlan, z: int) -> Any:
        """The mean of the source planes that become plane ``z`` of the plan."""
        source, step = plan.source_size, plan.downsample.z
        total = np.zeros((source.y, source.x), dtype="float32")
        source_zs = range(z * step, min((z + 1) * step, source.z))
        for source_z in source_zs:
            values = self._channel(path, meta, plan.channel, z=source_z, t=plan.t or None)
            if values.shape != total.shape:
                raise SourceDecodeError(
                    "cannot decode native scalar plane with the advertised source geometry"
                )
            total += values
        return total if len(source_zs) == 1 else total / float(len(source_zs))

    def viewer_info(self, path: str) -> dict[str, Any]:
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
            mid = _depth(meta) // 2
            arr = self._values(path, meta, z=mid, channels=list(range(c)))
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
