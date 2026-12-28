"""OME-NGFF (OME-Zarr) reader — lazy, chunk-level, spec-correct.

Takes the OME-NGFF metadata (`multiscales`, `axes`, `omero`) that `ngff.metadata` has checked
and exposes lazy access to each multiscale level via zarr-python. Reads are always bounded to
the requested plane/region, so the whole (possibly 1 TB) array is never materialized.

Supports Zarr v2 and v3 stores (zarr-python ≥3 reads both). Axis handling is driven
by the NGFF `axes[].name` (the spec's canonical t/c/z/y/x), tolerating arbitrary axis
order and optional canonical axes (a 2D YX store, a TYX time-lapse, or a
multichannel ZYX volume). Generic Zarr arrays without declared NGFF axes are
rejected rather than assigned guessed trailing dimensions.
"""

from __future__ import annotations

import math
import os
import stat
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from ultra_deepagents.environment import env_int
from ultra_deepagents.imaging.errors import ImageRequestError, SourceTooLargeError
from ultra_deepagents.ngff.chunks import (
    _check_chunk_size,
    _chunk_stamps,
    _ChunkStamps,
    _read_array,
    _Selection,
)
from ultra_deepagents.ngff.metadata import (
    _CANONICAL,
    _MAX_LEVELS,
    NgffChannel,
    NgffError,
    NgffLevel,
    _ngff_metadata,
    _parse_channels,
    _read_attrs,
    _select_multiscale,
    _selected_version,
    _validate_resolution_shape_order,
    _validate_spatial_scale_order,
    _validate_v05_dimension_names,
    _validate_viewer_axis_geometry,
    _validated_axes,
    _validated_dataset_path,
)
from ultra_deepagents.ngff.transforms import (
    _compose_transform_sequences,
    _validated_transform_sequence,
)

__all__ = ["NgffImage", "open_ngff"]
# Decoded-plane cache (the application-level chunk cache, layered above the OS page cache
# and below the Go edge tile LRU). The byte budget is process-wide, not per image: otherwise
# the open-image LRU could multiply a 256 MiB setting by 64 images (and again by every
# worker). A full 2D plane is cached per (image,level,t,c,z) only when it is below a byte
# threshold, while gigapixel level-0 planes are never materialized whole.
_PLANE_CACHE_MAX_BYTES = env_int("ULTRA_NGFF_DECODE_CACHE_BYTES", 256 * 1024 * 1024)
_PLANE_CACHE_MAX_PLANE_BYTES = env_int("ULTRA_NGFF_DECODE_CACHE_PLANE_BYTES", 48 * 1024 * 1024)
# A cached plane is only as good as its chunk files, which are looked at on every request.
# A plane with more files than this is read again instead.
_PLANE_CACHE_MAX_DEPENDENCY_FILES = env_int("ULTRA_NGFF_DECODE_CACHE_DEPENDENCY_FILES", 4096)
_PLANE_CACHE_MAX_ENTRIES = env_int("ULTRA_NGFF_DECODE_CACHE_ENTRIES", 4096)
_PROCESS_PLANE_CACHE_LOCK = threading.RLock()
_PROCESS_PLANE_CACHE_BYTES = 0
_PROCESS_PLANE_CACHE_LRU: OrderedDict[
    tuple[int, tuple[int, int, int, int]],
    tuple[weakref.ReferenceType[NgffImage], int],
] = OrderedDict()
# A display window is estimated from nine spatially distributed patches. Each patch is
# at most this edge length and at most one quarter of the corresponding image dimension,
# so a tile request cannot accidentally decode a complete thumbnail level for contrast.
_DISPLAY_SAMPLE_PATCH_EDGE = env_int("ULTRA_NGFF_DISPLAY_SAMPLE_PATCH_EDGE", 128, minimum=1)
# Metadata must never present a sampled plane as the image's true range.  The exact
# min/max scan is therefore allowed only when the *entire* smallest multiscale array
# fits both caps.  Larger arrays report the range as unknown instead of sampling.
_INTENSITY_RANGE_MAX_ELEMENTS = env_int("ULTRA_NGFF_INTENSITY_RANGE_MAX_ELEMENTS", 5_000_000)
_INTENSITY_RANGE_MAX_BYTES = env_int("ULTRA_NGFF_INTENSITY_RANGE_MAX_BYTES", 64 * 1024 * 1024)
# Full-plane reads back the direct 2D/scrub endpoints. Large images are advertised through
# the bounded tile path, so a direct read must never materialize an unbounded level-0 plane.
# Elements and source bytes are capped independently because dtype width varies.
_MAX_PLANE_READ_ELEMENTS = env_int("ULTRA_NGFF_MAX_PLANE_READ_ELEMENTS", 64 * 1024 * 1024)
_MAX_PLANE_READ_BYTES = env_int("ULTRA_NGFF_MAX_PLANE_READ_BYTES", 256 * 1024 * 1024)
# The current display renderer is defined only for real scalar samples. Rejecting other kinds
# avoids silently dropping the imaginary component or misinterpreting structured values.
_RENDERABLE_DTYPE_KINDS = frozenset("biuf")
_PlaneCacheEntry = tuple[np.ndarray, _ChunkStamps]


def _drop_process_plane_cache_owner(owner_id: int) -> None:
    """Forget accounting for a collected image without retaining that image globally."""

    global _PROCESS_PLANE_CACHE_BYTES
    with _PROCESS_PLANE_CACHE_LOCK:
        owned = [token for token in _PROCESS_PLANE_CACHE_LRU if token[0] == owner_id]
        for token in owned:
            _owner_ref, nbytes = _PROCESS_PLANE_CACHE_LRU.pop(token)
            _PROCESS_PLANE_CACHE_BYTES -= nbytes


def process_plane_cache_info() -> dict[str, int]:
    """Return process-wide decoded-plane cache accounting for health/qualification."""

    with _PROCESS_PLANE_CACHE_LOCK:
        return {
            "bytes": _PROCESS_PLANE_CACHE_BYTES,
            "max_bytes": _PLANE_CACHE_MAX_BYTES,
            "entries": len(_PROCESS_PLANE_CACHE_LRU),
            "max_entries": _PLANE_CACHE_MAX_ENTRIES,
        }


def clear_process_plane_cache() -> None:
    """Evict every decoded plane while leaving opened Zarr metadata reusable."""

    global _PROCESS_PLANE_CACHE_BYTES
    with _PROCESS_PLANE_CACHE_LOCK:
        for token, (owner_ref, _nbytes) in tuple(_PROCESS_PLANE_CACHE_LRU.items()):
            owner = owner_ref()
            if owner is not None:
                entry = owner._plane_cache.pop(token[1], None)
                if entry is not None:
                    owner._plane_cache_bytes -= int(entry[0].nbytes)
        _PROCESS_PLANE_CACHE_LRU.clear()
        _PROCESS_PLANE_CACHE_BYTES = 0


@dataclass
class NgffImage:
    """An opened OME-Zarr image: axis layout, multiscale levels, and channel render hints."""

    path: str
    axes: list[str]  # lowercase names in stored order, e.g. ["t", "c", "y", "x"]
    levels: list[NgffLevel]
    dtype: np.dtype
    channels: list[NgffChannel]
    sizes: dict[str, int]  # full-res size per canonical axis; 1 when the axis is absent
    physical: dict[str, float]  # effective units/pixel per canonical axis
    translation: dict[str, float]  # effective physical translation per canonical axis
    units: dict[str, str]  # NGFF axis unit per canonical axis (e.g. x/y "micrometer", t "hour")
    omero: dict[str, Any] | None
    multiscale_name: str | None
    multiscale_index: int | None = None
    name: str | None = None  # human image name (multiscales.name or omero.name)
    version: str | None = None  # NGFF version (e.g. "0.4" / "0.5")
    # Cached exact intensity range over the complete smallest multiscale level.  The
    # associated status makes a budget-limited unknown distinguishable from a true value.
    _intensity_range: tuple[float, float] | None = None
    _intensity_range_evaluated: bool = False
    _intensity_range_status: str = "not_evaluated"
    # Cache of the resolved global display window per channel index — computed once
    # (omero-if-valid, else auto-contrast on the smallest level) so every slice/tile
    # renders with the SAME mapping (no per-tile checkerboard). Populated by the renderer.
    window_cache: dict[int, tuple[float, float]] = field(default_factory=dict)
    # Size-bounded LRU of decoded full planes (see module docstring). Kept on the image so
    # it lives exactly as long as the per-(path,mtime) open-image cache entry.
    _plane_cache: OrderedDict[tuple[int, int, int, int], _PlaneCacheEntry] = field(
        default_factory=OrderedDict
    )
    _plane_cache_bytes: int = 0
    _plane_cache_lock: threading.RLock = field(
        default_factory=lambda: _PROCESS_PLANE_CACHE_LOCK, repr=False, compare=False
    )
    _plane_cache_owner_ref: weakref.ReferenceType[NgffImage] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        owner_id = id(self)
        self._plane_cache_owner_ref = weakref.ref(
            self, lambda _reference: _drop_process_plane_cache_owner(owner_id)
        )

    # --- canonical-size convenience ---
    @property
    def num_t(self) -> int:
        return self.sizes["t"]

    @property
    def num_c(self) -> int:
        return self.sizes["c"]

    @property
    def num_z(self) -> int:
        return self.sizes["z"]

    @property
    def num_y(self) -> int:
        return self.sizes["y"]

    @property
    def num_x(self) -> int:
        return self.sizes["x"]

    def _axis_pos(self, axis: str) -> int | None:
        try:
            return self.axes.index(axis)
        except ValueError:
            return None

    def _validated_level(self, level: int) -> int:
        if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)):
            raise ImageRequestError("multiscale level must be an integer")
        value = int(level)
        if value < 0 or value >= len(self.levels):
            raise ImageRequestError(
                f"multiscale level {value} is outside [0, {len(self.levels) - 1}]"
            )
        return value

    @staticmethod
    def _validated_axis_index(axis: str, value: int, size: int) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ImageRequestError(f"{axis} index must be an integer")
        index = int(value)
        if index < 0 or index >= size:
            raise ImageRequestError(f"{axis} index {index} is outside [0, {size - 1}]")
        return index

    def _spatial_axis_order(self) -> tuple[str, str]:
        order = tuple(axis for axis in self.axes if axis in ("y", "x"))
        if order not in (("y", "x"), ("x", "y")):
            raise NgffError("OME-NGFF viewer requires exactly one explicit 'y' and 'x' axis")
        return cast(tuple[str, str], order)

    def _index_tuple(
        self,
        level: int,
        *,
        t: int,
        c: int,
        z: int,
        y: slice = slice(None),
        x: slice = slice(None),
    ) -> _Selection:
        """Build the zarr index tuple in stored axis order without substituting indices."""
        sel: dict[str, Any] = {}
        lvl_shape = self.levels[level].shape
        for canonical, value in (("t", t), ("c", c), ("z", z)):
            pos = self._axis_pos(canonical)
            size = int(lvl_shape[pos]) if pos is not None else 1
            sel[canonical] = self._validated_axis_index(canonical, value, size)
        sel["y"] = y
        sel["x"] = x
        # Of an unexpected extra axis, take the first element.
        return tuple(sel.get(axis, 0) for axis in self.axes)

    def _validate_full_plane_read(self, level: int) -> None:
        height, width = self.level_yx(level)
        elements = height * width
        if elements > _MAX_PLANE_READ_ELEMENTS:
            raise SourceTooLargeError(
                f"plane {width}x{height} at level {level} exceeds the "
                f"{_MAX_PLANE_READ_ELEMENTS}-element full-plane read budget; request a "
                "coarser multiscale level or use the tile path"
            )
        source_bytes = elements * int(self.dtype.itemsize)
        if source_bytes > _MAX_PLANE_READ_BYTES:
            raise SourceTooLargeError(
                f"plane {width}x{height} at level {level} requires {source_bytes} source "
                f"bytes, exceeding the {_MAX_PLANE_READ_BYTES}-byte source-byte budget; "
                "request a coarser multiscale level or use the tile path"
            )

    def read_plane(self, *, t: int = 0, c: int = 0, z: int = 0, level: int = 0) -> np.ndarray:
        """Read one full 2D (Y, X) plane for the given t/c/z at a multiscale level.
        Only the chunks covering that plane are fetched. Sub-threshold planes are cached
        (size-aware LRU) so scrub/channel re-renders skip NFS + decompression."""
        level = self._validated_level(level)
        selection = self._index_tuple(level, t=t, c=c, z=z)
        self._validate_full_plane_read(level)
        array = self.levels[level].array
        key = (level, int(t), int(c), int(z))
        cached = self._cached_plane(key, array, selection)
        if cached is not None:
            return cached
        pixels, stamps = _read_array(array, selection)
        plane = _as_2d_yx(pixels, stored_spatial_order=self._spatial_axis_order())
        # Never cache a read that raced a writer, or one with too many files to look at
        # again on every later request.
        if len(stamps) <= _PLANE_CACHE_MAX_DEPENDENCY_FILES and stamps == _chunk_stamps(
            array, selection
        ):
            self._maybe_cache_plane(key, plane, stamps)
        return plane

    def _cached_plane(
        self, key: tuple[int, int, int, int], array: Any, selection: _Selection
    ) -> np.ndarray | None:
        """The decoded plane, if none of its chunk files has changed since."""
        with self._plane_cache_lock:
            cached = self._plane_cache.get(key)
        if cached is None:
            return None
        plane, stamps = cached
        fresh = _chunk_stamps(array, selection) == stamps
        with self._plane_cache_lock:
            # Another request may have refreshed the entry while the files were looked at.
            if self._plane_cache.get(key) is not cached:
                return None
            if not fresh:
                self._evict_cached_plane(key)
                # A changed chunk may also invalidate a previously sampled display window.
                self.window_cache.clear()
                return None
            self._plane_cache.move_to_end(key)
            process_key = (id(self), key)
            if process_key in _PROCESS_PLANE_CACHE_LRU:
                _PROCESS_PLANE_CACHE_LRU.move_to_end(process_key)
            return plane

    def _evict_cached_plane(self, key: tuple[int, int, int, int]) -> None:
        global _PROCESS_PLANE_CACHE_BYTES
        with _PROCESS_PLANE_CACHE_LOCK:
            entry = self._plane_cache.pop(key, None)
            if entry is not None:
                self._plane_cache_bytes -= int(entry[0].nbytes)
            process_entry = _PROCESS_PLANE_CACHE_LRU.pop((id(self), key), None)
            if process_entry is not None:
                _PROCESS_PLANE_CACHE_BYTES -= process_entry[1]

    def _maybe_cache_plane(
        self,
        key: tuple[int, int, int, int],
        plane: np.ndarray,
        stamps: _ChunkStamps,
    ) -> None:
        global _PROCESS_PLANE_CACHE_BYTES
        nbytes = int(plane.nbytes)
        # Never materialize a gigapixel plane into the cache — tiles read bounded regions.
        if nbytes > _PLANE_CACHE_MAX_PLANE_BYTES or nbytes > _PLANE_CACHE_MAX_BYTES:
            return
        with _PROCESS_PLANE_CACHE_LOCK:
            self._evict_cached_plane(key)
            self._plane_cache[key] = (plane, stamps)
            self._plane_cache.move_to_end(key)
            self._plane_cache_bytes += nbytes
            process_key = (id(self), key)
            _PROCESS_PLANE_CACHE_LRU[process_key] = (self._plane_cache_owner_ref, nbytes)
            _PROCESS_PLANE_CACHE_LRU.move_to_end(process_key)
            _PROCESS_PLANE_CACHE_BYTES += nbytes
            while (
                _PROCESS_PLANE_CACHE_BYTES > _PLANE_CACHE_MAX_BYTES
                or len(_PROCESS_PLANE_CACHE_LRU) > _PLANE_CACHE_MAX_ENTRIES
            ):
                evicted_key, (owner_ref, evicted_nbytes) = _PROCESS_PLANE_CACHE_LRU.popitem(
                    last=False
                )
                _PROCESS_PLANE_CACHE_BYTES -= evicted_nbytes
                owner = owner_ref()
                if owner is None:
                    continue
                owner_entry = owner._plane_cache.pop(evicted_key[1], None)
                if owner_entry is not None:
                    owner._plane_cache_bytes -= int(owner_entry[0].nbytes)

    def read_region(
        self,
        *,
        level: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        t: int = 0,
        c: int = 0,
        z: int = 0,
    ) -> np.ndarray:
        """Read a bounded 2D (Y, X) region (a tile) — only the covering chunks."""
        level = self._validated_level(level)
        h, w = self.level_yx(level)
        bounds = (("y0", y0), ("y1", y1), ("x0", x0), ("x1", x1))
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            for _, value in bounds
        ):
            raise ImageRequestError("region bounds must be integers")
        y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ImageRequestError(
                f"region [{y0}:{y1}, {x0}:{x1}] is outside level geometry ({h}, {w})"
            )
        selection = self._index_tuple(level, t=t, c=c, z=z, y=slice(y0, y1), x=slice(x0, x1))
        pixels, _ = _read_array(self.levels[level].array, selection)
        return _as_2d_yx(pixels, stored_spatial_order=self._spatial_axis_order())

    def level_yx(self, level: int) -> tuple[int, int]:
        """(height, width) of a multiscale level."""
        level = self._validated_level(level)
        shp = self.levels[level].shape
        yp, xp = self._axis_pos("y"), self._axis_pos("x")
        if yp is None or xp is None:
            raise NgffError("OME-NGFF viewer requires explicit 'y' and 'x' axes")
        return int(shp[yp]), int(shp[xp])

    def read_display_sample(self, *, c: int = 0) -> np.ndarray:
        """Read a bounded, deterministic sample for global display-window estimation.

        Nine distributed patches come from the smallest multiscale level. A patch is at
        most 128x128 (configurable) and no more than one quarter of each non-degenerate
        spatial dimension, so first-tile rendering never performs a whole-plane read just
        to choose contrast. The returned vector is a rendering heuristic, never reported
        as an exact scientific intensity range.
        """

        level = len(self.levels) - 1
        h, w = self.level_yx(level)
        patch_edge = _DISPLAY_SAMPLE_PATCH_EDGE
        patch_h = min(patch_edge, max(1, (h + 3) // 4))
        patch_w = min(patch_edge, max(1, (w + 3) // 4))
        y_starts = tuple(dict.fromkeys((0, (h - patch_h) // 2, h - patch_h)))
        x_starts = tuple(dict.fromkeys((0, (w - patch_w) // 2, w - patch_w)))
        patches = [
            self.read_region(
                level=level,
                y0=y0,
                y1=y0 + patch_h,
                x0=x0,
                x1=x0 + patch_w,
                c=c,
            ).reshape(-1)
            for y0 in y_starts
            for x0 in x_starts
        ]
        return np.concatenate(patches) if len(patches) > 1 else patches[0]

    def thumbnail_level(self, max_size: int) -> int:
        """Smallest level whose long edge is still >= max_size (bounded, fast)."""
        chosen = len(self.levels) - 1
        for i in range(len(self.levels)):
            h, w = self.level_yx(i)
            if max(h, w) <= max_size:
                return i
            chosen = i
        return chosen

    @property
    def intensity_range_status(self) -> str:
        """Why :meth:`intensity_range` is exact or unavailable."""

        return self._intensity_range_status

    def intensity_range(self) -> tuple[float, float] | None:
        """Exact finite min/max over the complete smallest multiscale array.

        The method never samples.  If the full smallest level exceeds either configured
        scan cap, or cannot be read, it returns ``None`` and records an explicit status.
        This range describes the stored smallest level, not unscanned full-resolution data.
        """
        if self._intensity_range_evaluated:
            return self._intensity_range
        self._intensity_range_evaluated = True
        try:
            small = len(self.levels) - 1
            level = self.levels[small]
            elements = math.prod(level.shape)
            decoded_bytes = elements * int(self.dtype.itemsize)
            if (
                elements > _INTENSITY_RANGE_MAX_ELEMENTS
                or decoded_bytes > _INTENSITY_RANGE_MAX_BYTES
            ):
                self._intensity_range_status = "unknown_budget_exceeded"
                return None
            values, _ = _read_array(level.array, (slice(None),) * len(level.shape))
            flat = values.reshape(-1)
            if np.issubdtype(flat.dtype, np.floating):
                flat = flat[np.isfinite(flat)]
            if flat.size == 0:
                self._intensity_range_status = "unknown_no_finite_values"
                return None
            lo, hi = float(flat.min()), float(flat.max())
        except SourceTooLargeError:
            self._intensity_range_status = "unknown_budget_exceeded"
            return None
        except Exception:  # metadata is best-effort, never fatal
            self._intensity_range_status = "unknown_read_error"
            return None
        self._intensity_range = (lo, hi)
        self._intensity_range_status = "exact_smallest_level"
        return self._intensity_range


def _as_2d_yx(plane: np.ndarray, *, stored_spatial_order: tuple[str, str]) -> np.ndarray:
    """Return a spatial read in canonical ``(Y, X)`` order.

    Scalar indexing drops every non-spatial dimension, while slices retain both spatial
    dimensions even when either has length one.  Rejecting any other rank avoids silently
    reshaping a malformed or unexpectedly indexed scientific array.
    """

    arr = np.asarray(plane)
    if arr.ndim != 2:
        raise NgffError(f"spatial read returned rank {arr.ndim}; expected exactly two dimensions")
    if stored_spatial_order == ("y", "x"):
        return cast(np.ndarray, arr)
    if stored_spatial_order == ("x", "y"):
        return cast(np.ndarray, arr.T)
    raise NgffError(f"unsupported stored spatial-axis order {stored_spatial_order!r}")


def open_ngff(path: str, *, multiscale: int | str | None = None) -> NgffImage:
    """Open one OME-Zarr image and parse its NGFF metadata.

    ``multiscale`` is either a bounded zero-based list index or an exact
    ``multiscales[].name``. It is optional only when exactly one multiscale image
    exists; ambiguous stores fail closed. Pixel arrays remain lazy. At most five
    values are read eagerly only when a valid transformation uses a path-backed
    scale or translation vector.
    """
    try:
        import zarr
    except Exception as exc:
        raise NgffError(f"zarr is not installed: {exc!r}") from exc

    if not stat.S_ISDIR(os.stat(path).st_mode):
        raise NgffError(f"not a directory: {path!r}")
    attrs = _read_attrs(path)
    multiscales, container_version, nested_ome = _ngff_metadata(attrs)
    if not multiscales:
        raise NgffError(
            f"no OME-NGFF 'multiscales' metadata in {path!r}; generic Zarr axis "
            "semantics are not guessed by the OME-NGFF viewer"
        )

    group: Any
    try:
        group = zarr.open_group(path, mode="r")
    except Exception:  # fall back to generic open
        try:
            group = zarr.open(path, mode="r")
        except Exception as exc:
            raise NgffError(f"zarr could not open {path!r}: {exc!r}") from exc

    ms, selected_index = _select_multiscale(multiscales, multiscale)
    version = _selected_version(ms, container_version)
    datasets = ms.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise NgffError(f"OME-Zarr multiscale has no datasets in {path!r}")
    if len(datasets) > _MAX_LEVELS:
        raise NgffError(
            f"OME-NGFF declares {len(datasets)} resolution levels; limit is {_MAX_LEVELS}"
        )

    opened: list[tuple[str, Any, tuple[int, ...], dict[str, Any]]] = []
    ndim: int | None = None
    dtype: np.dtype | None = None
    seen_paths: set[str] = set()
    for dataset_index, ds in enumerate(datasets):
        if not isinstance(ds, dict):
            raise NgffError(f"OME-NGFF datasets[{dataset_index}] must be an object")
        dpath = _validated_dataset_path(
            ds.get("path"),
            context=f"datasets[{dataset_index}]",
        )
        if dpath in seen_paths:
            raise NgffError(f"OME-NGFF dataset path {dpath!r} is duplicated")
        seen_paths.add(dpath)
        try:
            arr = group if dpath == "" and hasattr(group, "shape") else group[dpath]
        except Exception as exc:
            raise NgffError(f"missing multiscale level {dpath!r} in {path!r}: {exc!r}") from exc
        try:
            shape = tuple(int(s) for s in arr.shape)
        except Exception as exc:
            raise NgffError(f"multiscale level {dpath!r} is not a readable Zarr array") from exc
        if any(size <= 0 for size in shape):
            raise NgffError(f"multiscale level {dpath!r} has a non-positive dimension")
        if ndim is None:
            ndim = len(shape)
        elif len(shape) != ndim:
            raise NgffError(
                f"multiscale level {dpath!r} dimensionality {len(shape)} does not match {ndim}"
            )
        current_dtype = np.dtype(arr.dtype)
        if current_dtype.kind not in _RENDERABLE_DTYPE_KINDS:
            raise NgffError(
                f"unsupported pixel dtype {current_dtype!r}: the OME-Zarr viewer renders "
                "only real scalar bool, integer, and floating-point arrays"
            )
        _check_chunk_size(arr, name=f"multiscale level {dpath!r}")
        if dtype is None:
            dtype = current_dtype
        elif current_dtype != dtype:
            raise NgffError(
                f"multiscale level {dpath!r} dtype {current_dtype} does not match "
                f"base dtype {dtype}"
            )
        opened.append((dpath, arr, shape, ds))

    if ndim is None:
        raise NgffError("OME-NGFF multiscale contains no readable arrays")

    axes, axis_units, axis_types = _validated_axes(ms, ndim, version=version)
    if version == "0.5":
        _validate_v05_dimension_names(ms, opened)
    if "coordinateTransformations" in ms:
        global_sequence = _validated_transform_sequence(
            ms["coordinateTransformations"],
            ndim=ndim,
            group=group,
            context="multiscales.coordinateTransformations",
        )
    else:
        global_sequence = []

    _validate_resolution_shape_order(axes, axis_types, opened)
    _validate_viewer_axis_geometry(axes, opened)

    levels: list[NgffLevel] = []
    for dataset_index, (dpath, arr, shape, ds) in enumerate(opened):
        if "coordinateTransformations" not in ds:
            raise NgffError(f"datasets[{dataset_index}].coordinateTransformations is required")
        dataset_sequence = _validated_transform_sequence(
            ds["coordinateTransformations"],
            ndim=ndim,
            group=group,
            context=f"datasets[{dataset_index}].coordinateTransformations",
        )
        scale, level_translation = _compose_transform_sequences(
            ndim, dataset_sequence, global_sequence
        )
        levels.append(
            NgffLevel(
                path=dpath,
                array=arr,
                shape=shape,
                scale=scale,
                translation=level_translation,
                axis_units=axis_units,
            )
        )

    _validate_spatial_scale_order(axes, levels)

    # Canonical sizes from level 0 (full res). physical = scale per axis (t = time
    # increment); units = the NGFF axis unit (x/y "micrometer", t "hour", …).
    base = levels[0]
    sizes = {ax: 1 for ax in _CANONICAL}
    physical = {ax: 0.0 for ax in _CANONICAL}
    translation = {ax: 0.0 for ax in _CANONICAL}
    units = {ax: "" for ax in _CANONICAL}
    for canonical in _CANONICAL:
        if canonical in axes:
            pos = axes.index(canonical)
            sizes[canonical] = int(base.shape[pos])
            physical[canonical] = float(base.scale[pos])
            translation[canonical] = float(base.translation[pos])
            units[canonical] = axis_units[pos]

    ome = attrs.get("ome")
    if nested_ome:
        omero = ome.get("omero") if isinstance(ome, dict) else None
    else:
        omero = attrs.get("omero")
    channels = _parse_channels(omero, sizes["c"])

    name = ms.get("name")
    if not name and isinstance(omero, dict):
        name = omero.get("name")
    return NgffImage(
        path=path,
        axes=axes,
        levels=levels,
        dtype=dtype or np.dtype("uint16"),
        channels=channels,
        sizes=sizes,
        physical=physical,
        translation=translation,
        units=units,
        omero=omero if isinstance(omero, dict) else None,
        multiscale_name=str(ms.get("name")) if ms.get("name") else None,
        multiscale_index=selected_index,
        name=str(name) if name else None,
        version=version,
    )
