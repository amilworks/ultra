"""What every image engine has in common: the operations the image service calls, the error for
a decoder that is not installed, and small helpers of the decoding engines.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from ultra_deepagents.imaging import hdf5
from ultra_deepagents.imaging.errors import ImageRequestError, decoding

__all__ = ["EngineUnavailable", "ImageEngine"]


class _Hdf5EngineMixin:
    """HDF5 data-viewer operations, shared by both engines.

    Unlike raster decode (libbioimage vs stub), an HDF5 file is opened directly with
    :mod:`h5py`, so the implementation is identical regardless of engine backend. Each
    op is a thin delegation to :mod:`ultra_deepagents.imaging.hdf5` and runs in the
    process pool (via ``runner.call``) so a poison file is crash/timeout isolated. The
    ``name`` hint lets the caller pass the upload's original filename when the on-disk
    blob path has lost its extension (see :meth:`_maybe_hdf5_viewer_info`)."""

    def _maybe_hdf5_viewer_info(self, path: str, name: str | None = None) -> dict[str, Any] | None:
        basename = name or os.path.basename(path)
        if not hdf5.is_hdf5_data_file(basename):
            return None
        with decoding(path):
            return hdf5.build_hdf5_viewer_info(path, original_name=basename)

    def _maybe_hdf5_thumbnail(self, path: str, max_size: int) -> bytes | None:
        if not hdf5.is_hdf5_data_file(os.path.basename(path)):
            return None
        with decoding(path):
            return hdf5.thumbnail_png(path, max_size=max_size)

    def _maybe_hdf5_slice(self, path: str, z: Any) -> bytes | None:
        if not hdf5.is_hdf5_data_file(os.path.basename(path)):
            return None
        with decoding(path):
            dataset = hdf5.default_dataset_path(path)
            if not dataset:
                raise ImageRequestError("no renderable dataset in HDF5 file")
            return hdf5.slice_png(path, dataset, axis="z", index=None if z is None else int(z))

    def hdf5_dataset_summary(
        self, path: str, dataset_path: str, *, file_id: str = ""
    ) -> dict[str, Any]:
        with decoding(path):
            return hdf5.dataset_summary(path, dataset_path, file_id=file_id)

    def hdf5_materials_dashboard(self, path: str, *, file_id: str = "") -> dict[str, Any]:
        with decoding(path):
            return hdf5.materials_dashboard(path, file_id=file_id)

    def hdf5_slice_png(
        self,
        path: str,
        dataset_path: str,
        *,
        axis: str = "z",
        index: int | None = None,
        component: int = 0,
        feature_ids: str | None = None,
    ) -> bytes:
        with decoding(path):
            return hdf5.slice_png(
                path,
                dataset_path,
                axis=axis,
                index=index,
                component=component,
                feature_ids=feature_ids,
            )

    def hdf5_atlas_png(self, path: str, dataset_path: str, **kwargs: Any) -> bytes:
        with decoding(path):
            return hdf5.atlas_png(path, dataset_path, **kwargs)

    def hdf5_scalar_volume(
        self, path: str, dataset_path: str, *, channel: int = 0
    ) -> dict[str, Any]:
        with decoding(path):
            return hdf5.scalar_volume(path, dataset_path, channel=channel)

    def hdf5_histogram(
        self, path: str, dataset_path: str, *, component: int = 0, bins: int = 24, file_id: str = ""
    ) -> dict[str, Any]:
        with decoding(path):
            return hdf5.dataset_histogram(
                path, dataset_path, component=component, bins=bins, file_id=file_id
            )

    def hdf5_table(
        self, path: str, dataset_path: str, *, offset: int = 0, limit: int = 12, file_id: str = ""
    ) -> dict[str, Any]:
        with decoding(path):
            return hdf5.table_preview(
                path, dataset_path, offset=offset, limit=limit, file_id=file_id
            )


def _engine_cache_entries() -> int:
    """Max entries for the per-worker metadata caches (env-overridable)."""
    try:
        value = int(os.environ.get("ULTRA_IMAGE_ENGINE_CACHE_ENTRIES", "256") or "256")
    except ValueError:
        return 256
    return value if value > 0 else 256


class _BoundedDict(dict):
    """A dict that evicts its oldest entry once it exceeds ``max_size`` (insertion
    order). Keeps a worker's metadata caches from growing without bound across many
    distinct files; the per-file working set is tiny, so eviction never thrashes."""

    def __init__(self, max_size: int) -> None:
        super().__init__()
        self._max = max(1, max_size)

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self:
            super().__delitem__(key)
        super().__setitem__(key, value)
        while len(self) > self._max:
            super().__delitem__(next(iter(self)))


# Target long-edge (px) for a non-full-resolution z-scrub frame: the engine reads
# the smallest pyramid level whose long edge is still >= this, so a transient scrub
# frame stays crisp at typical viewports while decoding/transferring far less than
# a native plane. Sub-target planes stay native (no downscale).
SCRUB_MAX_DIMENSION = 1024


class EngineUnavailable(RuntimeError):  # noqa: N818 - stable public exception name
    """Raised when a backend's native dependencies are not installed."""


@runtime_checkable
class ImageEngine(Protocol):
    """Decode/convert operations the image service needs from the engine."""

    def meta(self, path: str) -> dict[str, Any]:
        """Image metadata dict (dims, channels, resolution, ...)."""
        ...

    def tile(
        self,
        path: str,
        *,
        level: int,
        col: int,
        row: int,
        tile_size: int = 512,
        t: int = 0,
        z: int = 0,
        channels: Sequence[int] | None = None,
        colors: Any = None,
    ) -> bytes:
        """One embedded tile as PNG (bounded read). ``colors`` enables additive
        multi-channel LUT compositing."""
        ...

    def slice_plane(
        self,
        path: str,
        *,
        z: int | None = None,
        t: int | None = None,
        level: int | None = None,
        channels: Sequence[int] | None = None,
        colors: Any = None,
        full_resolution: bool = True,
        scalar_render_mode: str = "intensity",
        scalar_threshold_value: float | None = None,
        scalar_threshold_foreground: str = "above",
    ) -> bytes:
        """A 2D plane (z/t) as PNG. ``full_resolution=False`` may read a bounded level."""
        ...

    def thumbnail(
        self,
        path: str,
        *,
        max_size: int = 256,
        z: int | None = None,
        t: int | None = None,
        level: int | None = None,
        channels: Sequence[int] | None = None,
        colors: Any = None,
    ) -> bytes:
        """A thumbnail (or one z-scrub frame when ``z`` is set) as PNG."""
        ...

    def atlas(
        self,
        path: str,
        *,
        level: int | None = None,
        t: int = 0,
        channels: Sequence[int] | None = None,
        colors: Any = None,
    ) -> bytes:
        """A texture atlas (z-stack -> 2D grid) as PNG. ``colors`` enables
        additive multi-channel LUT compositing of the stack."""
        ...

    def histogram(
        self,
        path: str,
        *,
        bins: int = 256,
        channels: Sequence[int] | None = None,
        t: int = 0,
        scope: str = "volume",
    ) -> dict[str, Any]:
        """Per-channel intensity histogram."""
        ...

    def viewer_info(self, path: str, name: str | None = None) -> dict[str, Any]:
        """Structured viewer metadata (axis_sizes, channels, spacing, tile_scheme).

        ``name`` is the upload's original filename, used to detect HDF5-data files
        when the on-disk blob path has lost its extension."""
        ...

    def scalar_volume(
        self, path: str, *, channel: int = 0, t: int = 0, sampling: str = "box"
    ) -> dict[str, Any]:
        """Raw float volume bytes + dims/dtype/min/max for client-side rendering."""
        ...


def _robust_window(values, np) -> tuple[float, float]:
    """A robust [p1, p99] intensity window for a 1-D value array — the same
    convention the atlas/fusion paths use. Missing (NaN) and infinite values do not count.
    Guarantees hi > lo so the mapping never divides by zero on a constant region."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    lo, hi = (float(v) for v in np.percentile(values, (1.0, 99.0)))
    if not hi > lo:
        hi = lo + 1.0
    return (lo, hi)


def _window_to_uint8(arr, windows, np):
    """Map a float array — (H,W) or (C,H,W) — to uint8 by applying a per-channel
    [lo,hi] window: ``out = clip((v - lo) / (hi - lo), 0, 1) * 255``.

    The window is supplied by the caller (one GLOBAL window per image), so EVERY tile
    of an image maps identically — this is what kills the per-tile contrast stretch
    (the checkerboard) that libbioimage's ``-depth 8,D,U`` produces on tiled reads.
    A missing value (NaN) is black. Pure + unit-tested. Preserves the input rank (2-D
    stays 2-D)."""
    single = arr.ndim == 2
    a = arr[np.newaxis, ...] if single else arr
    out = np.empty(a.shape, dtype="uint8")
    for c in range(a.shape[0]):
        lo, hi = windows[c] if c < len(windows) else (windows[-1] if windows else (0.0, 1.0))
        scale = 255.0 / max(float(hi) - float(lo), 1e-6)
        scaled = (a[c].astype("float32") - float(lo)) * scale
        out[c] = np.fmin(np.fmax(scaled, 0.0), 255.0).astype("uint8")
    return out[0] if single else out
