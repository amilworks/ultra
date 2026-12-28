"""Which reader opens which file."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

from ultra_deepagents.imaging import hdf5
from ultra_deepagents.imaging.bioio_engine import BioioEngine
from ultra_deepagents.imaging.bioio_sources import is_tiff
from ultra_deepagents.imaging.derivative_manifest import is_ultra_owned_pyramid
from ultra_deepagents.imaging.engine_api import (
    AtlasPlan,
    Engine,
    EngineUnavailable,
    ScalarPlan,
    View,
)
from ultra_deepagents.imaging.errors import ImageRequestError, SourceDecodeError, decoding
from ultra_deepagents.imaging.native_engine import LibBioImageEngine
from ultra_deepagents.imaging.pixels import Window
from ultra_deepagents.imaging.stub_engine import StubEngine

__all__ = ["RoutingEngine", "build_engine"]

logger = logging.getLogger(__name__)


class RoutingEngine(Engine):
    """Gives every file to the reader for it.

    HDF5 data files are read with h5py. The TIFF files of users go to ``tiff``, because
    libbioimage can mix up the planes, times and channels of a stack. Only their tiles and
    atlases come from ``raster``: they are asked for until the pyramid of the file is ready, which
    ``raster`` reads as well, and so the brightness does not change then. All other files go to
    ``raster``. A reader that is not installed is None.
    """

    def __init__(self, raster: Engine | None, tiff: Engine | None) -> None:
        self._raster = raster
        self._tiff = tiff

    def _for_grid(self, path: str) -> Engine:
        if _is_hdf5(path):
            raise ImageRequestError("an HDF5 file is shown one dataset at a time")
        return _installed_for(path, self._raster)

    def _for_planes(self, path: str) -> Engine:
        if is_tiff(path) and not is_ultra_owned_pyramid(path):
            return _installed_for(path, self._tiff)
        return self._for_grid(path)

    def hdf5(self, operation: str, path: str, *args: Any, **options: Any) -> Any:
        """One of the functions of the HDF5 viewer."""
        with decoding(path):
            return getattr(hdf5, operation)(path, *args, **options)

    def viewer_info(self, path: str, name: str | None = None) -> dict[str, Any]:
        """``name`` is the name that the file had when it was uploaded. The stored file can have
        lost the extension that tells an HDF5 file from an image."""
        name = name or os.path.basename(path)
        if _is_hdf5(name):
            info: dict[str, Any] = self.hdf5("build_hdf5_viewer_info", path, original_name=name)
            return info
        return self._for_planes(path).viewer_info(path)

    def slice_plane(
        self,
        path: str,
        view: View,
        *,
        full_resolution: bool = True,
        mask_above: float | None = None,
    ) -> bytes:
        if not _is_hdf5(path):
            return self._for_planes(path).slice_plane(
                path, view, full_resolution=full_resolution, mask_above=mask_above
            )
        _refuse_channels(view)
        if mask_above is not None:
            raise ImageRequestError("unsupported mask slice for this source decoder")
        dataset = self.hdf5("default_dataset_path", path)
        if not dataset:
            raise ImageRequestError("no renderable dataset in HDF5 file")
        plane: bytes = self.hdf5("slice_png", path, dataset, axis="z", index=view.z)
        return plane

    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        if not _is_hdf5(path):
            return self._for_planes(path).thumbnail(path, view, max_size=max_size)
        _refuse_channels(view)
        thumbnail: bytes = self.hdf5("thumbnail_png", path, max_size=max_size)
        return thumbnail

    def display_histogram(
        self, path: str, *, channels: list[int], t: int, bins: int
    ) -> dict[str, Any]:
        return self._for_planes(path).display_histogram(path, channels=channels, t=t, bins=bins)

    def volume_histogram(self, path: str, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        return self._for_planes(path).volume_histogram(path, channel=channel, t=t, bins=bins)

    def scalar_plan(self, path: str, *, channel: int, t: int, sampling: str) -> ScalarPlan:
        return self._for_planes(path).scalar_plan(path, channel=channel, t=t, sampling=sampling)

    def scalar_planes(self, path: str, plan: ScalarPlan, zs: Sequence[int]) -> list[Any]:
        return self._for_planes(path).scalar_planes(path, plan, zs)

    def tile(self, path: str, view: View, *, col: int, row: int, size: int) -> bytes:
        return self._for_grid(path).tile(path, view, col=col, row=row, size=size)

    def atlas_plan(self, path: str, view: View) -> AtlasPlan:
        return self._for_grid(path).atlas_plan(path, view)

    def atlas_windows(self, path: str, plan: AtlasPlan) -> list[Window]:
        return self._for_grid(path).atlas_windows(path, plan)

    def atlas_cells(
        self, path: str, plan: AtlasPlan, windows: Sequence[Window], zs: Sequence[int]
    ) -> list[Any]:
        return self._for_grid(path).atlas_cells(path, plan, windows, zs)


def _is_hdf5(name: str) -> bool:
    """By the name alone: images (.ims) and other data (.mat, .nc) can be HDF5 inside, too."""
    return hdf5.is_hdf5_data_file(os.path.basename(name))


def _refuse_channels(view: View) -> None:
    if view.channels is not None:
        raise ImageRequestError("the channels of an HDF5 file are chosen for one dataset at a time")


def _installed_for(path: str, reader: Engine | None) -> Engine:
    if reader is None:
        raise SourceDecodeError(
            f"unsupported format: no reader for {os.path.basename(path)} is installed"
        )
    return reader


def build_engine(*, prefer_real: bool = True, cache_size: int = 4) -> RoutingEngine:
    """All readers that are installed here. ``prefer_real=False`` is for tests: it makes up the
    pictures of images."""
    if not prefer_real:
        stub = StubEngine()
        return RoutingEngine(stub, stub)
    tiff = _build(BioioEngine, cache_size)
    return RoutingEngine(_build(LibBioImageEngine, cache_size) or tiff, tiff)


def _build(reader: Callable[..., Engine], cache_size: int) -> Engine | None:
    try:
        engine = reader(cache_size=cache_size)
    except EngineUnavailable as exc:
        logger.warning("imaging: %s", exc)
        return None
    logger.info("imaging: using %s", type(engine).__name__)
    return engine
