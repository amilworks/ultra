"""Which image engine a worker process gets.

The user-facing fallback ladder is

- :class:`~ultra_deepagents.imaging.native_engine.LibBioImageEngine`: the real engine over
  ``libbioimage``, which needs ``libimgcnv.so`` and the ``libbioimage`` wheel;
- :class:`~ultra_deepagents.imaging.bioio_engine.BioioEngine`: a real tifffile/bioio decoder
  when the native binding is unavailable;
- :class:`Hdf5OnlyEngine`: a final honest fallback that serves HDF5 through h5py and refuses
  raster formats it cannot decode.

Only tests select :class:`~ultra_deepagents.imaging.stub_engine.StubEngine`, whose pictures are
made up.
"""

from __future__ import annotations

from typing import Any

from ultra_deepagents.imaging.engine_api import EngineUnavailable, ImageEngine, _Hdf5EngineMixin
from ultra_deepagents.imaging.errors import SourceDecodeError
from ultra_deepagents.imaging.native_engine import LibBioImageEngine
from ultra_deepagents.imaging.stub_engine import StubEngine

__all__ = ["Hdf5OnlyEngine", "build_engine"]


class Hdf5OnlyEngine(_Hdf5EngineMixin):
    """Serve HDF5 data for real and refuse raster requests honestly.

    This is the last user-facing fallback when neither native libbioimage nor the
    Python raster decoder is available. ``StubEngine`` deliberately fabricates
    deterministic pixels and is therefore only selected explicitly by tests.
    """

    _REFUSAL = (
        "unsupported format: this image service is running in hdf5-only mode "
        "(no raster decoder is available)"
    )

    def _refuse(self):
        raise SourceDecodeError(self._REFUSAL)

    def meta(self, path: str) -> dict[str, Any]:
        return self._refuse()

    def tile(
        self,
        path,
        *,
        level=0,
        col=0,
        row=0,
        tile_size=512,
        t=0,
        z=0,
        channels=None,
        colors=None,
    ) -> bytes:
        return self._refuse()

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
        return hdf5_png if hdf5_png is not None else self._refuse()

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
        return hdf5_png if hdf5_png is not None else self._refuse()

    def atlas(
        self,
        path,
        *,
        level=None,
        channels=None,
        colors=None,
        t=0,
    ) -> bytes:
        return self._refuse()

    def atlas_plan(self, path, *, channels=None, colors=None, level=None, t=0) -> dict[str, Any]:
        return self._refuse()

    def atlas_windows(self, path, *, depth, level, channels, paged, t=0):
        return self._refuse()

    def atlas_cell(self, path, *, z, level, channels, colors, windows, cell_w, cell_h, paged, t=0):
        return self._refuse()

    def atlas_cells(
        self, path, *, zs, level, channels, colors, windows, cell_w, cell_h, paged, t=0
    ):
        return self._refuse()

    def scalar_plan(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        return self._refuse()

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
        return self._refuse()

    def histogram(self, path, *, bins=256, channels=None, t=0, scope="volume") -> dict[str, Any]:
        return self._refuse()

    def viewer_info(self, path, name=None) -> dict[str, Any]:
        hdf5_info = self._maybe_hdf5_viewer_info(path, name)
        return hdf5_info if hdf5_info is not None else self._refuse()

    def scalar_volume(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        return self._refuse()


def build_engine(
    *, prefer_real: bool = True, cache_size: int = 4, hdf5_only: bool = False
) -> ImageEngine:
    """Construct the highest-fidelity available image engine.

    The user-facing fallback ladder is native libbioimage, then the real Python
    decoder, then HDF5-only refusal. The pixel-fabricating stub remains an
    explicit tests-only opt-out.
    """
    import logging

    log = logging.getLogger(__name__)
    if hdf5_only:
        log.info("imaging: using Hdf5OnlyEngine (rasters refused as unsupported)")
        return Hdf5OnlyEngine()
    if not prefer_real:
        return StubEngine()
    try:
        engine = LibBioImageEngine(cache_size=cache_size)
        log.info("imaging: using LibBioImageEngine")
        return engine
    except EngineUnavailable as exc:
        log.warning("imaging: libbioimage unavailable (%s); trying BioioEngine", exc)
    try:
        from ultra_deepagents.imaging.bioio_engine import BioioEngine

        engine = BioioEngine(cache_size=cache_size)
        log.info("imaging: using BioioEngine")
        return engine
    except Exception as exc:  # noqa: BLE001 - any dependency failure drops one tier
        log.warning("imaging: BioioEngine unavailable (%s); serving HDF5 only", exc)
    return Hdf5OnlyEngine()
