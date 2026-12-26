"""Pictures without a decoder, for tests of the service and of the proxy in front of it."""

from __future__ import annotations

import io
from typing import Any

from ultra_deepagents.imaging import viewerinfo
from ultra_deepagents.imaging.engine_api import EngineUnavailable, _Hdf5EngineMixin
from ultra_deepagents.imaging.errors import ImageRequestError

__all__ = ["StubEngine"]


class StubEngine(_Hdf5EngineMixin):
    """Deterministic Pillow-only backend for tests/CI without the native lib.

    Output is a pure function of the request, so callers can assert determinism
    and content-type and the Go proxy can be tested end-to-end. HDF5 ops are NOT
    stubbed — they read the real file with h5py (via :class:`_Hdf5EngineMixin`), so
    the hdf5 endpoints are exercised end-to-end against synthetic fixtures in tests.
    """

    def __init__(self) -> None:
        try:
            from PIL import Image
        except Exception as exc:  # pragma: no cover
            raise EngineUnavailable("StubEngine requires Pillow") from exc
        self._Image = Image

    def meta(self, path: str) -> dict[str, Any]:
        seed = _seed(path)
        return {
            "format": "STUB",
            "image_num_x": 1024,
            "image_num_y": 1024,
            "image_num_z": 1 + seed % 64,
            "image_num_c": 1 + seed % 3,
            "image_num_t": 1,
            "image_pixel_depth": 16,
            "image_pixel_format": "unsigned integer",
        }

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
        return self._png(
            tile_size,
            tile_size,
            _seed(path, "tile", level, col, row, t, z, channels, colors),
        )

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
        return self._png(512, 512, _seed(path, "slice", z, t, level, colors, full_resolution))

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
        return self._png(max_size, max_size, _seed(path, "thumb", z, t, level, colors))

    def atlas(
        self,
        path,
        *,
        level=None,
        channels=None,
        colors=None,
        t=0,
    ) -> bytes:
        return self._png(512, 512, _seed(path, "atlas", level, t, channels, colors))

    def histogram(self, path, *, bins=256, channels=None, t=0, scope="volume") -> dict[str, Any]:
        seed = _seed(path, "hist", bins)
        selected = [int(value) - 1 for value in channels] if channels else [0]
        edges = [65535.0 * index / int(bins) for index in range(int(bins) + 1)]
        entries = []
        for channel in selected:
            counts = [((seed + channel * 104729 + i * 2654435761) % 997) for i in range(int(bins))]
            entries.append(
                {
                    "index": channel,
                    "counts": counts,
                    "edges": edges,
                    "min": 0.0,
                    "max": 65535.0,
                    "sample_count": sum(counts),
                }
            )
        return {
            "bins": int(bins),
            "dtype": "uint16",
            "channels": entries,
            "t": int(t),
            "scope": str(scope),
            "sample_count": sum(entry["sample_count"] for entry in entries),
        }

    def viewer_info(self, path, name=None) -> dict[str, Any]:
        hdf5_info = self._maybe_hdf5_viewer_info(path, name)
        if hdf5_info is not None:
            return hdf5_info
        seed = _seed(path)
        # Deterministic meta WITH a pyramid so the tile path is exercisable in tests.
        meta = {
            "format": "STUB",
            "image_num_x": 2048,
            "image_num_y": 2048,
            "image_num_z": 1 + seed % 16,
            "image_num_c": 1 + seed % 3,
            "image_num_t": 1,
            "image_pixel_depth": 16,
            "image_pixel_format": "unsigned integer",
            "image_num_resolution_levels": 4,
            "image_res_l_scales": "1.0,0.5,0.25,0.125",
            "tile_size_x": "256",
            "pixel_resolution_x": 0.5,
            "pixel_resolution_y": 0.5,
            "pixel_resolution_z": 1.0,
        }
        return viewerinfo.build_viewer_info(meta)

    def scalar_volume(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        if str(sampling or "box").strip().lower() == "nearest":
            raise ImageRequestError(
                "unsupported nearest scalar sampling: exact Mask source required"
            )
        seed = _seed(path, "vol", channel, t)
        w = h = 16
        d = 1 + seed % 8
        data = bytes(bytearray(((seed + i) & 0xFF) for i in range(w * h * d * 4)))
        return {
            "data": data,
            "width": w,
            "height": h,
            "depth": d,
            "dtype": "float32",
            "bytes_per_voxel": 4,
            "raw_min": 0.0,
            "raw_max": 255.0,
            "channel": channel or 0,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "t": t or 0,
            "source_width": w,
            "source_height": h,
            "source_depth": d,
            "downsample_x": 1,
            "downsample_y": 1,
            "downsample_z": 1,
            "preview_policy": "stub-exact-v1",
            "sampling": sampling,
        }

    def scalar_plan(self, path, *, channel=0, t=0, sampling="box") -> dict[str, Any]:
        volume = self.scalar_volume(path, channel=channel, t=t, sampling=sampling)
        return {
            key: value
            for key, value in volume.items()
            if key not in {"data", "raw_min", "raw_max", "scl_slope", "scl_inter"}
        } | {"pages": 0}

    def _png(self, w: int, h: int, seed: int) -> bytes:
        w = max(1, int(w))
        h = max(1, int(h))
        # Deterministic gradient tinted by the seed; cheap and reproducible.
        r = seed & 0xFF
        g = (seed >> 8) & 0xFF
        b = (seed >> 16) & 0xFF
        data = bytearray(w * h * 3)
        for y in range(h):
            row = (y * 255) // h
            for x in range(w):
                i = (y * w + x) * 3
                data[i] = (r + ((x * 255) // w)) & 0xFF
                data[i + 1] = (g + row) & 0xFF
                data[i + 2] = b
        img = self._Image.frombytes("RGB", (w, h), bytes(data))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def _seed(*parts: Any) -> int:
    """Stable non-cryptographic seed from request parts (deterministic across runs)."""
    h = 1469598103934665603  # FNV-1a 64-bit
    for token in (str(p) for p in parts):
        for ch in token.encode("utf-8"):
            h ^= ch
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h
