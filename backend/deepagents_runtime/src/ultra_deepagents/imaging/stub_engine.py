"""Pictures without a decoder, for tests of the service and of the proxy in front of it."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from ultra_deepagents.imaging import viewerinfo
from ultra_deepagents.imaging.engine_api import (
    XYZ,
    AtlasPlan,
    Engine,
    ScalarPlan,
    View,
    check_index,
)
from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.pixels import Window, encode_png

__all__ = ["StubEngine"]


class StubEngine(Engine):
    """Makes up every answer. It depends only on the request, so a test can compare two of them."""

    def viewer_info(self, path: str) -> dict[str, Any]:
        seed = _seed(path)
        return viewerinfo.build_viewer_info(
            {
                "format": "STUB",
                "image_num_x": 2048,
                "image_num_y": 2048,
                "image_num_z": 1 + seed % 16,
                "image_num_c": _channel_count(path),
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
        )

    def tile(self, path: str, view: View, *, col: int, row: int, size: int) -> bytes:
        _check_channels(path, view)
        return encode_png(_picture(size, path, "tile", view, col, row))

    def slice_plane(
        self,
        path: str,
        view: View,
        *,
        full_resolution: bool = True,
        mask_above: float | None = None,
    ) -> bytes:
        _check_channels(path, view)
        return encode_png(_picture(512, path, "slice", view, full_resolution, mask_above))

    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        _check_channels(path, view)
        return encode_png(_picture(max_size, path, "thumbnail", view))

    def display_histogram(
        self, path: str, *, channels: list[int], t: int, bins: int
    ) -> dict[str, Any]:
        return _histogram(path, "display", channels, t, bins)

    def volume_histogram(self, path: str, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        return _histogram(path, "volume", [channel], t, bins)

    def atlas_plan(self, path: str, view: View) -> AtlasPlan:
        _check_channels(path, view)
        channels = view.channels or [0]
        return AtlasPlan(
            t=view.t or 0,
            level=view.level or 0,
            channels=channels,
            colors=view.colors or [(1.0, 1.0, 1.0)] * len(channels),
            depth=1,
            columns=1,
            rows=1,
            cell_width=512,
            cell_height=512,
        )

    def atlas_windows(self, path: str, plan: AtlasPlan) -> list[Window]:
        return [(0.0, 65535.0)] * len(plan.channels)

    def atlas_cells(
        self, path: str, plan: AtlasPlan, windows: Sequence[Window], zs: Sequence[int]
    ) -> list[Any]:
        return [_picture(512, path, "atlas", plan, z) for z in zs]

    def scalar_plan(self, path: str, *, channel: int, t: int, sampling: str) -> ScalarPlan:
        if sampling == "nearest":
            raise ImageRequestError(
                "unsupported nearest scalar sampling: exact Mask source required"
            )
        return ScalarPlan(
            channel=channel,
            t=t,
            source_size=XYZ(16, 16, 1 + _seed(path, "volume", channel, t) % 8),
            downsample=XYZ(1, 1, 1),
            dtype="float32",
            sampling=sampling,
            preview_policy="stub-exact-v1",
        )

    def scalar_planes(self, path: str, plan: ScalarPlan, zs: Sequence[int]) -> list[Any]:
        values = np.arange(256, dtype="<f4").reshape(16, 16)
        return [np.roll(values, _seed(path, plan.channel, plan.t, z) % 256) for z in zs]


def _channel_count(path: str) -> int:
    return 1 + _seed(path) % 3


def _check_channels(path: str, view: View) -> None:
    for channel in view.channels or ():
        check_index(channel, "channel", _channel_count(path))


def _picture(edge: int, *request: Any) -> Any:
    """A gradient in the colour of the request."""
    seed = _seed(*request)
    ramp = np.arange(edge) * 255 // edge
    picture = np.empty((edge, edge, 3), dtype="uint8")
    picture[..., 0] = (seed + ramp) & 0xFF
    picture[..., 1] = ((seed >> 8) + ramp[:, np.newaxis]) & 0xFF
    picture[..., 2] = (seed >> 16) & 0xFF
    return picture


def _histogram(path: str, scope: str, channels: list[int], t: int, bins: int) -> dict[str, Any]:
    entries = []
    for channel in channels:
        seed = _seed(path, "histogram", bins, channel)
        counts = [(seed + index * 2654435761) % 997 for index in range(bins)]
        entries.append(
            {
                "index": channel,
                "counts": counts,
                "edges": [65535.0 * index / bins for index in range(bins + 1)],
                "min": 0.0,
                "max": 65535.0,
                "sample_count": sum(counts),
            }
        )
    return {
        "bins": bins,
        "dtype": "uint16",
        "channels": entries,
        "t": t,
        "scope": scope,
        "sample_count": sum(entry["sample_count"] for entry in entries),
    }


def _seed(*request: Any) -> int:
    """The same number for the same request in every process, unlike ``hash``."""
    return zlib.crc32(repr(request).encode())
