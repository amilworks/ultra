"""The routes of images and videos: pictures, volumes, histograms and what a viewer has to know."""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import FiniteFloat
from starlette.types import Receive, Scope, Send

from ultra_deepagents.imaging import video
from ultra_deepagents.imaging.atlas import assemble_atlas, assemble_scalar_volume
from ultra_deepagents.imaging.engine_api import ScalarPlan, ScalarVolume, View
from ultra_deepagents.imaging.errors import ImageRequestError, SourceTooLargeError
from ultra_deepagents.imaging.pyramid_cache import localize_pyramid_async
from ultra_deepagents.imaging.selectors import parse_channels
from ultra_deepagents.imaging.web import (
    AppRunner,
    Fusion,
    Index,
    PngResponse,
    ThumbnailSize,
    TileSize,
    VolumeResponse,
)

router = APIRouter()

# A volume is in memory about three times: as planes, as one block, and as the answer.
_COPIES_OF_A_VOLUME = 3
_DEFAULT_VOLUME_MEMORY = 1024 * 1024 * 1024


class VolumeMemory:
    """What the volumes that are being read or sent may use together.

    A volume that does not fit is refused at once, and the viewer asks again: requests that wait
    would hold their connections and pile up behind the largest volumes.
    """

    def __init__(self) -> None:
        raw = os.environ.get("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "").strip()
        try:
            capacity = int(raw)
        except ValueError:
            capacity = 0
        self.capacity = capacity if capacity > 0 else _DEFAULT_VOLUME_MEMORY
        self._used = 0

    def take(self, size: int) -> bool:
        if self._used + size > self.capacity:
            return False
        self._used += size
        return True

    def give_back(self, size: int) -> None:
        self._used -= size


class _CountedVolumeResponse(VolumeResponse):
    """Gives the memory back when it has been sent, or could not be."""

    def __init__(self, volume: ScalarVolume, memory: VolumeMemory, size: int) -> None:
        super().__init__(volume)
        self._memory = memory
        self._size = size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._memory.give_back(self._size)


@router.get("/tile")
async def tile(
    runner: AppRunner,
    path: str,
    fusion: Fusion,
    level: Index = 0,
    col: Index = 0,
    row: Index = 0,
    size: TileSize = 512,
    t: Index = 0,
    z: Index | None = None,
) -> Response:
    view = View(z, t, level, *fusion)
    path = await localize_pyramid_async(path)
    return PngResponse(await runner.call("tile", path, view, col=col, row=row, size=size))


@router.get("/slice")
async def slice_plane(
    runner: AppRunner,
    path: str,
    fusion: Fusion,
    z: Index | None = None,
    t: Index | None = None,
    level: Index | None = None,
    full_resolution: bool = True,
    scalar_render_mode: Literal["intensity", "mask"] = "intensity",
    scalar_threshold_value: FiniteFloat | None = None,
    scalar_threshold_foreground: Literal["above"] = "above",
) -> Response:
    if scalar_render_mode == "mask" and scalar_threshold_value is None:
        raise ImageRequestError("a mask needs a scalar_threshold_value")
    mask_above = scalar_threshold_value if scalar_render_mode == "mask" else None
    view = View(z, t, level, *fusion)
    path = await localize_pyramid_async(path)
    png = await runner.call(
        "slice_plane", path, view, full_resolution=full_resolution, mask_above=mask_above
    )
    return PngResponse(png)


@router.get("/thumbnail")
async def thumbnail(
    runner: AppRunner,
    path: str,
    fusion: Fusion,
    max_size: ThumbnailSize = 256,
    z: Index | None = None,
    level: Index | None = None,
) -> Response:
    view = View(z, None, level, *fusion)
    path = await localize_pyramid_async(path)
    return PngResponse(await runner.call("thumbnail", path, view, max_size=max_size))


@router.get("/atlas")
async def atlas(
    runner: AppRunner, path: str, fusion: Fusion, level: Index | None = None, t: Index = 0
) -> Response:
    view = View(None, t, level, *fusion)
    path = await localize_pyramid_async(path)
    return PngResponse(await assemble_atlas(runner, path, view))


@router.get("/histogram")
async def histogram(
    runner: AppRunner,
    path: str,
    bins: Annotated[int, Query(ge=1, le=4096)] = 256,
    channel: Index | None = None,
    channels: str | None = None,
    t: Index = 0,
    scope: Literal["display", "volume"] = "display",
) -> Any:
    if channel is not None and channels is not None:
        raise ImageRequestError("histogram channel selectors are ambiguous")
    selected = parse_channels(channels) or [channel or 0]
    if scope == "volume" and len(selected) != 1:
        raise ImageRequestError("volume histogram requires exactly one channel")
    path = await localize_pyramid_async(path)
    if scope == "volume":
        return await runner.call("volume_histogram", path, channel=selected[0], t=t, bins=bins)
    return await runner.call("display_histogram", path, channels=selected, t=t, bins=bins)


@router.get("/viewerinfo")
async def viewerinfo(runner: AppRunner, path: str, name: str | None = None) -> Any:
    return await runner.call("viewer_info", await localize_pyramid_async(path), name=name)


@router.get("/scalar-volume")
async def scalar_volume(
    request: Request,
    runner: AppRunner,
    path: str,
    channel: Index = 0,
    t: Index = 0,
    sampling: Literal["box", "nearest"] = "box",
) -> Response:
    path = await localize_pyramid_async(path)
    plan: ScalarPlan = await runner.call(
        "scalar_plan", path, channel=channel, t=t, sampling=sampling
    )
    memory: VolumeMemory = request.app.state.volume_memory
    size = plan.byte_count * _COPIES_OF_A_VOLUME
    if size > memory.capacity:
        raise SourceTooLargeError(
            f"the volume needs {size} bytes of memory; all volumes together may use "
            f"{memory.capacity}"
        )
    if not memory.take(size):
        raise HTTPException(503, "other volumes use the memory now", {"Retry-After": "1"})
    try:
        volume = await assemble_scalar_volume(runner, path, plan)
        return _CountedVolumeResponse(volume, memory, size)
    except BaseException:
        memory.give_back(size)
        raise


@router.get("/video-poster")
async def video_poster(path: str, t: float = 1.0, max_size: ThumbnailSize = 512) -> Response:
    # ffmpeg is a process of its own and takes no worker from the images.
    return PngResponse(await video.extract_poster(path, time_seconds=t, max_size=max_size))
