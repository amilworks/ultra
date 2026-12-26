"""What the image service and the OME-Zarr service share on the web side."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, NonNegativeInt, PositiveInt

from ultra_deepagents.imaging.constants import MAX_TILE_EDGE
from ultra_deepagents.imaging.engine_api import ScalarVolume
from ultra_deepagents.imaging.errors import (
    DatasetNotFoundError,
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
)
from ultra_deepagents.imaging.pixels import RGB
from ultra_deepagents.imaging.pool import Runner
from ultra_deepagents.imaging.selectors import parse_fusion

# Anything that is not one of these is a fault of the service and stays a 500.
_REFUSALS: dict[type[Exception], tuple[int, str]] = {
    DatasetNotFoundError: (404, "dataset not found"),
    ImageRequestError: (422, "the request does not fit this image"),
    SourceTooLargeError: (413, "the image is too large for this request"),
    SourceDecodeError: (422, "the image could not be decoded"),
}
# Here the control plane takes 415 and 422 as final and any other status as an outage: it would
# ask for a thumbnail again and again, and show an empty viewer instead of the "no preview" card.
_ANSWER_TOO_LARGE_WITH_422 = frozenset({"/thumbnail", "/viewerinfo"})

#: Levels, tiles, channels, planes and time points count from zero.
Index = NonNegativeInt
TileSize = Annotated[int, Field(ge=1, le=MAX_TILE_EDGE)]
ThumbnailSize = PositiveInt


async def _fusion(
    channels: str | None = None, channel_colors: str | None = None
) -> tuple[list[int] | None, list[RGB] | None]:
    return parse_fusion(channels, channel_colors)


async def _runner(request: Request) -> Runner:
    runner: Runner = request.app.state.runner
    return runner


#: The selected channels and their colours; None leaves the choice to the reader.
Fusion = Annotated[tuple[list[int] | None, list[RGB] | None], Depends(_fusion)]
AppRunner = Annotated[Runner, Depends(_runner)]


class PngResponse(Response):
    media_type = "image/png"


class VolumeResponse(Response):
    media_type = "application/octet-stream"

    def __init__(self, volume: ScalarVolume) -> None:
        super().__init__(volume.data, headers=volume.headers())


async def _refuse(request: Request, exc: Exception) -> JSONResponse:
    status, summary = next(_REFUSALS[kind] for kind in type(exc).__mro__ if kind in _REFUSALS)
    if status == 413 and request.url.path in _ANSWER_TOO_LARGE_WITH_422:
        status = 422
    return JSONResponse(status_code=status, content={"error": summary, "detail": str(exc)})


async def _refuse_selectors(request: Request, exc: Exception) -> JSONResponse:
    """What FastAPI finds wrong with the parameters, in the form of all other refusals."""
    assert isinstance(exc, RequestValidationError)
    problems = [f"{problem['loc'][-1]}: {problem['msg']}" for problem in exc.errors()]
    return await _refuse(request, ImageRequestError("; ".join(problems)))


async def _one_value_per_selector(request: Request) -> None:
    """FastAPI keeps the last of several values, which would quietly drop a time or a channel."""
    for name in request.query_params:
        if len(request.query_params.getlist(name)) > 1:
            raise ImageRequestError(f"repeated {name} selector is not allowed")


def image_app(title: str) -> FastAPI:
    app = FastAPI(title=title, dependencies=[Depends(_one_value_per_selector)])
    for kind in _REFUSALS:
        app.add_exception_handler(kind, _refuse)
    app.add_exception_handler(RequestValidationError, _refuse_selectors)
    return app
