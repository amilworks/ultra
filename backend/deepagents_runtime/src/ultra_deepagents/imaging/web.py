"""What the image service and the OME-Zarr service share on the web side."""

from __future__ import annotations

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from ultra_deepagents.imaging.errors import (
    DatasetNotFoundError,
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
)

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


async def _refuse(request: Request, exc: Exception) -> JSONResponse:
    status, summary = next(_REFUSALS[kind] for kind in type(exc).__mro__ if kind in _REFUSALS)
    if status == 413 and request.url.path in _ANSWER_TOO_LARGE_WITH_422:
        status = 422
    return JSONResponse(status_code=status, content={"error": summary, "detail": str(exc)})


async def _one_value_per_selector(request: Request) -> None:
    """FastAPI keeps the last of several values, which would quietly drop a time or a channel."""
    for name in request.query_params:
        if len(request.query_params.getlist(name)) > 1:
            raise ImageRequestError(f"repeated {name} selector is not allowed")


def image_app(title: str) -> FastAPI:
    app = FastAPI(title=title, dependencies=[Depends(_one_value_per_selector)])
    for kind in _REFUSALS:
        app.add_exception_handler(kind, _refuse)
    return app
