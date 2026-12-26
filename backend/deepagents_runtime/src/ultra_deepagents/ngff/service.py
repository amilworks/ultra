"""ngff-service FastAPI app — native OME-Zarr serving.

Stateless: reads zarr chunks from a path (resolved + authorized by the control plane,
never the client) and renders viewer-info / slices / thumbnails. Blocking zarr reads run
in a threadpool (zarr/blosc release the GIL) so the async event loop stays responsive and
the process scales with threads (unlike the libbioimage process pool). Opened images are
cached per path+mtime so the parsed NGFF metadata + the resolved display windows are reused
across the many tile/slice requests of one viewing session.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any

from fastapi import FastAPI, Response
from starlette.concurrency import run_in_threadpool

from ultra_deepagents.environment import env_int
from ultra_deepagents.imaging.engine_api import SCRUB_MAX_DIMENSION
from ultra_deepagents.imaging.web import (
    Fusion,
    Index,
    PngResponse,
    ThumbnailSize,
    TileSize,
    image_app,
)
from ultra_deepagents.ngff.reader import NgffImage, open_ngff, process_plane_cache_info
from ultra_deepagents.ngff.render import render_slice_png, render_thumbnail_png, render_tile_png
from ultra_deepagents.ngff.viewerinfo import build_ngff_viewer_info

# How many opened images (parsed metadata + window cache + zarr handles) to keep warm.
_OPEN_CACHE_MAX = env_int("ULTRA_NGFF_OPEN_CACHE", 64)

_open_cache: OrderedDict[tuple[str, float], NgffImage] = OrderedDict()
_open_lock = threading.Lock()


def _stat_stamp(path: str) -> float:
    """mtime of the group metadata — invalidates the cache if the store is rewritten."""
    for marker in (".zattrs", "zarr.json"):
        p = os.path.join(path, marker)
        try:
            return os.path.getmtime(p)
        except OSError:
            continue
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _get_image(path: str) -> NgffImage:
    key = (path, _stat_stamp(path))
    with _open_lock:
        img = _open_cache.get(key)
        if img is not None:
            _open_cache.move_to_end(key)
            return img
    img = open_ngff(path)  # parse metadata (no pixel read)
    with _open_lock:
        _open_cache[key] = img
        _open_cache.move_to_end(key)
        while len(_open_cache) > _OPEN_CACHE_MAX:
            _open_cache.popitem(last=False)
    return img


def create_app() -> FastAPI:
    app = image_app("ultra-ngff-service")

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:  # noqa: D401
        return {
            "status": "ok",
            "service": "ngff",
            "open_cached": len(_open_cache),
            "decoded_plane_cache": process_plane_cache_info(),
        }

    @app.get("/viewerinfo")
    async def viewerinfo(path: str) -> dict[str, Any]:
        img = await run_in_threadpool(_get_image, path)
        return await run_in_threadpool(build_ngff_viewer_info, img)

    @app.get("/slice")
    async def slice_plane(
        path: str,
        fusion: Fusion,
        t: Index = 0,
        z: Index | None = None,
        level: Index = 0,
        full_resolution: bool = True,
    ) -> Response:
        img = await run_in_threadpool(_get_image, path)
        channels, colors = fusion
        png = await run_in_threadpool(
            render_slice_png,
            img,
            t=t,
            z=z,
            level=level,
            channels=channels,
            colors=colors,
            max_dim=None if full_resolution else SCRUB_MAX_DIMENSION,
        )
        return PngResponse(png)

    @app.get("/tile")
    async def tile(
        path: str,
        fusion: Fusion,
        level: Index = 0,
        col: Index = 0,
        row: Index = 0,
        size: TileSize = 256,
        t: Index = 0,
        z: Index | None = None,
    ) -> Response:
        # One DeepZoom tile, reading ONLY the chunks covering the tile region (gigapixel-safe).
        img = await run_in_threadpool(_get_image, path)
        channels, colors = fusion
        png = await run_in_threadpool(
            render_tile_png,
            img,
            level=level,
            col=col,
            row=row,
            tile_size=size,
            t=t,
            z=z,
            channels=channels,
            colors=colors,
        )
        return PngResponse(png)

    @app.get("/thumbnail")
    async def thumbnail(
        path: str, max_size: ThumbnailSize = 256, t: Index = 0, z: Index | None = None
    ) -> Response:
        img = await run_in_threadpool(_get_image, path)
        png = await run_in_threadpool(render_thumbnail_png, img, max_size=max_size, t=t, z=z)
        return PngResponse(png)

    return app
