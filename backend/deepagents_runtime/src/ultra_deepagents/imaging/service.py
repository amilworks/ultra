"""The image service: pictures, volumes and descriptions of scientific files over HTTP.

An internal service. The control plane decides who may see a file, finds out where it is stored
and asks here with that path; it answers the browser itself.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from ultra_deepagents.imaging.pool import Runner
from ultra_deepagents.imaging.routes import hdf5, raster
from ultra_deepagents.imaging.web import image_app

__all__ = ["create_app"]


def create_app(runner: Runner) -> FastAPI:
    app = image_app("Ultra Image Service")
    app.state.runner = runner
    app.state.volume_memory = raster.VolumeMemory()
    app.include_router(raster.router)
    app.include_router(hdf5.router)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "workers": runner.workers}

    return app
