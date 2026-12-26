"""FastAPI image service backed by libbioimage.

Internal service: the Go control plane proxies its V2 image endpoints here and
owns auth, quota, and catalog. This service owns decode/convert only. It returns
PNG bytes for image operations and JSON for viewer info and histograms.

``create_app`` takes a runner (:class:`~ultra_deepagents.imaging.pool.ImagePool`
in production, :class:`~ultra_deepagents.imaging.pool.InlineRunner` in tests).
FastAPI/uvicorn are only required to run the service, so they are imported lazily
and live in the ``imaging`` optional-dependency extra.
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from ultra_deepagents.imaging.atlas import assemble_atlas, assemble_scalar_volume
from ultra_deepagents.imaging.engine_api import ScalarPlan, ScalarVolume, View
from ultra_deepagents.imaging.errors import ImageRequestError, SourceTooLargeError
from ultra_deepagents.imaging.pyramid_cache import localize_pyramid_async
from ultra_deepagents.imaging.selectors import (
    check_indices,
    check_thumbnail_size,
    check_tile_size,
    parse_channels,
    parse_fusion,
)

__all__ = ["create_app"]

_PNG = "image/png"
_VOXELS = "application/octet-stream"
_SCALAR_VOLUME_RESIDENT_MULTIPLIER = 3
_DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES = 1024 * 1024 * 1024


def _scalar_volume_inflight_budget_bytes() -> int:
    raw = os.environ.get("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "").strip()
    if not raw:
        return _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES
    return parsed if parsed > 0 else _DEFAULT_SCALAR_VOLUME_INFLIGHT_BYTES


class _WeightedByteBudget:
    """Fail-fast process-local admission for large scalar response residency."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._used = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self, weight: int) -> bool:
        async with self._lock:
            if self._used + weight > self.capacity:
                return False
            self._used += weight
            return True

    async def release(self, weight: int) -> None:
        async with self._lock:
            self._used = max(0, self._used - weight)


def _histogram_channels(channel: int | None, channels: str | None, scope: str) -> list[int]:
    if channel is not None and channels is not None:
        raise ImageRequestError("histogram channel selectors are ambiguous")
    check_indices(channel=channel)
    selected = parse_channels(channels) or [channel or 0]
    if scope == "volume" and len(selected) != 1:
        raise ImageRequestError("volume histogram requires exactly one channel")
    return selected


def _mask_threshold(mode: str, value: float | None, foreground: str) -> float | None:
    """The value above which a mask is white; None asks for the picture itself."""
    if mode.strip().lower() != "mask":
        return None
    if foreground != "above":
        raise ImageRequestError("mask slice requires threshold foreground 'above'")
    if value is None or not math.isfinite(value):
        raise ImageRequestError("mask slice requires a finite scalar_threshold_value")
    return value


def _volume_sampling(sampling: str) -> str:
    sampling = sampling.strip().lower() or "box"
    if sampling not in {"box", "nearest"}:
        raise ImageRequestError("unsupported scalar volume sampling")
    return sampling


def create_app(runner: Any = None, *, prefer_real: bool = True):
    try:
        from fastapi import HTTPException, Response

        from ultra_deepagents.imaging.web import image_app
    except Exception as exc:  # pragma: no cover - exercised only without fastapi
        raise RuntimeError(
            "image service requires fastapi/uvicorn (install the 'imaging' extra)"
        ) from exc

    if runner is None:
        from ultra_deepagents.imaging.pool import ImagePool

        runner = ImagePool(prefer_real=prefer_real)

    app = image_app("Ultra Image Service")
    app.state.runner = runner
    scalar_volume_budget = _WeightedByteBudget(_scalar_volume_inflight_budget_bytes())
    app.state.scalar_volume_budget = scalar_volume_budget

    class _ScalarBudgetResponse(Response):
        def __init__(self, *, budget: _WeightedByteBudget, weight: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._budget = budget
            self._weight = weight

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self._budget.release(self._weight)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "workers": runner.workers}

    @app.get("/tile")
    async def tile(
        path: str,
        level: int = 0,
        col: int = 0,
        row: int = 0,
        size: int = 512,
        t: int = 0,
        z: int = 0,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(level=level, col=col, row=row, t=t, z=z)
        check_tile_size(size)
        view = View(z, t, level, *parse_fusion(channels, channel_colors))
        path = await localize_pyramid_async(path)
        png = await runner.call("tile", path, view, col=col, row=row, size=size)
        return Response(content=png, media_type=_PNG)

    @app.get("/slice")
    async def slice_plane(
        path: str,
        z: int | None = None,
        t: int | None = None,
        level: int | None = None,
        channels: str | None = None,
        channel_colors: str | None = None,
        full_resolution: bool = True,
        scalar_render_mode: str = "intensity",
        scalar_threshold_value: float | None = None,
        scalar_threshold_foreground: str = "above",
    ):
        check_indices(z=z, t=t, level=level)
        view = View(z, t, level, *parse_fusion(channels, channel_colors))
        mask_above = _mask_threshold(
            scalar_render_mode, scalar_threshold_value, scalar_threshold_foreground
        )
        path = await localize_pyramid_async(path)
        png = await runner.call(
            "slice_plane", path, view, full_resolution=full_resolution, mask_above=mask_above
        )
        return Response(content=png, media_type=_PNG)

    @app.get("/thumbnail")
    async def thumbnail(
        path: str,
        max_size: int = 256,
        z: int | None = None,
        level: int | None = None,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(z=z, level=level)
        check_thumbnail_size(max_size)
        view = View(z, None, level, *parse_fusion(channels, channel_colors))
        path = await localize_pyramid_async(path)
        png = await runner.call("thumbnail", path, view, max_size=max_size)
        return Response(content=png, media_type=_PNG)

    @app.get("/atlas")
    async def atlas(
        path: str,
        level: int | None = None,
        t: int = 0,
        channels: str | None = None,
        channel_colors: str | None = None,
    ):
        check_indices(level=level, t=t)
        view = View(None, t, level, *parse_fusion(channels, channel_colors))
        path = await localize_pyramid_async(path)
        return Response(content=await assemble_atlas(runner, path, view), media_type=_PNG)

    @app.get("/histogram")
    async def histogram(
        path: str,
        bins: int = 256,
        channel: int | None = None,
        channels: str | None = None,
        t: int = 0,
        scope: str = "display",
    ) -> dict[str, Any]:
        scope = scope.strip().lower()
        if scope not in {"display", "volume"}:
            raise ImageRequestError("unsupported histogram scope")
        selected = _histogram_channels(channel, channels, scope)
        path = await localize_pyramid_async(path)
        answer: dict[str, Any]
        if scope == "volume":
            answer = await runner.call(
                "volume_histogram", path, channel=selected[0], t=t, bins=bins
            )
        else:
            answer = await runner.call("display_histogram", path, channels=selected, t=t, bins=bins)
        return answer

    @app.get("/viewerinfo")
    async def viewerinfo(path: str, name: str | None = None) -> dict[str, Any]:
        path = await localize_pyramid_async(path)
        info: dict[str, Any] = await runner.call("viewer_info", path, name=name)
        return info

    @app.get("/video-poster")
    async def video_poster(path: str, t: float = 1.0, max_size: int = 512):
        # ffmpeg runs as a bounded subprocess, off the libbioimage decode pool.
        from ultra_deepagents.imaging import video

        png = await video.extract_poster(path, time_seconds=t, max_size=max_size)
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/scalar-volume")
    async def scalar_volume(path: str, channel: int = 0, t: int = 0, sampling: str = "box"):
        check_indices(channel=channel, t=t)
        sampling = _volume_sampling(sampling)
        path = await localize_pyramid_async(path)
        plan: ScalarPlan = await runner.call(
            "scalar_plan", path, channel=channel, t=t, sampling=sampling
        )
        resident_bytes = plan.byte_count * _SCALAR_VOLUME_RESIDENT_MULTIPLIER
        if resident_bytes > scalar_volume_budget.capacity:
            raise SourceTooLargeError(
                f"scalar volume needs {resident_bytes} bytes of memory; the service may use "
                f"{scalar_volume_budget.capacity} for all volumes"
            )
        if not await scalar_volume_budget.try_acquire(resident_bytes):
            raise HTTPException(
                status_code=503,
                detail="scalar-volume process residency budget is currently exhausted",
                headers={"Retry-After": "1"},
            )
        try:
            volume = await assemble_scalar_volume(runner, path, plan)
            return _ScalarBudgetResponse(
                budget=scalar_volume_budget,
                weight=resident_bytes,
                content=volume.data,
                media_type=_VOXELS,
                headers=volume.headers(),
            )
        except BaseException:
            await scalar_volume_budget.release(resident_bytes)
            raise

    # --- HDF5 data viewer -------------------------------------------------------
    # These serve the frontend HDF5 explorer (frontend/src/components/viewer/hdf5).
    # The Go control plane resolves file_id -> path + forwards dataset_path (+ the
    # per-endpoint params). Response shapes are the frozen FE wire contract
    # (frontend/src/types.ts Hdf5* types). Heavy reads run in the pool (runner.call), bounded +
    # downsampled inside imaging/hdf5/.
    @app.get("/hdf5/dataset")
    async def hdf5_dataset(path: str, dataset_path: str, file_id: str = ""):
        return await runner.call("hdf5", "dataset_summary", path, dataset_path, file_id=file_id)

    @app.get("/hdf5/materials/dashboard")
    async def hdf5_materials_dashboard(path: str, file_id: str = ""):
        return await runner.call("hdf5", "materials_dashboard", path, file_id=file_id)

    @app.get("/hdf5/preview/slice")
    async def hdf5_slice(
        path: str,
        dataset_path: str,
        axis: str = "z",
        index: int | None = None,
        component: int = 0,
        feature_ids: str | None = None,
    ):
        png = await runner.call(
            "hdf5",
            "slice_png",
            path,
            dataset_path,
            axis=axis,
            index=index,
            component=component,
            feature_ids=feature_ids,
        )
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/hdf5/preview/atlas")
    async def hdf5_atlas(
        path: str,
        dataset_path: str,
        enhancement: str | None = None,
        fusion_method: str | None = None,
        negative: str | None = None,
        channels: str | None = None,
        component: int = 0,
        feature_ids: str | None = None,
    ):
        png = await runner.call(
            "hdf5",
            "atlas_png",
            path,
            dataset_path,
            component=component,
            feature_ids=feature_ids,
        )
        return Response(
            content=png, media_type=_PNG, headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/hdf5/preview/scalar-volume")
    async def hdf5_scalar_volume(path: str, dataset_path: str, channel: int = 0):
        volume: ScalarVolume = await runner.call(
            "hdf5", "scalar_volume", path, dataset_path, channel=channel
        )
        return Response(content=volume.data, media_type=_VOXELS, headers=volume.headers())

    @app.get("/hdf5/preview/histogram")
    async def hdf5_histogram(
        path: str, dataset_path: str, component: int = 0, bins: int = 24, file_id: str = ""
    ):
        return await runner.call(
            "hdf5",
            "dataset_histogram",
            path,
            dataset_path,
            component=component,
            bins=bins,
            file_id=file_id,
        )

    @app.get("/hdf5/preview/table")
    async def hdf5_table(
        path: str, dataset_path: str, offset: int = 0, limit: int = 12, file_id: str = ""
    ):
        return await runner.call(
            "hdf5",
            "table_preview",
            path,
            dataset_path,
            offset=offset,
            limit=limit,
            file_id=file_id,
        )

    return app
