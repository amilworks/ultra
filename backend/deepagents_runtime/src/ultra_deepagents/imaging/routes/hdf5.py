"""The routes of the HDF5 viewer: a dataset, its pictures, numbers and rows, and DREAM.3D files.

Bounds and shapes are the concern of the reader, ``imaging/hdf5/``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from ultra_deepagents.imaging.web import AppRunner, PngResponse, VolumeResponse

router = APIRouter(prefix="/hdf5")


@router.get("/dataset")
async def dataset(runner: AppRunner, path: str, dataset_path: str, file_id: str = "") -> Any:
    return await runner.call("hdf5", "dataset_summary", path, dataset_path, file_id=file_id)


@router.get("/materials/dashboard")
async def materials_dashboard(runner: AppRunner, path: str, file_id: str = "") -> Any:
    return await runner.call("hdf5", "materials_dashboard", path, file_id=file_id)


@router.get("/preview/slice")
async def slice_(
    runner: AppRunner,
    path: str,
    dataset_path: str,
    axis: str = "z",
    index: int | None = None,
    component: int = 0,
    feature_ids: str | None = None,
) -> Response:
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
    return PngResponse(png)


@router.get("/preview/atlas")
async def atlas(
    runner: AppRunner,
    path: str,
    dataset_path: str,
    component: int = 0,
    feature_ids: str | None = None,
) -> Response:
    png = await runner.call(
        "hdf5", "atlas_png", path, dataset_path, component=component, feature_ids=feature_ids
    )
    return PngResponse(png)


@router.get("/preview/scalar-volume")
async def scalar_volume(
    runner: AppRunner, path: str, dataset_path: str, channel: int = 0
) -> Response:
    volume = await runner.call("hdf5", "scalar_volume", path, dataset_path, channel=channel)
    return VolumeResponse(volume)


@router.get("/preview/histogram")
async def histogram(
    runner: AppRunner,
    path: str,
    dataset_path: str,
    component: int = 0,
    bins: int = 24,
    file_id: str = "",
) -> Any:
    return await runner.call(
        "hdf5",
        "dataset_histogram",
        path,
        dataset_path,
        component=component,
        bins=bins,
        file_id=file_id,
    )


@router.get("/preview/table")
async def table(
    runner: AppRunner,
    path: str,
    dataset_path: str,
    offset: int = 0,
    limit: int = 12,
    file_id: str = "",
) -> Any:
    return await runner.call(
        "hdf5",
        "table_preview",
        path,
        dataset_path,
        offset=offset,
        limit=limit,
        file_id=file_id,
    )
