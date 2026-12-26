"""Volumes for the browser: a stack as one picture (a texture atlas), or as raw numbers.

A deep stack takes many reads, and a decoder does one at a time in its process. So the planes are
divided among the worker processes and put together here.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging.engine_api import XYZ, AtlasPlan, ScalarPlan, ScalarVolume, View
from ultra_deepagents.imaging.errors import SourceDecodeError, SourceTooLargeError
from ultra_deepagents.imaging.fusion import composite_channels
from ultra_deepagents.imaging.limits import ATLAS_CELL_CAP
from ultra_deepagents.imaging.pixels import Window, encode_png, value_range
from ultra_deepagents.imaging.pool import Runner

__all__ = [
    "SCALAR_DECODE_WORK_MAX_BYTES",
    "SCALAR_MASK_MAX_BYTES",
    "SCALAR_MASK_MAX_GRID_CROSSINGS",
    "SCALAR_MASK_NATIVE_POLICY",
    "assemble_atlas",
    "assemble_scalar_volume",
    "atlas_cell",
    "atlas_layout",
    "compose_atlas",
    "fit_cell",
    "plan_atlas",
    "plan_scalar_mask_native",
    "plan_scalar_preview",
]

SCALAR_PREVIEW_MAX_DIMENSION = 512
SCALAR_PREVIEW_MAX_VOXELS = 16_777_216
SCALAR_PREVIEW_POLICY = "auto-v1"
SCALAR_MASK_NATIVE_POLICY = "mask-native-integer-v1"
SCALAR_MASK_MAX_BYTES = 128 * 1024 * 1024
SCALAR_MASK_MAX_DIMENSION = 1024
SCALAR_MASK_MAX_GRID_CROSSINGS = 2048
# What the decoders may unpack for one volume.
SCALAR_DECODE_WORK_MAX_BYTES = 512 * 1024 * 1024 + 4 * 1024 * 1024

_WHITE = (1.0, 1.0, 1.0)


def atlas_layout(width: int, height: int, depth: int) -> dict[str, Any]:
    """The atlas of a stack as the viewer info announces it: a grid that is nearly square, with
    the planes from left to right, each reduced to at most ``ATLAS_CELL_CAP`` pixels. The browser
    cuts the picture by these numbers."""
    downsample = max(1, math.ceil(max(width, height) / ATLAS_CELL_CAP))
    cell_width, cell_height = (max(1, round(edge / downsample)) for edge in (width, height))
    columns = math.ceil(math.sqrt(depth))
    rows = math.ceil(depth / columns)
    return {
        "slice_count": depth,
        "columns": columns,
        "rows": rows,
        "slice_width": cell_width,
        "slice_height": cell_height,
        "atlas_width": cell_width * columns,
        "atlas_height": cell_height * rows,
        "downsample": downsample,
        "format": "png",
    }


def plan_atlas(layout: dict[str, Any], view: View, level: int) -> AtlasPlan:
    """How to draw the atlas of this layout. Without colours it shows one channel."""
    channels = view.channels or [0]
    return AtlasPlan(
        t=view.t or 0,
        level=level,
        channels=channels[:1] if view.colors is None else channels,
        colors=view.colors,
        depth=layout["slice_count"],
        columns=layout["columns"],
        rows=layout["rows"],
        cell_width=layout["slice_width"],
        cell_height=layout["slice_height"],
    )


def plan_scalar_preview(
    size: XYZ, *, spacing: Sequence[float], channel: int, t: int, dtype: str
) -> ScalarPlan:
    """A grid that fits a browser texture.

    The axis whose samples are closest together (``spacing`` is x, y, z) is halved first, so that
    one that is coarse already, such as Z in microscopy, keeps its planes as long as possible.
    """
    if min(size) <= 0:
        raise SourceDecodeError("the image has no pixels")
    distance = [value if math.isfinite(value) and value > 0 else 1.0 for value in spacing]
    steps = [1, 1, 1]
    while True:
        grid = [(count + step - 1) // step for count, step in zip(size, steps, strict=True)]
        too_long = [axis for axis in range(3) if grid[axis] > SCALAR_PREVIEW_MAX_DIMENSION]
        if not too_long and math.prod(grid) <= SCALAR_PREVIEW_MAX_VOXELS:
            break
        candidates = too_long or [axis for axis in range(3) if grid[axis] > 1]
        finest = min(candidates, key=lambda axis: (distance[axis] * steps[axis], -grid[axis], axis))
        steps[finest] *= 2
    return ScalarPlan(
        channel=channel,
        t=t,
        source_size=size,
        downsample=XYZ(*steps),
        dtype=dtype,
        sampling="box",
        preview_policy=SCALAR_PREVIEW_POLICY,
    )


def plan_scalar_mask_native(
    size: XYZ, *, channel: int, t: int, dtype: str, source: FileIdentity
) -> ScalarPlan:
    """Every stored value of a stack, to be compared with a threshold in the browser.

    The browser walks through the voxels one by one, so the number that a ray can cross is
    limited too. A stack that is too large for this is refused rather than reduced: which voxels
    belong to a mask cannot be averaged.
    """
    plan = ScalarPlan(
        channel=channel,
        t=t,
        source_size=size,
        downsample=XYZ(1, 1, 1),
        dtype=dtype,
        sampling="nearest",
        preview_policy=SCALAR_MASK_NATIVE_POLICY,
        source=source,
    )
    if max(size) > SCALAR_MASK_MAX_DIMENSION:
        raise SourceTooLargeError(
            f"exact Mask volume {size} is larger than a texture ({SCALAR_MASK_MAX_DIMENSION})"
        )
    if sum(size) > SCALAR_MASK_MAX_GRID_CROSSINGS:
        raise SourceTooLargeError(
            f"exact Mask volume {size} exceeds the DDA crossing limit "
            f"({SCALAR_MASK_MAX_GRID_CROSSINGS})"
        )
    if plan.byte_count > SCALAR_MASK_MAX_BYTES:
        raise SourceTooLargeError(
            f"exact Mask volume needs {plan.byte_count} bytes, the limit is {SCALAR_MASK_MAX_BYTES}"
        )
    return plan


async def _read_planes(runner: Runner, depth: int, method: str, *args: Any) -> list[Any]:
    """What ``method`` gives for every plane, in order. Each worker gets one range of planes: its
    decoder would read them one after another anyway, and one call costs less than many."""

    async def read(zs: list[int]) -> list[Any]:
        async with runner.bulk:
            planes: list[Any] = await runner.call(method, *args, zs)
            return planes

    parts = await asyncio.gather(*(read(zs) for zs in _split_chunks(depth, runner.workers)))
    return [plane for part in parts for plane in part]


def _split_chunks(depth: int, n: int) -> list[list[int]]:
    """Split range(depth) into n contiguous, near-even z-ranges (preserving order)."""
    n = max(1, min(n, depth))
    base, extra = divmod(depth, n)
    chunks: list[list[int]] = []
    start = 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


async def assemble_atlas(runner: Runner, path: str, view: View) -> bytes:
    """The whole stack as one PNG."""
    plan: AtlasPlan = await runner.call("atlas_plan", path, view)
    windows = await runner.call("atlas_windows", path, plan)
    cells = await _read_planes(runner, plan.depth, "atlas_cells", path, plan, windows)
    return await asyncio.to_thread(compose_atlas, cells, plan.columns, plan.rows)


async def assemble_scalar_volume(runner: Runner, path: str, plan: ScalarPlan) -> ScalarVolume:
    """The planned numbers of the whole stack."""
    planes = await _read_planes(runner, plan.size.z, "scalar_planes", path, plan)
    return await asyncio.to_thread(_stack_planes, planes, plan)


def atlas_cell(planes: Any, plan: AtlasPlan, windows: Sequence[Window]) -> Any:
    """The channels of one plane on top of each other, or its only channel in grey."""
    picture = composite_channels(planes, plan.colors or [_WHITE], windows=windows)
    return fit_cell(picture, plan.cell_width, plan.cell_height)


def fit_cell(picture: Any, width: int, height: int) -> Any:
    """The picture of a plane in exactly the announced size; with any other, the browser would cut
    the atlas in the wrong places."""
    if picture.shape[:2] == (height, width):
        return picture
    return np.asarray(Image.fromarray(picture).resize((width, height), Image.Resampling.BILINEAR))


def compose_atlas(cells: Sequence[Any], columns: int, rows: int) -> bytes:
    """The cells of an atlas as one PNG. What is left of the last row stays black."""
    height, width, colours = cells[0].shape
    atlas = np.zeros((rows * height, columns * width, colours), dtype="uint8")
    for index, cell in enumerate(cells):
        row, column = divmod(index, columns)
        top, left = row * height, column * width
        atlas[top : top + height, left : left + width] = cell
    return encode_png(atlas)


def _stack_planes(planes: list[Any], plan: ScalarPlan) -> ScalarVolume:
    values = np.stack(planes).astype(plan.wire_dtype, casting="equiv", copy=False)
    low, high = value_range(values)
    return ScalarVolume(plan, values.tobytes(), low, high)
