"""Atlases and volumes put together from the planes of several workers (imaging/atlas.py)."""

from __future__ import annotations

import asyncio
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from ultra_deepagents.derivatives.files import FileIdentity  # noqa: E402
from ultra_deepagents.imaging.atlas import (  # noqa: E402
    SCALAR_MASK_MAX_GRID_CROSSINGS,
    SCALAR_MASK_NATIVE_POLICY,
    assemble_atlas,
    assemble_scalar_volume,
    atlas_layout,
    plan_scalar_mask_native,
    plan_scalar_preview,
)
from ultra_deepagents.imaging.engine_api import XYZ, AtlasPlan, ScalarPlan, View  # noqa: E402
from ultra_deepagents.imaging.errors import SourceTooLargeError  # noqa: E402
from ultra_deepagents.imaging.pool import bulk_slots  # noqa: E402

_WHITE = (1.0, 1.0, 1.0)


def _preview(size, spacing=(1.0, 1.0, 1.0), dtype="float32"):
    return plan_scalar_preview(XYZ(*size), spacing=spacing, channel=0, t=0, dtype=dtype)


def _mask(size, dtype="uint8", **selection):
    selection = {"channel": 0, "t": 0, "source": FileIdentity(1, 2, 3, 4, 5)} | selection
    return plan_scalar_mask_native(XYZ(*size), dtype=dtype, **selection)


def test_an_atlas_is_a_nearly_square_grid_of_planes_with_a_bounded_edge():
    assert atlas_layout(924, 624, 80) == {
        "slice_count": 80,
        "columns": 9,
        "rows": 9,
        "slice_width": 231,
        "slice_height": 156,
        "atlas_width": 9 * 231,
        "atlas_height": 9 * 156,
        "downsample": 4,
        "format": "png",
    }


def test_the_planes_of_a_small_stack_are_not_enlarged_in_its_atlas():
    layout = atlas_layout(200, 120, 5)
    assert layout["downsample"] == 1
    assert (layout["atlas_width"], layout["atlas_height"]) == (3 * 200, 2 * 120)


def test_preview_keeps_a_volume_of_usual_size_as_it_is():
    plan = _preview((440, 440, 30))
    assert plan.size == (440, 440, 30)
    assert plan.byte_count == 440 * 440 * 30 * 4


def test_preview_policy_uses_power_of_two_spacing_aware_factors_without_allocating():
    plan = _preview((924, 624, 80), spacing=(0.1083333333333, 0.1083333333333, 0.29))
    assert plan.size == (462, 312, 80)
    assert plan.source_size == (924, 624, 80)
    assert plan.downsample == (2, 2, 1)
    assert plan.preview_policy == "auto-v1"


@pytest.mark.parametrize(
    "size", [(16_384, 16_384, 1), (100_000, 90_000, 5_000), (1, 1, 300_000), (513, 7, 3)]
)
def test_preview_of_any_size_fits_a_texture(size):
    plan = _preview(size, spacing=(0.5, 0.5, 2.0))
    assert max(plan.size) <= 512
    assert plan.size.x * plan.size.y * plan.size.z <= 16_777_216
    assert all(step & (step - 1) == 0 for step in plan.downsample)


@pytest.mark.parametrize(("depth", "dtype", "value_bytes"), [(65, "uint8", 1), (70, "uint16", 2)])
def test_exact_integer_mask_policy_keeps_reference_microscopy_grid_native(
    depth, dtype, value_bytes
):
    plan = _mask((924, 624, depth), dtype)

    assert plan.size == plan.source_size == (924, 624, depth)
    assert plan.downsample == (1, 1, 1)
    assert plan.preview_policy == SCALAR_MASK_NATIVE_POLICY
    assert plan.byte_count == 924 * 624 * depth * value_bytes
    assert sum(plan.size) <= SCALAR_MASK_MAX_GRID_CROSSINGS


@pytest.mark.parametrize(
    ("size", "dtype", "reason"),
    [
        ((1025, 8, 8), "uint8", "larger than a texture"),
        ((1_000, 1_000, 100), "uint8", "DDA crossing"),
        # 900 + 900 + 100 stays within the dimension and DDA envelopes, while the
        # native uint16 texture is ~154 MiB and must not be advertised/uploaded.
        ((900, 900, 100), "uint16", "134217728"),
    ],
)
def test_exact_integer_mask_policy_fails_closed_before_materialization(size, dtype, reason):
    with pytest.raises(SourceTooLargeError, match=reason):
        _mask(size, dtype)


class FakeParallelRunner:
    """Mimics ImagePool: each call is awaitable, and answers with what the test gives for it."""

    def __init__(self, *, workers, **answers):
        self.workers = workers
        self.bulk = bulk_slots(workers)
        self.answers = answers
        self.active = self.peak = 0
        self.asked = []

    async def call(self, method, path, *args):
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)  # hold the worker so concurrency is observable
        self.active -= 1
        self.asked.append((method, *args))
        return self.answers[method](*args)


def _volume_runner(planes, *, workers=2):
    return FakeParallelRunner(
        workers=workers, scalar_planes=lambda _plan, zs: [planes[z] for z in zs]
    )


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "float32"])
def test_scalar_assembly_supports_canonical_native_dtypes(dtype):
    planes = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    plan = plan_scalar_preview(XYZ(4, 3, 2), spacing=(1, 1, 1), channel=2, t=3, dtype=dtype)

    volume = asyncio.run(assemble_scalar_volume(_volume_runner(planes), "vol.nii", plan))

    assert volume.plan is plan
    assert volume.data == planes.astype(np.dtype(dtype).newbyteorder("<")).tobytes()
    assert (volume.raw_min, volume.raw_max) == (0.0, 23.0)


def test_planes_in_another_number_type_or_size_than_planned_are_an_error():
    plan = _preview((4, 3, 2), dtype="uint16")
    for planes in (np.zeros((2, 3, 4), dtype="float32"), np.zeros((2, 3, 5), dtype="uint16")):
        with pytest.raises((TypeError, ValueError)):
            asyncio.run(assemble_scalar_volume(_volume_runner(planes), "vol.nii", plan))


def test_parallel_atlas_places_cells_in_grid_order():
    # gather() preserves submission order, so cell z must land at (row=z//cols, col=z%cols)
    # even though the reads complete concurrently/out of order.
    plan = AtlasPlan(
        t=0,
        level=0,
        channels=[0],
        colors=[_WHITE],
        depth=5,
        columns=3,
        rows=2,
        cell_width=5,
        cell_height=4,
    )
    windows = [(0.0, 255.0)]
    runner = FakeParallelRunner(
        workers=4,
        atlas_plan=lambda _view: plan,
        atlas_windows=lambda _plan: windows,
        atlas_cells=lambda _plan, _windows, zs: [
            np.full((4, 5, 3), 17 * (z + 1), dtype="uint8") for z in zs
        ],
    )
    view = View(channels=[0], colors=[_WHITE])
    png = asyncio.run(assemble_atlas(runner, "vol.ome.tif", view))
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

    assert img.shape == (4 * 2, 5 * 3, 3)  # rows*cell height x columns*cell width
    for z in range(5):
        r, c = divmod(z, 3)
        block = img[r * 4 : (r + 1) * 4, c * 5 : (c + 1) * 5, 0]
        assert (block == 17 * (z + 1)).all(), f"cell {z} misplaced"
    assert (img[4:8, 10:15, 0] == 0).all()  # the 6th (empty) grid slot stays zero
    cells = [asked for asked in runner.asked if asked[0] == "atlas_cells"]
    assert all(asked[1:3] == (plan, windows) for asked in cells)
    assert sorted(z for asked in cells for z in asked[3]) == [0, 1, 2, 3, 4]  # each exactly once


@pytest.mark.parametrize(
    ("setting", "workers", "peak"),
    [(None, 6, 5), ("2", 6, 4), ("0", 6, 6), ("9", 6, 1)],
)
def test_bulk_read_reserves_a_worker_for_interactive(monkeypatch, setting, workers, peak):
    """A bulk scalar-volume/atlas read must never occupy EVERY decode worker — at
    least `reserve` worker(s) stay free so a concurrent z-scrub /slice or viewer
    /tile is served immediately (the fix for the 'open fMRI locks up the viewer')."""
    monkeypatch.delenv("ULTRA_IMAGE_INTERACTIVE_RESERVE", raising=False)
    if setting is not None:
        monkeypatch.setenv("ULTRA_IMAGE_INTERACTIVE_RESERVE", setting)
    runner = _volume_runner(np.zeros((60, 2, 2), dtype="float32"), workers=workers)

    async def two_volumes_at_once():
        await asyncio.gather(
            *(assemble_scalar_volume(runner, name, _preview((2, 2, 60))) for name in ("a", "b"))
        )

    asyncio.run(two_volumes_at_once())
    assert runner.peak == peak


def test_every_worker_gets_the_complete_plan_of_an_exact_mask():
    planes = np.stack([np.full((2, 2), z, dtype="uint8") for z in range(4)])
    plan = _mask((2, 2, 4), channel=1, t=2)
    runner = _volume_runner(planes)

    volume = asyncio.run(assemble_scalar_volume(runner, "mask.tif", plan))

    assert runner.asked == [("scalar_planes", plan, [0, 1]), ("scalar_planes", plan, [2, 3])]
    assert volume.data == planes.tobytes()
    assert volume.headers() == {
        "x-volume-width": "2",
        "x-volume-height": "2",
        "x-volume-depth": "4",
        "x-volume-dtype": "uint8",
        "x-volume-bytes-per-voxel": "1",
        "x-volume-raw-min": "0.0",
        "x-volume-raw-max": "3.0",
        "x-volume-scl-slope": "1.0",
        "x-volume-scl-inter": "0.0",
        "x-volume-channel": "1",
        "x-volume-time": "2",
        "x-volume-source-width": "2",
        "x-volume-source-height": "2",
        "x-volume-source-depth": "4",
        "x-volume-downsample-x": "1",
        "x-volume-downsample-y": "1",
        "x-volume-downsample-z": "1",
        "x-volume-preview-policy": SCALAR_MASK_NATIVE_POLICY,
        "x-volume-sampling": "nearest",
    }


@pytest.mark.parametrize(
    ("source_size", "downsample", "size"),
    [((9, 5, 7), (2, 2, 1), (5, 3, 7)), ((8, 4, 7), (2, 2, 4), (4, 2, 2))],
)
def test_the_last_value_of_an_axis_can_stand_for_fewer_source_values(source_size, downsample, size):
    plan = ScalarPlan(0, 0, XYZ(*source_size), XYZ(*downsample), "int16", "box", "auto-v1")
    assert plan.size == size
    assert plan.byte_count == size[0] * size[1] * size[2] * 2
