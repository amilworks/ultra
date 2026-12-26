"""Tile rendering must apply ONE global window per image, not libbioimage's per-tile
``-depth 8,D,U`` data-range — which auto-scales each tile to its own min/max and
checkerboards a tiled scalar (uint16) image. These tests pin the fix.
"""

from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from imaging_stand_ins import native_library
from PIL import Image
from ultra_deepagents.imaging.engine_api import View
from ultra_deepagents.imaging.native_engine import LibBioImageEngine
from ultra_deepagents.imaging.pixels import robust_window, shrink, window_to_uint8


def test_robust_window_is_p1_p99_and_never_degenerate():
    values = np.arange(0, 1000, dtype="float32")
    lo, hi = robust_window(values)
    assert lo == pytest.approx(float(np.percentile(values, 1.0)), abs=1e-2)
    assert hi == pytest.approx(float(np.percentile(values, 99.0)), abs=1e-2)
    # A constant region must not produce a zero-width window (division by zero).
    clo, chi = robust_window(np.full(16, 7.0, dtype="float32"))
    assert chi > clo
    # Empty input is tolerated.
    assert robust_window(np.zeros(0, dtype="float32")) == (0.0, 1.0)


def test_window_to_uint8_maps_a_value_identically_across_tiles():
    """THE anti-checkerboard property: with one shared global window, a given intensity
    maps to the same uint8 no matter which tile (local range) it appears in."""
    window = [(0.0, 1000.0)]
    # Two tiles whose LOCAL ranges differ wildly but both contain the value 500.
    dark_tile = np.array([[[0.0, 500.0], [100.0, 250.0]]], dtype="float32")  # local max 500
    bright_tile = np.array([[[500.0, 1000.0], [900.0, 1000.0]]], dtype="float32")  # local max 1000
    out_dark = window_to_uint8(dark_tile, window)
    out_bright = window_to_uint8(bright_tile, window)
    # 500 -> ~127 in BOTH (global window), NOT 255 in the dark tile (which per-tile
    # data-range would have done).
    assert out_dark[0, 0, 1] == out_bright[0, 0, 0]
    assert 125 <= int(out_dark[0, 0, 1]) <= 130
    assert out_dark.dtype == np.uint8


def test_window_to_uint8_gives_every_channel_its_own_window():
    chw = np.stack([np.full((2, 2), 100.0), np.full((2, 2), 800.0)]).astype("float32")
    out = window_to_uint8(chw, [(0.0, 200.0), (0.0, 8000.0)])
    assert out.shape == (2, 2, 2)
    assert (out[0] == 127).all() and (out[1] == 25).all()


def test_scalar_tiles_are_read_raw_and_share_the_window_of_the_whole_image(monkeypatch):
    """A scalar (uint16) tile is rendered via the raw-float + global-window path, never
    the per-tile ``8,D,U`` data-range that produced the block artifacts."""
    whole = np.linspace(0.0, 65535.0, 64, dtype="float32").reshape(1, 8, 8)

    def read(_path, pipeline):
        return whole / 4 if "-tile" in pipeline else whole

    pipelines = native_library(
        monkeypatch,
        meta=lambda _path: {
            "image_pixel_format": "unsigned integer",
            "image_pixel_depth": 16,
            "image_num_c": 1,
            "image_num_x": 5913,
            "image_num_y": 5679,
        },
        read=read,
    )
    engine = LibBioImageEngine()
    first, second = (
        np.asarray(
            Image.open(io.BytesIO(engine.tile("/scene.czi", View(), col=col, row=0, size=8)))
        )
        for col in (0, 1)
    )

    assert (first == window_to_uint8(whole / 4, [robust_window(whole)])[0]).all()
    assert first.max() < 70  # stretched on its own, the tile would reach 255
    assert (first == second).all()
    assert all("32,D,F" in pipeline for pipeline in pipelines)
    assert len(pipelines) == 3  # the whole image once, and two tiles


@pytest.mark.parametrize(
    ("size", "shrunk"), [((100, 50, 3), (20, 10, 3)), ((4000, 3), (20, 1)), ((20, 8), (20, 8))]
)
def test_shrink_keeps_the_proportions_and_enlarges_nothing(size, shrunk):
    assert shrink(np.zeros(size, dtype="uint8"), 20).shape == shrunk
