"""What libbioimage is asked for: selections that count from zero become ``imgcnv`` options."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from ultra_deepagents.imaging.pipelines import (
    DEPTH_DISPLAY_8U,
    DEPTH_DISPLAY_8U_FULLRANGE,
    DEPTH_SCALAR_F32,
    plane,
    tile,
)


@pytest.mark.parametrize(
    ("selection", "pipeline"),
    [
        ({}, "-tile 512,1,2,3 -depth 8,D,U"),
        ({"channels": [1, 0, 2]}, "-tile 512,1,2,3 -remap 2,1,3 -depth 8,D,U"),
    ],
)
def test_tile(selection, pipeline):
    assert tile(512, 1, 2, 3, out_depth=DEPTH_DISPLAY_8U, **selection) == pipeline


@pytest.mark.parametrize(
    ("selection", "pipeline"),
    [
        ({}, "-depth 8,D,U"),
        ({"z": 5, "t": 0}, "-slice z:5,t:0 -depth 8,D,U"),
        ({"t": 3}, "-slice t:3 -depth 8,D,U"),
        ({"z": 2, "level": 1, "channels": [0]}, "-slice z:2 -res-level 1 -remap 1 -depth 8,D,U"),
        # The resize fits the picture into a box: same proportions, never enlarged. That bounds
        # a plane without a pyramid, where -res-level changes nothing.
        ({"z": 5, "max_dim": 1024}, "-slice z:5 -resize 1024,1024,BC,MX -depth 8,D,U"),
        ({"max_dim": 128}, "-resize 128,128,BC,MX -depth 8,D,U"),
        # The planes of a plain document are its pages.
        ({"page": 3}, "-page 3 -depth 8,D,U"),
        ({"page": 2, "level": 1, "channels": [0]}, "-page 2 -res-level 1 -remap 1 -depth 8,D,U"),
        ({"page": 3, "max_dim": 1024}, "-page 3 -resize 1024,1024,BC,MX -depth 8,D,U"),
    ],
)
def test_plane(selection, pipeline):
    assert plane(out_depth=DEPTH_DISPLAY_8U, **selection) == pipeline


def test_output_numbers():
    assert plane(z=5, channels=[0], out_depth=DEPTH_SCALAR_F32) == (
        "-slice z:5 -remap 1 -depth 32,D,F"
    )
    assert plane(out_depth=DEPTH_DISPLAY_8U_FULLRANGE) == "-depth 8,F,U"
