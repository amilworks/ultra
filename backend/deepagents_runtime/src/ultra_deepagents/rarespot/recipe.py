"""The RareSpot recipe: the numbers and class names that detection, review,
training and evaluation must share.

Users run the detector with these values and a promotion is measured with them,
so a value that stood in two places could change for one and not the other.
This module imports only the standard library: the runtime settings and the
code sandbox both load it early.
"""

from __future__ import annotations

from dataclasses import dataclass

PRAIRIE_DOG = "prairie_dog"
BURROW = "burrow"


@dataclass(frozen=True)
class RareSpotRecipe:
    class_names: tuple[str, ...] = (PRAIRIE_DOG, BURROW)  # the position is the class id
    tile_size: int = 512  # pixels
    tile_overlap: float = 0.25
    conf: float = 0.25  # the lowest confidence that counts as a detection
    iou: float = 0.45  # above this overlap the weaker of two boxes is dropped
    match_iou: float = 0.5  # from this overlap two boxes are the same object
    trusted_stability: float = 0.75
    borderline_stability: float = 0.5


RECIPE = RareSpotRecipe()
