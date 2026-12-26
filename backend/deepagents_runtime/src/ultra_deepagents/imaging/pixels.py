"""Arithmetic on pixel values that every reader and renderer of images shares."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["value_range"]


def value_range(values: Any) -> tuple[float, float]:
    """The smallest and the largest value, without missing (NaN) and infinite ones; (0, 1) if
    nothing is left."""
    if values.size:
        low, high = float(values.min()), float(values.max())
        if math.isfinite(low) and math.isfinite(high):
            return low, high
        finite = values[np.isfinite(values)]
        if finite.size:
            return float(finite.min()), float(finite.max())
    return 0.0, 1.0
