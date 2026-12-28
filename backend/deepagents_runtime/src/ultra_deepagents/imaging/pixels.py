"""Arithmetic on pixel values that every reader and renderer of images shares."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

__all__ = ["RGB", "Window", "encode_png", "robust_window", "value_range", "window_to_uint8"]

#: Parts of red, green and blue, each from 0 to 1.
RGB = tuple[float, float, float]
#: The values that are drawn black and white.
Window = tuple[float, float]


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


def robust_window(values: Any) -> Window:
    """The values between the 1st and the 99th percentile, so that a few hot pixels do not darken
    the picture. Missing (NaN) and infinite values do not count, and the window is never empty."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = (float(value) for value in np.percentile(finite, (1.0, 99.0)))
    return low, high if high > low else low + 1.0


def window_to_uint8(planes: Any, windows: Sequence[Window]) -> Any:
    """Draw (C, H, W) values in 8 bits, each channel over its own window. A missing value is
    black."""
    pixels = np.empty(planes.shape, dtype="uint8")
    for plane, (low, high), drawn in zip(planes, windows, pixels, strict=True):
        scaled = (plane.astype("float32") - low) * (255.0 / max(high - low, 1e-6))
        drawn[...] = np.fmin(np.fmax(scaled, 0.0), 255.0)
    return pixels


def encode_png(pixels: Any) -> bytes:
    """(H, W) or (H, W, colours) in 8 bits as a PNG file."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()
