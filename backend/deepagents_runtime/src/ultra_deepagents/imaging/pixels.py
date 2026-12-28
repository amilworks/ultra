"""Arithmetic on pixel values that every reader and renderer of images shares."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

__all__ = [
    "RGB",
    "SIGNAL_SCORE_EDGE",
    "Box",
    "Window",
    "centre_box",
    "encode_png",
    "robust_window",
    "shrink",
    "signal_score",
    "value_range",
    "window_to_uint8",
]

#: Parts of red, green and blue, each from 0 to 1.
RGB = tuple[float, float, float]
#: The values that are drawn black and white. Black can be the larger one of them.
Window = tuple[float, float]
#: Part of a plane: its first and last row, then its first and last column (the ends excluded).
Box = tuple[int, int, int, int]

# A score looks at this many pixels along each edge: enough to tell noise from a picture.
SIGNAL_SCORE_EDGE = 256


def centre_box(size: tuple[int, int], edge: int) -> Box:
    """The middle of a (height, width) plane, at most ``edge`` pixels high and wide."""
    (height, width), (rows, columns) = size, (min(length, edge) for length in size)
    top, left = (height - rows) // 2, (width - columns) // 2
    return top, top + rows, left, left + columns


def signal_score(plane: Any) -> float:
    """How much neighbouring pixels are alike in the middle of a plane, from 0 for noise to 1."""
    if min(plane.shape) < 4:
        return 1.0  # too small to tell
    top, bottom, left, right = centre_box(plane.shape, SIGNAL_SCORE_EDGE)
    values = plane[top:bottom, left:right].astype("float32")
    centered = values - float(values.mean())
    variance = float((centered * centered).mean())
    if variance <= 1e-9:
        return 0.0
    horizontal = float((centered[:, :-1] * centered[:, 1:]).mean()) / variance
    vertical = float((centered[:-1, :] * centered[1:, :]).mean()) / variance
    return max(0.0, min(1.0, (horizontal + vertical) * 0.5))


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
    for plane, (black, white), drawn in zip(planes, windows, pixels, strict=True):
        span = math.copysign(max(abs(white - black), 1e-6), white - black)
        scaled = (plane.astype("float32") - black) * (255.0 / span)
        drawn[...] = np.fmin(np.fmax(scaled, 0.0), 255.0)
    return pixels


def shrink(
    pixels: Any, max_edge: int, resampling: Image.Resampling = Image.Resampling.BILINEAR
) -> Any:
    """A picture that is at most ``max_edge`` pixels high and wide."""
    height, width = pixels.shape[:2]
    scale = max_edge / max(height, width)
    if scale >= 1:
        return pixels
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(pixels).resize(size, resampling))


def encode_png(pixels: Any, *, compress_level: int = -1) -> bytes:
    """(H, W) or (H, W, colours) in 8 bits as a PNG file. The level is that of zlib, from 1 for
    speed to 9 for a small file; -1 lies between them."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()
