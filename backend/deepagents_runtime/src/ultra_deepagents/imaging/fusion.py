"""The colours of fluorescence channels, and the overlay that shows several of them at once.

A DAPI/GFP/RFP stack is not red, green and blue: each channel is stretched over its own values and
tinted with its colour, and the tinted channels are added up.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ultra_deepagents.imaging.pixels import RGB, Window


def hex_to_rgb(color: str) -> RGB:
    """``RRGGBB``, with or without a ``#``."""
    red, green, blue = bytes.fromhex(color.removeprefix("#"))
    return red / 255.0, green / 255.0, blue / 255.0


def composite_channels(
    planes: Any, colors: Sequence[RGB], *, windows: Sequence[Window] | None = None
) -> Any:
    """Overlay (C, H, W) values as an (H, W, 3) picture in 8 bits.

    Each channel is stretched over its window, or else over its own 1st to 99th percentile, so
    that a dim channel stays visible and a hot pixel does not darken the rest. Sums above white
    are white, and a missing value (NaN) adds no light.
    """
    _, height, width = planes.shape
    light = np.zeros((height, width, 3), dtype="float32")
    for index, (plane, color) in enumerate(zip(planes, colors, strict=True)):
        values = plane.astype("float32")
        if windows is not None:
            low, high = windows[index]
        else:
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue
            low, high = (float(np.percentile(finite, percent)) for percent in (1.0, 99.0))
        span = high - low if high > low else 1.0
        share = np.fmin(np.fmax((values - low) / span, 0.0), 1.0)
        for part, amount in enumerate(color):
            light[..., part] += share * amount
    return (np.clip(light, 0.0, 1.0) * 255.0 + 0.5).astype("uint8")


# Convention default LUT colors for fluorescence channels lacking an explicit
# color (first channel is typically a nuclear/DAPI stain shown blue).
CONVENTION_CHANNEL_HEX = ["#1e90ff", "#00ff66", "#ff3b3b", "#ff00ff", "#ffd400", "#00e5ff"]


def convention_channel_color(index: int) -> RGB:
    return hex_to_rgb(CONVENTION_CHANNEL_HEX[index % len(CONVENTION_CHANNEL_HEX)])
