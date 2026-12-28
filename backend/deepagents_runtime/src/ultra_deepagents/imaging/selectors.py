"""Channel and colour selectors, read the same way by every route of both image services."""

from __future__ import annotations

import re

from ultra_deepagents.imaging.constants import MAX_COMPOSITE_CHANNELS
from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.fusion import hex_to_rgb
from ultra_deepagents.imaging.pixels import RGB

_INDEX = re.compile(r"[0-9]{1,9}")
_HEX_COLOR = re.compile(r"#?[0-9A-Fa-f]{6}")


def parse_channels(text: str | None) -> list[int] | None:
    """A comma-separated list of zero-based channels, in the order they are composited."""
    if text is None:
        return None
    parts = [part.strip() for part in text.split(",")]
    if not all(_INDEX.fullmatch(part) for part in parts):
        raise ImageRequestError(
            "channel selection must be a comma-separated list of zero-based indices"
        )
    channels = [int(part) for part in parts]
    if len(set(channels)) != len(channels):
        raise ImageRequestError("channel selection must not contain duplicates")
    if len(channels) > MAX_COMPOSITE_CHANNELS:
        raise ImageRequestError(
            f"channel selection supports at most {MAX_COMPOSITE_CHANNELS} channels"
        )
    return channels


def parse_fusion(
    channels: str | None, channel_colors: str | None
) -> tuple[list[int] | None, list[RGB] | None]:
    """The selected channels, and a ``RRGGBB`` colour for each of them, in the same order. A colour
    counts for a single channel, too."""
    selected = parse_channels(channels)
    if channel_colors is None:
        return selected, None
    if selected is None:
        raise ImageRequestError("channel colors require an explicit channel selection")
    colors = [text.strip() for text in channel_colors.split(",")]
    if not all(_HEX_COLOR.fullmatch(color) for color in colors):
        raise ImageRequestError("channel colors must be six-digit hexadecimal colors")
    if len(colors) != len(selected):
        raise ImageRequestError("channel colors must match the selected channel count")
    return selected, [hex_to_rgb(color) for color in colors]
