"""Channel, colour and tile selectors, read the same way by every route of both image services."""

from __future__ import annotations

import re

from ultra_deepagents.imaging import fusion
from ultra_deepagents.imaging.constants import MAX_COMPOSITE_CHANNELS, MAX_TILE_EDGE
from ultra_deepagents.imaging.errors import ImageRequestError

_INDEX = re.compile(r"[0-9]{1,9}")
_HEX_COLOR = re.compile(r"#?([0-9A-Fa-f]{6})")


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


def parse_channel_colors(text: str | None, channels: list[int] | None) -> list[str] | None:
    """One ``RRGGBB`` colour for each selected channel, in the same order."""
    if text is None:
        return None
    if channels is None:
        raise ImageRequestError("channel colors require an explicit channel selection")
    colors = [_HEX_COLOR.fullmatch(part.strip()) for part in text.split(",")]
    if not all(colors):
        raise ImageRequestError("channel colors must be six-digit hexadecimal colors")
    if len(colors) != len(channels):
        raise ImageRequestError("channel colors must match the selected channel count")
    return [color[1].upper() for color in colors if color]


def parse_fusion(
    channels: str | None, channel_colors: str | None
) -> tuple[list[int] | None, list[tuple[float, float, float] | None] | None]:
    """The channels as the engines count them (from one) and the colours as RGB fractions.

    An explicit colour is part of what a view shows, so it is kept for a single channel too.
    """
    selected = parse_channels(channels)
    colors = parse_channel_colors(channel_colors, selected)
    return (
        None if selected is None else [index + 1 for index in selected],
        None if colors is None else [fusion.parse_hex_color(color) for color in colors],
    )


def check_indices(**selectors: int | None) -> None:
    for name, index in selectors.items():
        if index is not None and index < 0:
            raise ImageRequestError(f"{name} must not be negative")


def check_tile_size(size: int) -> None:
    if not 0 < size <= MAX_TILE_EDGE:
        raise ImageRequestError(f"tile size must be between 1 and {MAX_TILE_EDGE} pixels")


def check_thumbnail_size(max_size: int) -> None:
    if max_size < 1:
        raise ImageRequestError("thumbnail size must be at least 1 pixel")
