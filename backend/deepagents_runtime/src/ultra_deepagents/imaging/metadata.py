"""The metadata of a file as libbioimage gives it: one flat dictionary of names and values.

The TIFF reader writes the same names. Any of them can be missing, and a number can be a text.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = [
    "channel_count",
    "dtype_name",
    "is_photo",
    "level_count",
    "level_scales",
    "paged_depth",
    "plane_count",
    "whole_number",
]


def whole_number(meta: dict[str, Any], key: str, default: int = 0) -> int:
    """The number at ``key``, or ``default`` if there is none or it is 0."""
    try:
        return int(float(meta.get(key) or 0)) or default
    except (TypeError, ValueError, OverflowError):
        return default


def paged_depth(meta: dict[str, Any]) -> int:
    """How many planes a plain document of several pages has, or 0 for any other file.

    A z-stack saved by ImageJ or PIL reports its planes as pages and a depth of 1. With several
    channels or times the pages are not only planes, and the decoder has to sort them.
    """
    pages = whole_number(meta, "image_num_p")
    others = max(whole_number(meta, f"image_num_{axis}") for axis in "zct")
    return pages if pages > 1 and others <= 1 else 0


def plane_count(meta: dict[str, Any]) -> int:
    """How many planes a stack has. The pages of a plain document are planes too."""
    return paged_depth(meta) or max(1, whole_number(meta, "image_num_z"))


def channel_count(meta: dict[str, Any]) -> int:
    return max(1, whole_number(meta, "image_num_c"))


def dtype_name(meta: dict[str, Any]) -> str:
    """The type of the stored numbers, by the name that numpy has for it."""
    kind = str(meta.get("image_pixel_format") or "").lower()
    bits = whole_number(meta, "image_pixel_depth", 8)
    if bits not in (8, 16, 32, 64):
        bits = 16
    if "float" in kind:
        return f"float{max(32, bits)}"
    return f"{'int' if 'signed' in kind and 'unsigned' not in kind else 'uint'}{bits}"


def is_photo(meta: dict[str, Any]) -> bool:
    """Whether the channels are the colors of one picture: a photo, an orthomosaic, a slide. It is
    shown as it is, while the values of everything else have to be stretched to be seen.

    The color space or the names of the channels tell, not their number: three or four channels
    of a microscope are measurements. The fourth one of a photo is its transparency.
    """
    color_space = str(meta.get("image_mode") or meta.get("ColorProfile/color_space") or "")
    names = [str(meta.get(f"channels/channel:{index}/name") or "") for index in range(3)]
    named = [name.strip().lower() for name in names] == ["red", "green", "blue"]
    return (
        dtype_name(meta).startswith("uint")
        and whole_number(meta, "image_pixel_depth", 8) <= 8
        and channel_count(meta) in (3, 4)
        and (named or color_space.strip().lower().startswith("rgb"))
    )


def level_count(meta: dict[str, Any]) -> int:
    """How many levels of a pyramid the file has. For a CZI, libbioimage can also report levels
    that it would make up itself, but the tiles of the viewer need the real ones."""
    return whole_number(meta, "image_num_resolution_levels_actual") or whole_number(
        meta, "image_num_resolution_levels"
    )


def level_scales(meta: dict[str, Any]) -> list[float]:
    """The size of each level as a part of the full one, or 0 if the file does not tell."""
    raw = (
        meta.get("image_resolution_level_scales_actual")
        or meta.get("image_res_l_scales_actual")
        or meta.get("image_resolution_level_scales")
        or meta.get("image_res_l_scales")
        or ()
    )
    parts = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    scales = [_scale(part) for part in parts if str(part).strip()]
    return scales[: level_count(meta) or None]


def _scale(value: Any) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return 0.0
    return scale if 0 < scale < math.inf else 0.0
