"""Read pipelines: what ``libbioimage.read`` is asked for, as a string of ``imgcnv`` options.

Checked against the source of libbioimage 3.23:

- ``-tile SIZE,COLUMN,ROW,LEVEL``  one embedded tile
- ``-slice z:N,t:M``               one plane of a stack at one time
- ``-page N``                      one page of a document
- ``-res-level L``                 one pyramid level; 0 is the full size
- ``-remap C1,C2,...``             these channels in this order; the library counts them from one
- ``-resize W,H,BC,MX``            fit into this box in the same proportions, never enlarge
- ``-depth BITS,MODE,TYPE``        the numbers that come back
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "DEPTH_DISPLAY_8U",
    "DEPTH_DISPLAY_8U_FULLRANGE",
    "DEPTH_SCALAR_F32",
    "plane",
    "tile",
]

#: 8 bits for the screen, stretched over the values that are read.
DEPTH_DISPLAY_8U = "8,D,U"
#: 8 bits as they are, for photos. Stretching would change their colours from tile to tile, and an
#: alpha channel that is the same everywhere would become 0, which is transparent.
DEPTH_DISPLAY_8U_FULLRANGE = "8,F,U"
#: The stored values, as 32-bit floats.
DEPTH_SCALAR_F32 = "32,D,F"


def tile(
    size: int,
    col: int,
    row: int,
    level: int,
    *,
    out_depth: str,
    channels: Sequence[int] | None = None,
) -> str:
    """One embedded tile. Nothing else of the image is decoded for it."""
    return _join(f"-tile {size},{col},{row},{level}", _remap(channels), f"-depth {out_depth}")


def plane(
    *,
    out_depth: str,
    z: int | None = None,
    t: int | None = None,
    page: int | None = None,
    level: int | None = None,
    channels: Sequence[int] | None = None,
    max_dim: int | None = None,
) -> str:
    """One plane, with ``max_dim`` pixels along its long edge at most.

    The planes of a plain multi-page document have to be selected with ``page``: with ``z``, the
    library gives the first one every time.
    """
    position = [f"{axis}:{index}" for axis, index in (("z", z), ("t", t)) if index is not None]
    return _join(
        f"-slice {','.join(position)}" if position else None,
        f"-page {page}" if page is not None else None,
        f"-res-level {level}" if level is not None else None,
        _remap(channels),
        f"-resize {max_dim},{max_dim},BC,MX" if max_dim is not None else None,
        f"-depth {out_depth}",
    )


def _remap(channels: Sequence[int] | None) -> str | None:
    if channels is None:
        return None
    return "-remap " + ",".join(str(channel + 1) for channel in channels)


def _join(*parts: str | None) -> str:
    return " ".join(part for part in parts if part)
