"""Point chunks: their local frame and their ``UPC1`` bytes (contract §4, §5).

Chunk-local coordinates keep magnitudes small, which is what makes a 1211-unit corridor
scan survive float32 centres.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "CHUNK_NAME",
    "DEFAULT_MAX_PER_CHUNK",
    "DEFAULT_TIER_COUNT",
    "FLAG_POINT_ALPHA",
    "chunk_frame",
    "pack_upc1_chunk",
]

CHUNK_NAME = "chunk_{index:05d}.bin"
DEFAULT_MAX_PER_CHUNK = 200_000
DEFAULT_TIER_COUNT = 3
# UPC1 flags bit 0: the alpha byte carries real data (otherwise it is a constant 255).
FLAG_POINT_ALPHA = 1
_HEADER_BYTES = 64
_VERSION = 1


def _pow2_grid(magnitude: float) -> float:
    """The ULP of a float32 at ``magnitude`` — the coarsest grid every coordinate on that
    axis is already aligned to. Snapping the origin to it maximizes the trailing zero
    bits of the subtraction and so maximizes the chance it is exactly representable."""
    if not math.isfinite(magnitude) or magnitude <= 0.0:
        return 1.0
    return float(np.float32(2.0 ** (math.floor(math.log2(magnitude)) - 23)))


def chunk_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose an origin; return ``(origin, local)`` with ``local + origin == points``.

    The origin is the chunk's low corner snapped down to a power-of-two grid, per axis.
    That is not exact for *every* float32 input: an axis spanning -345 to +0.001 cannot
    round-trip the small values through a -345 offset, because 345.001 has a coarser ULP
    than 0.001 does. The round trip is therefore verified in float32 — the arithmetic the
    shader actually performs — and any axis that fails falls back to an origin of 0,
    where ``local == points`` is exact by construction.

    The fallback is *per axis* because the failure is: a corridor scan straddling zero in
    one axis should not lose the chunk-local benefit on the other two.
    """
    low = points.min(axis=0).astype(np.float64)
    grid = np.array([_pow2_grid(float(np.abs(points[:, a]).max())) for a in range(3)])
    origin = (np.floor(low / grid) * grid).astype(np.float32)
    local = (points - origin).astype(np.float32)
    exact = np.all(local + origin == points, axis=0)
    if bool(exact.all()):
        return origin, local
    origin = np.where(exact, origin, np.float32(0.0)).astype(np.float32)
    return origin, (points - origin).astype(np.float32)


def pack_upc1_chunk(
    *,
    positions: np.ndarray,
    colors_rgba: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    origin: np.ndarray,
    has_alpha: bool = False,
) -> bytes:
    """Header + planar chunk-local ``xyz`` float32 + planar ``rgba`` uint8.

    The header takes 64 bytes, not the 40 its fields need, so every array that follows
    starts 4- and 8-byte aligned and the browser can build typed-array views with zero
    copying. Colours stay sRGB here, source-faithful: they come from photographs, and the
    renderer owns the single documented conversion to linear (contract §4.3).
    """
    xyz = np.ascontiguousarray(positions, dtype="<f4")
    rgba = np.ascontiguousarray(colors_rgba, dtype=np.uint8)
    count = int(xyz.shape[0])
    if xyz.shape != (count, 3) or rgba.shape != (count, 4):
        raise ValueError("positions and colors_rgba must be (n,3) and (n,4)")
    header = bytearray(_HEADER_BYTES)
    header[0:4] = b"UPC1"
    header[4:6] = _VERSION.to_bytes(2, "little")
    header[6:8] = (FLAG_POINT_ALPHA if has_alpha else 0).to_bytes(2, "little")
    header[8:12] = count.to_bytes(4, "little")
    # Bytes 12..16 hold the spherical-harmonic degree, which a point does not have.
    header[16:28] = np.asarray(bbox_min, dtype="<f4").tobytes()
    header[28:40] = np.asarray(bbox_max, dtype="<f4").tobytes()
    header[40:52] = np.asarray(origin, dtype="<f4").tobytes()
    return bytes(header) + xyz.tobytes() + rgba.tobytes()
