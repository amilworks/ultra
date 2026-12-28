"""Point chunks: exact chunk-local reconstruction and the ``UPC1`` byte layout."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from ultra_deepagents.scene3d import chunks


def _corridor(count=20000, seed=5):
    """The measured point-cloud aspect: 449.7 x 112.6 x 1119.2, offset far from origin."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            rng.uniform(1000.0, 1449.7, count),
            rng.uniform(-200.0, -87.4, count),
            rng.uniform(0.0, 1119.2, count),
        ],
        axis=1,
    ).astype(np.float32)


def test_chunk_local_plus_origin_reconstructs_world_coordinates_exactly():
    """float32 addition, the arithmetic the shader performs — not an approximate match."""
    world = _corridor()

    origin, local = chunks.chunk_frame(world)

    assert local.dtype == origin.dtype == np.float32
    assert np.array_equal(local + origin, world)


def test_chunk_local_magnitudes_are_small_even_far_from_the_origin():
    """The whole point of an origin: a 1449-unit coordinate becomes a small offset."""
    world = _corridor()
    cell = world[(world < world.min(axis=0) + 50.0).all(axis=1)]

    origin, local = chunks.chunk_frame(cell)

    assert float(np.abs(cell).max()) > 1000.0
    assert origin.all()
    assert 0.0 <= float(local.min()) and float(local.max()) <= 51.0


def test_an_axis_that_cannot_round_trip_falls_back_to_a_zero_origin():
    """An axis spanning -1000 and 1e-6 cannot round-trip 1e-6 through a -1000 offset.

    1e-6 - (-1000) rounds to exactly 1000.0 in float32, and adding the origin back gives
    0.0 rather than 1e-6. That axis keeps world coordinates instead, which is exact, and
    the other two keep their origin.
    """
    world = np.array([[-1000.0, 500.0, 500.0], [1e-6, 501.0, 502.0]], dtype=np.float32)

    origin, local = chunks.chunk_frame(world)

    assert origin[0] == 0.0 and origin[1] == 500.0 and origin[2] == 500.0
    assert np.array_equal(local + origin, world)


def test_coincident_points_keep_their_position():
    world = np.tile(np.array([[3.5, 0.0, -7.25]], dtype=np.float32), (5, 1))

    origin, local = chunks.chunk_frame(world)

    assert np.array_equal(local + origin, world)


def test_upc1_chunk_is_a_64_byte_header_then_positions_then_rgba():
    positions = np.arange(12, dtype=np.float32).reshape(4, 3)
    colors = np.arange(16, dtype=np.uint8).reshape(4, 4)
    origin = np.array([1.5, -2.0, 3.25], dtype=np.float32)

    blob = chunks.pack_upc1_chunk(
        positions=positions,
        colors_rgba=colors,
        bbox_min=positions.min(axis=0),
        bbox_max=positions.max(axis=0),
        origin=origin,
        has_alpha=True,
    )

    assert len(blob) == 64 + 4 * 12 + 4 * 4
    assert blob[0:4] == b"UPC1"
    assert int.from_bytes(blob[4:6], "little") == 1
    assert int.from_bytes(blob[6:8], "little") == chunks.FLAG_POINT_ALPHA
    assert int.from_bytes(blob[8:12], "little") == 4
    assert int.from_bytes(blob[12:16], "little") == 0  # points carry no harmonics
    assert np.array_equal(np.frombuffer(blob[16:28], "<f4"), positions.min(axis=0))
    assert np.array_equal(np.frombuffer(blob[28:40], "<f4"), positions.max(axis=0))
    assert np.array_equal(np.frombuffer(blob[40:52], "<f4"), origin)
    assert blob[52:64] == bytes(12)  # reserved, zero
    assert np.array_equal(np.frombuffer(blob[64 : 64 + 48], "<f4").reshape(4, 3), positions)
    assert np.array_equal(np.frombuffer(blob[64 + 48 :], np.uint8).reshape(4, 4), colors)
