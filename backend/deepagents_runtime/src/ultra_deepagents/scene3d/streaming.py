"""Bounded-memory point derivation and splat measurement for the Lens 3D scene viewer.

The source fixtures are deliberately larger than either a browser or a worker should
materialize: 2.07 million RGB points and 14.47 million Gaussian splats.  This module
keeps memory proportional to ``read batch + tier_count * output chunk`` rather than to
the number of source vertices.

Every finite source record is emitted exactly once.  Records are assigned to additive,
deterministic density tiers with a stable hash of their source row.  Tier 0 is a uniform
whole-scene preview; later tiers refine it, and the union of all tiers is the full source.
The browser therefore selects a complete tier that fits its residency budget instead of
fetching a spatially-biased prefix of a multi-gigabyte file.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np

from ultra_deepagents.imaging.derivative_manifest import DeterministicDerivativeError
from ultra_deepagents.scene3d import ply
from ultra_deepagents.scene3d.chunks import CHUNK_NAME, chunk_frame, pack_upc1_chunk

__all__ = [
    "DEFAULT_POINT_PREVIEW",
    "PointScan",
    "SplatAnalysis",
    "StreamedPoints",
    "analyze_splats",
    "dc_to_base_color",
    "derive_points",
    "ply_blocks",
    "scan_ply",
    "scan_points",
    "tier_rates",
]

# Leave deterministic-sampling headroom below the smallest browser residency budget
# (300k points). Hash sampling has binomial variance, so setting a target equal to the
# browser ceiling can exceed it by a few hundred records and make a valid preview
# unloadable on that device.
DEFAULT_POINT_PREVIEW = 280_000
ROBUST_SAMPLE_CAP = 200_000
_POSITION_NAMES = ("x", "y", "z")
_SCALE_NAMES = ("scale_0", "scale_1", "scale_2")
_ROT_NAMES = ("rot_0", "rot_1", "rot_2", "rot_3")
_DC_NAMES = ("f_dc_0", "f_dc_1", "f_dc_2")
# INRIA's degree-0 spherical-harmonic constant, 1/(2*sqrt(pi)), as the identical literal
# Spark uses, so the base colours agree bit for bit.
_SH_C0 = 0.28209479177387814


@dataclass(frozen=True)
class PointScan:
    source_total: int
    valid_total: int
    nonfinite: int
    bbox: list[float]
    bbox_robust: list[float]


@dataclass(frozen=True)
class StreamedPoints:
    source_total: int
    total: int
    entries: list[dict[str, Any]]
    tiers: list[list[int]]
    bbox: list[float]
    bbox_robust: list[float]
    nonfinite: int
    max_position_error: float
    sample: dict[str, Any]


@dataclass(frozen=True)
class SplatAnalysis:
    """Source measurements needed beside a native paged LoD artifact."""

    source_total: int
    total: int
    bbox: list[float]
    bbox_robust: list[float]
    measured_sh_degree: int
    out_of_range_color_fraction: float
    nonfinite: int
    sample: dict[str, Any]


PointBlocks = Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]]


def _point_block(
    block: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """One block as ``(xyz float64, colour uint8)``; the colour is rgb or rgba."""
    xyz = np.asarray(block[0], dtype=np.float64)
    colour = np.asarray(block[1], dtype=np.uint8)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise DeterministicDerivativeError("unsupported_scene_source")
    if colour.shape not in (xyz.shape, (xyz.shape[0], 4)):
        raise DeterministicDerivativeError("unsupported_scene_source")
    return xyz, colour


def scan_points(iter_blocks: PointBlocks, *, sample_cap: int = ROBUST_SAMPLE_CAP) -> PointScan:
    """Measure a generic coloured point stream with bounded resident memory.

    The robust box is a deterministic bottom-k hash sample of finite source rows.  It
    stays uniform without knowing the record count in advance, which is important for
    COLMAP text models that have no count header.
    """

    if sample_cap < 1:
        raise ValueError("sample_cap must be positive")
    seen = 0
    valid = 0
    low = np.full(3, np.inf, dtype=np.float64)
    high = np.full(3, -np.inf, dtype=np.float64)
    sample_xyz = np.empty((0, 3), dtype=np.float64)
    sample_hash = np.empty(0, dtype=np.uint64)
    for raw in iter_blocks():
        xyz, _colour = _point_block(raw)
        count = int(xyz.shape[0])
        finite = np.isfinite(xyz).all(axis=1)
        kept = xyz[finite]
        if kept.size:
            low = np.minimum(low, kept.min(axis=0))
            high = np.maximum(high, kept.max(axis=0))
            rows = np.arange(seen, seen + count, dtype=np.uint64)[finite]
            hashes = _splitmix64(rows)
            candidate_xyz = np.concatenate((sample_xyz, kept), axis=0)
            candidate_hash = np.concatenate((sample_hash, hashes), axis=0)
            if candidate_hash.size > sample_cap:
                selected = np.argpartition(candidate_hash, sample_cap - 1)[:sample_cap]
                sample_xyz = candidate_xyz[selected].copy()
                sample_hash = candidate_hash[selected].copy()
            else:
                sample_xyz = candidate_xyz
                sample_hash = candidate_hash
            valid += int(kept.shape[0])
        seen += count
    if valid < 1:
        return PointScan(
            source_total=seen,
            valid_total=0,
            nonfinite=seen,
            bbox=[0.0] * 6,
            bbox_robust=[0.0] * 6,
        )
    robust_low = np.percentile(sample_xyz, 1.0, axis=0)
    robust_high = np.percentile(sample_xyz, 99.0, axis=0)
    return PointScan(
        source_total=seen,
        valid_total=valid,
        nonfinite=seen - valid,
        bbox=[*(float(value) for value in low), *(float(value) for value in high)],
        bbox_robust=[
            *(float(value) for value in robust_low),
            *(float(value) for value in robust_high),
        ],
    )


def _positions(block: np.ndarray) -> np.ndarray:
    """One bounded float64 coordinate table for exact scan/quantization accounting."""

    count = int(block.shape[0])
    result: np.ndarray = np.empty((count, 3), dtype=np.float64)
    for axis, name in enumerate(_POSITION_NAMES):
        result[:, axis] = np.asarray(block[name], dtype=np.float64)
    return result


def scan_ply(
    path: str,
    header: ply.PlyHeader,
    *,
    sample_cap: int = ROBUST_SAMPLE_CAP,
) -> PointScan:
    """First sequential pass: validate record count and compute exact/robust bounds."""

    stride = max(1, math.ceil(header.count / max(1, sample_cap)))
    seen = 0
    valid = 0
    low = np.full(3, np.inf, dtype=np.float64)
    high = np.full(3, -np.inf, dtype=np.float64)
    samples: list[np.ndarray] = []
    for block in ply.iter_chunks(path, header, names=_POSITION_NAMES):
        count = int(block.shape[0])
        xyz = _positions(block)
        finite = np.isfinite(xyz).all(axis=1)
        kept = xyz[finite]
        if kept.size:
            low = np.minimum(low, kept.min(axis=0))
            high = np.maximum(high, kept.max(axis=0))
            source_rows = np.arange(seen, seen + count, dtype=np.int64)
            sampled = finite & ((source_rows % stride) == 0)
            if np.any(sampled):
                samples.append(xyz[sampled].copy())
            valid += int(kept.shape[0])
        seen += count
    if seen != header.count:
        raise DeterministicDerivativeError("truncated_scene_source")
    if valid < 1:
        raise DeterministicDerivativeError("empty_scene_source")

    robust = np.concatenate(samples, axis=0) if samples else np.stack([low, high])
    robust_low = np.percentile(robust, 1.0, axis=0)
    robust_high = np.percentile(robust, 99.0, axis=0)
    return PointScan(
        source_total=header.count,
        valid_total=valid,
        nonfinite=header.count - valid,
        bbox=[*(float(value) for value in low), *(float(value) for value in high)],
        bbox_robust=[
            *(float(value) for value in robust_low),
            *(float(value) for value in robust_high),
        ],
    )


def tier_rates(total: int, preview_target: int, tier_count: int) -> tuple[float, ...]:
    """Cumulative sampling rates, geometrically spaced from preview to full source."""

    if total < 1:
        raise ValueError("total must be positive")
    if preview_target < 1:
        raise ValueError("preview_target must be positive")
    if tier_count < 1:
        raise ValueError("tier_count must be positive")
    first = min(1.0, preview_target / total)
    if first >= 1.0 or tier_count == 1:
        return (1.0,)
    return tuple(
        1.0 if level == tier_count - 1 else first ** (1.0 - level / (tier_count - 1))
        for level in range(tier_count)
    )


def _splitmix64(index: np.ndarray) -> np.ndarray:
    """Stable vectorized SplitMix64; independent of Python/NumPy RNG versions."""

    with np.errstate(over="ignore"):
        value = np.asarray(index, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed: np.ndarray = value ^ (value >> np.uint64(31))
    return mixed


def _levels(source_rows: np.ndarray, rates: tuple[float, ...]) -> np.ndarray:
    if len(rates) == 1:
        only_level: np.ndarray = np.zeros(source_rows.shape[0], dtype=np.uint8)
        return only_level
    hashed = _splitmix64(source_rows)
    levels: np.ndarray = np.full(source_rows.shape[0], len(rates) - 1, dtype=np.uint8)
    unassigned = np.ones(source_rows.shape[0], dtype=bool)
    maximum = (1 << 64) - 1
    for level, rate in enumerate(rates[:-1]):
        threshold = np.uint64(min(maximum - 1, max(0, int(rate * maximum))))
        selected = unassigned & (hashed <= threshold)
        levels[selected] = level
        unassigned[selected] = False
    return levels


def _atomic_write(path: str, payload: bytes) -> None:
    directory = os.path.dirname(path) or "."
    descriptor, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with suppress(OSError):
            os.unlink(temporary)


class _ChunkSet:
    """Fixed-capacity per-tier buffers and their emitted manifest entries."""

    def __init__(
        self,
        directory: str,
        *,
        tier_count: int,
        max_per_chunk: int,
        has_alpha: bool,
    ) -> None:
        self.directory = directory
        self.max_per_chunk = max_per_chunk
        self.has_alpha = has_alpha
        self.entries: list[dict[str, Any]] = []
        self.tiers: list[list[int]] = [[] for _ in range(tier_count)]
        self.counts = np.zeros(tier_count, dtype=np.int64)
        self.max_position_error = 0.0
        self.world = [np.empty((max_per_chunk, 3), dtype=np.float64) for _ in self.tiers]
        self.rgba = [np.empty((max_per_chunk, 4), dtype=np.uint8) for _ in self.tiers]

    def append(self, level: int, world: np.ndarray, rgba: np.ndarray) -> None:
        offset = 0
        while offset < world.shape[0]:
            used = int(self.counts[level])
            take = min(self.max_per_chunk - used, int(world.shape[0]) - offset)
            self.world[level][used : used + take] = world[offset : offset + take]
            self.rgba[level][used : used + take] = rgba[offset : offset + take]
            self.counts[level] += take
            offset += take
            if int(self.counts[level]) == self.max_per_chunk:
                self._flush(level)

    def finish(self) -> None:
        for level in range(len(self.tiers)):
            self._flush(level)

    def _flush(self, level: int) -> None:
        count = int(self.counts[level])
        if count < 1:
            return
        world = self.world[level][:count]
        world_min = world.min(axis=0)
        world_max = world.max(axis=0)
        origin, xyz = chunk_frame(np.asarray(world, dtype=np.float32))
        reconstructed = xyz.astype(np.float64) + origin.astype(np.float64)
        self.max_position_error = max(
            self.max_position_error,
            float(np.max(np.abs(reconstructed - world))),
        )
        payload = pack_upc1_chunk(
            positions=xyz,
            colors_rgba=self.rgba[level][:count],
            bbox_min=xyz.min(axis=0),
            bbox_max=xyz.max(axis=0),
            origin=origin,
            has_alpha=self.has_alpha,
        )
        index = len(self.entries)
        name = CHUNK_NAME.format(index=index)
        _atomic_write(os.path.join(self.directory, name), payload)
        self.entries.append(
            {
                "index": index,
                "count": count,
                "bytes": len(payload),
                "origin": [float(value) for value in origin],
                "bbox": [
                    *(float(value) for value in world_min),
                    *(float(value) for value in world_max),
                ],
            }
        )
        self.tiers[level].append(index)
        self.counts[level] = 0


class _PosterSample:
    def __init__(self, total: int, target: int) -> None:
        self.stride = max(1, math.ceil(total / max(1, target)))
        self.seen = 0
        self.positions: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []
        self.opacities: list[np.ndarray] = []
        self.radii: list[np.ndarray] = []

    def take(self, count: int) -> np.ndarray:
        rows = np.arange(self.seen, self.seen + count, dtype=np.int64)
        self.seen += count
        selected: np.ndarray = np.asarray((rows % self.stride) == 0, dtype=np.bool_)
        return selected

    def result(self, *, splat: bool) -> dict[str, Any]:
        return {
            "positions": np.concatenate(self.positions),
            "colors": np.concatenate(self.colors),
            "opacities": np.concatenate(self.opacities) if splat else None,
            "radii": np.concatenate(self.radii) if splat else None,
        }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Logit -> [0,1] opacity. Saturating inputs overflow to exactly 0.0/1.0."""
    raw = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-raw))


def dc_to_base_color(f_dc: np.ndarray) -> tuple[np.ndarray, int]:
    """Return ``0.5 + C0*f_dc`` and the out-of-range *component* count.

    This is the display-referred colour Spark's PLY reader hands its encoder. It is not
    clamped here: the source has real HDR tails, and only a raster output such as the
    poster clamps, at its final display boundary.
    """
    base = 0.5 + _SH_C0 * np.asarray(f_dc, dtype=np.float64)
    out_of_range = int(np.count_nonzero((base < 0.0) | (base > 1.0)))
    return base, out_of_range


def analyze_splats(
    *,
    path: str,
    header: ply.PlyHeader,
    poster_sample: int,
) -> SplatAnalysis:
    """Measure a splat source and retain only a bounded poster sample.

    The native RAD converter owns interactive LoD generation.  This pass still owns
    Ultra's independent bounds, SH, gamut, and poster provenance; it never materializes
    the multi-million-row source.
    """

    required = (*_POSITION_NAMES, *_DC_NAMES, "opacity", *_SCALE_NAMES, *_ROT_NAMES)
    if not header.has(*required):
        raise DeterministicDerivativeError("splat_fields")
    scan = scan_ply(path, header)
    # RAD retention changes the scientific appearance and the renderer's texture-plane
    # residency, so every row is read: a sample cannot prove an SH band is empty.
    measured = ply.measured_sh_degree(path, header)
    sample = _PosterSample(scan.valid_total, poster_sample)
    source_seen = 0
    valid_seen = 0
    out_of_range = 0

    for block in ply.iter_chunks(path, header, names=required):
        source_count = int(block.shape[0])
        world64 = _positions(block)
        finite = np.isfinite(world64).all(axis=1)
        source_seen += source_count
        if not np.any(finite):
            continue

        world = np.asarray(world64[finite], dtype=np.float32)
        f_dc = np.stack(
            [np.asarray(block[name][finite], dtype=np.float32) for name in _DC_NAMES],
            axis=1,
        )
        opacity = np.asarray(block["opacity"][finite], dtype=np.float32)
        ln_scales = np.stack(
            [np.asarray(block[name][finite], dtype=np.float32) for name in _SCALE_NAMES],
            axis=1,
        )
        base, outside = dc_to_base_color(f_dc)
        out_of_range += outside
        poster_rows = sample.take(int(world.shape[0]))
        if np.any(poster_rows):
            biggest = np.sort(
                np.exp(np.clip(ln_scales[poster_rows].astype(np.float64), -700.0, 700.0)),
                axis=1,
            )[:, 1:]
            sample.positions.append(world[poster_rows].copy())
            sample.colors.append(np.asarray(np.clip(base[poster_rows], 0.0, 1.0), np.float32))
            sample.opacities.append(np.asarray(_sigmoid(opacity[poster_rows]), dtype=np.float32))
            sample.radii.append(np.sqrt(biggest[:, 0] * biggest[:, 1]))
        valid_seen += int(world.shape[0])

    if source_seen != header.count:
        raise DeterministicDerivativeError("truncated_scene_source")
    if valid_seen != scan.valid_total:
        raise DeterministicDerivativeError("scene_source_changed")
    return SplatAnalysis(
        source_total=scan.source_total,
        total=scan.valid_total,
        bbox=scan.bbox,
        bbox_robust=scan.bbox_robust,
        measured_sh_degree=measured,
        out_of_range_color_fraction=out_of_range / (3.0 * scan.valid_total),
        nonfinite=scan.nonfinite,
        sample=sample.result(splat=True),
    )


def _to_byte(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "f":
        byte_values: np.ndarray = np.asarray(
            np.clip(np.rint(array * 255.0), 0, 255), dtype=np.uint8
        )
        return byte_values
    byte_values = np.clip(array, 0, 255).astype(np.uint8)
    return byte_values


def ply_blocks(path: str, header: ply.PlyHeader) -> PointBlocks:
    """A PLY point map as coloured blocks in source order; missing colour is opaque white."""

    has_rgb = header.has("red", "green", "blue")
    colours = [
        (channel, name)
        for channel, name in enumerate(("red", "green", "blue", "alpha"))
        if has_rgb and header.has(name)
    ]

    def blocks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        names = (*_POSITION_NAMES, *(name for _channel, name in colours))
        for block in ply.iter_chunks(path, header, names=names):
            rgba = np.full((block.shape[0], 4), 255, dtype=np.uint8)
            for channel, name in colours:
                rgba[:, channel] = _to_byte(block[name])
            yield _positions(block), rgba

    return blocks


def derive_points(
    *,
    directory: str,
    iter_blocks: PointBlocks,
    scan: PointScan,
    max_per_chunk: int,
    tier_count: int,
    preview_points: int = DEFAULT_POINT_PREVIEW,
    poster_sample: int,
    has_alpha: bool = False,
) -> StreamedPoints:
    """Emit a generic coloured point stream into deterministic bounded LoD tiers."""

    if max_per_chunk < 1 or max_per_chunk > 250_000:
        raise ValueError("max_per_chunk must be between 1 and 250000")
    if scan.valid_total < 1:
        raise DeterministicDerivativeError("empty_scene_source")
    rates = tier_rates(scan.valid_total, preview_points, tier_count)
    os.makedirs(directory, exist_ok=True)
    chunks = _ChunkSet(
        directory,
        tier_count=len(rates),
        max_per_chunk=max_per_chunk,
        has_alpha=has_alpha,
    )
    sample = _PosterSample(scan.valid_total, poster_sample)
    source_seen = 0
    valid_seen = 0
    for raw in iter_blocks():
        xyz, colour = _point_block(raw)
        source_count = int(xyz.shape[0])
        finite = np.isfinite(xyz).all(axis=1)
        world64 = xyz[finite]
        source_rows = np.arange(source_seen, source_seen + source_count, dtype=np.uint64)[finite]
        source_seen += source_count
        if world64.size == 0:
            continue
        rgba = np.full((world64.shape[0], 4), 255, dtype=np.uint8)
        rgba[:, : colour.shape[1]] = colour[finite]
        levels = _levels(source_rows, rates)
        poster_rows = sample.take(int(world64.shape[0]))
        for level in range(len(rates)):
            selected = levels == level
            if np.any(selected):
                chunks.append(level, world64[selected], rgba[selected])
        if np.any(poster_rows):
            sample.positions.append(np.asarray(world64[poster_rows], dtype=np.float32))
            sample.colors.append(rgba[poster_rows, :3].astype(np.float32) / np.float32(255.0))
        valid_seen += int(world64.shape[0])
    if source_seen != scan.source_total:
        raise DeterministicDerivativeError("scene_source_changed")
    if valid_seen != scan.valid_total:
        raise DeterministicDerivativeError("scene_source_changed")
    chunks.finish()
    if sum(entry["count"] for entry in chunks.entries) != scan.valid_total:
        raise RuntimeError("streaming derive lost source records")
    return StreamedPoints(
        source_total=scan.source_total,
        total=scan.valid_total,
        entries=chunks.entries,
        tiers=chunks.tiers,
        bbox=scan.bbox,
        bbox_robust=scan.bbox_robust,
        nonfinite=scan.nonfinite,
        max_position_error=chunks.max_position_error,
        sample=sample.result(splat=False),
    )
