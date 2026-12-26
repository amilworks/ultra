"""Bounded, deterministic source profiling for scalar image volumes.

The profiler is deliberately source-authoritative: callers pass the normalized
decoder source, and both viewer-info and the public volume histogram consume the
same result.  It never profiles a display pyramid or a rendered PNG.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ultra_deepagents.imaging.errors import ImageRequestError, SourceTooLargeError

PROFILE_ALGORITHM = "scalar-profile-otsu-256-v1"
MAX_PROFILE_Z_PLANES = 32
MAX_PROFILE_DECODED_BYTES = 32 * 1024 * 1024
MAX_PROFILE_DECODE_WORK_BYTES = 128 * 1024 * 1024
MAX_PROFILE_SAMPLES = 1_048_576
MAX_PROFILE_SPATIAL_REGIONS = 5
MAX_PROFILE_READS = MAX_PROFILE_Z_PLANES * MAX_PROFILE_SPATIAL_REGIONS
MAX_ADMITTED_READS = 4096


def admit_reads(source: Any, reads: Iterable[dict[str, Any]], *, label: str, limit: int) -> int:
    """How many bytes the decoder has to unpack for these reads; more than ``limit`` is refused.

    A compressed chunk is unpacked as a whole for every read that touches it, so the work can be
    far larger than the pixels that come out of it.
    """
    work = 0
    for count, read in enumerate(reads, start=1):
        if count > MAX_ADMITTED_READS:
            raise SourceTooLargeError(f"{label} needs more than {MAX_ADMITTED_READS} reads")
        work += source.estimate_read_work(**read)
        if work > limit:
            raise SourceTooLargeError(f"{label} decode work is more than {limit} bytes")
    return work


def _stratified_indices(size: int, count: int) -> list[int]:
    if size <= 1:
        return [0]
    count = max(1, min(size, count))
    if count == size:
        return list(range(size))
    return sorted(
        {min(size - 1, max(0, int(round(i * (size - 1) / (count - 1))))) for i in range(count)}
    )


def profile_z_indices(size: int, count: int = MAX_PROFILE_Z_PLANES) -> list[int]:
    """Return a bounded Z plan that always includes both ends and the exact centre."""
    if size <= 1:
        return [0]
    required = {0, size // 2, size - 1}
    target = max(len(required), min(size, max(1, count)))
    candidates = _stratified_indices(size, target)
    selected = set(required)
    for candidate in candidates:
        if len(selected) >= target:
            break
        selected.add(candidate)
    return sorted(selected)


def _plane_sample_regions(
    source: Any, *, byte_budget: int
) -> list[tuple[int, int, int, int] | None]:
    max_voxels = max(1, byte_budget // source.dtype.itemsize)
    if source.x * source.y <= max_voxels:
        return [None]

    crop_voxels = max(1, max_voxels // MAX_PROFILE_SPATIAL_REGIONS)
    crop_w = max(1, min(source.x, int(math.sqrt(crop_voxels))))
    crop_h = max(1, min(source.y, crop_voxels // crop_w))
    # The exact centre is load-bearing: a compact object centered in a mostly
    # empty field must be represented. Four quarter-strata retain broad coverage.
    anchors = (
        (0.5, 0.5),
        (0.25, 0.25),
        (0.25, 0.75),
        (0.75, 0.25),
        (0.75, 0.75),
    )
    regions: list[tuple[int, int, int, int] | None] = []
    for y_frac, x_frac in anchors:
        y0 = min(max(0, int(round(source.y * y_frac - crop_h / 2))), source.y - crop_h)
        x0 = min(max(0, int(round(source.x * x_frac - crop_w / 2))), source.x - crop_w)
        regions.append((y0, y0 + crop_h, x0, x0 + crop_w))
    return regions


def plan_profile(source: Any, *, channel: int, t: int) -> tuple[list[dict[str, Any]], int]:
    """The reads that represent a whole stack, and the bytes that have to be unpacked for them."""
    z_indices = profile_z_indices(source.z)
    regions = _plane_sample_regions(source, byte_budget=MAX_PROFILE_DECODED_BYTES // len(z_indices))
    reads = [
        {"t": t, "c": channel, "z": z, "level": 0, "box": region}
        for z in z_indices
        for region in regions
    ]
    work = admit_reads(source, reads, label="scalar histogram", limit=MAX_PROFILE_DECODE_WORK_BYTES)
    return reads, work


def imagej_otsu_first_max(counts: Any) -> int:
    """Return ImageJ/Fiji's Otsu threshold bin with first-maximum tie semantics."""
    histogram = np.asarray(counts, dtype="float64")
    if histogram.ndim != 1 or histogram.size == 0 or float(histogram.sum()) <= 0:
        return 0
    indices = np.arange(histogram.size, dtype="float64")
    total = float(histogram.sum())
    total_mean = float((indices * histogram).sum())
    background_weight = 0.0
    background_sum = 0.0
    best_variance = -1.0
    best_threshold = 0
    for threshold in range(histogram.size):
        background_weight += float(histogram[threshold])
        if background_weight <= 0:
            continue
        foreground_weight = total - background_weight
        if foreground_weight <= 0:
            break
        background_sum += threshold * float(histogram[threshold])
        background_mean = background_sum / background_weight
        foreground_mean = (total_mean - background_sum) / foreground_weight
        between = background_weight * foreground_weight * (background_mean - foreground_mean) ** 2
        # Strictly greater is intentional: ImageJ keeps the first maximum.
        if between > best_variance:
            best_variance = between
            best_threshold = threshold
    return best_threshold


def _histogram(samples: Any, dtype: Any, bins: int) -> tuple[Any, Any, float]:
    values = np.asarray(samples)
    source_dtype = np.dtype(dtype)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if bins == 256 and source_dtype.kind == "u" and source_dtype.itemsize == 1:
        counts = np.bincount(values.astype("uint8", copy=False), minlength=256)
        edges = np.arange(257, dtype="float64") - 0.5
        threshold = float(imagej_otsu_first_max(counts))
        return counts, edges, threshold
    if maximum <= minimum:
        edges = np.linspace(minimum - 0.5, maximum + 0.5, bins + 1)
        counts, edges = np.histogram(values, bins=edges)
        return counts, edges, minimum
    counts, edges = np.histogram(values.astype("float64", copy=False), bins=bins)
    threshold_index = imagej_otsu_first_max(counts)
    threshold = strict_above_threshold(edges, threshold_index, source_dtype)
    return counts, edges, threshold


def display_histogram(
    samples: list[tuple[int, Any]],
    *,
    dtype: Any,
    bins: int,
    t: int,
    algorithm: str,
) -> dict[str, Any]:
    """Build a bounded display histogram with common edges for all channels.

    This response is intentionally not threshold authority: it describes one
    representative display plane and carries no Otsu threshold or semantic
    recommendation. Common edges let the control plane combine selected
    channels without silently adding incompatible bins.
    """
    if not samples or isinstance(bins, bool) or int(bins) <= 0:
        raise ImageRequestError("display histogram selection is empty or invalid")
    finite_samples: list[tuple[int, Any]] = []
    minimum = math.inf
    maximum = -math.inf
    for channel, raw in samples:
        values = np.asarray(raw).reshape(-1)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ImageRequestError("display histogram channel contains no finite samples")
        minimum = min(minimum, float(finite.min()))
        maximum = max(maximum, float(finite.max()))
        finite_samples.append((int(channel), finite))
    edges = (
        np.linspace(minimum - 0.5, maximum + 0.5, int(bins) + 1)
        if maximum <= minimum
        else np.linspace(minimum, maximum, int(bins) + 1)
    )
    channels = []
    total_samples = 0
    for channel, values in finite_samples:
        counts = np.histogram(values.astype("float64", copy=False), bins=edges)[0]
        sample_count = int(values.size)
        total_samples += sample_count
        channels.append(
            {
                "index": channel,
                "counts": [int(value) for value in counts],
                "edges": [float(value) for value in edges],
                "min": float(values.min()),
                "max": float(values.max()),
                "sample_count": sample_count,
            }
        )
    return {
        "bins": int(bins),
        "dtype": str(np.dtype(dtype)),
        "channels": channels,
        "t": int(t),
        "scope": "display",
        "sample_count": total_samples,
        "sampling": {
            "algorithm": str(algorithm),
            "scope": "display",
            "strategy": "representative-plane",
            "sample_count": total_samples,
            "read_count": len(channels),
        },
    }


def strict_above_threshold(edges: Any, threshold_index: int, dtype: Any) -> float:
    """Map an Otsu bin to a raw ``sample > threshold`` comparison exactly.

    Integer samples above the selected bin begin at ``ceil(upper_edge)``.
    Float32 samples begin at the smallest representable value greater than or
    equal to that edge, so the comparison threshold is its predecessor.
    """
    source_dtype = np.dtype(dtype)
    upper_edge = float(edges[min(int(threshold_index) + 1, len(edges) - 1)])
    if source_dtype.kind in {"u", "i"}:
        limits: Any = np.iinfo(source_dtype)
        return float(min(limits.max, max(limits.min, math.ceil(upper_edge) - 1)))
    if source_dtype.kind == "f" and source_dtype.itemsize == 4:
        first_above = np.float32(upper_edge)
        if float(first_above) < upper_edge:
            first_above = np.nextafter(first_above, np.float32(math.inf), dtype=np.float32)
        return float(np.nextafter(first_above, np.float32(-math.inf), dtype=np.float32))
    raise ImageRequestError("source dtype cannot preserve exact mask membership")


def mask_membership_dtype(dtype: Any) -> str | None:
    """Return the exact client/server mask dtype, or None for lossy delivery."""
    source_dtype = np.dtype(dtype)
    return {
        ("u", 1): "uint8",
        ("u", 2): "uint16",
        ("i", 2): "int16",
    }.get((source_dtype.kind, source_dtype.itemsize))


def canonical_mask_threshold(value: float, dtype: Any) -> float:
    """Canonicalize once to the comparison domain shared by CPU and GLSL."""
    source_dtype = np.dtype(dtype)
    dtype_name = mask_membership_dtype(source_dtype)
    threshold = float(value)
    if not math.isfinite(threshold):
        raise ImageRequestError("source dtype cannot preserve exact mask membership")
    if source_dtype.kind == "f" and source_dtype.itemsize == 4:
        # Float32 masking is withheld for now because NaN/Inf membership cannot
        # be made identical across PNG slices, CPU extraction, and WebGL.
        # Preserve the caller's finite value here rather than silently rounding it.
        return threshold
    if dtype_name is None:
        raise ImageRequestError("source dtype cannot preserve exact mask membership")
    limits: Any = np.iinfo(source_dtype)
    return float(min(limits.max, max(int(limits.min) - 1, math.floor(threshold))))


def _probability_mask_suggestion(samples: Any, threshold: float) -> bool:
    """Conservative mask heuristic; never interprets integer values as labels."""
    values = np.asarray(samples, dtype="float64")
    minimum = float(values.min())
    maximum = float(values.max())
    span = maximum - minimum
    if not math.isfinite(span) or span <= 0:
        return False
    normalized_threshold = (threshold - minimum) / span
    low_fraction = float(np.mean(values <= minimum + span * 0.03))
    foreground_fraction = float(np.mean(values > threshold))
    high_extreme_fraction = float(np.mean(values >= minimum + span * 0.97))
    intermediate_fraction = float(
        np.mean((values > minimum + span * 0.05) & (values < minimum + span * 0.95))
    )
    occupied_codes = int(np.unique(values).size)
    # Extreme-heavy, sparse, and meaningfully bimodal. The high plateau plus
    # intermediate probability mass distinguish calibrated probability outputs
    # from sparse fluorescence and ordinary tomography with a dark background.
    return (
        occupied_codes > 2
        and low_fraction >= 0.60
        and 0.002 <= foreground_fraction <= 0.30
        and high_extreme_fraction >= 0.05
        and intermediate_fraction >= 0.005
        and 0.15 <= normalized_threshold <= 0.85
    )


def _volume_answer(
    *,
    dtype: Any,
    channel: int,
    t: int,
    counts: Any,
    edges: Any,
    minimum: float,
    maximum: float,
    threshold: float,
    z_samples: list[int],
    exact: bool,
    algorithm: str,
    reads: dict[str, int],
    basis: str,
    kind: str = "intensity",
    strength: str = "unknown",
) -> dict[str, Any]:
    """The histogram of one channel at one time, with the threshold that it suggests and what the
    values seem to mean."""
    sample_count = int(counts.sum())
    threshold_record = {
        "method": "otsu-256-v1",
        "value": float(threshold),
        "domain": "raw",
        "foreground": "above",
        "sample_scope": "volume" if exact else "stratified_z",
        "sample_count": sample_count,
        "z_samples": z_samples,
        "channel": channel,
        "t": t,
        "sampling_algorithm": algorithm,
    }
    return {
        "bins": len(counts),
        "dtype": str(np.dtype(dtype)),
        "channels": [
            {
                "index": channel,
                "counts": [int(value) for value in counts],
                "edges": [float(value) for value in edges],
                "min": minimum,
                "max": maximum,
            }
        ],
        "channel": channel,
        "t": t,
        "scope": "volume",
        "sample_count": sample_count,
        "sampling": {
            "algorithm": algorithm,
            "scope": "volume",
            "strategy": "exact" if exact else "stratified-z-spatial",
            "sample_count": sample_count,
            "z_samples": z_samples,
            **reads,
        },
        "threshold": threshold_record,
        "data_semantics": {
            "kind": kind,
            "basis": basis,
            "strength": strength,
            "supported_modes": ["intensity"] if kind == "intensity" else ["intensity", "mask"],
            "recommended_view": (
                "mask" if kind == "binary_mask" and strength == "exact" else "intensity"
            ),
            "threshold": threshold_record,
        },
    }


def profile_scalar_volume(source: Any, *, channel: int, t: int, bins: int) -> dict[str, Any]:
    """Profile one exact C/T selection under fixed decode and sample budgets."""
    reads, decode_work = plan_profile(source, channel=channel, t=t)
    values = np.concatenate([np.asarray(source.read(**read)).reshape(-1) for read in reads])
    returned_bytes = values.nbytes
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ImageRequestError("the volume contains no finite values")
    if values.size > MAX_PROFILE_SAMPLES:
        indices = np.linspace(0, values.size - 1, MAX_PROFILE_SAMPLES, dtype="int64")
        values = values[indices]
    z_samples = sorted({read["z"] for read in reads})
    exact = len(z_samples) == source.z and source.x * source.y * source.z <= MAX_PROFILE_SAMPLES
    counts, edges, threshold = _histogram(values, source.dtype, bins)
    kind, strength = "intensity", "unknown"
    if mask_membership_dtype(source.dtype) is not None:
        if np.unique(values).size == 2:
            kind, strength = "binary_mask", "exact" if exact else "suggested"
        elif _probability_mask_suggestion(values, threshold):
            kind, strength = "probability_mask", "suggested"
    return _volume_answer(
        dtype=source.dtype,
        channel=channel,
        t=t,
        counts=counts,
        edges=edges,
        minimum=float(values.min()),
        maximum=float(values.max()),
        threshold=threshold,
        z_samples=z_samples,
        exact=exact,
        algorithm=PROFILE_ALGORITHM,
        reads={
            "returned_bytes": returned_bytes,
            "read_count": len(reads),
            "max_reads": MAX_PROFILE_READS,
            "max_returned_bytes": MAX_PROFILE_DECODED_BYTES,
            "declared_max_decoded_chunk_bytes": source.max_decoded_chunk_bytes,
            "admitted_decode_work_bytes": decode_work,
            "max_decode_work_bytes": MAX_PROFILE_DECODE_WORK_BYTES,
        },
        basis="bounded_scalar_profile",
        kind=kind,
        strength=strength,
    )


def exact_volume_histogram(
    planes: Callable[[], Iterable[Any]], *, depth: int, channel: int, t: int, bins: int
) -> dict[str, Any]:
    """The histogram of every value of a stack. ``planes`` gives them in float32, one plane at a
    time, and is asked twice: for the range, and then for the counts."""
    minimum, maximum = math.inf, -math.inf
    for plane in planes():
        finite = plane[np.isfinite(plane)]
        if finite.size:
            minimum = min(minimum, float(finite.min()))
            maximum = max(maximum, float(finite.max()))
    if maximum < minimum:
        raise ImageRequestError("the volume contains no finite values")
    edges = (
        np.linspace(minimum, maximum, bins + 1)
        if maximum > minimum
        else np.linspace(minimum - 0.5, maximum + 0.5, bins + 1)
    )
    counts = np.zeros(bins, dtype="int64")
    for plane in planes():
        counts += np.histogram(plane[np.isfinite(plane)], bins=edges)[0]
    threshold = strict_above_threshold(edges, imagej_otsu_first_max(counts), "float32")
    return _volume_answer(
        dtype="float32",
        channel=channel,
        t=t,
        counts=counts,
        edges=edges,
        minimum=minimum,
        maximum=maximum,
        threshold=threshold,
        z_samples=list(range(depth)),
        exact=True,
        algorithm="native-exact-planes-v1",
        reads={"read_count": 2 * depth, "returned_bytes": 2 * 4 * int(counts.sum())},
        basis="exact_volume_histogram",
    )
