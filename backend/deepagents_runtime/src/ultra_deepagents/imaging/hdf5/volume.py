"""What a dataset shows (volume, labels, colours, series, table), and its bounded preview grid."""

from __future__ import annotations

import math
import operator
import os
from typing import Any

from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.hdf5.attrs import (
    _is_compound,
    _is_integer_dtype,
    _is_numeric_dtype,
    _is_string_dtype,
)
from ultra_deepagents.imaging.hdf5.limits import (
    ATLAS_CELL_CAP,
    LABEL_MAX_UNIQUE,
    PREVIEW_MAX_PLANE,
    PREVIEW_MAX_VOXELS,
    WINDOW_SAMPLE_VALUES,
)
from ultra_deepagents.imaging.hdf5.reading import _fits, _read, _shape

# Volume preview kinds the frontend renders through the slice/atlas/volume surface.
_VOLUME_KINDS = frozenset({"scalar_volume", "label_volume", "rgb_volume", "vector_volume"})
# Dataset/group name hints that a categorical (label) integer volume.
_LABEL_NAME_HINTS = (
    "featureids",
    "grainids",
    "cellids",
    "phases",
    "phaseid",
    "labels",
    "mask",
    "segmentation",
    "ids",
    "regionids",
    "parentids",
)


def _classify_shallow(name: str, dt: Any, shape: tuple[int, ...]) -> str | None:
    """Preview-kind guess WITHOUT reading data (used for tree nodes + as the
    starting point for :func:`dataset_summary`). Label-vs-scalar and rgb-vs-vector
    are refined by sampling in the summary; here we use dtype/shape/name only."""
    if _is_compound(dt):
        return "table"
    rank = len(shape)
    if _is_string_dtype(dt):
        return "table" if rank == 1 else None
    if not _is_numeric_dtype(dt):
        return None
    if rank == 0:
        return None
    if rank == 1:
        return "series"

    def _scalar_or_label() -> str:
        # Name-hinted categorical volumes (FeatureIds/GrainIds/Phases/mask/...) render as
        # a label palette. dataset_summary additionally promotes an *unnamed* integer
        # volume with few distinct values via sampling (LABEL_MAX_UNIQUE).
        if _is_integer_dtype(dt) and any(h in name.strip().lower() for h in _LABEL_NAME_HINTS):
            return "label_volume"
        return "scalar_volume"

    if rank == 2:
        return _scalar_or_label()
    if rank == 3:
        last = shape[-1]
        if last in (3, 4) and shape[0] > last and shape[1] > last:
            # A 2D multi-component image (H, W, C).
            if _is_integer_dtype(dt):
                return "rgb_volume"
            return "vector_volume"
        return _scalar_or_label()
    if rank == 4:
        c = shape[-1]
        if c == 1:
            return _scalar_or_label()
        if c in (3, 4) and _is_integer_dtype(dt):
            return "rgb_volume"
        return "vector_volume"
    return None


def _interpret_volume(
    shape: tuple[int, ...],
    dt: Any,
    *,
    exact_zyx: tuple[int, int, int] | None = None,
) -> dict[str, Any] | None:
    """Map a numeric dataset shape onto a (Z, Y, X, C) preview volume + strides.

    Returns ``None`` for shapes that are not a renderable volume (rank 0/1, rank≥5
    without a component interpretation). ``layout`` records how to index the native
    dataset; ``s?`` are per-axis strides that fold the native grid into a preview
    grid (``p?``) bounded by :data:`PREVIEW_MAX_PLANE` / :data:`PREVIEW_MAX_VOXELS`.
    """
    rank = len(shape)
    if rank == 3 and exact_zyx is not None and shape == exact_zyx:
        z, y, x, comp, layout = int(shape[0]), int(shape[1]), int(shape[2]), 1, "zyx"
    elif rank == 4 and exact_zyx is not None and shape[:3] == exact_zyx:
        z, y, x, comp, layout = int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]), "zyxc"
    elif rank == 2:
        z, y, x, comp, layout = 1, int(shape[0]), int(shape[1]), 1, "hw"
    elif rank == 3:
        last = shape[-1]
        if last in (3, 4) and shape[0] > last and shape[1] > last:
            z, y, x, comp, layout = 1, int(shape[0]), int(shape[1]), int(last), "hwc"
        else:
            z, y, x, comp, layout = int(shape[0]), int(shape[1]), int(shape[2]), 1, "zyx"
    elif rank == 4:
        z, y, x, comp, layout = int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]), "zyxc"
    else:
        return None
    if min(z, y, x) <= 0:
        return None
    base_z_stride = max(1, math.ceil(z / ATLAS_CELL_CAP))
    base_plane_stride = max(1, math.ceil(max(y, x) / PREVIEW_MAX_PLANE))

    def _pdim(n: int, s: int) -> int:
        return (n + s - 1) // s

    def _preview_count(factor: int) -> int:
        return (
            _pdim(z, base_z_stride * factor)
            * _pdim(y, base_plane_stride * factor)
            * _pdim(x, base_plane_stride * factor)
        )

    # Algebraic/binary stride selection is O(log(shape)), including adversarial
    # sparse shapes whose dimensions are far larger than realistic allocations.
    factor = 1
    if _preview_count(factor) > PREVIEW_MAX_VOXELS:
        estimate = max(2, math.ceil((_preview_count(1) / PREVIEW_MAX_VOXELS) ** (1 / 3)))
        upper = estimate
        while _preview_count(upper) > PREVIEW_MAX_VOXELS:
            upper *= 2
        lower = 1
        while lower + 1 < upper:
            middle = (lower + upper) // 2
            if _preview_count(middle) <= PREVIEW_MAX_VOXELS:
                upper = middle
            else:
                lower = middle
        factor = upper
    sz = base_z_stride * factor
    sy = base_plane_stride * factor
    sx = base_plane_stride * factor
    return {
        "layout": layout,
        "z": z,
        "y": y,
        "x": x,
        "comp": comp,
        "sz": sz,
        "sy": sy,
        "sx": sx,
        "pz": _pdim(z, sz),
        "py": _pdim(y, sy),
        "px": _pdim(x, sx),
    }


def _refine_preview_kind(
    shallow: str | None, dt: Any, vol: dict[str, Any] | None, name: str, integer_unique: int | None
) -> str:
    """Finalize the volume preview kind using the sampled unique count (for
    label detection) and the shallow guess. Non-volume kinds pass through."""
    if shallow not in _VOLUME_KINDS or vol is None:
        return shallow or ""
    comp = vol["comp"]
    layout = vol["layout"]
    if layout in ("hwc", "zyxc") and comp >= 2:
        if comp in (3, 4) and _is_integer_dtype(dt):
            return "rgb_volume"
        return "vector_volume"
    # Single-component numeric volume: label vs scalar.
    if _is_integer_dtype(dt):
        low = name.strip().lower()
        name_is_label = any(h in low for h in _LABEL_NAME_HINTS)
        few_unique = integer_unique is not None and integer_unique <= LABEL_MAX_UNIQUE
        if name_is_label or few_unique:
            return "label_volume"
    return "scalar_volume"


def _component_labels(name: str, count: int) -> list[str]:
    low = name.strip().lower()
    if "euler" in low and count == 3:
        return ["phi1", "Phi", "phi2"]
    if "quat" in low and count == 4:
        return ["q0", "q1", "q2", "q3"]
    return [f"component_{i}" for i in range(count)]


def _atlas_component_index(value: Any, vol: dict[str, Any], kind: str) -> int:
    """Validate the scalar component represented by an atlas.

    Vector atlases expose one selected component. RGB/IPF atlases are already a
    complete color value and every other atlas kind is scalar, so a non-zero
    component for those kinds would claim to change data while doing nothing.
    """
    if isinstance(value, bool):
        raise ImageRequestError("unsupported: atlas component must be an integer")
    try:
        component = operator.index(value)
    except TypeError as exc:
        raise ImageRequestError("unsupported: atlas component must be an integer") from exc
    component_count = int(vol["comp"])
    if component < 0 or component >= component_count:
        raise ImageRequestError(
            f"unsupported: atlas component {component} is out of range for C={component_count}"
        )
    if kind != "vector_volume" and component != 0:
        raise ImageRequestError(f"unsupported: atlas component selection does not apply to {kind}")
    return int(component)


def _atlas_scheme(px: int, py: int, pz: int, *, cell_cap: int = ATLAS_CELL_CAP) -> dict[str, Any]:
    w, h, d = max(1, int(px)), max(1, int(py)), max(1, int(pz))
    downsample = max(1, math.ceil(max(w, h) / max(1, cell_cap)))
    cell_w = max(1, round(w / downsample))
    cell_h = max(1, round(h / downsample))
    columns = max(1, math.ceil(math.sqrt(d)))
    rows = max(1, math.ceil(d / columns))
    return {
        "slice_count": d,
        "columns": columns,
        "rows": rows,
        "slice_width": cell_w,
        "slice_height": cell_h,
        "atlas_width": cell_w * columns,
        "atlas_height": cell_h * rows,
        "downsample": downsample,
        "format": "png",
    }


def _select(vol: dict[str, Any], *, z: Any, y: Any, x: Any, comp: Any) -> tuple[Any, ...]:
    """The index of a volume's voxels in its dataset, whose layout can lack Z or components."""
    layouts = {"hw": (y, x), "hwc": (y, x, comp), "zyx": (z, y, x), "zyxc": (z, y, x, comp)}
    return layouts[vol["layout"]]


def _preview_steps(vol: dict[str, Any]) -> dict[str, slice]:
    """The strides from the native grid of a volume to its preview grid."""
    return {axis: slice(None, None, vol[f"s{axis}"]) for axis in "zyx"}


def _read_preview_plane(
    dset: Any, vol: dict[str, Any], axis: str, index: int, comp: int, *, rgb: bool
):
    """Extract one preview plane (matching the summary's ``preview_planes`` dims).

    ``index`` is a *preview-grid* index; it maps to the native index ``index*stride``.
    Reads a single native plane/slab, strided in the in-plane axes, so cost is bounded
    to one plane regardless of dataset depth.
    """
    import numpy as np

    parts: dict[str, Any] = _preview_steps(vol)
    if vol["layout"].startswith("z"):  # the others are one plane
        parts[axis] = max(0, min(int(index), vol[f"p{axis}"] - 1)) * vol[f"s{axis}"]
    comp_part = slice(0, 3) if rgb else max(0, min(comp, vol["comp"] - 1))
    selection = _select(vol, **parts, comp=comp_part)
    # HDF5 is slow at picking single values, so a plane that fits is read whole and thinned here.
    whole = tuple(slice(part.stop) if isinstance(part, slice) else part for part in selection)
    if _fits(dset, whole):
        thin = tuple(slice(None, None, part.step) for part in selection if isinstance(part, slice))
        return np.ascontiguousarray(_read(dset, whole)[thin])
    return np.ascontiguousarray(_read(dset, selection))


def _read_preview_volume(dset: Any, vol: dict[str, Any], comp: int):
    """The full strided preview volume as float32 (Z', Y', X'). Bounded by
    :data:`PREVIEW_MAX_VOXELS`. Used by the scalar-volume endpoint."""
    import numpy as np

    if isinstance(comp, bool):
        raise ImageRequestError("scalar volume channel must be an integer")
    try:
        comp = operator.index(comp)
    except TypeError as exc:
        raise ImageRequestError("scalar volume channel must be an integer") from exc
    if comp < 0 or comp >= int(vol["comp"]):
        raise ImageRequestError(
            f"scalar volume channel {comp} is out of range for C={int(vol['comp'])}"
        )
    arr = _read(dset, _select(vol, **_preview_steps(vol), comp=comp))
    return np.ascontiguousarray(arr.reshape(vol["pz"], vol["py"], vol["px"]), dtype="float32")


def _strided_sample(dset: Any, vol: dict[str, Any] | None, comp: int, max_values: int):
    """A bounded 1-D float32 sample of a numeric dataset's values (component-selected
    for vector layouts), at one stride along every axis."""
    import numpy as np

    shape = _shape(dset)
    if vol is None:  # a series, or more axes than a volume has
        total, axes = math.prod(shape), sum(size > 1 for size in shape)
    else:
        total, axes = vol["z"] * vol["y"] * vol["x"], 3
    stride = math.ceil((total / max_values) ** (1.0 / axes)) if total > max_values else 1
    while True:
        step = slice(None, None, stride)
        selection = (
            (step,) * len(shape) if vol is None else _select(vol, z=step, y=step, x=step, comp=comp)
        )
        if _fits(dset, selection) or stride > max(shape):
            break
        stride *= 2
    try:
        return np.asarray(_read(dset, selection)).ravel().astype("float32", copy=False)
    except Exception:  # noqa: BLE001
        return np.zeros(0, dtype="float32")


def _sample_statistics(values, dt: Any) -> dict[str, Any]:
    """min/max/mean + (for integers) unique count over a bounded value sample."""
    import numpy as np

    values = values[np.isfinite(values)] if values.size else values
    n = int(values.size)
    stats: dict[str, Any] = {
        "sample_count": n,
        "min": None,
        "max": None,
        "mean": None,
        "unique_values": None,
    }
    if n == 0:
        return stats
    stats["min"] = float(values.min())
    stats["max"] = float(values.max())
    stats["mean"] = float(values.mean())
    if _is_integer_dtype(dt):
        uniq = np.unique(values)
        stats["unique_values"] = int(uniq.size)
    return stats


def _robust_window(values) -> tuple[float, float]:
    """A [p1, p99] display window; guarantees hi > lo so mapping never divides by 0."""
    import numpy as np

    values = values[np.isfinite(values)] if getattr(values, "size", 0) else values
    if getattr(values, "size", 0) == 0:
        return (0.0, 1.0)
    lo, hi = (float(v) for v in np.percentile(values, (1.0, 99.0)))
    if not hi > lo:
        hi = lo + 1.0
    return (lo, hi)


# Per-worker cache of the global display window, keyed on (path, mtime, dataset, comp),
# so a z-scrub of one dataset shares a single mapping without re-sampling every slice.
_WINDOW_CACHE: dict[tuple, tuple[float, float]] = {}


def _global_window(
    path: str, dset: Any, dataset_path: str, vol: dict[str, Any] | None, comp: int
) -> tuple[float, float]:
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = 0
    key = (path, mtime, dataset_path, comp)
    cached = _WINDOW_CACHE.get(key)
    if cached is not None:
        return cached
    win = _robust_window(_strided_sample(dset, vol, comp, WINDOW_SAMPLE_VALUES))
    if len(_WINDOW_CACHE) > 512:
        _WINDOW_CACHE.clear()
    _WINDOW_CACHE[key] = win
    return win
