"""The coordinate transformations of OME-NGFF: from array indices to physical positions."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np

from ultra_deepagents.ngff.chunks import _check_chunk_size, _read_array
from ultra_deepagents.ngff.metadata import NgffError, _validated_dataset_path


def _transform_vector(
    transform: dict[str, Any],
    *,
    kind: str,
    ndim: int,
    group: Any,
    context: str,
) -> tuple[float, ...]:
    """Read one inline or path-backed scale/translation vector, bounded to ``ndim``."""

    has_inline = kind in transform
    has_path = "path" in transform
    other_kind = "translation" if kind == "scale" else "scale"
    if other_kind in transform:
        raise NgffError(f"{context} contains a conflicting {other_kind!r} parameter")
    if has_inline == has_path:
        raise NgffError(f"{context} must contain exactly one of {kind!r} or 'path'")
    if has_inline:
        raw_vector = transform[kind]
        if not isinstance(raw_vector, list):
            raise NgffError(f"{context}.{kind} must be a JSON array")
    else:
        parameter_path = _validated_dataset_path(transform.get("path"), context=context)
        try:
            parameter_array = group[parameter_path]
        except Exception as exc:
            raise NgffError(
                f"{context}.path does not resolve to a transformation parameter array"
            ) from exc
        shape = tuple(int(size) for size in getattr(parameter_array, "shape", ()))
        if shape != (ndim,):
            raise NgffError(f"{context}.path array shape {shape!r} must be ({ndim},)")
        try:
            _check_chunk_size(parameter_array, name=f"{context}.path")
            raw_vector = _read_array(parameter_array, (slice(None),))[0].tolist()
        except Exception as exc:
            raise NgffError(f"could not read {context}.path parameter array") from exc

    if len(raw_vector) != ndim:
        raise NgffError(
            f"{context} vector length {len(raw_vector)} does not match dimensionality {ndim}"
        )
    values: list[float] = []
    for index, raw_value in enumerate(raw_vector):
        if isinstance(raw_value, (bool, np.bool_)) or not isinstance(raw_value, Real):
            raise NgffError(f"{context}[{index}] must be a finite JSON number")
        value = float(raw_value)
        if not math.isfinite(value):
            raise NgffError(f"{context}[{index}] must be finite")
        if kind == "scale" and value <= 0.0:
            raise NgffError(f"{context}[{index}] scale must be positive")
        values.append(value)
    return tuple(values)


def _validated_transform_sequence(
    raw: Any, *, ndim: int, group: Any, context: str
) -> list[tuple[str, tuple[float, ...]]]:
    """Validate the v0.4/v0.5 multiscale transform subset.

    Both specification versions require exactly one scale and permit one
    translation after it in dataset and multiscale transformation lists.
    """

    if not isinstance(raw, list):
        raise NgffError(f"{context} must be a list")
    if len(raw) not in (1, 2):
        raise NgffError(
            f"{context} must contain exactly one scale and optionally one following translation"
        )
    kinds: list[str] = []
    for index, transform in enumerate(raw):
        if not isinstance(transform, dict):
            raise NgffError(f"{context}[{index}] must be an object")
        kind = transform.get("type")
        if kind not in ("scale", "translation"):
            raise NgffError(
                f"unsupported {context}[{index}] transformation type {kind!r}; "
                "only scale and translation are supported"
            )
        kinds.append(kind)
    if kinds.count("scale") != 1:
        raise NgffError(f"{context} must contain exactly one scale transformation")
    if kinds.count("translation") > 1:
        raise NgffError(f"{context} may contain at most one translation transformation")
    if kinds not in (["scale"], ["scale", "translation"]):
        raise NgffError(f"{context} must apply scale first and optional translation second")
    return [
        (
            kind,
            _transform_vector(
                raw[index],
                kind=kind,
                ndim=ndim,
                group=group,
                context=f"{context}[{index}]",
            ),
        )
        for index, kind in enumerate(kinds)
    ]


def _compose_transform_sequences(
    ndim: int, *sequences: list[tuple[str, tuple[float, ...]]]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compose diagonal affine transforms in their declared application order."""

    scale = np.ones(ndim, dtype=np.float64)
    translation = np.zeros(ndim, dtype=np.float64)
    for sequence in sequences:
        for kind, vector in sequence:
            values = np.asarray(vector, dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                if kind == "scale":
                    scale *= values
                    translation *= values
                else:
                    translation += values
            if not np.all(np.isfinite(scale)) or not np.all(np.isfinite(translation)):
                raise NgffError("composed OME-NGFF coordinate transformation is non-finite")
    return tuple(float(value) for value in scale), tuple(float(value) for value in translation)
