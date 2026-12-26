"""JSON-safe values, element types and attributes."""

from __future__ import annotations

import itertools
import math
from typing import Any

from ultra_deepagents.imaging.hdf5.limits import (
    MAX_ATTR_ARRAY,
    MAX_ATTRS,
    MAX_METADATA_ITEM_BYTES,
    MAX_METADATA_TOTAL_BYTES,
)


def _to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Coerce an h5py/numpy value into something ``json.dumps`` accepts.

    Handles numpy scalars/arrays, bytes (utf-8, replacement on error), non-finite
    floats (→ None, since JSON has no NaN/Inf), and nested lists/tuples. Bounded in
    depth so a pathological object attribute can't recurse forever.
    """
    import numpy as np

    if _depth > 6:
        return str(value)
    if value is None:
        return None
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, bytes):
            return item.decode("utf-8", "replace")
        return item
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _to_jsonable(value.item(), _depth=_depth + 1)
        return [_to_jsonable(v, _depth=_depth + 1) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v, _depth=_depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v, _depth=_depth + 1) for k, v in value.items()}
    return str(value)


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt_num(v: float) -> str:
    if abs(v) >= 1000 or (v != 0 and abs(v) < 0.01):
        return f"{v:.2e}"
    return f"{v:.3g}"


def _compound_row_to_dict(dt: Any, row: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, fname in enumerate(dt.names):
        try:
            out[str(fname)] = _to_jsonable(row[i])
        except Exception:  # noqa: BLE001
            out[str(fname)] = None
    return out


def _dtype_str(dt: Any) -> str:
    """A readable dtype string for a dataset (compound → ``compound[a,b,...]``)."""
    try:
        if dt.names:
            return "compound[" + ",".join(dt.names) + "]"
    except Exception:  # noqa: BLE001
        pass
    if getattr(dt, "kind", "") in ("S", "U"):
        return "string"
    if getattr(dt, "kind", "") == "O":
        return "string"
    return str(dt)


def _is_compound(dt: Any) -> bool:
    return bool(getattr(dt, "names", None))


def _is_string_dtype(dt: Any) -> bool:
    return getattr(dt, "kind", "") in ("S", "U", "O")


def _is_numeric_dtype(dt: Any) -> bool:
    return getattr(dt, "kind", "") in ("i", "u", "f", "b")


def _is_integer_dtype(dt: Any) -> bool:
    return getattr(dt, "kind", "") in ("i", "u", "b")


def _metadata_payload_bytes(value: Any, *, _depth: int = 0) -> int:
    """Conservative decoded-size estimate for already-bounded metadata values."""
    if _depth > 8:
        return MAX_METADATA_TOTAL_BYTES + 1
    if value is None or isinstance(value, (bool, int, float)):
        return 8
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8", "replace"))
    if isinstance(value, (list, tuple)):
        return sum(_metadata_payload_bytes(item, _depth=_depth + 1) for item in value)
    if isinstance(value, dict):
        return sum(
            len(str(key).encode("utf-8", "replace"))
            + _metadata_payload_bytes(item, _depth=_depth + 1)
            for key, item in value.items()
        )
    return len(str(value).encode("utf-8", "replace"))


def _iter_bounded_attrs(obj: Any):
    """Yield at most :data:`MAX_ATTRS` small attributes without eager key/value lists.

    Attribute array shape and fixed-width storage are checked through the attribute
    ID before reading. Variable-length attributes are accepted only as scalars and
    are rejected from the response if their decoded payload exceeds the per-item or
    cumulative byte budget.
    """
    import numpy as np

    total_bytes = 0
    try:
        keys = itertools.islice(obj.attrs.keys(), MAX_ATTRS)
        for key in keys:
            try:
                attr_id = obj.attrs.get_id(key)
                shape = tuple(int(value) for value in attr_id.shape)
                element_count = int(np.prod(shape)) if shape else 1
                dtype = attr_id.dtype
                if element_count > MAX_ATTR_ARRAY:
                    continue
                itemsize = int(getattr(dtype, "itemsize", 0) or 0)
                kind = getattr(dtype, "kind", "")
                if kind == "O" and element_count != 1:
                    continue
                if kind != "O" and (
                    itemsize <= 0
                    or itemsize > MAX_METADATA_ITEM_BYTES
                    or element_count * itemsize > MAX_METADATA_TOTAL_BYTES
                ):
                    continue
                raw = obj.attrs[key]
                value = _to_jsonable(raw)
                value_bytes = _metadata_payload_bytes(value)
                if (
                    value_bytes > MAX_METADATA_ITEM_BYTES
                    or total_bytes + value_bytes > MAX_METADATA_TOTAL_BYTES
                ):
                    continue
                total_bytes += value_bytes
                yield str(key), raw
            except Exception:  # noqa: BLE001 - one malformed attribute is isolated
                continue
    except Exception:  # noqa: BLE001 - a broken attribute block must not fail the walk
        return


def _read_attrs(obj: Any) -> dict[str, Any]:
    """A bounded, JSON-safe view of an h5py object's attributes."""
    out: dict[str, Any] = {}
    for key, raw in _iter_bounded_attrs(obj):
        try:
            out[key] = _to_jsonable(raw)
        except Exception:  # noqa: BLE001
            out[key] = None
    return out


def _units_hint(name: str, dataset: Any | None = None) -> str | None:
    """Return only bounded units declared in dataset metadata.

    Dataset names such as ``EulerAngles`` and ``EquivalentDiameters`` do not
    establish radians or micrometres; DREAM.3D pipelines can store either with
    other conventions. Unknown units stay unknown instead of becoming a
    scientifically false display label.
    """

    _ = name
    if dataset is None:
        return None
    try:
        for key, value in _iter_bounded_attrs(dataset):
            normalized = "".join(char for char in str(key).casefold() if char.isalnum())
            if normalized not in {"unit", "units", "unitname", "unitsname"}:
                continue
            value = _to_jsonable(value)
            while isinstance(value, list) and len(value) == 1:
                value = value[0]
            if not isinstance(value, str):
                continue
            text = value.strip()
            if (
                text
                and len(text) <= 128
                and all(ord(char) >= 32 and char != "\x7f" for char in text)
            ):
                return text
    except Exception:  # noqa: BLE001
        return None
    return None
