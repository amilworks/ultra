"""The grains of a DREAM.3D file: which cell belongs to which, and which can be shown on their own."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.hdf5.attrs import _iter_bounded_attrs
from ultra_deepagents.imaging.hdf5.dream3d_geometry import (
    _cell_dataset_matches_geometry,
    _dataset_local_geometry,
    _native_zyx_shape,
    _normalized_group_name,
)
from ultra_deepagents.imaging.hdf5.limits import (
    FEATURE_FILTER_MAX_IDS,
    FEATURE_FILTER_MAX_QUERY_BYTES,
    FEATURE_ID_MAX_TRACKED_IDENTITIES,
    FEATURE_ID_SCAN_CHUNK_VALUES,
    FEATURE_ID_UINT32_MAX,
)
from ultra_deepagents.imaging.hdf5.links import (
    _bounded_child_names,
    _direct_hard_child,
    _direct_hard_object_at_path,
    _hard_child,
    _hard_links_scoped_to_parent,
    _hard_object_at_path,
    _is_dataset,
    _is_group,
    _object_address,
)
from ultra_deepagents.imaging.hdf5.reading import _read
from ultra_deepagents.imaging.hdf5.volume import _classify_shallow, _interpret_volume


def _is_cell_data_group_path(path: str) -> bool:
    return _normalized_group_name(path) == "celldata"


def _is_orientation_array(name: str, dset: Any, shape: tuple[int, ...]) -> bool:
    """Require a typed multi-component Euler/quaternion array, not a group hint."""
    if not _is_dataset(dset) or len(shape) < 2:
        return False
    itemsize = int(getattr(dset.dtype, "itemsize", 0) or 0)
    if getattr(dset.dtype, "kind", "") not in {"i", "u", "f"} or not (0 < itemsize <= 8):
        return False
    normalized = "".join(char for char in str(name).casefold() if char.isalnum())
    components = int(shape[-1]) if shape else 0
    return ("euler" in normalized and components >= 3) or ("quat" in normalized and components >= 4)


def _feature_id_dataset(h5: Any, geometry: dict[str, Any] | None) -> Any | None:
    if not isinstance(geometry, dict):
        return None
    cell_data_path = geometry.get("cell_data_path")
    dimensions = geometry.get("dimensions")
    if not isinstance(cell_data_path, str) or not isinstance(dimensions, list):
        return None
    cell_group = _hard_object_at_path(h5, cell_data_path)
    if not _is_group(cell_group):
        return None
    candidates: list[tuple[int, Any]] = []
    for key in _bounded_child_names(cell_group):
        normalized = "".join(char for char in str(key).casefold() if char.isalnum())
        if normalized not in {"featureids", "grainids"}:
            continue
        dset = _hard_child(cell_group, key)
        if not _is_dataset(dset):
            continue
        try:
            shape = tuple(int(value) for value in dset.shape)
            itemsize = int(getattr(dset.dtype, "itemsize", 0) or 0)
            if (
                getattr(dset.dtype, "kind", "") in {"i", "u"}
                and 0 < itemsize <= 8
                and _cell_dataset_matches_geometry(shape, dimensions)
            ):
                candidates.append((0 if normalized == "featureids" else 1, dset))
        except Exception:
            continue
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _bounded_hyperslabs(shape: tuple[int, ...], max_values: int):
    """Yield selections whose element count never exceeds ``max_values``."""
    if not shape or any(dimension <= 0 for dimension in shape):
        return
    remaining = max(1, int(max_values))
    block_shape = [1] * len(shape)
    for index in range(len(shape) - 1, -1, -1):
        take = min(int(shape[index]), remaining)
        block_shape[index] = max(1, take)
        remaining = max(1, remaining // block_shape[index])
    starts = [range(0, shape[index], block_shape[index]) for index in range(len(shape))]
    for origin in itertools.product(*starts):
        yield tuple(
            slice(start, min(start + block_shape[index], shape[index]))
            for index, start in enumerate(origin)
        )


@dataclass(frozen=True)
class _FeatureIds:
    """The identities that the cells of a map use."""

    count: int  # different positive ones
    largest: int
    any_negative: bool

    def number(self, features: int) -> bool:
        """Whether they are exactly 1, 2, ... ``features``."""
        return not self.any_negative and self.count == self.largest == features


def _scan_feature_ids(dset: Any) -> _FeatureIds | None:
    """Read every cell of a FeatureIds array, in bounded hyperslabs.

    The number of different identities is itself capped. Crossing that cap gives None, which
    leaves the relationship unverified, rather than an answer from a sample.
    """
    positive = np.zeros(0, dtype=dset.dtype)
    any_negative = False
    for selection in _bounded_hyperslabs(dset.shape, FEATURE_ID_SCAN_CHUNK_VALUES):
        found = np.unique(_read(dset, selection))
        any_negative = any_negative or bool(found[0] < 0)
        positive = np.union1d(positive, found[found > 0])
        if positive.size > FEATURE_ID_MAX_TRACKED_IDENTITIES:
            return None
    return _FeatureIds(positive.size, int(positive.max(initial=0)), any_negative)


def _feature_group_declaration(
    h5: Any, group_path: str, geometry: dict[str, Any]
) -> dict[str, Any] | None:
    group = _hard_object_at_path(h5, group_path)
    if not _is_group(group):
        return None
    row_length_frequency: dict[int, int] = {}
    orientation = False
    for key in _bounded_child_names(group):
        dset = _hard_child(group, key)
        if not _is_dataset(dset):
            continue
        try:
            shape = tuple(int(value) for value in dset.shape)
            if len(shape) >= 1 and int(shape[0]) >= 1:
                row_count = int(shape[0])
                row_length_frequency[row_count] = row_length_frequency.get(row_count, 0) + 1
            orientation = orientation or _is_orientation_array(str(key), dset, shape)
        except Exception:
            continue
    if not row_length_frequency:
        return None
    stored_rows = max(
        row_length_frequency,
        key=lambda rows: (row_length_frequency[rows], -rows),
    )
    reserved_zero = _feature_group_has_reserved_zero(h5, group, geometry)
    return {
        "path": group_path,
        "declared_count": max(0, stored_rows - int(reserved_zero)),
        "modal_support": row_length_frequency[stored_rows],
        "reserved_zero": reserved_zero,
        "orientation": orientation,
    }


_RESERVED_ZERO_ATTRIBUTE_NAMES = {
    "haszerotuple",
    "reservedfeaturezero",
    "reservedtuplezero",
    "tuple0isreserved",
    "tuplezeroisreserved",
    "zerotupleisreserved",
}


def _attribute_bool(value: Any) -> bool | None:
    try:
        if hasattr(value, "tolist"):
            value = value.tolist()
        while isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"1", "true", "yes", "reserved"}:
                return True
            if normalized in {"0", "false", "no", "not reserved"}:
                return False
            return None
        if isinstance(value, (bool, int)):
            return bool(value)
    except Exception:
        return None
    return None


def _feature_group_has_reserved_zero(h5: Any, group: Any, geometry: dict[str, Any]) -> bool:
    """Require file/schema evidence before dropping per-feature tuple zero.

    An explicit group attribute is authoritative. Otherwise, a typed
    ``FeatureIds``/``GrainIds`` cell array in the selected DREAM.3D container
    establishes the schema relationship in which cell label zero refers to the
    reserved feature tuple. A group name alone is not sufficient evidence.
    """

    try:
        for key, value in _iter_bounded_attrs(group):
            normalized = "".join(char for char in str(key).casefold() if char.isalnum())
            if normalized in _RESERVED_ZERO_ATTRIBUTE_NAMES:
                declared = _attribute_bool(value)
                if declared is not None:
                    return declared
    except Exception:
        pass
    container, dimensions = geometry["path"].rpartition("/")[0], geometry["dimensions"]
    for cell_name in ("CellData", "Cell Data", "Cell_Data"):
        cell_group = _hard_object_at_path(h5, f"{container}/{cell_name}")
        if not _is_group(cell_group):
            continue
        for child_key in _bounded_child_names(cell_group):
            normalized = "".join(char for char in str(child_key).casefold() if char.isalnum())
            if normalized not in {"featureids", "grainids"}:
                continue
            try:
                dataset = _hard_child(cell_group, child_key)
                if dataset is None:
                    continue
                shape = tuple(int(value) for value in dataset.shape)
                if (
                    _is_dataset(dataset)
                    and getattr(dataset.dtype, "kind", "") in {"i", "u"}
                    and 0 < int(getattr(dataset.dtype, "itemsize", 0) or 0) <= 8
                    and isinstance(dimensions, list)
                    and _cell_dataset_matches_geometry(shape, dimensions)
                ):
                    return True
            except Exception:
                continue
    return False


def _semantic_role(name: str, kind: str) -> str:
    low = name.strip().lower()
    if "ipf" in low or ("colors" in low and "ipf" in low):
        return "ipf_colors"
    if "ipfcolor" in low:
        return "ipf_colors"
    if "featureids" in low or "grainids" in low:
        return "feature_ids"
    if "confidence" in low:
        return "confidence_index"
    if "imagequality" in low or "image_quality" in low:
        return "image_quality"
    if "euler" in low:
        return "euler_angles"
    if "phase" in low:
        return "phases"
    if "quat" in low:
        return "quaternions"
    if kind == "label_volume":
        return "labels"
    if kind == "rgb_volume":
        return "color_map"
    if kind == "vector_volume":
        return "vector_field"
    return "scalar_field"


def _feature_filter_ids(raw: str | None) -> tuple[int, ...] | None:
    """Parse the public comma-list contract into sorted, unique positive uint32 IDs."""
    if raw is None:
        return None
    text = str(raw)
    if (
        not text
        or len(text.encode("utf-8")) > FEATURE_FILTER_MAX_QUERY_BYTES
        or re.fullmatch(r"[0-9]+(?:,[0-9]+)*", text) is None
    ):
        raise ImageRequestError(
            "unsupported: feature_ids must be a comma-separated list of positive uint32 values"
        )
    values: set[int] = set()
    for token in text.split(","):
        value = int(token, 10)
        if value <= 0 or value > FEATURE_ID_UINT32_MAX:
            raise ImageRequestError(
                "unsupported: feature_ids must contain only positive uint32 values"
            )
        values.add(value)
    if len(values) > FEATURE_FILTER_MAX_IDS:
        raise ImageRequestError(
            f"unsupported: feature_ids supports at most {FEATURE_FILTER_MAX_IDS} unique values"
        )
    return tuple(sorted(values))


def _resolve_feature_registration(
    h5: Any,
    dataset_path: str,
    *,
    target: Any | None = None,
    target_kind: str | None = None,
) -> dict[str, Any]:
    """Resolve an exact DREAM.3D CellData target↔FeatureIds registration.

    This deliberately accepts only direct hard-linked siblings under the selected,
    complete image geometry.  Names or matching dimensions alone are insufficient:
    filtering the wrong array would look convincing while corrupting the science.
    """
    normalized_path = "/" + str(dataset_path or "").strip().strip("/")
    cell_data_path, _, target_name = normalized_path.rpartition("/")
    cell_data_path = cell_data_path or "/"
    if not target_name or not _is_cell_data_group_path(cell_data_path):
        raise ImageRequestError(
            "unsupported: feature filtering requires a selected DREAM.3D CellData map"
        )
    geometry = _dataset_local_geometry(h5, normalized_path, target=target)
    if geometry is None:
        raise ImageRequestError(
            "unsupported: feature filtering requires exact direct hard-linked ownership"
        )
    cell_group = _direct_hard_object_at_path(h5, cell_data_path)
    if not _is_group(cell_group):
        raise ImageRequestError("unsupported: DREAM.3D CellData must be direct hard linked")
    dimensions = geometry["dimensions"]
    try:
        xyz = tuple(int(value) for value in dimensions[:3])
        if any(float(dimensions[index]) != xyz[index] or xyz[index] <= 0 for index in range(3)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ImageRequestError("unsupported: invalid DREAM.3D geometry dimensions") from exc
    expected_zyx = (xyz[2], xyz[1], xyz[0])

    direct_target = _direct_hard_child(cell_group, target_name)
    if not _is_dataset(direct_target):
        raise ImageRequestError("unsupported: selected CellData map must be direct hard linked")
    if target is not None and _object_address(direct_target) != _object_address(target):
        raise ImageRequestError("unsupported: selected CellData identity is ambiguous")
    target = direct_target

    target_shape = _native_zyx_shape(target)
    if target_shape != expected_zyx:
        raise ImageRequestError(
            "unsupported: selected CellData map does not match native geometry ZYX"
        )
    target_volume = _interpret_volume(tuple(int(v) for v in target.shape), exact_zyx=expected_zyx)
    if target_volume is None or target_volume.get("layout") not in {"zyx", "zyxc"}:
        raise ImageRequestError("unsupported: selected CellData map has no exact ZYX volume layout")
    target_kind = (
        target_kind or _classify_shallow(target_name, target.dtype, tuple(target.shape)) or ""
    )
    target_role = _semantic_role(target_name, target_kind)
    dtype_kind = getattr(target.dtype, "kind", "")
    components = int(target_volume.get("comp", 0))
    role_is_exact = (
        (target_role == "feature_ids" and dtype_kind in {"i", "u"} and components == 1)
        or (target_role == "euler_angles" and dtype_kind == "f" and components == 3)
        or (target_role == "ipf_colors" and dtype_kind in {"i", "u"} and components in {3, 4})
    )
    if not role_is_exact:
        raise ImageRequestError(
            "unsupported: selected CellData map is not FeatureIds, Euler angles, or IPF colors"
        )

    feature_ids_present = "FeatureIds" in cell_group
    grain_ids_present = "GrainIds" in cell_group
    feature_ids = _direct_hard_child(cell_group, "FeatureIds") if feature_ids_present else None
    grain_ids = _direct_hard_child(cell_group, "GrainIds") if grain_ids_present else None
    if feature_ids_present and not _is_dataset(feature_ids):
        raise ImageRequestError("unsupported: FeatureIds must be a direct hard-linked dataset")
    if (
        feature_ids_present
        and grain_ids_present
        and (
            not _is_dataset(grain_ids) or _object_address(feature_ids) != _object_address(grain_ids)
        )
    ):
        raise ImageRequestError("unsupported: FeatureIds and GrainIds identities are ambiguous")
    identity_name = "FeatureIds" if feature_ids_present else "GrainIds"
    identity = feature_ids if feature_ids_present else grain_ids
    if not _is_dataset(identity):
        raise ImageRequestError("unsupported: no direct hard-linked FeatureIds identity volume")
    if not _hard_links_scoped_to_parent(identity, cell_group):
        raise ImageRequestError("unsupported: FeatureIds hard-linked ownership is ambiguous")
    identity_shape = tuple(int(value) for value in identity.shape)
    identity_zyx = _native_zyx_shape(identity)
    identity_volume = _interpret_volume(identity_shape, exact_zyx=expected_zyx)
    if (
        getattr(identity.dtype, "kind", "") not in {"i", "u"}
        or identity_zyx != expected_zyx
        or identity_volume is None
        or identity_volume.get("layout") not in {"zyx", "zyxc"}
        or int(identity_volume.get("comp", 0)) != 1
    ):
        raise ImageRequestError(
            "unsupported: FeatureIds must be a co-registered integer ZYX volume"
        )
    stride = (target_volume["sz"], target_volume["sy"], target_volume["sx"])
    if stride != (identity_volume["sz"], identity_volume["sy"], identity_volume["sx"]):
        raise ImageRequestError("unsupported: target and FeatureIds preview grids do not match")

    source_path = f"{cell_data_path.rstrip('/')}/{identity_name}"
    return {
        "target": target,
        "target_volume": target_volume,
        "target_role": target_role,
        "identity": identity,
        "identity_volume": identity_volume,
        "source_dataset_path": source_path,
        "native_shape": expected_zyx,
        "preview_shape": (
            int(target_volume["pz"]),
            int(target_volume["py"]),
            int(target_volume["px"]),
        ),
        "preview_stride": stride,
    }


def _feature_filter_metadata(registration: dict[str, Any]) -> dict[str, Any]:
    native = registration["native_shape"]
    preview = registration["preview_shape"]
    stride = registration["preview_stride"]
    source = registration["source_dataset_path"]
    return {
        "supported": True,
        "source_dataset_path": source,
        "max_ids": FEATURE_FILTER_MAX_IDS,
        "background_id": 0,
        "provenance": "co_registered_raw_integer_feature_ids",
        "registration_key": (
            f"{source}|{native[0]}x{native[1]}x{native[2]}|{stride[0]}x{stride[1]}x{stride[2]}"
        ),
        "target_role": registration["target_role"],
        "native_shape": list(native),
        "preview_shape": list(preview),
        "preview_stride": {"z": stride[0], "y": stride[1], "x": stride[2]},
    }
