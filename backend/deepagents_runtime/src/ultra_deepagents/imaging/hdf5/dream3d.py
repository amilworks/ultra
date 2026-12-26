"""DREAM.3D: geometry, phases, feature identities and the materials dashboard."""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

from ultra_deepagents.imaging.errors import DatasetNotFoundError, ImageRequestError
from ultra_deepagents.imaging.hdf5.attrs import (
    _fmt_num,
    _is_compound,
    _is_numeric_dtype,
    _is_string_dtype,
    _iter_bounded_attrs,
    _num,
    _to_jsonable,
    _units_hint,
)
from ultra_deepagents.imaging.hdf5.limits import (
    FEATURE_FILTER_MAX_IDS,
    FEATURE_FILTER_MAX_QUERY_BYTES,
    FEATURE_ID_MAX_TRACKED_IDENTITIES,
    FEATURE_ID_SCAN_CHUNK_VALUES,
    FEATURE_ID_UINT32_MAX,
    MATERIAL_ORIENTATION_MAX_ROWS,
    MATERIAL_PHASE_MAX_ITEM_BYTES,
    MATERIAL_PHASE_MAX_NAMES,
    MATERIAL_PHASE_MAX_TOTAL_BYTES,
    MAX_ATTR_ARRAY,
    MAX_ATTRS,
    MAX_TREE_NODES,
    TABLE_CHART_MAX_ROWS,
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
    _open,
    _safe_close,
    _visit_hard_objects,
)
from ultra_deepagents.imaging.hdf5.reading import _read
from ultra_deepagents.imaging.hdf5.volume import _VOLUME_KINDS, _classify_shallow, _interpret_volume

_PHASE_NAMES_PROVENANCE = (
    "Read from stored DREAM.3D PhaseName/MaterialName metadata; "
    "no phase-identification algorithm was run."
)
_FEATURE_GROUP_NAMES = frozenset(
    {
        "cellfeaturedata",
        "featuredata",
        "grainfeaturedata",
        "graindata",
        "cellgraindata",
    }
)
_ENSEMBLE_GROUP_NAMES = frozenset(
    {
        "cellensembledata",
        "ensembledata",
        "phaseensembledata",
    }
)


def _bounded_geometry_vector(dset: Any) -> list[Any] | None:
    """Read one tiny geometry vector without trusting its dataset name alone.

    DREAM.3D geometry vectors normally contain three values.  A malformed file can
    attach that name to an arbitrarily large dataset, so reject rather than eagerly
    materialize anything beyond the existing attribute-array bound.
    """
    import numpy as np

    if dset is None or not _is_dataset(dset):
        return None
    try:
        dtype = dset.dtype
        itemsize = int(getattr(dtype, "itemsize", 0) or 0)
        if getattr(dtype, "kind", "") not in {"i", "u", "f"} or not (0 < itemsize <= 8):
            return None
        shape = tuple(int(value) for value in dset.shape)
        size = int(np.prod(shape)) if shape else 1
        if size < 3 or size > MAX_ATTR_ARRAY:
            return None
        values = np.asarray(_read(dset)).ravel()
        return [_to_jsonable(value) for value in values[:3]]
    except Exception:  # noqa: BLE001
        return None


def _valid_geometry_vector(values: Any, *, positive: bool) -> bool:
    if not isinstance(values, list) or len(values) < 3:
        return False
    try:
        numbers = [float(value) for value in values[:3]]
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(value) and (not positive or value > 0) for value in numbers)


def _normalized_group_name(path: str) -> str:
    """Normalize only the final group segment for DREAM.3D naming variants."""
    segment = str(path).rstrip("/").rsplit("/", 1)[-1]
    return "".join(char for char in segment.casefold() if char.isalnum())


def _is_feature_group_path(path: str) -> bool:
    return _normalized_group_name(path) in _FEATURE_GROUP_NAMES


def _is_cell_data_group_path(path: str) -> bool:
    return _normalized_group_name(path) == "celldata"


def _is_ensemble_group_path(path: str) -> bool:
    return _normalized_group_name(path) in _ENSEMBLE_GROUP_NAMES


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


def _read_bounded_phase_names(
    dset: Any,
    *,
    max_names: int,
    max_bytes: int,
) -> tuple[list[str], int, int]:
    """Read stored string labels one scalar at a time within count/byte caps."""
    import h5py
    import numpy as np

    if not _is_dataset(dset) or max_names <= 0 or max_bytes <= 0:
        return [], 0, 0
    try:
        dtype = dset.dtype
        string_info = h5py.check_string_dtype(dtype)
        if string_info is None and getattr(dtype, "kind", "") not in {"S", "U"}:
            return [], 0, 0
        itemsize = int(getattr(dtype, "itemsize", 0) or 0)
        # Fixed-width strings have a trustworthy pre-read bound. Vlen strings have
        # an object descriptor and are read one scalar at a time, then byte-checked.
        if getattr(dtype, "kind", "") != "O" and not (
            0 < itemsize <= MATERIAL_PHASE_MAX_ITEM_BYTES
        ):
            return [], 0, 0
        shape = tuple(int(value) for value in dset.shape)
        total_items = int(np.prod(shape)) if shape else 1
        limit = min(total_items, max_names, MATERIAL_PHASE_MAX_NAMES)
        indices = iter([()]) if not shape else itertools.islice(np.ndindex(shape), limit)
        names: list[str] = []
        decoded_bytes = 0
        items_read = 0
        for index in indices:
            raw = _read(dset, index)
            items_read += 1
            if isinstance(raw, np.ndarray):
                if raw.size != 1:
                    continue
                raw = raw.reshape(-1)[0]
            if isinstance(raw, np.generic):
                raw = raw.item()
            if isinstance(raw, bytes):
                raw_bytes = raw.rstrip(b"\x00")
                if len(raw_bytes) > MATERIAL_PHASE_MAX_ITEM_BYTES:
                    continue
                text = raw_bytes.decode("utf-8", "replace")
            elif isinstance(raw, str):
                raw_bytes = raw.encode("utf-8", "replace")
                if len(raw_bytes) > MATERIAL_PHASE_MAX_ITEM_BYTES:
                    continue
                text = raw
            else:
                continue
            text = text.strip()
            item_bytes = len(text.encode("utf-8", "replace"))
            if item_bytes > MATERIAL_PHASE_MAX_ITEM_BYTES:
                continue
            if decoded_bytes + item_bytes > max_bytes:
                break
            decoded_bytes += item_bytes
            names.append(text)
        return names, decoded_bytes, items_read
    except Exception:  # noqa: BLE001
        return [], 0, 0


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
        except Exception:  # noqa: BLE001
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


def _scan_feature_ids(dset: Any) -> dict[str, Any]:
    """Completely scan a valid cell FeatureIds array in bounded hyperslabs.

    The set of distinct identities is itself capped. Crossing that cap makes the
    relationship unverified (``complete=False``) rather than silently sampling.
    """
    import numpy as np

    empty = {
        "complete": False,
        "positive_count": None,
        "positive_min": None,
        "positive_max": None,
        "has_negative": None,
    }
    if not _is_dataset(dset):
        return empty
    try:
        shape = tuple(int(value) for value in dset.shape)
        itemsize = int(getattr(dset.dtype, "itemsize", 0) or 0)
        if (
            not shape
            or getattr(dset.dtype, "kind", "") not in {"i", "u"}
            or not (0 < itemsize <= 8)
        ):
            return empty
        positive_ids: set[int] = set()
        has_negative = False
        for selection in _bounded_hyperslabs(shape, FEATURE_ID_SCAN_CHUNK_VALUES):
            block = np.asarray(_read(dset, selection))
            if block.size > FEATURE_ID_SCAN_CHUNK_VALUES:
                return empty
            unique = np.unique(block)
            if getattr(dset.dtype, "kind", "") == "i" and unique.size:
                has_negative = has_negative or bool(unique[0] < 0)
            for value in unique:
                identity = int(value)
                if identity > 0:
                    positive_ids.add(identity)
                    if len(positive_ids) > FEATURE_ID_MAX_TRACKED_IDENTITIES:
                        return empty
        return {
            "complete": True,
            "positive_count": len(positive_ids),
            "positive_min": min(positive_ids) if positive_ids else None,
            "positive_max": max(positive_ids) if positive_ids else None,
            "has_negative": has_negative,
        }
    except Exception:  # noqa: BLE001
        return empty


def _feature_group_declaration(
    h5: Any,
    *,
    group_path: str,
    geometry_container: str | None,
    geometry_dimensions: list[Any] | None,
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
        except Exception:  # noqa: BLE001
            continue
    if not row_length_frequency:
        return None
    stored_rows = max(
        row_length_frequency,
        key=lambda rows: (row_length_frequency[rows], -rows),
    )
    reserved_zero = _feature_group_has_reserved_zero(
        h5,
        group=group,
        geometry_container=geometry_container,
        geometry_dimensions=geometry_dimensions,
        stored_rows=stored_rows,
    )
    return {
        "path": group_path,
        "stored_rows": stored_rows,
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
    except Exception:  # noqa: BLE001
        return None
    return None


def _feature_group_has_reserved_zero(
    h5: Any,
    *,
    group: Any,
    geometry_container: str | None,
    geometry_dimensions: list[Any] | None,
    stored_rows: int,
) -> bool:
    """Require file/schema evidence before dropping per-feature tuple zero.

    An explicit group attribute is authoritative. Otherwise, a typed
    ``FeatureIds``/``GrainIds`` cell array in the selected DREAM.3D container
    establishes the schema relationship in which cell label zero refers to the
    reserved feature tuple. A group name alone is not sufficient evidence.
    """

    if stored_rows <= 0:
        return False
    try:
        for key, value in _iter_bounded_attrs(group):
            normalized = "".join(char for char in str(key).casefold() if char.isalnum())
            if normalized in _RESERVED_ZERO_ATTRIBUTE_NAMES:
                declared = _attribute_bool(value)
                if declared is not None:
                    return declared
    except Exception:  # noqa: BLE001
        pass
    if not geometry_container:
        return False
    for cell_name in ("CellData", "Cell Data", "Cell_Data"):
        cell_group = _hard_object_at_path(h5, geometry_container.rstrip("/") + "/" + cell_name)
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
                    and isinstance(geometry_dimensions, list)
                    and _cell_dataset_matches_geometry(shape, geometry_dimensions)
                ):
                    return True
            except Exception:  # noqa: BLE001
                continue
    return False


def _cell_dataset_matches_geometry(shape: tuple[int, ...], dimensions: list[Any]) -> bool:
    """Return whether a CellData tuple shape is consistent with image dimensions.

    DREAM.3D stores ``DIMENSIONS`` as X/Y/Z while its HDF5 image arrays are
    normally Z/Y/X/(components). Some writers flatten cell tuples instead. Both
    representations are accepted; a merely present ``CellData`` group is not.
    """

    try:
        xyz = tuple(int(value) for value in dimensions[:3])
    except (TypeError, ValueError):
        return False
    if len(xyz) != 3 or any(value <= 0 for value in xyz):
        return False
    if len(shape) >= 3 and tuple(shape[:3]) in {xyz, tuple(reversed(xyz))}:
        return True
    voxel_count = math.prod(xyz)
    return bool(shape) and int(shape[0]) == voxel_count and len(shape) <= 2


def _geometry_cell_data_evidence(
    parent: Any, dimensions: list[Any] | None
) -> tuple[bool, bool, str | None]:
    """Inspect bounded CellData metadata for geometry/tuple-shape consistency."""

    if parent is None or not isinstance(dimensions, list):
        return False, False, None
    has_cell_data = False
    first_cell_data_path: str | None = None
    for key in ("CellData", "Cell Data", "Cell_Data"):
        group = _hard_child(parent, key)
        if not _is_group(group):
            continue
        has_cell_data = True
        group_path = str(getattr(group, "name", "") or "") or None
        if first_cell_data_path is None:
            first_cell_data_path = group_path
        for child_key in _bounded_child_names(group):
            try:
                child = _hard_child(group, child_key)
                if child is None:
                    continue
                shape = tuple(int(value) for value in child.shape)
            except Exception:  # noqa: BLE001
                continue
            itemsize = int(getattr(getattr(child, "dtype", None), "itemsize", 0) or 0)
            if (
                _is_dataset(child)
                and getattr(child.dtype, "kind", "") in {"i", "u", "f", "b"}
                and 0 < itemsize <= 16
                and _cell_dataset_matches_geometry(shape, dimensions)
            ):
                return has_cell_data, True, group_path
    return has_cell_data, False, first_cell_data_path


def _find_geometry(h5: Any) -> dict[str, Any] | None:
    """Find the best DREAM.3D image geometry, not merely the first marker.

    StatsGenerator data containers commonly carry an empty ``_SIMPL_GEOMETRY``
    before the populated image container.  Candidates are ranked by valid geometry
    fields and then by an associated CellData group.  Only the three small geometry
    vectors are read, and metadata traversal stops at :data:`MAX_TREE_NODES`.
    """
    found: dict[str, Any] | None = None
    found_score: tuple[int, int, int, int, float] = (-1, -1, -1, -1, -1.0)
    visited = 0

    def _visit(name: str, obj: Any) -> bool | None:
        nonlocal found, found_score, visited
        visited += 1
        if visited > MAX_TREE_NODES:
            return True
        base = name.rsplit("/", 1)[-1]
        if base != "_SIMPL_GEOMETRY":
            return None
        try:
            dims = _hard_child(obj, "DIMENSIONS")
            spacing = _hard_child(obj, "SPACING")
            origin = _hard_child(obj, "ORIGIN")
            dimensions = _bounded_geometry_vector(dims)
            spacing_values = _bounded_geometry_vector(spacing)
            origin_values = _bounded_geometry_vector(origin)
            valid_dimensions = _valid_geometry_vector(dimensions, positive=True)
            valid_spacing = _valid_geometry_vector(spacing_values, positive=True)
            valid_origin = _valid_geometry_vector(origin_values, positive=False)
            valid_fields = sum((valid_dimensions, valid_spacing, valid_origin))
            parent = getattr(obj, "parent", None)
            has_cell_data, cell_data_consistent, cell_data_path = _geometry_cell_data_evidence(
                parent, dimensions
            )
            complete = bool(
                valid_dimensions and valid_spacing and valid_origin and cell_data_consistent
            )
            voxel_count = (
                math.prod(float(value) for value in dimensions[:3])
                if valid_dimensions and dimensions is not None
                else 0.0
            )
            score = (
                int(complete),
                valid_fields,
                int(cell_data_consistent),
                int(has_cell_data),
                voxel_count,
            )
            candidate = {
                "path": "/" + name,
                "dimensions": dimensions,
                "spacing": spacing_values,
                "origin": origin_values,
                "cell_data_path": cell_data_path,
                "cell_data_consistent": cell_data_consistent,
                "complete": complete,
            }
            if score > found_score:
                found = candidate
                found_score = score
        except Exception:  # noqa: BLE001
            return None
        return None

    try:
        _visit_hard_objects(h5, _visit)
    except Exception:  # noqa: BLE001
        return None
    return found


def _looks_like_dream3d(h5: Any) -> bool:
    """DREAM.3D heuristic: a ``/DataContainers`` group (or ``/DataStructure`` in
    DREAM3D-NX), plus a version root attribute or an image geometry marker."""
    has_container = any(
        _is_group(_hard_child(h5, key)) for key in ("DataContainers", "DataStructure")
    )
    if not has_container:
        return False
    try:
        attrs = {str(k).lower() for k in itertools.islice(h5.attrs.keys(), MAX_ATTRS)}
    except Exception:  # noqa: BLE001
        attrs = set()
    version_attr = any("dream" in a or "fileversion" in a or a == "version" for a in attrs)
    return version_attr or _find_geometry(h5) is not None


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


def _native_zyx_shape(dset: Any) -> tuple[int, int, int] | None:
    try:
        shape = tuple(int(value) for value in dset.shape)
    except Exception:  # noqa: BLE001
        return None
    if len(shape) == 3:
        return shape
    if len(shape) == 4 and shape[-1] >= 1:
        return shape[:3]
    return None


def _dataset_local_geometry(
    h5: Any, dataset_path: str, *, target: Any | None = None
) -> dict[str, Any] | None:
    """Resolve geometry owned by the selected direct-hard-linked CellData dataset."""
    text = str(dataset_path or "").strip()
    if not text.startswith("/") or "\x00" in text:
        return None
    parts = text.split("/")[1:]
    if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
        return None
    target_name = parts[-1]
    cell_data_name = parts[-2]
    if _normalized_group_name(cell_data_name) != "celldata":
        return None
    container_path = "/" + "/".join(parts[:-2])
    container = _direct_hard_object_at_path(h5, container_path)
    cell_group = _direct_hard_child(container, cell_data_name)
    geometry_group = _direct_hard_child(container, "_SIMPL_GEOMETRY")
    direct_target = _direct_hard_child(cell_group, target_name)
    if not (
        _is_group(container)
        and _is_group(cell_group)
        and _is_group(geometry_group)
        and _is_dataset(direct_target)
        and _hard_links_scoped_to_parent(cell_group, container)
        and _hard_links_scoped_to_parent(geometry_group, container)
        and _hard_links_scoped_to_parent(direct_target, cell_group)
    ):
        return None
    direct_address = _object_address(direct_target)
    target_address = _object_address(target) if target is not None else direct_address
    if direct_address is None or target_address is None or direct_address != target_address:
        return None

    dimensions_dataset = _direct_hard_child(geometry_group, "DIMENSIONS")
    spacing_dataset = _direct_hard_child(geometry_group, "SPACING")
    origin_dataset = _direct_hard_child(geometry_group, "ORIGIN")
    if not all(
        _is_dataset(dataset) and _hard_links_scoped_to_parent(dataset, geometry_group)
        for dataset in (dimensions_dataset, spacing_dataset, origin_dataset)
    ):
        return None
    dimensions = _bounded_geometry_vector(dimensions_dataset)
    spacing = _bounded_geometry_vector(spacing_dataset)
    origin = _bounded_geometry_vector(origin_dataset)
    if not (
        _valid_geometry_vector(dimensions, positive=True)
        and _valid_geometry_vector(spacing, positive=True)
        and _valid_geometry_vector(origin, positive=False)
    ):
        return None
    try:
        xyz = tuple(int(value) for value in dimensions[:3])
        if any(float(dimensions[index]) != xyz[index] for index in range(3)):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if _native_zyx_shape(direct_target) != tuple(reversed(xyz)):
        return None

    return {
        "path": str(getattr(geometry_group, "name", "") or ""),
        "dimensions": dimensions,
        "spacing": spacing,
        "origin": origin,
        "cell_data_path": str(getattr(cell_group, "name", "") or ""),
        "cell_data_consistent": True,
        "complete": True,
    }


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
    target_volume = _interpret_volume(
        tuple(int(v) for v in target.shape),
        target.dtype,
        exact_zyx=expected_zyx,
    )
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
    if feature_ids_present and grain_ids_present:
        if not _is_dataset(grain_ids) or _object_address(feature_ids) != _object_address(grain_ids):
            raise ImageRequestError("unsupported: FeatureIds and GrainIds identities are ambiguous")
    identity_name = "FeatureIds" if feature_ids_present else "GrainIds"
    identity = feature_ids if feature_ids_present else grain_ids
    if not _is_dataset(identity):
        raise ImageRequestError("unsupported: no direct hard-linked FeatureIds identity volume")
    if not _hard_links_scoped_to_parent(identity, cell_group):
        raise ImageRequestError("unsupported: FeatureIds hard-linked ownership is ambiguous")
    identity_shape = tuple(int(value) for value in identity.shape)
    identity_zyx = _native_zyx_shape(identity)
    identity_volume = _interpret_volume(identity_shape, identity.dtype, exact_zyx=expected_zyx)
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


def _materials_probe(h5: Any) -> dict[str, Any]:
    """Detect DREAM.3D and collect the materials capabilities/roles/phase names +
    renderable cell-data maps and relationally validated feature/grain tables.

    Traversal is hard-link-only. Phase labels must be typed string datasets in an
    ensemble group belonging to the selected geometry container. Grain count is not
    inferred from table rows: it is published only after a complete cell FeatureIds
    scan proves that declared tuples and referenced positive identities agree.
    """

    detected = _looks_like_dream3d(h5)
    result: dict[str, Any] = {
        "detected": detected,
        "geometry": None,
        "phase_names": [],
        "phase_names_source": None,
        "phase_names_provenance": None,
        "roles": {},
        "capabilities": [],
        "feature_count": None,
        "grain_count": None,
        "declared_feature_tuple_count": None,
        "referenced_positive_feature_count": None,
        "feature_id_scan_complete": False,
        "feature_id_consistency": None,
        "maps": [],  # list of (path, name, kind, role)
        "feature_groups": [],  # selected relationship-backed feature group
        "feature_group_reserved_zero": {},
        "feature_zero_reserved": None,
        "recommended": None,
    }
    if not detected:
        return result
    result["geometry"] = _find_geometry(h5)
    geometry = result["geometry"]
    geometry_container = None
    if isinstance(geometry, dict) and isinstance(geometry.get("path"), str):
        geometry_container = geometry["path"].rsplit("/", 1)[0]

    maps: list[tuple[str, str, str, str]] = []
    feature_group_paths: list[str] = []
    phase_names: list[str] = []
    phase_names_seen: set[str] = set()
    phase_bytes = 0
    phase_items_read = 0
    map_orientation = False

    def _visit(name: str, obj: Any) -> bool | None:
        nonlocal phase_bytes, phase_items_read, map_orientation
        base = name.rsplit("/", 1)[-1]
        dataset_path = "/" + name
        parent = "/" + name.rsplit("/", 1)[0] if "/" in name else "/"
        in_selected_container = bool(
            geometry_container and dataset_path.startswith(geometry_container.rstrip("/") + "/")
        )

        # Phase/material labels are accepted only from a direct, typed ensemble
        # group inside the geometry container selected by _find_geometry.
        if base in ("PhaseName", "MaterialName", "PhaseNames") and _is_dataset(obj):
            ensemble_parent = parent.rsplit("/", 1)[0] if "/" in parent.rstrip("/") else "/"
            if not (
                in_selected_container
                and _is_ensemble_group_path(parent)
                and ensemble_parent == geometry_container
            ):
                return None
            remaining_names = MATERIAL_PHASE_MAX_NAMES - phase_items_read
            remaining_bytes = MATERIAL_PHASE_MAX_TOTAL_BYTES - phase_bytes
            stored_names, used_bytes, items_read = _read_bounded_phase_names(
                obj, max_names=remaining_names, max_bytes=remaining_bytes
            )
            phase_bytes += used_bytes
            phase_items_read += items_read
            for text in stored_names:
                normalized = text.casefold()
                if (
                    text
                    and normalized not in ("invalid phase", "unknown phase")
                    and normalized not in phase_names_seen
                ):
                    phase_names_seen.add(normalized)
                    phase_names.append(text)
            return None
        if not _is_dataset(obj):
            return None
        try:
            dt = obj.dtype
            shape = tuple(int(s) for s in obj.shape)
        except Exception:  # noqa: BLE001
            return None
        if _is_compound(dt) or _is_string_dtype(dt):
            return None
        kind = _classify_shallow(base, dt, shape)
        # Renderable spatial maps: volumes under a *CellData* group (the per-voxel
        # spatial arrays). Match the final normalized segment so similarly named
        # per-feature/per-phase groups never leak into the map list.
        if in_selected_container and kind in _VOLUME_KINDS and _is_cell_data_group_path(parent):
            vol = _interpret_volume(shape, dt)
            if vol is not None and (vol["z"] > 1 or (vol["y"] > 1 and vol["x"] > 1)):
                role = _semantic_role(base, kind)
                maps.append((dataset_path, base, kind, role))
                map_orientation = map_orientation or _is_orientation_array(base, obj, shape)
        # Per-feature arrays may use classic CellFeatureData or the real pipeline's
        # ``Grain Data`` spelling. Keep this to known final group names.
        if in_selected_container and _is_feature_group_path(parent) and len(shape) in (1, 2):
            grp = parent
            if grp not in feature_group_paths:
                feature_group_paths.append(grp)
        return None

    try:
        _visit_hard_objects(h5, _visit)
    except Exception:  # noqa: BLE001
        pass

    geometry_dimensions = geometry.get("dimensions") if isinstance(geometry, dict) else None
    declarations = [
        declaration
        for group_path in feature_group_paths
        if (
            declaration := _feature_group_declaration(
                h5,
                group_path=group_path,
                geometry_container=geometry_container,
                geometry_dimensions=geometry_dimensions,
            )
        )
        is not None
    ]
    feature_id_dset = _feature_id_dataset(h5, geometry)
    feature_id_scan = _scan_feature_ids(feature_id_dset)
    referenced_count = feature_id_scan["positive_count"]

    for declaration in declarations:
        consistency: bool | None = None
        declared_count = declaration["declared_count"]
        if feature_id_scan["complete"] and referenced_count is not None:
            consistency = bool(
                not feature_id_scan["has_negative"]
                and referenced_count == declared_count
                and (
                    (declared_count == 0 and feature_id_scan["positive_min"] is None)
                    or (
                        declared_count > 0
                        and feature_id_scan["positive_min"] == 1
                        and feature_id_scan["positive_max"] == declared_count
                    )
                )
            )
        declaration["consistency"] = consistency

    selected_declaration = None
    if declarations:

        def _relationship_score(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int]:
            index, declaration = item
            consistency = declaration["consistency"]
            relationship_rank = 2 if consistency is True else (1 if consistency is False else 0)
            difference = (
                abs(declaration["declared_count"] - referenced_count)
                if referenced_count is not None
                else 0
            )
            # Relationship dominates; modal support resolves unverified ties. The
            # final tie preserves bounded traversal order rather than filename sort.
            return (
                relationship_rank,
                -difference,
                declaration["modal_support"],
                -index,
            )

        selected_declaration = max(enumerate(declarations), key=_relationship_score)[1]

    feature_groups: list[str] = []
    feature_group_reserved_zero: dict[str, bool] = {}
    feature_zero_reserved: bool | None = None
    declared_feature_tuple_count = None
    feature_id_consistency = None
    feature_count = None
    grain_count = None
    selected_orientation = False
    if selected_declaration is not None:
        selected_path = selected_declaration["path"]
        feature_groups = [selected_path]
        feature_zero_reserved = selected_declaration["reserved_zero"]
        feature_group_reserved_zero[selected_path] = feature_zero_reserved
        declared_feature_tuple_count = selected_declaration["declared_count"]
        feature_count = declared_feature_tuple_count
        feature_id_consistency = selected_declaration["consistency"]
        selected_orientation = selected_declaration["orientation"]
        if feature_id_consistency is True:
            grain_count = referenced_count

    caps: list[str] = ["maps"] if maps else []
    if feature_groups:
        caps.append("grain_metrics")
    if map_orientation or selected_orientation:
        caps.append("orientation")

    roles = {role: path for (path, _n, _k, role) in maps}

    # Recommended map: IPF colors > feature ids > confidence/quality > first.
    priority = ["ipf_colors", "feature_ids", "confidence_index", "image_quality"]
    recommended = None
    for want in priority:
        for path, _n, _k, role in maps:
            if role == want:
                recommended = path
                break
        if recommended is not None:
            break
    if recommended is None and maps:
        recommended = maps[0][0]

    result.update(
        {
            "phase_names": phase_names,
            "phase_names_source": "stored_metadata" if phase_names else None,
            "phase_names_provenance": _PHASE_NAMES_PROVENANCE if phase_names else None,
            "roles": roles,
            "capabilities": caps,
            "feature_count": feature_count,
            "grain_count": grain_count,
            "declared_feature_tuple_count": declared_feature_tuple_count,
            "referenced_positive_feature_count": referenced_count,
            "feature_id_scan_complete": bool(feature_id_scan["complete"]),
            "feature_id_consistency": feature_id_consistency,
            "maps": maps,
            "feature_groups": feature_groups,
            "feature_group_reserved_zero": feature_group_reserved_zero,
            "feature_zero_reserved": feature_zero_reserved,
            "recommended": recommended,
        }
    )
    return result


def materials_dashboard(path: str, *, file_id: str = "") -> dict[str, Any]:
    import numpy as np

    h5 = _open(path)
    try:
        probe = _materials_probe(h5)
        if not probe["detected"]:
            raise DatasetNotFoundError("materials dashboard is only available for DREAM.3D files")

        geometry = probe["geometry"]
        spacing_note = None
        if geometry and geometry.get("spacing"):
            spacing_note = f"Voxel spacing {geometry['spacing']} (from _SIMPL_GEOMETRY)."

        maps = []
        for mpath, mname, kind, role in probe["maps"]:
            maps.append(
                {
                    "title": _titleize(mname),
                    "description": None,
                    "dataset_path": mpath,
                    "semantic_role": role,
                    "preview_kind": kind,
                }
            )

        dataset_links = []
        for mpath, mname, kind, role in probe["maps"]:
            dataset_links.append(
                {
                    "label": _titleize(mname),
                    "dataset_path": mpath,
                    "semantic_role": role,
                    "group": mpath.rsplit("/", 1)[0] if "/" in mpath else "/",
                }
            )

        grain_charts = _grain_charts(h5, probe, np)
        orientation_charts = _orientation_charts(h5, probe, np)
        synthetic_stats: list[dict[str, Any]] = []

        overview = {
            "geometry": geometry,
            "spacing_note": spacing_note,
            "phase_names": probe["phase_names"],
            "phase_names_source": probe["phase_names_source"],
            "phase_names_provenance": probe["phase_names_provenance"],
            "feature_count": probe["feature_count"],
            "grain_count": probe["grain_count"],
            "declared_feature_tuple_count": probe["declared_feature_tuple_count"],
            "referenced_positive_feature_count": probe["referenced_positive_feature_count"],
            "feature_id_scan_complete": probe["feature_id_scan_complete"],
            "feature_id_consistency": probe["feature_id_consistency"],
            "feature_zero_reserved": probe["feature_zero_reserved"],
            "capabilities": probe["capabilities"],
            "recommended_map_dataset_path": probe["recommended"],
        }
        return {
            "file_id": file_id,
            "schema": "dream3d",
            "overview": overview,
            "maps": maps,
            "grain_charts": grain_charts,
            "orientation_charts": orientation_charts,
            "synthetic_stats": synthetic_stats,
            "dataset_links": dataset_links,
        }
    finally:
        _safe_close(h5)


def _bounded_feature_row_sample(
    dset,
    np,
    *,
    max_rows: int,
    max_columns: int | None = None,
    reserved_zero: bool,
):
    """Sample feature rows, excluding tuple zero only with schema evidence.

    The slice stride is computed before reading, so a multi-gigabyte feature table
    never enters memory in full. When tuple zero is established as reserved,
    exclusion is positional: zero-valued measurements in rows 1..N remain valid.
    """
    try:
        shape = tuple(int(value) for value in dset.shape)
        start_row = 1 if reserved_zero else 0
        if len(shape) not in (1, 2) or not shape or shape[0] <= start_row:
            return np.asarray([], dtype="float64")
        available_rows = shape[0] - start_row
        step = max(1, math.ceil(available_rows / max(1, max_rows)))
        row_slice = slice(start_row, shape[0], step)
        if len(shape) == 1:
            block = _read(dset, (row_slice,))
        else:
            column_count = shape[1]
            if max_columns is not None:
                column_count = min(column_count, max_columns)
            if column_count <= 0:
                return np.asarray([], dtype="float64")
            block = _read(dset, (row_slice, slice(column_count)))
        return np.asarray(block, dtype="float64")
    except Exception:  # noqa: BLE001
        return np.asarray([], dtype="float64")


def _grain_charts(h5, probe, np) -> list[dict[str, Any]]:
    """Grain-scale distributions from per-feature 1-D arrays (EquivalentDiameters,
    NumNeighbors, ...). Bounded sampling; empty list if nothing suitable."""
    charts: list[dict[str, Any]] = []
    wanted = ("equivalentdiameters", "numneighbors", "numelements", "volumes", "size")
    for grp_path in probe["feature_groups"]:
        reserved_zero = bool(probe["feature_group_reserved_zero"].get(grp_path, False))
        grp = _hard_object_at_path(h5, grp_path)
        if not _is_group(grp):
            continue
        for key in _bounded_child_names(grp):
            low = key.lower()
            if not any(w in low for w in wanted):
                continue
            try:
                d = _hard_child(grp, key)
                if not _is_dataset(d) or not _is_numeric_dtype(d.dtype):
                    continue
                vals = _bounded_feature_row_sample(
                    d,
                    np,
                    max_rows=TABLE_CHART_MAX_ROWS,
                    max_columns=1,
                    reserved_zero=reserved_zero,
                ).ravel()
                vals = vals[np.isfinite(vals)]
                if vals.size < 2:
                    continue
                counts, edges = np.histogram(vals, bins=min(24, max(8, int(math.sqrt(vals.size)))))
                data = [
                    {"label": _fmt_num((edges[i] + edges[i + 1]) / 2), "count": int(counts[i])}
                    for i in range(len(counts))
                ]
                charts.append(
                    {
                        "kind": "bar",
                        "title": f"{_titleize(key)} distribution",
                        "description": f"{vals.size} features sampled",
                        "x_key": "label",
                        "y_key": "count",
                        "data": data,
                        "source_paths": [grp_path.rstrip("/") + "/" + key],
                        "units_hint": _units_hint(key, d),
                        "provenance": (
                            "Bounded sample of per-feature values; reserved feature row 0 "
                            "excluded by index based on selected-container FeatureIds/GrainIds "
                            "schema evidence. Zero-valued measurements in real rows are retained."
                            if reserved_zero
                            else "Bounded sample of per-feature values; no reserved feature row "
                            "was established by file/schema evidence, so row 0 is retained."
                        ),
                    }
                )
            except Exception:  # noqa: BLE001
                continue
            if len(charts) >= 4:
                return charts
    return charts


def _orientation_charts(h5, probe, np) -> list[dict[str, Any]]:
    """An orientation scatter (phi1 vs Phi) from a per-feature AvgEulerAngles array,
    if present. Bounded to :data:`MATERIAL_ORIENTATION_MAX_ROWS` points."""
    charts: list[dict[str, Any]] = []
    for grp_path in probe["feature_groups"]:
        reserved_zero = bool(probe["feature_group_reserved_zero"].get(grp_path, False))
        grp = _hard_object_at_path(h5, grp_path)
        if not _is_group(grp):
            continue
        for key in _bounded_child_names(grp):
            if "euler" not in key.lower():
                continue
            try:
                d = _hard_child(grp, key)
                if not _is_dataset(d) or not _is_numeric_dtype(d.dtype):
                    continue
                arr = _bounded_feature_row_sample(
                    d,
                    np,
                    max_rows=MATERIAL_ORIENTATION_MAX_ROWS,
                    max_columns=3,
                    reserved_zero=reserved_zero,
                )
                if arr.ndim != 2 or arr.shape[1] < 2:
                    continue
                data = [
                    {"phi1": _num(arr[i, 0]), "value": _num(arr[i, 1])}
                    for i in range(arr.shape[0])
                    if math.isfinite(arr[i, 0]) and math.isfinite(arr[i, 1])
                ]
                if data:
                    charts.append(
                        {
                            "kind": "scatter",
                            "title": f"{_titleize(key)}: φ1 vs Φ",
                            "description": f"{len(data)} features sampled",
                            "x_key": "phi1",
                            "y_key": "value",
                            "data": data,
                            "source_paths": [grp_path.rstrip("/") + "/" + key],
                            "units_hint": _units_hint(key, d),
                            "provenance": (
                                "Bounded sample of stored per-feature orientation angles; reserved "
                                "feature row 0 excluded by index based on selected-container "
                                "FeatureIds/GrainIds schema evidence."
                                if reserved_zero
                                else "Bounded sample of stored per-feature orientation angles; no "
                                "reserved feature row was established, so row 0 is retained."
                            ),
                        }
                    )
            except Exception:  # noqa: BLE001
                continue
            if len(charts) >= 2:
                return charts
    return charts


def _titleize(name: str) -> str:
    text = str(name).replace("_", " ").strip()
    return text if text else name
