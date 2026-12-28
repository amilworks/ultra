"""The grid of a DREAM.3D file: its size, spacing and origin, and which arrays lie on it."""

from __future__ import annotations

import math
from typing import Any, TypeGuard

import numpy as np

from ultra_deepagents.imaging.hdf5.attrs import _to_jsonable
from ultra_deepagents.imaging.hdf5.limits import MAX_ATTR_ARRAY, MAX_TREE_NODES
from ultra_deepagents.imaging.hdf5.links import (
    _bounded_child_names,
    _direct_hard_child,
    _direct_hard_object_at_path,
    _hard_child,
    _hard_links_scoped_to_parent,
    _is_dataset,
    _is_group,
    _object_address,
    _visit_hard_objects,
)
from ultra_deepagents.imaging.hdf5.reading import _read


def _bounded_geometry_vector(dset: Any) -> list[Any] | None:
    """Read one tiny geometry vector without trusting its dataset name alone.

    DREAM.3D geometry vectors normally contain three values.  A malformed file can
    attach that name to an arbitrarily large dataset, so reject rather than eagerly
    materialize anything beyond the existing attribute-array bound.
    """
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
    except Exception:
        return None


def _valid_geometry_vector(values: Any, *, positive: bool) -> TypeGuard[list[Any]]:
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
            except Exception:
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
        except Exception:
            return None
        return None

    try:
        _visit_hard_objects(h5, _visit)
    except Exception:
        return None
    return found


def _native_zyx_shape(dset: Any) -> tuple[int, int, int] | None:
    try:
        shape = tuple(int(value) for value in dset.shape)
    except Exception:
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
