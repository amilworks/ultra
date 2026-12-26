"""The tree of a file, the dataset shown first, and the summary of one dataset."""

from __future__ import annotations

import math
import os
from typing import Any

from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.hdf5.attrs import (
    _compound_row_to_dict,
    _dtype_str,
    _is_compound,
    _is_numeric_dtype,
    _num,
    _read_attrs,
    _to_jsonable,
    _units_hint,
)
from ultra_deepagents.imaging.hdf5.dream3d import (
    _dataset_local_geometry,
    _feature_filter_metadata,
    _materials_probe,
    _resolve_feature_registration,
    _semantic_role,
    _valid_geometry_vector,
)
from ultra_deepagents.imaging.hdf5.limits import (
    MAX_GROUP_CHILDREN,
    MAX_TREE_DEPTH,
    MAX_TREE_NODES,
    SAMPLE_CORNER,
    SAMPLE_CORNER_AXES,
    SAMPLE_MAX_VALUES,
)
from ultra_deepagents.imaging.hdf5.links import (
    _bounded_child_names,
    _hard_child,
    _hard_object_at_path,
    _is_dataset,
    _is_group,
    _object_address,
    _open,
    _resolve_dataset,
    _safe_close,
)
from ultra_deepagents.imaging.hdf5.reading import _has_own_values, _read, _shape
from ultra_deepagents.imaging.hdf5.volume import (
    _VOLUME_KINDS,
    _atlas_scheme,
    _classify_shallow,
    _component_labels,
    _interpret_volume,
    _refine_preview_kind,
    _sample_statistics,
    _strided_sample,
)


def _walk_tree(h5: Any) -> tuple[list[dict[str, Any]], dict[str, int], bool, int, int, str | None]:
    """Walk groups/datasets into ``Hdf5ViewerTreeNode``s (bounded by node/depth caps).

    Returns ``(tree, dataset_kinds, truncated, group_count, dataset_count, default_path)``.
    ``default_path`` is the largest renderable dataset (by element count), which the
    frontend uses as the initial selection.
    """
    import numpy as np

    state = {"nodes": 0, "truncated": False, "groups": 0, "datasets": 0}
    dataset_kinds: dict[str, int] = {}
    best_default = {"path": None, "score": -1.0}
    seen: set[int] = set()
    root_address = _object_address(h5)
    if root_address is not None:
        seen.add(root_address)

    def _node(name: str, obj: Any, path: str, depth: int) -> dict[str, Any] | None:
        if state["nodes"] >= MAX_TREE_NODES or depth > MAX_TREE_DEPTH:
            state["truncated"] = True
            return None
        state["nodes"] += 1
        attrs_count = 0
        try:
            attrs_count = len(obj.attrs)
        except Exception:  # noqa: BLE001
            attrs_count = 0
        if _is_group(obj):
            state["groups"] += 1
            try:
                child_count = len(obj)
            except Exception:  # noqa: BLE001
                child_count = 0
            children: list[dict[str, Any]] = []
            for key in _bounded_child_names(obj):
                if state["nodes"] >= MAX_TREE_NODES:
                    state["truncated"] = True
                    break
                child = _hard_child(obj, key)
                if child is None:
                    continue
                address = _object_address(child)
                if address is not None and address in seen:
                    continue
                if address is not None:
                    seen.add(address)
                child_path = (path.rstrip("/") + "/" + key) if path != "/" else "/" + key
                built = _node(key, child, child_path, depth + 1)
                if built is not None:
                    children.append(built)
            if child_count > MAX_GROUP_CHILDREN:
                state["truncated"] = True
            return {
                "path": path,
                "name": name,
                "node_type": "group",
                "child_count": int(child_count),
                "attributes_count": int(attrs_count),
                "shape": None,
                "dtype": None,
                "preview_kind": None,
                "children": children,
            }
        if _is_dataset(obj):
            state["datasets"] += 1
            try:
                dt = obj.dtype
                shape = _shape(obj)
            except Exception:  # noqa: BLE001
                dt, shape = None, ()
            kind = None
            if dt is not None and _has_own_values(obj):
                kind = _classify_shallow(name, dt, shape)
            token = kind or "metadata"
            dataset_kinds[token] = dataset_kinds.get(token, 0) + 1
            if kind in _VOLUME_KINDS and shape:
                score = float(np.prod(shape))
                if score > best_default["score"]:
                    best_default["score"] = score
                    best_default["path"] = path
            return {
                "path": path,
                "name": name,
                "node_type": "dataset",
                "child_count": 0,
                "attributes_count": int(attrs_count),
                "shape": list(shape),
                "dtype": _dtype_str(dt) if dt is not None else None,
                "preview_kind": kind,
                "children": [],
            }
        return None

    tree: list[dict[str, Any]] = []
    try:
        root_child_count = len(h5)
    except Exception:  # noqa: BLE001
        root_child_count = 0
    for key in _bounded_child_names(h5):
        child = _hard_child(h5, key)
        if child is None:
            continue
        address = _object_address(child)
        if address is not None and address in seen:
            continue
        if address is not None:
            seen.add(address)
        built = _node(key, child, "/" + key, 1)
        if built is not None:
            tree.append(built)
    if root_child_count > MAX_GROUP_CHILDREN:
        state["truncated"] = True

    return (
        tree,
        dataset_kinds,
        state["truncated"],
        state["groups"],
        state["datasets"],
        best_default["path"],
    )


# Per-worker cache of the default-dataset choice, keyed on (path, mtime): the
# tree walk is bounded but the DREAM.3D materials probe scans the full
# FeatureIds array, and the grid z-scrub calls this once per FRAME — uncached,
# one hover over a production-sized .dream3d card re-reads gigabytes per frame.
_DEFAULT_DATASET_CACHE: dict[tuple, str | None] = {}


def default_dataset_path(path: str) -> str | None:
    """The dataset the viewer would select by default: the recommended DREAM.3D
    map when the materials schema is detected, else the largest renderable
    dataset from the tree walk (same policy as :func:`build_hdf5_viewer_info`)."""
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = 0
    key = (path, mtime)
    if key in _DEFAULT_DATASET_CACHE:
        return _DEFAULT_DATASET_CACHE[key]
    h5 = _open(path)
    try:
        _tree, _kinds, _truncated, _groups, _datasets, walk_default = _walk_tree(h5)
        probe = _materials_probe(h5)
    finally:
        _safe_close(h5)
    result: str | None = walk_default
    if probe["detected"] and probe["recommended"]:
        result = str(probe["recommended"])
    if len(_DEFAULT_DATASET_CACHE) > 512:
        _DEFAULT_DATASET_CACHE.clear()
    _DEFAULT_DATASET_CACHE[key] = result
    return result


def build_hdf5_viewer_info(
    path: str, *, file_id: str = "", original_name: str = ""
) -> dict[str, Any]:
    """Build the ``kind:"hdf5"`` viewer-info payload for ``path``.

    Never raises on an undecodable/corrupt HDF5 file: returns ``supported:false`` +
    ``status:"unsupported"`` + a human ``error`` + an empty tree so the frontend
    renders "Metadata only" instead of crashing into the image pipeline.
    """
    name = original_name or os.path.basename(path)
    top: dict[str, Any] = {
        "kind": "hdf5",
        "file_id": file_id,
        "original_name": name,
        "modality": "image",
        "reader": "h5py",
    }
    try:
        import h5py
    except Exception:  # pragma: no cover - h5py is a hard dep of the imaging extra
        top["modality"] = "image"
        top["hdf5"] = _unsupported_hdf5("HDF5 reader (h5py) is not available")
        return top

    try:
        # locking=False: uploads live on an NFS mount where HDF5's default
        # POSIX file lock can wedge the open in an uninterruptible syscall.
        # We only ever open read-only, so the writer-coordination lock is moot.
        h5 = h5py.File(path, "r", locking=False)
    except Exception as exc:  # noqa: BLE001
        top["hdf5"] = _unsupported_hdf5(f"could not open as HDF5: {exc}")
        return top

    try:
        root_keys = [str(key) for key in _bounded_child_names(h5)]
        root_attributes = _read_attrs(h5)
        tree, dataset_kinds, truncated, group_count, dataset_count, default_path = _walk_tree(h5)
        materials_probe = _materials_probe(h5)

        materials_payload = None
        if materials_probe["detected"]:
            recommended_view = "materials" if materials_probe["maps"] else "explorer"
            materials_payload = {
                "detected": True,
                "schema": "dream3d",
                "capabilities": materials_probe["capabilities"],
                "roles": materials_probe["roles"],
                "phase_names": materials_probe["phase_names"],
                "phase_names_source": materials_probe["phase_names_source"],
                "phase_names_provenance": materials_probe["phase_names_provenance"],
                "feature_count": materials_probe["feature_count"],
                "grain_count": materials_probe["grain_count"],
                "declared_feature_tuple_count": materials_probe["declared_feature_tuple_count"],
                "referenced_positive_feature_count": materials_probe[
                    "referenced_positive_feature_count"
                ],
                "feature_id_scan_complete": materials_probe["feature_id_scan_complete"],
                "feature_id_consistency": materials_probe["feature_id_consistency"],
                "feature_zero_reserved": materials_probe["feature_zero_reserved"],
                "recommended_view": recommended_view,
            }
            top["modality"] = "materials"

        # Default selection: for DREAM.3D prefer the recommended map; else the largest
        # renderable dataset from the tree walk.
        default_dataset_path = None
        if materials_payload is not None and materials_probe["recommended"]:
            default_dataset_path = materials_probe["recommended"]
        elif default_path is not None:
            default_dataset_path = default_path

        # Top-level axis_sizes for the DEFAULT dataset (preview grid — the same
        # index range the generic /slice endpoint serves), so the Resources-grid
        # hover z-scrub engages for HDF5 cards. Advisory: any failure just means
        # no scrub.
        if default_dataset_path:
            try:
                dset = _hard_object_at_path(h5, str(default_dataset_path))
                if dset is not None and _is_dataset(dset):
                    vol = _interpret_volume(tuple(dset.shape), dset.dtype)
                    if vol is not None:
                        top["axis_sizes"] = {
                            "T": 1,
                            "C": int(vol["comp"]),
                            "Z": int(vol["pz"]),
                            "Y": int(vol["py"]),
                            "X": int(vol["px"]),
                        }
            except Exception:  # noqa: BLE001 - axis sizes are advisory
                pass

        geometry = materials_probe["geometry"]

        limitations: list[str] = []
        if truncated:
            limitations.append(
                f"This file is large; the group tree was truncated to {MAX_TREE_NODES} nodes "
                "for a fast open. Datasets beyond the shown tree are not listed."
            )
        limitations.append(
            "Previews are sampled/downsampled for interactivity; exact values are in the source file."
        )

        hdf5_block = {
            "enabled": True,
            "supported": True,
            "status": "ready",
            "error": None,
            "root_keys": root_keys,
            "root_attributes": root_attributes,
            "summary": {
                "group_count": int(group_count),
                "dataset_count": int(dataset_count),
                "dataset_kinds": dataset_kinds,
                "truncated": bool(truncated),
                "geometry": geometry,
            },
            "tree": tree,
            "limitations": limitations,
            "selected_dataset_path": default_dataset_path,
            "default_dataset_path": default_dataset_path,
            "materials": materials_payload,
        }
        top["hdf5"] = hdf5_block
        return top
    except Exception as exc:  # noqa: BLE001 - any walk failure degrades to metadata-only
        top["hdf5"] = _unsupported_hdf5(f"could not read HDF5 structure: {exc}")
        return top
    finally:
        try:
            h5.close()
        except Exception:  # noqa: BLE001
            pass


def _unsupported_hdf5(reason: str) -> dict[str, Any]:
    return {
        "enabled": True,
        "supported": False,
        "status": "unsupported",
        "error": reason,
        "root_keys": [],
        "root_attributes": {},
        "summary": {
            "group_count": 0,
            "dataset_count": 0,
            "dataset_kinds": {},
            "truncated": False,
            "geometry": None,
        },
        "tree": [],
        "limitations": [reason],
        "selected_dataset_path": None,
        "default_dataset_path": None,
        "materials": None,
    }


def dataset_summary(path: str, dataset_path: str, *, file_id: str = "") -> dict[str, Any]:
    import numpy as np

    h5 = _open(path)
    try:
        dset = _resolve_dataset(h5, dataset_path)
        dt = dset.dtype
        shape = _shape(dset)
        rank = len(shape)
        name = dataset_path.rsplit("/", 1)[-1] or dataset_path
        element_count = int(np.prod(shape)) if shape else 1
        try:
            itemsize = int(dt.itemsize)
        except Exception:  # noqa: BLE001
            itemsize = 0
        estimated_bytes = itemsize * element_count if itemsize else None

        own_values = _has_own_values(dset)
        shallow = _classify_shallow(name, dt, shape) if own_values else None
        registration = None
        role_hint = _semantic_role(name, shallow or "")
        if role_hint in {"feature_ids", "euler_angles", "ipf_colors"}:
            try:
                registration = _resolve_feature_registration(
                    h5,
                    dataset_path,
                    target=dset,
                    target_kind=shallow,
                )
            except ImageRequestError:
                registration = None
        if registration is not None:
            vol = registration["target_volume"]
            shallow = {
                "feature_ids": "label_volume",
                "euler_angles": "vector_volume",
                "ipf_colors": "rgb_volume",
            }[registration["target_role"]]
        else:
            vol = _interpret_volume(shape, dt) if shallow in _VOLUME_KINDS else None

        attributes = _read_attrs(dset)

        # Geometry is dataset-local: only a direct CellData sibling may calibrate it.
        geometry = _dataset_local_geometry(h5, dataset_path, target=dset)

        # Structured fields (compound) → columns.
        structured_fields: list[dict[str, str]] = []
        if _is_compound(dt):
            for fname in dt.names:
                structured_fields.append(
                    {"name": str(fname), "dtype": _dtype_str(dt.fields[fname][0])}
                )

        # Sampling (numeric volumes/series only).
        sample_stats = None
        integer_unique = None
        if _is_numeric_dtype(dt) and rank >= 1:
            sample = _strided_sample(dset, vol, 0, SAMPLE_MAX_VALUES)
            sample_stats = _sample_statistics(sample, dt)
            integer_unique = sample_stats.get("unique_values")

        preview_kind = _refine_preview_kind(shallow, dt, vol, name, integer_unique) or None

        # Component handling (vector/rgb volumes).
        component_count = int(vol["comp"]) if vol is not None else 1
        component_labels: list[str] = []
        if preview_kind == "vector_volume":
            component_labels = _component_labels(name, component_count)

        # Volume eligibility + policies.
        is_volume_kind = preview_kind in _VOLUME_KINDS
        volume_eligible = bool(is_volume_kind and vol is not None and (vol["pz"] > 1))
        volume_reason = None
        if is_volume_kind and not volume_eligible:
            if vol is not None and vol["pz"] <= 1:
                volume_reason = "2-D dataset — no volume axis"
            else:
                volume_reason = "Dataset has no renderable volume axis"
        elif not own_values:
            volume_reason = "The values of this dataset are in another file"

        semantic_role = _semantic_role(name, preview_kind or "") if is_volume_kind else None
        render_policy = _render_policy(preview_kind)
        texture_policy = (
            "nearest"
            if preview_kind == "label_volume" or semantic_role == "ipf_colors"
            else "linear"
        )
        delivery_mode = _delivery_mode(preview_kind, render_policy)

        # Axis sizes / dimension summary (PREVIEW grid — what the slice/volume endpoints serve).
        axis_sizes = None
        dimension_summary = None
        slice_axes: list[str] = []
        preview_planes: dict[str, Any] = {}
        atlas_scheme = None
        physical_spacing = _preview_spacing_from_geometry(geometry, vol)

        if vol is not None:
            pz, py, px = vol["pz"], vol["py"], vol["px"]
            axis_sizes = {"T": 1, "C": component_count, "Z": int(pz), "Y": int(py), "X": int(px)}
            dimension_summary = {"z": int(pz), "y": int(py), "x": int(px)}
            slice_axes = ["z", "y", "x"] if pz > 1 else ["z"]
            preview_planes = _build_preview_planes(vol, slice_axes, physical_spacing)
            if volume_eligible and render_policy != "scalar":
                atlas_scheme = _atlas_scheme(px, py, pz)

        feature_filter = (
            _feature_filter_metadata(registration) if registration is not None else None
        )

        # Capabilities (load-bearing: "volume" gates the Volume tab; "histogram" gates
        # the Distribution tab). Only numeric renderable data gets histogram.
        capabilities: list[str] = []
        if is_volume_kind:
            capabilities.append("slice")
        if volume_eligible:
            capabilities.append("volume")
        if _is_numeric_dtype(dt) and preview_kind in (
            "scalar_volume",
            "label_volume",
            "vector_volume",
        ):
            capabilities.append("histogram")
        if sample_stats is not None:
            capabilities.append("statistics")
        if feature_filter is not None:
            capabilities.append("feature_filter")

        # sample_values: a tiny corner excerpt (JSON-safe).
        sample_values = _sample_values_excerpt(dset, dt, shape)
        sample_shape = list(np.asarray(sample_values).shape) if sample_values is not None else []

        summary: dict[str, Any] = {
            "file_id": file_id,
            "dataset_path": dataset_path,
            "dataset_name": name,
            "preview_kind": preview_kind,
            "semantic_role": semantic_role,
            "feature_filter": feature_filter,
            "units_hint": _units_hint(name, dset),
            "materials_domain_tags": [],
            "dtype": _dtype_str(dt),
            "shape": list(shape),
            "rank": int(rank),
            "element_count": element_count,
            "estimated_bytes": estimated_bytes,
            "dimension_summary": dimension_summary,
            "capabilities": capabilities,
            "render_policy": render_policy,
            "delivery_mode": delivery_mode,
            "diagnostic_surface": "none",
            "first_paint_mode": "image",
            "measurement_policy": "spacing-aware"
            if (physical_spacing and any(physical_spacing.values()))
            else "pixel-only",
            "texture_policy": texture_policy,
            "display_capabilities": [],
            "viewer_capabilities": [],
            "volume_eligible": volume_eligible,
            "volume_reason": volume_reason,
            "axis_sizes": axis_sizes,
            "physical_spacing": physical_spacing,
            "atlas_scheme": atlas_scheme,
            "attributes": attributes,
            "geometry": geometry,
            "structured_fields": structured_fields,
            "component_count": component_count,
            "component_labels": component_labels,
            "slice_axes": slice_axes,
            "preview_planes": preview_planes,
            "sample_shape": sample_shape,
            "sample_values": sample_values,
            "sample_statistics": sample_stats,
        }
        return summary
    finally:
        _safe_close(h5)


def _render_policy(preview_kind: str | None) -> str:
    if preview_kind == "scalar_volume":
        return "scalar"
    if preview_kind == "label_volume":
        return "categorical"
    if preview_kind == "rgb_volume":
        return "display"
    if preview_kind == "vector_volume":
        return "analysis"
    return "scalar"


def _delivery_mode(preview_kind: str | None, render_policy: str) -> str:
    if preview_kind in ("label_volume", "rgb_volume", "vector_volume"):
        return "atlas"
    if render_policy == "scalar" and preview_kind == "scalar_volume":
        return "scalar"
    return "direct"


def _spacing_from_geometry(geometry: dict[str, Any] | None) -> dict[str, Any]:
    if (
        geometry
        and isinstance(geometry.get("spacing"), (list, tuple))
        and len(geometry["spacing"]) >= 3
    ):
        sp = geometry["spacing"]
        return {"x": _num(sp[0]), "y": _num(sp[1]), "z": _num(sp[2])}
    return {"x": None, "y": None, "z": None}


def _preview_spacing_from_geometry(
    geometry: dict[str, Any] | None, vol: dict[str, Any] | None
) -> dict[str, Any]:
    """Calibrate native geometry spacing to the bounded preview grid.

    ``geometry`` remains raw XYZ source metadata; ``physical_spacing`` describes
    preview voxels.  Scaling by native/preview counts preserves the exact native
    physical extent even when ceil-based sampling produces a partial final stride.
    """
    missing = {"x": None, "y": None, "z": None}
    if vol is None or not geometry:
        return missing
    dimensions = geometry.get("dimensions")
    spacing = geometry.get("spacing")
    if not (
        _valid_geometry_vector(dimensions, positive=True)
        and _valid_geometry_vector(spacing, positive=True)
    ):
        return missing
    try:
        native_xyz = (int(vol["x"]), int(vol["y"]), int(vol["z"]))
        preview_xyz = (int(vol["px"]), int(vol["py"]), int(vol["pz"]))
        geometry_xyz = tuple(float(value) for value in dimensions[:3])
    except (KeyError, TypeError, ValueError, OverflowError):
        return missing
    if geometry_xyz != native_xyz or any(value <= 0 for value in preview_xyz):
        return missing

    raw = _spacing_from_geometry(geometry)
    try:
        source_extents = {
            axis: float(raw[axis]) * native_count
            for axis, native_count in zip(("x", "y", "z"), native_xyz, strict=True)
        }
    except (TypeError, ValueError, OverflowError):
        return missing
    if not all(math.isfinite(value) and value > 0 for value in source_extents.values()):
        return missing
    try:
        effective = {
            axis: source_extents[axis] / preview_count
            for axis, preview_count in zip(("x", "y", "z"), preview_xyz, strict=True)
        }
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return missing
    if not all(math.isfinite(value) and value > 0 for value in effective.values()):
        return missing
    return effective


def _build_preview_planes(
    vol: dict[str, Any], slice_axes: list[str], spacing: dict[str, Any]
) -> dict[str, Any]:
    pz, py, px = vol["pz"], vol["py"], vol["px"]
    sx = spacing.get("x") or 1.0
    sy = spacing.get("y") or 1.0
    sz = spacing.get("z") or 1.0
    planes: dict[str, Any] = {}
    # z-plane: rows=Y, cols=X
    specs = {
        "z": {"label": "XY (axial)", "axes": ["y", "x"], "w": px, "h": py, "col": sx, "row": sy},
        "y": {"label": "XZ (coronal)", "axes": ["z", "x"], "w": px, "h": pz, "col": sx, "row": sz},
        "x": {"label": "YZ (sagittal)", "axes": ["z", "y"], "w": py, "h": pz, "col": sy, "row": sz},
    }
    for axis in slice_axes:
        s = specs[axis]
        w = int(s["w"])
        h = int(s["h"])
        world_w = w * float(s["col"])
        world_h = h * float(s["row"])
        planes[axis] = {
            "axis": axis,
            "label": s["label"],
            "axes": s["axes"],
            "pixel_size": {"width": w, "height": h},
            "spacing": {"row": float(s["row"]), "col": float(s["col"])},
            "world_size": {"width": world_w, "height": world_h},
            "aspect_ratio": (world_w / world_h) if world_h else 1.0,
        }
    return planes


def _sample_values_excerpt(dset: Any, dt: Any, shape: tuple[int, ...]) -> Any:
    """A tiny JSON-safe corner block for the Inspector's ``<pre>`` excerpt."""
    corner = tuple(
        slice(0, SAMPLE_CORNER if axis >= len(shape) - SAMPLE_CORNER_AXES else 1)
        for axis in range(len(shape))
    )
    try:
        values = _read(dset, corner)
        if _is_compound(dt):
            return [_compound_row_to_dict(dt, row) for row in (values if shape else [values])]
        return _to_jsonable(values)
    except Exception:  # noqa: BLE001
        return None
