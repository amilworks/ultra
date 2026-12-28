"""DREAM.3D: geometry, phases, feature identities and the materials dashboard."""

from __future__ import annotations

import itertools
import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ultra_deepagents.imaging.errors import DatasetNotFoundError
from ultra_deepagents.imaging.hdf5.attrs import (
    _fmt_num,
    _is_compound,
    _is_numeric_dtype,
    _is_string_dtype,
    _num,
    _units_hint,
)
from ultra_deepagents.imaging.hdf5.dream3d_features import (
    _feature_group_declaration,
    _feature_id_dataset,
    _FeatureIds,
    _is_cell_data_group_path,
    _is_orientation_array,
    _scan_feature_ids,
    _semantic_role,
)
from ultra_deepagents.imaging.hdf5.dream3d_geometry import _find_geometry, _normalized_group_name
from ultra_deepagents.imaging.hdf5.limits import (
    MATERIAL_ORIENTATION_MAX_ROWS,
    MATERIAL_PHASE_MAX_ITEM_BYTES,
    MATERIAL_PHASE_MAX_NAMES,
    MATERIAL_PHASE_MAX_TOTAL_BYTES,
    MAX_ATTRS,
    TABLE_CHART_MAX_ROWS,
)
from ultra_deepagents.imaging.hdf5.links import (
    _bounded_child_names,
    _hard_child,
    _hard_object_at_path,
    _is_dataset,
    _is_group,
    _open,
    _remembered,
    _safe_close,
    _visit_hard_objects,
)
from ultra_deepagents.imaging.hdf5.reading import _read, _shape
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


def _is_feature_group_path(path: str) -> bool:
    return _normalized_group_name(path) in _FEATURE_GROUP_NAMES


def _is_ensemble_group_path(path: str) -> bool:
    return _normalized_group_name(path) in _ENSEMBLE_GROUP_NAMES


def _read_bounded_phase_names(
    dset: Any,
    *,
    max_names: int,
    max_bytes: int,
) -> tuple[list[str], int, int]:
    """Read stored string labels one scalar at a time within count/byte caps."""
    import h5py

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
    except Exception:
        return [], 0, 0


def _has_version_attribute(h5: Any) -> bool:
    try:
        names = [str(name).lower() for name in itertools.islice(h5.attrs.keys(), MAX_ATTRS)]
    except Exception:
        return False
    return any("dream" in name or "fileversion" in name or name == "version" for name in names)


class _Map(NamedTuple):
    path: str
    name: str
    kind: str
    role: str


@dataclass(frozen=True)
class _Materials:
    """What the names, shapes and small metadata of a DREAM.3D file tell."""

    geometry: dict[str, Any] | None
    maps: list[_Map]
    has_orientation_map: bool
    feature_tables: list[str]
    phase_names: list[str]

    @property
    def roles(self) -> dict[str, str]:
        return {entry.role: entry.path for entry in self.maps}

    @property
    def recommended(self) -> str | None:
        """The map to show first: IPF colors > feature ids > confidence/quality > any."""
        order = ["ipf_colors", "feature_ids", "confidence_index", "image_quality"]
        first = min(
            self.maps,
            key=lambda entry: order.index(entry.role) if entry.role in order else len(order),
            default=None,
        )
        return first.path if first else None

    @property
    def phases(self) -> dict[str, Any]:
        return {
            "phase_names": self.phase_names,
            "phase_names_source": "stored_metadata" if self.phase_names else None,
            "phase_names_provenance": _PHASE_NAMES_PROVENANCE if self.phase_names else None,
        }


def _find_materials(h5: Any) -> _Materials | None:
    """The geometry, maps, feature tables and phase names of a DREAM.3D file, else None.

    A DREAM.3D file has a ``/DataContainers`` group (``/DataStructure`` in DREAM3D-NX), plus a
    version attribute or an image geometry. Only what belongs to the container of the selected
    geometry counts. No map is read, so this is cheap for a file of any size.
    """
    if not any(_is_group(_hard_child(h5, key)) for key in ("DataContainers", "DataStructure")):
        return None
    geometry = _find_geometry(h5)
    if geometry is None and not _has_version_attribute(h5):
        return None
    container = geometry["path"].rpartition("/")[0] if geometry else ""
    maps: list[_Map] = []
    has_orientation_map = False
    feature_tables: list[str] = []
    phase_names: dict[str, str] = {}  # the first spelling of each
    phase_bytes = 0
    phase_items_read = 0

    def _visit(name: str, obj: Any) -> None:
        nonlocal has_orientation_map, phase_bytes, phase_items_read
        path = "/" + name
        parent, _, base = path.rpartition("/")
        if not path.startswith(container + "/") or not _is_dataset(obj):
            return
        # Phase labels are typed strings in an ensemble group directly in the container.
        if base in ("PhaseName", "MaterialName", "PhaseNames"):
            if not _is_ensemble_group_path(parent) or parent.rpartition("/")[0] != container:
                return
            stored_names, used_bytes, items_read = _read_bounded_phase_names(
                obj,
                max_names=MATERIAL_PHASE_MAX_NAMES - phase_items_read,
                max_bytes=MATERIAL_PHASE_MAX_TOTAL_BYTES - phase_bytes,
            )
            phase_bytes += used_bytes
            phase_items_read += items_read
            for text in stored_names:
                if text and text.casefold() not in ("invalid phase", "unknown phase"):
                    phase_names.setdefault(text.casefold(), text)
            return
        try:
            dt, shape = obj.dtype, _shape(obj)
        except Exception:  # NumPy has no such type
            return
        if _is_compound(dt) or _is_string_dtype(dt):
            return
        kind = _classify_shallow(base, dt, shape)
        # Renderable spatial maps: volumes under a *CellData* group (the per-voxel
        # spatial arrays). Match the final normalized segment so similarly named
        # per-feature/per-phase groups never leak into the map list.
        if kind in _VOLUME_KINDS and _is_cell_data_group_path(parent):
            vol = _interpret_volume(shape)
            if vol is not None and (vol["z"] > 1 or (vol["y"] > 1 and vol["x"] > 1)):
                maps.append(_Map(path, base, kind, _semantic_role(base, kind)))
                has_orientation_map |= _is_orientation_array(base, obj, shape)
        # Per-feature arrays may use classic CellFeatureData or the real pipeline's
        # ``Grain Data`` spelling. Keep this to known final group names.
        if _is_feature_group_path(parent) and len(shape) in (1, 2) and parent not in feature_tables:
            feature_tables.append(parent)

    if container:
        with suppress(Exception):  # what lies before a damaged part still counts
            _visit_hard_objects(h5, _visit)
    return _Materials(
        geometry=geometry,
        maps=maps,
        has_orientation_map=has_orientation_map,
        feature_tables=feature_tables,
        phase_names=list(phase_names.values()),
    )


def _feature_evidence(
    h5: Any, materials: _Materials
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The table that describes the features of the maps, and what the file proves about them.

    The rows of a table are no grain count: that is given only after a complete scan of the
    cells, if the identities found there are exactly those that the table declares. The scan
    reads a whole map, so its result is kept.
    """
    ids: _FeatureIds | None = None
    cells = _feature_id_dataset(h5, materials.geometry)
    if cells is not None:
        with suppress(Exception):  # cells that cannot be read prove nothing
            ids = _remembered(
                h5.filename, ("feature ids", cells.name), lambda: _scan_feature_ids(cells)
            )

    tables = [
        table
        for path in materials.feature_tables
        if materials.geometry
        and (table := _feature_group_declaration(h5, path, materials.geometry)) is not None
    ]

    def closeness(table: dict[str, Any]) -> tuple[bool, int, int]:
        count = table["declared_count"]
        if not ids:
            return False, 0, table["modal_support"]
        return ids.number(count), -abs(count - ids.count), table["modal_support"]

    table = max(tables, key=closeness, default=None)  # the first of equal ones
    declared = table["declared_count"] if table else None
    consistent = ids.number(declared) if ids and declared is not None else None
    capabilities = []
    if materials.maps:
        capabilities.append("maps")
    if table:
        capabilities.append("grain_metrics")
    if materials.has_orientation_map or (table and table["orientation"]):
        capabilities.append("orientation")
    return table, {
        "capabilities": capabilities,
        "feature_count": declared,
        "grain_count": ids.count if ids and consistent else None,
        "declared_feature_tuple_count": declared,
        "referenced_positive_feature_count": ids.count if ids else None,
        "feature_id_scan_complete": ids is not None,
        "feature_id_consistency": consistent,
        "feature_zero_reserved": table["reserved_zero"] if table else None,
    }


def materials_dashboard(path: str, *, file_id: str = "") -> dict[str, Any]:
    h5 = _open(path)
    try:
        materials = _find_materials(h5)
        if materials is None:
            raise DatasetNotFoundError("materials dashboard is only available for DREAM.3D files")
        table, evidence = _feature_evidence(h5, materials)

        geometry = materials.geometry
        spacing_note = None
        if geometry and geometry.get("spacing"):
            spacing_note = f"Voxel spacing {geometry['spacing']} (from _SIMPL_GEOMETRY)."

        return {
            "file_id": file_id,
            "schema": "dream3d",
            "overview": {
                "geometry": geometry,
                "spacing_note": spacing_note,
                **materials.phases,
                **evidence,
                "recommended_map_dataset_path": materials.recommended,
            },
            "maps": [
                {
                    "title": _titleize(entry.name),
                    "description": None,
                    "dataset_path": entry.path,
                    "semantic_role": entry.role,
                    "preview_kind": entry.kind,
                }
                for entry in materials.maps
            ],
            "grain_charts": _grain_charts(h5, table, np) if table else [],
            "orientation_charts": _orientation_charts(h5, table, np) if table else [],
            "synthetic_stats": [],
            "dataset_links": [
                {
                    "label": _titleize(entry.name),
                    "dataset_path": entry.path,
                    "semantic_role": entry.role,
                    "group": entry.path.rpartition("/")[0],
                }
                for entry in materials.maps
            ],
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
    except Exception:
        return np.asarray([], dtype="float64")


def _grain_charts(h5, table, np) -> list[dict[str, Any]]:
    """Grain-scale distributions from per-feature 1-D arrays (EquivalentDiameters,
    NumNeighbors, ...). Bounded sampling; empty list if nothing suitable."""
    charts: list[dict[str, Any]] = []
    wanted = ("equivalentdiameters", "numneighbors", "numelements", "volumes", "size")
    grp_path, reserved_zero = table["path"], table["reserved_zero"]
    grp = _hard_object_at_path(h5, grp_path)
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
        except Exception:
            continue
        if len(charts) >= 4:
            return charts
    return charts


def _orientation_charts(h5, table, np) -> list[dict[str, Any]]:
    """An orientation scatter (phi1 vs Phi) from a per-feature AvgEulerAngles array,
    if present. Bounded to :data:`MATERIAL_ORIENTATION_MAX_ROWS` points."""
    charts: list[dict[str, Any]] = []
    grp_path, reserved_zero = table["path"], table["reserved_zero"]
    grp = _hard_object_at_path(h5, grp_path)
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
        except Exception:
            continue
        if len(charts) >= 2:
            return charts
    return charts


def _titleize(name: str) -> str:
    text = str(name).replace("_", " ").strip()
    return text if text else name
