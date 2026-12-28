"""What the metadata of an OME-Zarr store says, checked before anything is read by it.

The attributes come with an upload: their size and depth are limited before they are parsed, and
every path, axis and scale is checked. Zarr v2 and v3 stores, OME-NGFF 0.4 and 0.5.
"""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from typing import Any, cast

from ultra_deepagents.environment import env_int
from ultra_deepagents.imaging.errors import SourceDecodeError

# Canonical dimension order Ultra's viewer-info uses.
_CANONICAL = ("t", "c", "z", "y", "x")
_SUPPORTED_NGFF_VERSIONS = frozenset({"0.4", "0.5"})
_MAX_MULTISCALES = 256
_MAX_LEVELS = 256
_MAX_MULTISCALE_NAME_LENGTH = 256
_MAX_ZARR_PATH_LENGTH = 1024
# Root metadata is upload-controlled. Bound bytes and nesting before json.loads so malformed
# attributes fail as a domain error instead of exhausting memory or Python recursion.
_MAX_METADATA_JSON_BYTES = env_int("ULTRA_NGFF_MAX_METADATA_BYTES", 8 * 1024 * 1024)
_MAX_METADATA_JSON_DEPTH = env_int("ULTRA_NGFF_MAX_METADATA_DEPTH", 200)
# A colour of the `omero` block, with or without its alpha.
_HEX_COLOR = re.compile(r"#?([0-9A-Fa-f]{6})(?:[0-9A-Fa-f]{2})?")


class NgffError(SourceDecodeError):
    """The store is not a readable OME-Zarr (missing/invalid NGFF metadata)."""


@dataclass
class NgffLevel:
    """One multiscale level: its dataset path, the lazy zarr array, and its per-axis
    effective array-to-physical scale and translation.

    ``scale`` and ``translation`` are the result of applying the dataset
    ``coordinateTransformations`` in order and then the selected multiscale's
    transformations in order. ``axis_units`` is aligned with both vectors and
    with :attr:`NgffImage.axes`.
    """

    path: str
    array: Any  # zarr.Array (lazy)
    shape: tuple[int, ...]
    scale: tuple[float, ...]
    translation: tuple[float, ...]
    axis_units: tuple[str, ...]


@dataclass
class NgffChannel:
    """Rendering hints for one channel, from the OME `omero` block (when present)."""

    label: str
    color: str  # "RRGGBB" hex (no '#')
    window_start: float | None
    window_end: float | None
    active: bool


def _json_depth_within_limit(text: str) -> bool:
    """Check JSON bracket depth without recursing and without counting quoted brackets."""

    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > _MAX_METADATA_JSON_DEPTH:
                return False
        elif character in "]}":
            depth -= 1
    return True


def _load_bounded_json(path: str) -> Any:
    """Load one local metadata document through byte, nesting, and no-follow guards."""

    try:
        before = os.lstat(path)
    except OSError as exc:
        raise NgffError(
            f"cannot inspect OME-NGFF metadata {os.path.basename(path)!r}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise NgffError(
            f"refusing OME-NGFF metadata {os.path.basename(path)!r} that is a symbolic link"
        )
    if not stat.S_ISREG(before.st_mode):
        raise NgffError(f"OME-NGFF metadata {os.path.basename(path)!r} is not a regular file")
    if before.st_size > _MAX_METADATA_JSON_BYTES:
        raise NgffError(
            f"OME-NGFF metadata {os.path.basename(path)!r} exceeds the "
            f"{_MAX_METADATA_JSON_BYTES}-byte metadata byte budget"
        )

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise NgffError(f"cannot open OME-NGFF metadata {os.path.basename(path)!r}: {exc}") from exc
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_dev != before.st_dev
            or opened.st_ino != before.st_ino
        ):
            raise NgffError(
                f"OME-NGFF metadata {os.path.basename(path)!r} changed during validation"
            )
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            payload = handle.read(_MAX_METADATA_JSON_BYTES + 1)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(payload) > _MAX_METADATA_JSON_BYTES:
        raise NgffError(
            f"OME-NGFF metadata {os.path.basename(path)!r} exceeds the "
            f"{_MAX_METADATA_JSON_BYTES}-byte metadata byte budget"
        )
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NgffError(f"OME-NGFF metadata {os.path.basename(path)!r} is not valid UTF-8") from exc
    if not _json_depth_within_limit(text):
        raise NgffError(
            f"OME-NGFF metadata nesting exceeds the depth limit of {_MAX_METADATA_JSON_DEPTH}"
        )
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise NgffError(
            f"invalid OME-NGFF metadata JSON in {os.path.basename(path)!r}: {exc}"
        ) from exc


def _read_attrs(path: str) -> dict[str, Any]:
    """Read the group attributes (.zattrs for v2, attributes in zarr.json for v3)
    directly from disk — robust to zarr version quirks."""
    zgroup = os.path.join(path, ".zgroup")
    if os.path.lexists(zgroup):
        marker = _load_bounded_json(zgroup)
        if not isinstance(marker, dict):
            raise NgffError("Zarr v2 group metadata must be a JSON object")
    zattrs = os.path.join(path, ".zattrs")
    if os.path.lexists(zattrs):
        loaded = _load_bounded_json(zattrs)
        if not isinstance(loaded, dict):
            raise NgffError("OME-NGFF group attributes must be a JSON object")
        return loaded
    zjson = os.path.join(path, "zarr.json")  # zarr v3 group metadata
    if os.path.lexists(zjson):
        meta = _load_bounded_json(zjson)
        if not isinstance(meta, dict):
            raise NgffError("Zarr v3 group metadata must be a JSON object")
        raw_attrs = meta.get("attributes", {})
        if not isinstance(raw_attrs, dict):
            raise NgffError("Zarr v3 group attributes must be a JSON object")
        return dict(raw_attrs)
    return {}


def is_ome_zarr(path: str) -> bool:
    """A directory is an OME-Zarr group if it carries group metadata AND OME `multiscales`."""
    if not os.path.isdir(path):
        return False
    has_group = os.path.isfile(os.path.join(path, ".zgroup")) or os.path.isfile(
        os.path.join(path, "zarr.json")
    )
    if not has_group:
        return False
    attrs = _read_attrs(path)
    return bool(_multiscales(attrs))


def _multiscales(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    ms = attrs.get("multiscales")
    if isinstance(ms, list) and ms:
        return list(ms)
    # Some writers nest under "ome" (NGFF 0.5).
    ome = attrs.get("ome")
    if isinstance(ome, dict) and isinstance(ome.get("multiscales"), list):
        return list(ome["multiscales"])
    return []


def _ngff_metadata(attrs: dict[str, Any]) -> tuple[list[Any], str | None, bool]:
    """Return ``(multiscales, container_version, nested_ome)``.

    Version 0.4 stores ``multiscales`` directly in group attributes and puts the
    version on each multiscale entry (where it is only a SHOULD). Version 0.5
    stores both the mandatory version and ``multiscales`` below ``attributes.ome``.
    A document containing both locations is ambiguous and is rejected by the
    scientific reader instead of assigning precedence silently.
    """

    root = attrs.get("multiscales")
    ome = attrs.get("ome")
    nested = ome.get("multiscales") if isinstance(ome, dict) else None
    has_root = isinstance(root, list) and bool(root)
    has_nested = isinstance(nested, list) and bool(nested)
    if has_root and has_nested:
        raise NgffError(
            "ambiguous OME-NGFF metadata: multiscales is present both at the group "
            "root and under 'ome'"
        )
    if has_nested and isinstance(ome, dict) and isinstance(nested, list):
        raw_version = ome.get("version")
        if not isinstance(raw_version, str) or raw_version.strip() != "0.5":
            raise NgffError("OME-NGFF metadata under 'ome' requires version '0.5'")
        return list(nested), "0.5", True
    if has_root and isinstance(root, list):
        return list(root), None, False
    return [], None, False


def _select_multiscale(
    multiscales: list[Any], selector: int | str | None
) -> tuple[dict[str, Any], int]:
    """Select one image without ever treating list position zero as implicit policy."""

    if len(multiscales) > _MAX_MULTISCALES:
        raise NgffError(
            f"OME-NGFF declares {len(multiscales)} multiscales; limit is {_MAX_MULTISCALES}"
        )
    if not multiscales:
        raise NgffError("OME-NGFF multiscales is empty")
    if any(not isinstance(entry, dict) for entry in multiscales):
        raise NgffError("every OME-NGFF multiscales entry must be an object")
    for index, entry in enumerate(multiscales):
        name = entry.get("name")
        if name is not None and (
            not isinstance(name, str) or not name or len(name) > _MAX_MULTISCALE_NAME_LENGTH
        ):
            raise NgffError(
                f"multiscales[{index}].name must contain 1..{_MAX_MULTISCALE_NAME_LENGTH} characters"
            )

    if selector is None:
        if len(multiscales) != 1:
            names = [
                str(entry.get("name")) if entry.get("name") is not None else "<unnamed>"
                for entry in multiscales
            ]
            raise NgffError(
                "OME-NGFF contains multiple multiscale images; choose one explicitly "
                f"by zero-based index or exact name (available: {names!r})"
            )
        return multiscales[0], 0

    if isinstance(selector, bool):
        raise NgffError("multiscale selector must be a zero-based integer index or exact name")
    if isinstance(selector, int):
        if selector < 0 or selector >= len(multiscales):
            raise NgffError(f"multiscale index {selector} is outside [0, {len(multiscales) - 1}]")
        return multiscales[selector], selector
    if not isinstance(selector, str):
        raise NgffError("multiscale selector must be a zero-based integer index or exact name")
    if not selector or len(selector) > _MAX_MULTISCALE_NAME_LENGTH:
        raise NgffError(f"multiscale name must contain 1..{_MAX_MULTISCALE_NAME_LENGTH} characters")
    matches = [index for index, entry in enumerate(multiscales) if entry.get("name") == selector]
    if not matches:
        raise NgffError(f"no OME-NGFF multiscale image is named {selector!r}")
    if len(matches) != 1:
        raise NgffError(f"OME-NGFF multiscale name {selector!r} is not unique")
    index = matches[0]
    return multiscales[index], index


def _selected_version(ms: dict[str, Any], container_version: str | None) -> str:
    """Resolve the selected image's supported metadata version."""

    entry_version = ms.get("version")
    if entry_version is not None and not isinstance(entry_version, str):
        raise NgffError("selected multiscale version must be a string")
    if container_version is not None:
        if entry_version is not None and entry_version.strip() != container_version:
            raise NgffError(
                "selected multiscale version conflicts with the OME-NGFF container version"
            )
        version = container_version
    else:
        # v0.4 says the per-entry version SHOULD be present, not MUST. Root-level
        # metadata with the complete v0.4 axes/transform contract is therefore
        # accepted as 0.4 when this optional field is absent.
        version = "0.4" if entry_version is None else entry_version.strip()
        if version == "0.5":
            raise NgffError("OME-NGFF 0.5 metadata must be nested under 'ome'")
    if version not in _SUPPORTED_NGFF_VERSIONS:
        raise NgffError(
            f"unsupported OME-NGFF multiscales version {version!r}; supported versions are 0.4 and 0.5"
        )
    return version


def _validated_dataset_path(value: Any, *, context: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise NgffError(f"{context}.path must be a non-empty relative Zarr path")
    if len(value) > _MAX_ZARR_PATH_LENGTH:
        raise NgffError(f"{context}.path exceeds the {_MAX_ZARR_PATH_LENGTH}-character limit")
    if value.startswith(("/", "\\")) or "\\" in value:
        raise NgffError(f"{context}.path must use a relative forward-slash Zarr path")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts) and not (allow_empty and value == ""):
        raise NgffError(f"{context}.path contains an unsafe or empty path component")
    return value


def _validated_axes(
    ms: dict[str, Any], ndim: int, *, version: str
) -> tuple[list[str], tuple[str, ...], tuple[str | None, ...]]:
    raw_axes = ms.get("axes")
    if not isinstance(raw_axes, list) or len(raw_axes) != ndim:
        raise NgffError(f"OME-NGFF axes length must equal array dimensionality {ndim}")
    if ndim < 2 or ndim > 5:
        raise NgffError("OME-NGFF image arrays must have between 2 and 5 dimensions")

    names: list[str] = []
    types: list[str | None] = []
    units: list[str] = []
    canonical_types = {"t": "time", "c": "channel", "z": "space", "y": "space", "x": "space"}
    for index, raw_axis in enumerate(raw_axes):
        if not isinstance(raw_axis, dict):
            raise NgffError(f"OME-NGFF axes[{index}] must be an object")
        raw_name = raw_axis.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise NgffError(f"OME-NGFF axes[{index}].name must be a non-empty string")
        name = raw_name.strip().lower()
        if name in names:
            raise NgffError(f"OME-NGFF axis name {name!r} is duplicated")
        raw_type = raw_axis.get("type")
        if raw_type is not None and (not isinstance(raw_type, str) or not raw_type.strip()):
            raise NgffError(f"OME-NGFF axes[{index}].type must be null or a non-empty string")
        axis_type = raw_type.strip() if isinstance(raw_type, str) else None
        expected_type = canonical_types.get(name)
        if expected_type is not None and (
            (version == "0.5" and axis_type is None)
            or (axis_type is not None and axis_type != expected_type)
        ):
            raise NgffError(
                f"OME-NGFF canonical axis {name!r} requires type {expected_type!r}, "
                f"not {axis_type!r}"
            )
        raw_unit = raw_axis.get("unit")
        if raw_unit is not None and (not isinstance(raw_unit, str) or not raw_unit.strip()):
            raise NgffError(f"OME-NGFF axes[{index}].unit must be a non-empty string")
        names.append(name)
        # Canonical axis names carry an unambiguous effective type even when the
        # older v0.4 metadata omitted the recommended type field.
        types.append(axis_type if axis_type is not None else expected_type)
        units.append(raw_unit.strip() if isinstance(raw_unit, str) else "")

    if version == "0.5":
        space_count = types.count("space")
        time_count = types.count("time")
        middle_count = len(types) - space_count - time_count
        if space_count not in (2, 3):
            raise NgffError("OME-NGFF 0.5 axes must contain exactly two or three space axes")
        if time_count > 1:
            raise NgffError("OME-NGFF 0.5 axes may contain at most one time axis")
        if middle_count > 1:
            raise NgffError(
                "OME-NGFF 0.5 axes may contain at most one channel, null, or custom axis"
            )
        order = [
            0 if axis_type == "time" else 2 if axis_type == "space" else 1 for axis_type in types
        ]
        if order != sorted(order):
            raise NgffError(
                "OME-NGFF 0.5 axes must order time first, then channel/custom, then space"
            )
    return names, tuple(units), tuple(types)


def _validate_v05_dimension_names(
    ms: dict[str, Any], opened: list[tuple[str, Any, tuple[int, ...], dict[str, Any]]]
) -> None:
    """Enforce the OME-NGFF 0.5 array-dimension binding.

    Version 0.5 requires every Zarr v3 image array's ``dimension_names`` to equal,
    position for position, the selected multiscale's ``axes[].name`` values.  Without
    that binding, interpreting dimensions from group metadata alone can transpose or
    otherwise mislabel scientific coordinates.
    """

    raw_axes = cast(list[dict[str, Any]], ms["axes"])
    expected = tuple(cast(str, axis["name"]) for axis in raw_axes)
    for dataset_index, (path, array, _, _) in enumerate(opened):
        metadata = getattr(array, "metadata", None)
        dimension_names = getattr(metadata, "dimension_names", None)
        if dimension_names is None:
            # Retain compatibility with a future zarr-python public property while
            # still failing closed for v2 arrays or v3 arrays that omit the field.
            dimension_names = getattr(array, "dimension_names", None)
        if dimension_names is None:
            raise NgffError(
                f"datasets[{dataset_index}] array {path!r} is OME-NGFF 0.5 but has no "
                "Zarr dimension_names"
            )
        actual = tuple(dimension_names)
        if actual != expected:
            raise NgffError(
                f"datasets[{dataset_index}] array {path!r} dimension_names {actual!r} "
                f"do not match axes names {expected!r}"
            )


def _validate_viewer_axis_geometry(
    axes: list[str], opened: list[tuple[str, Any, tuple[int, ...], dict[str, Any]]]
) -> None:
    """Reject dimensions that the 2-D viewer cannot select without data loss.

    Canonical ``t/c/z`` axes have explicit request indices and ``y/x`` are returned. A
    custom axis is safe to remove only when it is singleton at every level. Selecting index
    zero of a non-singleton custom axis would silently substitute one scientific condition
    for an unrepresented selector, so such stores fail closed.
    """

    if axes.count("y") != 1 or axes.count("x") != 1:
        raise NgffError("OME-NGFF viewer requires exactly one explicit 'y' and 'x' axis")
    for axis_position, axis in enumerate(axes):
        if axis in _CANONICAL:
            continue
        non_singleton = [
            (dataset_index, path, shape[axis_position])
            for dataset_index, (path, _, shape, _) in enumerate(opened)
            if shape[axis_position] != 1
        ]
        if non_singleton:
            raise NgffError(
                f"unsupported non-singleton axis {axis!r}; no request selector exists "
                f"for level dimensions {non_singleton!r}"
            )


def _validate_resolution_shape_order(
    axes: list[str],
    axis_types: tuple[str | None, ...],
    opened: list[tuple[str, Any, tuple[int, ...], dict[str, Any]]],
) -> None:
    """Require spatial nonincrease and exact non-spatial pyramid invariants."""

    for dataset_index in range(1, len(opened)):
        previous_path, _, previous_shape, _ = opened[dataset_index - 1]
        current_path, _, current_shape, _ = opened[dataset_index]
        nonspatial_changes = [
            f"{axis}:{previous_shape[position]}->{current_shape[position]}"
            for position, (axis, axis_type) in enumerate(zip(axes, axis_types, strict=True))
            if axis_type != "space" and current_shape[position] != previous_shape[position]
        ]
        if nonspatial_changes:
            raise NgffError(
                f"datasets[{dataset_index}] {current_path!r} changes non-spatial "
                f"dimensions relative to {previous_path!r}: {nonspatial_changes!r}"
            )
        increases = [
            f"{axis}:{previous_shape[position]}->{current_shape[position]}"
            for position, (axis, axis_type) in enumerate(zip(axes, axis_types, strict=True))
            if axis_type == "space" and current_shape[position] > previous_shape[position]
        ]
        if increases:
            raise NgffError(
                f"datasets[{dataset_index}] {current_path!r} increases resolution dimensions "
                f"relative to {previous_path!r}: {increases!r}"
            )


def _validate_spatial_scale_order(axes: list[str], levels: list[NgffLevel]) -> None:
    """Require later pyramid levels not to claim finer spatial sampling."""

    spatial_positions = [index for index, axis in enumerate(axes) if axis in ("z", "y", "x")]
    for level_index in range(1, len(levels)):
        previous = levels[level_index - 1]
        current = levels[level_index]
        decreases = [
            f"{axes[position]}:{previous.scale[position]:g}->{current.scale[position]:g}"
            for position in spatial_positions
            if current.scale[position] < previous.scale[position]
        ]
        if decreases:
            raise NgffError(
                f"datasets[{level_index}] spatial scale decreases relative to the prior "
                f"resolution level: {decreases!r}"
            )


def _parse_channels(omero: Any, num_c: int) -> list[NgffChannel]:
    """Build per-channel render hints from the OME `omero.channels` block; synthesize
    sensible defaults when absent so the renderer always has something to work with."""
    out: list[NgffChannel] = []
    if omero is not None and not isinstance(omero, dict):
        raise NgffError("OME-NGFF omero metadata must be an object")
    omero_channels = omero.get("channels") if isinstance(omero, dict) else None
    if isinstance(omero, dict):
        if not isinstance(omero_channels, list):
            raise NgffError("OME-NGFF omero.channels must be an array when omero is present")
        if len(omero_channels) != num_c:
            raise NgffError(
                f"OME-NGFF omero.channels has {len(omero_channels)} entries but the "
                f"channel dimension has size {num_c}"
            )
    if isinstance(omero_channels, list):
        for i, ch in enumerate(omero_channels):
            if not isinstance(ch, dict):
                raise NgffError(f"OME-NGFF omero.channels[{i}] must be an object")
            raw_window = ch.get("window")
            window = cast(dict[str, Any], raw_window) if isinstance(raw_window, dict) else {}
            out.append(
                NgffChannel(
                    label=str(ch.get("label") or f"Channel {i}"),
                    color=_normalize_hex(ch.get("color"), i),
                    window_start=_maybe_float(window.get("start")),
                    window_end=_maybe_float(window.get("end")),
                    active=bool(ch.get("active", True)),
                )
            )
        return out
    # No omero metadata: default channels (grayscale for single, RGB-ish for few).
    defaults = (
        ["FFFFFF"] if num_c <= 1 else ["FF0000", "00FF00", "0000FF", "FFFF00", "FF00FF", "00FFFF"]
    )
    for i in range(max(1, num_c)):
        out.append(
            NgffChannel(
                label=f"Channel {i}" if num_c > 1 else "Channel",
                color=defaults[i % len(defaults)],
                window_start=None,
                window_end=None,
                active=True,
            )
        )
    return out


def _normalize_hex(value: Any, index: int) -> str:
    fallbacks = ["FFFFFF", "FF0000", "00FF00", "0000FF", "FFFF00", "FF00FF", "00FFFF"]
    color = _HEX_COLOR.fullmatch(value.strip()) if isinstance(value, str) else None
    return color[1].upper() if color else fallbacks[index % len(fallbacks)]


def _maybe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
