"""What the manifest of a derived pyramid says.

``<resource id>__pyramid.manifest.json`` is the commit record of a pyramid: it names the file by
its digest, the generation of the source, how the file was made and what its pixels mean. The
control plane checks the same before it serves the file (``imageservice_derivative_manifest.go``).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ultra_deepagents.derivatives.errors import DeterministicDerivativeError
from ultra_deepagents.derivatives.files import encode_record, parse_strict_json, read_regular
from ultra_deepagents.derivatives.locks import DerivativeTarget
from ultra_deepagents.imaging.convert import PyramidSpec

SCHEMA = "ultra.image-derived-pyramid-manifest.v1"
CONVERSION_CONTRACT = "ultra.image-pyramid.v1"
PRODUCER_REVISION = "ultra-deepagents.image-pyramid-publisher.v1"
CONVERTER_REVISION = "libbioimage.imgcnv-pyramid.v1"
MAX_MANIFEST_BYTES = 1 << 20
MAX_MANIFEST_CHANNELS = 4096

# The local copy of a pyramid and one from before they were named by their digest have none.
_PYRAMID_NAME = re.compile(r".+__pyramid(\.sha256-[0-9a-f]{64})?\.tif")


def _strict_int(value: Any, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"invalid derivative manifest {field}")
    return int(value)


def _strict_string(value: Any, *, field: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"invalid derivative manifest {field}")
    return value


def _exact_keys(value: Any, expected: set[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid derivative manifest {field}")
    return dict(value)


def pyramid_target(destination: Path, source: Path) -> DerivativeTarget:
    """The resource whose pyramid is published as ``<root>/derived/<resource id>__pyramid.tif``."""
    resource_id = destination.name.removesuffix("__pyramid.tif")
    if not resource_id or resource_id == destination.name or destination.parent.name != "derived":
        raise DeterministicDerivativeError("publication_destination_invalid")
    return DerivativeTarget(destination.parent.parent, resource_id, source)


def manifest_path(target: DerivativeTarget) -> Path:
    return target.upload_root / "derived" / f"{target.resource_id}__pyramid.manifest.json"


def artifact_basename(target: DerivativeTarget, sha256: str) -> str:
    return f"{target.resource_id}__pyramid.sha256-{sha256}.tif"


def is_ultra_owned_pyramid(path: str) -> bool:
    """Whether this is a pyramid that was made here. The folder tells it from a TIFF file of a
    user with such a name, which another reader has to open."""
    folder, name = os.path.split(os.path.normpath(path))
    return os.path.basename(folder) == "derived" and _PYRAMID_NAME.fullmatch(name) is not None


def artifact_digest(target: DerivativeTarget, basename: Any) -> str:
    """The digest that names a pyramid of this resource. Any other file name is an error."""
    named = re.search(r"([0-9a-f]{64})\.tif$", basename) if isinstance(basename, str) else None
    if named is None or basename != artifact_basename(target, named[1]):
        raise ValueError("invalid derivative artifact basename")
    return named[1]


def semantic_fingerprint(info: dict[str, Any]) -> dict[str, Any]:
    axis_sizes_raw = _exact_keys(
        info.get("axis_sizes"), {"T", "C", "Z", "Y", "X"}, field="axis_sizes"
    )
    axis_sizes = {
        axis: _strict_int(axis_sizes_raw.get(axis), field=f"axis_sizes.{axis}", minimum=1)
        for axis in ("T", "C", "Z", "Y", "X")
    }
    dims_order = _strict_string(info.get("dims_order"), field="dims_order")
    dtype = _strict_string(info.get("dtype"), field="dtype")

    metadata_raw = info.get("metadata")
    metadata: dict[str, Any] = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
    scene_count = _strict_int(
        info.get("scene_count", metadata.get("scene_count", 1)),
        field="scene.count",
        minimum=1,
    )
    scene_id = info.get("selected_scene_id", metadata.get("selected_scene_id"))
    if scene_id is not None:
        scene_id = _strict_string(scene_id, field="scene.id", allow_empty=False)
    scene_index = info.get("selected_scene_index", metadata.get("selected_scene_index"))
    if scene_index is None:
        scene_index = 0
    scene_index = _strict_int(scene_index, field="scene.index")
    if scene_index >= scene_count:
        raise ValueError("viewer info selected scene is out of range")

    names = info.get("channel_names")
    if not isinstance(names, list) or len(names) != axis_sizes["C"]:
        raise ValueError("viewer info channel_names must match axis_sizes.C")
    channels = [
        {
            "index": index,
            "name": _strict_string(name, field=f"channels[{index}].name", allow_empty=True),
        }
        for index, name in enumerate(names)
    ]

    spacing_raw = _exact_keys(
        info.get("physical_spacing"), {"x", "y", "z"}, field="physical_spacing"
    )
    units_raw = _exact_keys(
        metadata.get("spacing_units"), {"x", "y", "z"}, field="metadata.spacing_units"
    )
    spacing: dict[str, dict[str, Any]] = {}
    for axis in ("x", "y", "z"):
        value = spacing_raw[axis]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"invalid viewer info physical_spacing.{axis}")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(f"invalid viewer info physical_spacing.{axis}")
        spacing[axis] = {
            "value": numeric,
            "unit": _strict_string(units_raw[axis], field=f"metadata.spacing_units.{axis}"),
        }

    viewer_raw = info.get("viewer")
    viewer: dict[str, Any] = dict(viewer_raw) if isinstance(viewer_raw, dict) else {}
    top_level_defaults = info.get("display_defaults")
    viewer_defaults = viewer.get("display_defaults")
    if isinstance(top_level_defaults, dict):
        display_defaults: dict[str, Any] = dict(top_level_defaults)
    elif isinstance(viewer_defaults, dict):
        display_defaults = dict(viewer_defaults)
    else:
        display_defaults = {}
    default_channels_raw = display_defaults.get("channels")
    if default_channels_raw is None:
        default_channels_raw = list(range(min(axis_sizes["C"], 3)))
    if not isinstance(default_channels_raw, list):
        raise ValueError("viewer info display default channels must be an array")
    default_channels: list[int] = []
    for channel in default_channels_raw:
        parsed = _strict_int(channel, field="display.default_channels")
        if parsed >= axis_sizes["C"] or parsed in default_channels:
            raise ValueError("viewer info display default channels are invalid")
        default_channels.append(parsed)

    return {
        "dims_order": dims_order,
        "axis_sizes": axis_sizes,
        "dtype": dtype,
        "scene": {"count": scene_count, "id": scene_id, "index": scene_index},
        "channels": channels,
        "spacing": spacing,
        "display": {
            "render_policy": _strict_string(
                viewer.get("render_policy", "scalar"), field="display.render_policy"
            ),
            "channel_mode": _strict_string(
                viewer.get("channel_mode", "composite" if axis_sizes["C"] > 1 else "single"),
                field="display.channel_mode",
            ),
            "default_channels": default_channels,
        },
    }


def _capabilities(info: dict[str, Any], semantics: dict[str, Any]) -> dict[str, bool]:
    viewer_raw = info.get("viewer")
    viewer: dict[str, Any] = dict(viewer_raw) if isinstance(viewer_raw, dict) else {}
    tile = isinstance(viewer.get("tile_scheme") or info.get("tile_scheme"), dict)
    atlas = semantics["axis_sizes"]["Z"] > 1 and isinstance(viewer.get("atlas_scheme"), dict)
    return {
        "atlas": atlas,
        "atlas_t": atlas,
        "lut": True,
        "ordered_channels": True,
        "slice": True,
        "thumbnail": True,
        # The embedded tile reader only has a proven selector contract for singleton
        # T/Z.  Non-singleton datasets are served via selector-aware slice/atlas paths.
        "tile": tile,
        "tile_t": tile and semantics["axis_sizes"]["T"] == 1,
        "tile_z": tile and semantics["axis_sizes"]["Z"] == 1,
    }


def _artifact_semantics_match(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Compare pixel semantics while keeping source-container scene provenance separate."""

    keys = {"dims_order", "axis_sizes", "dtype", "channels", "spacing"}
    return all(actual.get(key) == expected.get(key) for key in keys)


def derived_capabilities(info: dict[str, Any], source: dict[str, Any]) -> dict[str, bool] | None:
    """What a pyramid can be asked for, or None if it does not show what its source shows."""
    semantics = semantic_fingerprint(info)
    if not _artifact_semantics_match(semantics, source):
        return None
    return _capabilities(info, semantics)


def _effective_pyramid_spec(
    requested: PyramidSpec, semantics: dict[str, Any], reader: str
) -> PyramidSpec:
    """The requested spec with the format that keeps every plane of the source.

    In a plain BigTIFF ``imgcnv`` keeps a single plane of a stack, of a time series, and of the
    channels that bioio wrote to an OME-TIFF. Every other picture stays a plain BigTIFF, because
    the tiles of an OME-BigTIFF cannot be read one by one.
    """
    if requested.fmt != "auto" and (requested.fmt, reader) != ("bigtiff", "bioio"):
        return requested
    axes = semantics["axis_sizes"]
    several = axes["T"] > 1 or axes["Z"] > 1 or (reader == "bioio" and axes["C"] > 1)
    return replace(requested, fmt="ome-bigtiff" if several else "bigtiff")


def manifest_statement(
    semantics: dict[str, Any],
    *,
    reader: str,
    spec: PyramidSpec,
    source_sha256: str,
    source_size_bytes: int,
) -> dict[str, Any]:
    """All of a manifest that is known before the pyramid is made."""
    scene = semantics["scene"]
    return {
        "schema": SCHEMA,
        "conversion_contract": CONVERSION_CONTRACT,
        "conversion_spec": {
            "requested": asdict(spec),
            "effective": asdict(_effective_pyramid_spec(spec, semantics, reader)),
            "producer_revision": PRODUCER_REVISION,
            "converter_revision": CONVERTER_REVISION,
        },
        "producer": {
            "reader": reader,
            "series_count": scene["count"],
            "series_index": scene["index"],
            "series_name": scene["id"] or "",
        },
        "source": {"sha256": source_sha256, "size_bytes": source_size_bytes},
        "semantics": semantics,
    }


def encode_manifest(statement: dict[str, Any], artifact: Any, capabilities: Any) -> bytes:
    return encode_record({**statement, "artifact": artifact, "capabilities": capabilities})


def fits_readers(target: DerivativeTarget, statement: dict[str, Any]) -> bool:
    """Whether the manifest stays within what its readers accept, whatever the pyramid will be."""
    sha256 = "0" * 64
    artifact = {
        "basename": artifact_basename(target, sha256),
        "size_bytes": 2**63 - 1,
        "sha256": sha256,
    }
    semantics = statement["semantics"]
    capabilities = dict.fromkeys(_capabilities({}, semantics), False)  # longer than ``true``
    return (
        len(semantics["channels"]) <= MAX_MANIFEST_CHANNELS
        and len(encode_manifest(statement, artifact, capabilities)) <= MAX_MANIFEST_BYTES
    )


def read_manifest(
    target: DerivativeTarget, *, dir_fd: int | None = None
) -> tuple[bytes, dict[str, Any]]:
    """The published manifest, as bytes and parsed; ``dir_fd`` is its folder, if that is open.

    Only its ``artifact`` is checked: it is a pyramid of this resource.
    """
    path = manifest_path(target)
    payload = read_regular(
        path if dir_fd is None else path.name,
        label="derivative manifest",
        max_bytes=MAX_MANIFEST_BYTES,
        dir_fd=dir_fd,
    )
    manifest = parse_strict_json(payload)
    artifact = _exact_keys(
        manifest.get("artifact"), {"basename", "size_bytes", "sha256"}, field="artifact"
    )
    if artifact_digest(target, artifact["basename"]) != artifact["sha256"]:
        raise ValueError("invalid derivative manifest artifact.sha256")
    return payload, manifest
