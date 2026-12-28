"""Strict, source-bound publication for derived image pyramids.

The stable ``__pyramid.manifest.json`` file is the commit record.  Artifacts are
immutable, digest-named files in the same directory; a reader must never infer a
derivative from the legacy ``__pyramid.tif`` path alone.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
import stat
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.derivatives.errors import (
    DerivativeJobError,
    DeterministicDerivativeError,
    TransientDerivativeError,
    is_transient_io_error,
)
from ultra_deepagents.derivatives.files import (
    FileIdentity,
    current_identity,
    digest_file,
    digest_open_file,
    encode_record,
    fsync_directory,
    open_regular,
    parse_strict_json,
    read_regular,
    same_open_file,
    write_atomic,
    write_new,
)
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock, work_lock
from ultra_deepagents.safe_storage import open_directory_chain_no_follow

SCHEMA_V1 = "ultra.image-derived-pyramid-manifest.v1"
SCHEMA_V2 = "ultra.image-derived-pyramid-manifest.v2"
# Reader support lands before writers advance the public contract. Keeping the
# rollout writer on v1 lets independently deployed edge readers consume every
# new artifact; forced-delivery identity lives in a private publication record.
SCHEMA = SCHEMA_V1
SUPPORTED_SCHEMAS = frozenset({SCHEMA_V1, SCHEMA_V2})
CONVERSION_CONTRACT = "ultra.image-pyramid.v1"
FORCE_RECORD_SCHEMA = "ultra.image-pyramid-force-record.v1"
PUBLICATION_JOURNAL_SCHEMA_V1 = "ultra.image-pyramid-publication-journal.v1"
PUBLICATION_JOURNAL_SCHEMA_V2 = "ultra.image-pyramid-publication-journal.v2"
MAX_MANIFEST_BYTES = 1 << 20
MAX_MANIFEST_CHANNELS = 4096
PRODUCER_REVISION = "ultra-deepagents.image-pyramid-publisher.v1"
CONVERTER_REVISION = "libbioimage.imgcnv-pyramid.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_PYRAMID_COMPRESSIONS = frozenset({"none", "packbits", "lzw", "jpeg", "zip", "lzma", "jxr"})
_PYRAMID_LAYOUTS = frozenset({"subdirs", "topdirs"})
_PYRAMID_FORMATS = frozenset({"bigtiff", "ome-bigtiff"})

ViewerInfoFn = Callable[[str], dict[str, Any]]
ProduceFn = Callable[[str], dict[str, Any]]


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


def _publication_request(value: Any) -> dict[str, str]:
    request = _exact_keys(value, {"force_id"}, field="request")
    force_id = _strict_string(request["force_id"], field="request.force_id", allow_empty=True)
    if force_id and _FORCE_ID_RE.fullmatch(force_id) is None:
        raise ValueError("invalid derivative manifest request.force_id")
    return {"force_id": force_id}


def pyramid_target(destination: Path, source: Path) -> DerivativeTarget:
    """The resource whose pyramid is published as ``<root>/derived/<resource id>__pyramid.tif``."""
    resource_id = destination.name.removesuffix("__pyramid.tif")
    if not resource_id or resource_id == destination.name or destination.parent.name != "derived":
        raise DeterministicDerivativeError("publication_destination_invalid")
    return DerivativeTarget(destination.parent.parent, resource_id, source)


def _normalize_regular_file_permissions(path: Path, *, label: str) -> FileIdentity:
    descriptor, _ = open_regular(path, label=label)
    try:
        os.fchmod(descriptor, 0o644)
        identity = FileIdentity.of(os.fstat(descriptor))
    finally:
        os.close(descriptor)
    if current_identity(path, label=label) != identity:
        raise ValueError(f"{label} changed while setting permissions")
    return identity


def _open_digest_and_sync_regular_file(
    path: Path, *, label: str, expected_identity: FileIdentity
) -> tuple[int, int, str]:
    descriptor, identity = open_regular(path, label=label)
    try:
        if identity != expected_identity:
            raise ValueError(f"{label} changed before publication")
        digest = digest_open_file(descriptor)
        os.fsync(descriptor)
        if current_identity(path, label=label) != identity:
            raise ValueError(f"{label} changed before publication")
        return descriptor, identity.size_bytes, digest
    except Exception:
        os.close(descriptor)
        raise


@dataclass
class _ArtifactRecovery:
    artifact_path: Path
    link_path: Path | None
    descriptor: int
    identity: FileIdentity
    size_bytes: int
    sha256: str
    owns_descriptor: bool = False


@dataclass
class _ManifestSnapshot:
    payload: bytes
    artifact: _ArtifactRecovery


def _artifact_descriptor_matches(recovery: _ArtifactRecovery) -> bool:
    opened = os.fstat(recovery.descriptor)
    return (
        stat.S_ISREG(opened.st_mode)
        and FileIdentity.of(opened) == recovery.identity
        and opened.st_size == recovery.size_bytes
        and digest_open_file(recovery.descriptor) == recovery.sha256
        and FileIdentity.of(os.fstat(recovery.descriptor)) == recovery.identity
    )


def _artifact_recovery_tracks_target_quick(recovery: _ArtifactRecovery) -> bool:
    """Check the already-hashed generation without re-hashing while fenced."""

    try:
        opened = os.fstat(recovery.descriptor)
        return (
            stat.S_ISREG(opened.st_mode)
            and FileIdentity.of(opened) == recovery.identity
            and opened.st_size == recovery.size_bytes
            and recovery.link_path is not None
            and same_open_file(recovery.descriptor, recovery.link_path)
            and same_open_file(recovery.descriptor, recovery.artifact_path)
        )
    except (FileNotFoundError, ValueError):
        return False


def _recover_artifact_path_quick(recovery: _ArtifactRecovery) -> bool:
    """Restore a descriptor-retained artifact using identity already hashed earlier."""

    if recovery.link_path is None:
        return False
    try:
        opened = os.fstat(recovery.descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or FileIdentity.of(opened) != recovery.identity
            or opened.st_size != recovery.size_bytes
            or not same_open_file(recovery.descriptor, recovery.link_path)
        ):
            return False
        try:
            if same_open_file(recovery.descriptor, recovery.artifact_path):
                return True
        except (FileNotFoundError, ValueError):
            pass
        os.replace(recovery.link_path, recovery.artifact_path)
        recovery.link_path = None
        return same_open_file(recovery.descriptor, recovery.artifact_path)
    except (FileNotFoundError, ValueError):
        return False


def _retain_artifact_recovery_link_quick(
    recovery: _ArtifactRecovery,
    *,
    link_path: Path | None = None,
) -> None:
    """Retain an already content-verified artifact while the lifecycle lock is held."""

    if recovery.link_path is not None:
        if not _artifact_recovery_tracks_target_quick(recovery):
            raise ValueError("artifact recovery link changed")
        return
    opened = os.fstat(recovery.descriptor)
    if (
        not stat.S_ISREG(opened.st_mode)
        or FileIdentity.of(opened) != recovery.identity
        or opened.st_size != recovery.size_bytes
        or not same_open_file(recovery.descriptor, recovery.artifact_path)
    ):
        raise ValueError("artifact changed before recovery retention")
    candidates = (
        [link_path]
        if link_path is not None
        else [
            recovery.artifact_path.parent
            / f".{recovery.artifact_path.name}.recovery-{secrets.token_hex(12)}"
            for _attempt in range(10)
        ]
    )
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            os.link(recovery.artifact_path, candidate, follow_symlinks=False)
        except FileExistsError:
            continue
        recovery.link_path = candidate
        break
    if recovery.link_path is None:
        raise TransientDerivativeError("artifact_publication_unavailable")
    recovery.identity = FileIdentity.of(os.fstat(recovery.descriptor))
    if not _artifact_recovery_tracks_target_quick(recovery):
        recovery.link_path.unlink(missing_ok=True)
        recovery.link_path = None
        raise ValueError("artifact changed while retaining recovery link")


def _release_artifact_recovery(recovery: _ArtifactRecovery | None) -> None:
    if recovery is None:
        return
    if recovery.link_path is not None:
        with suppress(OSError):
            recovery.link_path.unlink(missing_ok=True)
        recovery.link_path = None
    if recovery.owns_descriptor and recovery.descriptor >= 0:
        os.close(recovery.descriptor)
        recovery.descriptor = -1


def _remove_superseded_artifact_quick(
    recovery: _ArtifactRecovery | None,
    *,
    current_artifact: Path,
) -> None:
    if recovery is None or recovery.artifact_path == current_artifact:
        return
    opened = os.fstat(recovery.descriptor)
    if (
        not stat.S_ISREG(opened.st_mode)
        or FileIdentity.of(opened) != recovery.identity
        or not same_open_file(recovery.descriptor, recovery.artifact_path)
    ):
        raise ValueError("superseded derivative artifact changed before reclamation")
    recovery.artifact_path.unlink()
    fsync_directory(recovery.artifact_path.parent)


def _refresh_retained_recovery_after_owned_replacement(recovery: _ArtifactRecovery) -> None:
    """Account for ctime changes caused by replacing one link we own.

    The descriptor content was fully hashed before the lifecycle fence. Replacing
    its public directory entry can change link count/ctime, but must not change
    its inode, size, or mtime. The private recovery link remains the authority.
    """

    if recovery.link_path is None:
        raise ValueError("artifact recovery link is unavailable")
    opened = os.fstat(recovery.descriptor)
    previous = recovery.identity
    current = FileIdentity.of(opened)
    if current._replace(ctime_ns=previous.ctime_ns) != previous:
        raise ValueError("artifact changed during owned replacement")
    if not stat.S_ISREG(opened.st_mode) or not same_open_file(
        recovery.descriptor, recovery.link_path
    ):
        raise ValueError("artifact recovery link changed during owned replacement")
    recovery.identity = current


def _open_publication_workspace(destination: Path) -> Path:
    """The private staging directory of one resource, empty of what a killed job left there."""
    upload_root = destination.parent.parent
    components = (".staging", _publication_resource_id(destination), "pyramid")
    with open_directory_chain_no_follow(upload_root, components, create=True):
        _cleanup_publication_workspace(destination)
    return upload_root.joinpath(*components)


def _force_record_matches(destination: Path, force_id: str, manifest_payload: bytes) -> bool:
    resource_id = _publication_resource_id(destination)
    try:
        with open_directory_chain_no_follow(
            destination.parent.parent,
            (".staging", resource_id, "pyramid"),
        ) as workspace_directory:
            payload = read_regular(
                "request.json",
                label="derivative force record",
                max_bytes=4096,
                dir_fd=workspace_directory,
            )
        record = _exact_keys(
            parse_strict_json(payload),
            {"schema", "force_id", "manifest_sha256"},
            field="force record",
        )
        return (
            record["schema"] == FORCE_RECORD_SCHEMA
            and _publication_request({"force_id": record["force_id"]})["force_id"] == force_id
            and record["manifest_sha256"] == hashlib.sha256(manifest_payload).hexdigest()
        )
    except FileNotFoundError:
        return False
    except OSError as exc:
        if is_transient_io_error(exc):
            raise TransientDerivativeError("manifest_io_unavailable") from exc
        return False
    except ValueError:
        return False


def _force_record_payload(force_id: str, manifest_sha256: str) -> bytes:
    if _SHA256_RE.fullmatch(manifest_sha256) is None:
        raise ValueError("invalid derivative force record manifest digest")
    return encode_record(
        {
            "schema": FORCE_RECORD_SCHEMA,
            "force_id": _publication_request({"force_id": force_id})["force_id"],
            "manifest_sha256": manifest_sha256,
        }
    )


def _write_force_record_at(
    workspace_directory: int,
    force_id: str,
    manifest_sha256: str,
) -> None:
    payload = _force_record_payload(force_id, manifest_sha256)
    write_new("request.tmp", payload, mode=0o600, dir_fd=workspace_directory)
    os.replace(
        "request.tmp",
        "request.json",
        src_dir_fd=workspace_directory,
        dst_dir_fd=workspace_directory,
    )
    os.fsync(workspace_directory)


def _write_force_record(destination: Path, force_id: str, manifest_payload: bytes) -> None:
    resource_id = _publication_resource_id(destination)
    try:
        with open_directory_chain_no_follow(
            destination.parent.parent,
            (".staging", resource_id, "pyramid"),
        ) as workspace_directory:
            _write_force_record_at(
                workspace_directory,
                force_id,
                hashlib.sha256(manifest_payload).hexdigest(),
            )
    except OSError as exc:
        raise TransientDerivativeError("manifest_io_unavailable") from exc


def _publication_artifact_basename(destination: Path, value: Any) -> str:
    basename = _strict_string(value, field="workspace artifact basename")
    pattern = re.compile(
        rf"^{re.escape(destination.stem)}\.sha256-[0-9a-f]{{64}}{re.escape(destination.suffix)}$"
    )
    if pattern.fullmatch(basename) is None or Path(basename).name != basename:
        raise ValueError("invalid publication workspace artifact basename")
    return basename


def _committed_manifest_state(
    destination: Path,
    derived_directory: int | None,
) -> tuple[str, bytes] | None:
    if derived_directory is None:
        return None
    manifest_name = destination.with_suffix(".manifest.json").name
    try:
        payload = read_regular(
            manifest_name,
            label="derivative manifest",
            max_bytes=MAX_MANIFEST_BYTES,
            dir_fd=derived_directory,
        )
    except FileNotFoundError:
        return None
    artifact = parse_strict_json(payload).get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("invalid committed derivative manifest artifact")
    return _publication_artifact_basename(destination, artifact.get("basename")), payload


def _cleanup_publication_workspace(destination: Path) -> None:
    """Reclaim one resource's exact crash journal and private staging paths."""

    upload_root = destination.parent.parent
    resource_id = _publication_resource_id(destination)
    try:
        with ExitStack() as stack:
            workspace_directory = stack.enter_context(
                open_directory_chain_no_follow(
                    upload_root,
                    (".staging", resource_id, "pyramid"),
                )
            )
            try:
                derived_directory: int | None = stack.enter_context(
                    open_directory_chain_no_follow(upload_root, ("derived",))
                )
            except FileNotFoundError:
                derived_directory = None

            journal: dict[str, Any] | None = None
            try:
                value = parse_strict_json(
                    read_regular(
                        "journal.json",
                        label="derivative publication journal",
                        max_bytes=4096,
                        dir_fd=workspace_directory,
                    )
                )
                schema = value.get("schema")
                journal_keys = {
                    "schema",
                    "artifact_basename",
                    "previous_artifact_basename",
                }
                if schema == PUBLICATION_JOURNAL_SCHEMA_V2:
                    journal_keys.update({"force_id", "manifest_sha256"})
                elif schema != PUBLICATION_JOURNAL_SCHEMA_V1:
                    raise ValueError("unsupported publication journal")
                journal = _exact_keys(
                    value,
                    journal_keys,
                    field="publication journal",
                )
                journal["artifact_basename"] = _publication_artifact_basename(
                    destination, journal["artifact_basename"]
                )
                previous = _strict_string(
                    journal["previous_artifact_basename"],
                    field="publication journal previous artifact",
                    allow_empty=True,
                )
                journal["previous_artifact_basename"] = (
                    _publication_artifact_basename(destination, previous) if previous else ""
                )
                if schema == PUBLICATION_JOURNAL_SCHEMA_V2:
                    journal["force_id"] = _publication_request({"force_id": journal["force_id"]})[
                        "force_id"
                    ]
                    manifest_sha256 = _strict_string(
                        journal["manifest_sha256"],
                        field="publication journal manifest digest",
                    )
                    if _SHA256_RE.fullmatch(manifest_sha256) is None:
                        raise ValueError("invalid publication journal manifest digest")
            except FileNotFoundError:
                journal = None

            committed_state: tuple[str, bytes] | None = None
            committed: str | None = None
            removed_public = False
            if journal is not None:
                # Only a durable crash journal authorizes public-artifact
                # recovery. All public operations remain anchored to the
                # verified derived-directory descriptor.
                committed_state = _committed_manifest_state(destination, derived_directory)
                committed = committed_state[0] if committed_state is not None else None
                for key in ("artifact_basename", "previous_artifact_basename"):
                    basename = str(journal[key])
                    if not basename or basename == committed or derived_directory is None:
                        continue
                    try:
                        os.unlink(basename, dir_fd=derived_directory)
                        removed_public = True
                    except FileNotFoundError:
                        pass
            if removed_public and derived_directory is not None:
                os.fsync(derived_directory)

            # A v2 journal durably binds a forced delivery to the public
            # manifest before publication begins. If a process dies after the
            # public manifest commit but before request.json, reconstruct that
            # private replay record before retiring the journal.
            if (
                journal is not None
                and journal["schema"] == PUBLICATION_JOURNAL_SCHEMA_V2
                and bool(journal["force_id"])
                and committed_state is not None
                and committed == journal["artifact_basename"]
                and hashlib.sha256(committed_state[1]).hexdigest() == journal["manifest_sha256"]
            ):
                try:
                    os.unlink("request.tmp", dir_fd=workspace_directory)
                except FileNotFoundError:
                    pass
                _write_force_record_at(
                    workspace_directory,
                    str(journal["force_id"]),
                    str(journal["manifest_sha256"]),
                )

            for name in (
                "artifact.tif",
                "artifact.tif.transcode.ome.tif",
                "manifest.tmp",
                "publish.link",
                "recovery.link",
                "journal.tmp",
                "journal.json",
                "request.tmp",
            ):
                try:
                    os.unlink(name, dir_fd=workspace_directory)
                except FileNotFoundError:
                    pass
            os.fsync(workspace_directory)
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        raise TransientDerivativeError("publication_recovery_unavailable") from exc


def _write_publication_journal(
    destination: Path,
    workspace: Path,
    artifact_path: Path,
    previous_artifact_path: Path | None,
    *,
    force_id: str,
    manifest_payload: bytes,
) -> None:
    payload = encode_record(
        {
            "schema": PUBLICATION_JOURNAL_SCHEMA_V2,
            "artifact_basename": _publication_artifact_basename(destination, artifact_path.name),
            "previous_artifact_basename": (
                _publication_artifact_basename(destination, previous_artifact_path.name)
                if previous_artifact_path is not None
                else ""
            ),
            "force_id": _publication_request({"force_id": force_id})["force_id"],
            "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
        }
    )
    temporary = workspace / "journal.tmp"
    write_new(temporary, payload, mode=0o600)
    os.replace(temporary, workspace / "journal.json")
    fsync_directory(workspace)


def _publication_resource_id(destination: Path) -> str:
    suffix = "__pyramid"
    if not destination.stem.endswith(suffix):
        raise ValueError("derivative destination does not match resource identity")
    resource_id = destination.stem[: -len(suffix)]
    if not resource_id or Path(resource_id).name != resource_id:
        raise ValueError("derivative destination does not match resource identity")
    return resource_id


def _read_semantic_viewer_info(
    viewer_info_fn: ViewerInfoFn,
    path: str,
    *,
    role: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        info = dict(viewer_info_fn(path))
    except DerivativeJobError:
        raise
    except Exception as exc:
        raise TransientDerivativeError(f"{role}_viewer_info_unavailable") from exc
    if not info:
        raise TransientDerivativeError(f"{role}_viewer_info_unavailable")
    if info.get("kind") == "unsupported" or info.get("decodable") is False:
        raise DeterministicDerivativeError("unsupported_source")
    try:
        return info, _semantic_fingerprint(info)
    except ValueError as exc:
        raise TransientDerivativeError(f"{role}_viewer_info_invalid") from exc


def _semantic_fingerprint(info: dict[str, Any]) -> dict[str, Any]:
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


def _pyramid_spec(value: Any, *, field: str, allow_auto_fmt: bool = False) -> dict[str, Any]:
    spec = _exact_keys(value, {"tile_size", "compression", "layout", "fmt"}, field=field)
    compression = _strict_string(spec["compression"], field=f"{field}.compression")
    layout = _strict_string(spec["layout"], field=f"{field}.layout")
    fmt = _strict_string(spec["fmt"], field=f"{field}.fmt")
    if compression not in _PYRAMID_COMPRESSIONS:
        raise ValueError(f"invalid derivative manifest {field}.compression")
    if layout not in _PYRAMID_LAYOUTS:
        raise ValueError(f"invalid derivative manifest {field}.layout")
    supported_formats = _PYRAMID_FORMATS | ({"auto"} if allow_auto_fmt else set())
    if fmt not in supported_formats:
        raise ValueError(f"invalid derivative manifest {field}.fmt")
    return {
        "tile_size": _strict_int(spec["tile_size"], field=f"{field}.tile_size", minimum=1),
        "compression": compression,
        "layout": layout,
        "fmt": fmt,
    }


def _conversion_spec(value: Any) -> dict[str, Any]:
    spec = _exact_keys(
        value,
        {"requested", "effective", "producer_revision", "converter_revision"},
        field="conversion_spec",
    )
    producer_revision = _strict_string(
        spec["producer_revision"], field="conversion_spec.producer_revision"
    )
    converter_revision = _strict_string(
        spec["converter_revision"], field="conversion_spec.converter_revision"
    )
    if producer_revision != PRODUCER_REVISION or converter_revision != CONVERTER_REVISION:
        raise ValueError("derivative manifest conversion revision is unsupported")
    return {
        "requested": _pyramid_spec(
            spec["requested"], field="conversion_spec.requested", allow_auto_fmt=True
        ),
        "effective": _pyramid_spec(spec["effective"], field="conversion_spec.effective"),
        "producer_revision": producer_revision,
        "converter_revision": converter_revision,
    }


def _producer(value: Any) -> dict[str, Any]:
    producer = _exact_keys(
        value,
        {"reader", "series_count", "series_index", "series_name"},
        field="producer",
    )
    count = _strict_int(producer["series_count"], field="producer.series_count", minimum=1)
    index = _strict_int(producer["series_index"], field="producer.series_index")
    if index >= count:
        raise ValueError("invalid derivative manifest producer series")
    return {
        "reader": _strict_string(producer["reader"], field="producer.reader"),
        "series_count": count,
        "series_index": index,
        "series_name": _strict_string(
            producer["series_name"], field="producer.series_name", allow_empty=True
        ),
    }


def _producer_from_source(
    info: dict[str, Any], semantics: dict[str, Any], reader: str
) -> dict[str, Any]:
    scene = semantics["scene"]
    metadata_raw = info.get("metadata")
    metadata: dict[str, Any] = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
    return _producer(
        {
            "reader": reader or str(metadata.get("reader") or "unknown"),
            "series_count": scene["count"],
            "series_index": scene["index"],
            "series_name": scene["id"] or "",
        }
    )


def _validate_manifest_shape(
    manifest: Any,
    *,
    destination: Path,
    source_sha256: str,
    source_size_bytes: int,
    semantics: dict[str, Any],
    conversion_spec: dict[str, Any],
    producer: dict[str, Any],
) -> tuple[Path, dict[str, Any], FileIdentity]:
    if not isinstance(manifest, dict):
        raise ValueError("invalid derivative manifest root")
    schema = manifest.get("schema")
    root_keys = {
        "schema",
        "conversion_contract",
        "conversion_spec",
        "producer",
        "source",
        "semantics",
        "artifact",
        "capabilities",
    }
    if schema == SCHEMA_V2:
        root_keys.add("request")
    elif schema != SCHEMA_V1:
        raise ValueError("unsupported derivative manifest contract")
    root = _exact_keys(manifest, root_keys, field="root")
    if (
        root["schema"] not in SUPPORTED_SCHEMAS
        or root["conversion_contract"] != CONVERSION_CONTRACT
    ):
        raise ValueError("unsupported derivative manifest contract")
    root["request"] = (
        _publication_request(root["request"]) if root["schema"] == SCHEMA_V2 else {"force_id": ""}
    )
    if _conversion_spec(root["conversion_spec"]) != conversion_spec:
        raise ValueError("derivative manifest conversion spec does not match request")
    if _producer(root["producer"]) != producer:
        raise ValueError("derivative manifest producer does not match source selection")

    source = _exact_keys(root["source"], {"sha256", "size_bytes"}, field="source")
    _strict_int(source["size_bytes"], field="source.size_bytes")
    if source["sha256"] != source_sha256 or source["size_bytes"] != source_size_bytes:
        raise ValueError("derivative manifest belongs to a different source generation")
    if root["semantics"] != semantics:
        raise ValueError("derivative manifest semantic fingerprint does not match source")

    artifact = _exact_keys(root["artifact"], {"basename", "size_bytes", "sha256"}, field="artifact")
    basename = _strict_string(artifact["basename"], field="artifact.basename")
    artifact_size = _strict_int(artifact["size_bytes"], field="artifact.size_bytes", minimum=1)
    artifact_sha256 = _strict_string(artifact["sha256"], field="artifact.sha256")
    if not _SHA256_RE.fullmatch(artifact_sha256):
        raise ValueError("invalid derivative manifest artifact.sha256")
    expected_basename = f"{destination.stem}.sha256-{artifact_sha256}{destination.suffix}"
    if basename != expected_basename or basename != os.path.basename(basename):
        raise ValueError("unsafe derivative manifest artifact basename")

    capabilities = _exact_keys(
        root["capabilities"],
        {
            "atlas",
            "atlas_t",
            "lut",
            "ordered_channels",
            "slice",
            "thumbnail",
            "tile",
            "tile_t",
            "tile_z",
        },
        field="capabilities",
    )
    if any(not isinstance(value, bool) for value in capabilities.values()):
        raise ValueError("invalid derivative manifest capabilities")

    artifact_path = destination.parent / basename
    actual_sha256, artifact_identity = digest_file(artifact_path, label="derivative artifact")
    if artifact_identity.size_bytes != artifact_size or actual_sha256 != artifact_sha256:
        raise ValueError("derivative artifact does not match manifest")
    return artifact_path, root, artifact_identity


def _load_replay(
    manifest_path: Path,
    *,
    destination: Path,
    source_sha256: str,
    source_size_bytes: int,
    semantics: dict[str, Any],
    conversion_spec: dict[str, Any],
    producer: dict[str, Any],
    required_force_id: str | None = None,
) -> tuple[Path, dict[str, Any], FileIdentity] | None:
    try:
        payload = read_regular(
            manifest_path, label="derivative manifest", max_bytes=MAX_MANIFEST_BYTES
        )
        validated = _validate_manifest_shape(
            parse_strict_json(payload),
            destination=destination,
            source_sha256=source_sha256,
            source_size_bytes=source_size_bytes,
            semantics=semantics,
            conversion_spec=conversion_spec,
            producer=producer,
        )
        if required_force_id is not None:
            if validated[1]["schema"] == SCHEMA_V2:
                if validated[1]["request"]["force_id"] != required_force_id:
                    return None
            elif not _force_record_matches(destination, required_force_id, payload):
                return None
        return validated
    except OSError as exc:
        if is_transient_io_error(exc):
            raise TransientDerivativeError("artifact_io_unavailable") from exc
        return None
    except ValueError:
        return None


def _prior_manifest_snapshot(
    manifest_path: Path,
    *,
    destination: Path,
) -> _ManifestSnapshot | None:
    """Retain a prior commit independently of replay compatibility.

    A source, reader, or conversion revision change must invalidate replay, but
    it must not orphan the artifact referenced by the prior commit. This parser
    trusts only the exact resource-bound digest basename and rehashes its bytes.
    """

    artifact_descriptor: int | None = None
    artifact_recovery: _ArtifactRecovery | None = None
    snapshot: _ManifestSnapshot | None = None
    try:
        payload = read_regular(
            manifest_path, label="derivative manifest", max_bytes=MAX_MANIFEST_BYTES
        )
        manifest = parse_strict_json(payload)
        schema = manifest.get("schema")
        root_keys = {
            "schema",
            "conversion_contract",
            "conversion_spec",
            "producer",
            "source",
            "semantics",
            "artifact",
            "capabilities",
        }
        if schema == SCHEMA_V2:
            root_keys.add("request")
        elif schema != SCHEMA_V1:
            raise ValueError("unsupported prior derivative manifest")
        root = _exact_keys(manifest, root_keys, field="prior root")
        if root["conversion_contract"] != CONVERSION_CONTRACT:
            raise ValueError("unsupported prior derivative contract")
        if schema == SCHEMA_V2:
            _publication_request(root["request"])
        source = _exact_keys(root["source"], {"sha256", "size_bytes"}, field="prior source")
        if (
            _SHA256_RE.fullmatch(_strict_string(source["sha256"], field="prior source.sha256"))
            is None
        ):
            raise ValueError("invalid prior source digest")
        _strict_int(source["size_bytes"], field="prior source.size_bytes")
        artifact = _exact_keys(
            root["artifact"],
            {"basename", "size_bytes", "sha256"},
            field="prior artifact",
        )
        artifact_size = _strict_int(
            artifact["size_bytes"], field="prior artifact.size_bytes", minimum=1
        )
        artifact_sha256 = _strict_string(artifact["sha256"], field="prior artifact.sha256")
        if _SHA256_RE.fullmatch(artifact_sha256) is None:
            raise ValueError("invalid prior artifact digest")
        basename = _strict_string(artifact["basename"], field="prior artifact.basename")
        expected_basename = f"{destination.stem}.sha256-{artifact_sha256}{destination.suffix}"
        if basename != expected_basename or Path(basename).name != basename:
            raise ValueError("unsafe prior artifact basename")
        artifact_path = destination.parent / basename
        artifact_identity = current_identity(artifact_path, label="prior derivative artifact")
        artifact_descriptor, artifact_size, artifact_sha256 = _open_digest_and_sync_regular_file(
            artifact_path,
            label="prior derivative artifact",
            expected_identity=artifact_identity,
        )
        if artifact_size != artifact["size_bytes"] or artifact_sha256 != artifact["sha256"]:
            raise ValueError("prior derivative artifact changed while retaining rollback")
        artifact_recovery = _ArtifactRecovery(
            artifact_path=artifact_path,
            link_path=None,
            descriptor=artifact_descriptor,
            identity=FileIdentity.of(os.fstat(artifact_descriptor)),
            size_bytes=artifact_size,
            sha256=artifact_sha256,
            owns_descriptor=True,
        )
        if not _artifact_descriptor_matches(artifact_recovery) or not same_open_file(
            artifact_descriptor, artifact_path
        ):
            raise ValueError("prior derivative artifact changed while retaining rollback")
        artifact_descriptor = None
        snapshot = _ManifestSnapshot(payload=payload, artifact=artifact_recovery)
        return snapshot
    except FileNotFoundError:
        return None
    except DerivativeJobError:
        raise
    except OSError as exc:
        if is_transient_io_error(exc):
            raise TransientDerivativeError("manifest_io_unavailable") from exc
        return None
    except ValueError:
        return None
    finally:
        if snapshot is None:
            _release_artifact_recovery(artifact_recovery)
            if artifact_descriptor is not None:
                os.close(artifact_descriptor)


def _restore_manifest_snapshot_quick(
    manifest_path: Path,
    snapshot: _ManifestSnapshot | None,
    *,
    current_artifact: _ArtifactRecovery | None,
) -> None:
    """Rollback a commit using descriptors whose content was verified before fencing."""

    restored_prior = False
    if snapshot is not None:
        try:
            restored_prior = _recover_artifact_path_quick(snapshot.artifact)
            if not restored_prior:
                raise ValueError("prior artifact recovery is no longer valid")
            write_atomic(manifest_path, snapshot.payload, infix="rollback-")
        except (OSError, ValueError):
            restored_prior = False
    if not restored_prior:
        manifest_path.unlink(missing_ok=True)
    if current_artifact is not None and (
        snapshot is None or current_artifact.artifact_path != snapshot.artifact.artifact_path
    ):
        try:
            if same_open_file(current_artifact.descriptor, current_artifact.artifact_path):
                current_artifact.artifact_path.unlink(missing_ok=True)
        except (FileNotFoundError, ValueError):
            pass
    fsync_directory(manifest_path.parent)


def _effective_pyramid_spec(
    requested: dict[str, Any], semantics: dict[str, Any], reader: str
) -> dict[str, Any]:
    effective = dict(requested)
    axes = semantics["axis_sizes"]
    multidimensional = axes["T"] > 1 or axes["Z"] > 1
    bioio_multidimensional = multidimensional or axes["C"] > 1
    if requested["fmt"] == "auto":
        effective["fmt"] = (
            "ome-bigtiff"
            if multidimensional or (reader == "bioio" and axes["C"] > 1)
            else "bigtiff"
        )
    elif requested["fmt"] == "bigtiff" and reader == "bioio" and bioio_multidimensional:
        effective["fmt"] = "ome-bigtiff"
    return effective


def _publication_conversion_spec(
    requested: dict[str, Any], semantics: dict[str, Any], reader: str
) -> dict[str, Any]:
    return {
        "requested": requested,
        "effective": _effective_pyramid_spec(requested, semantics, reader),
        "producer_revision": PRODUCER_REVISION,
        "converter_revision": CONVERTER_REVISION,
    }


def _prospective_manifest_size(
    *,
    destination: Path,
    conversion_spec: dict[str, Any],
    producer: dict[str, Any],
    source_sha256: str,
    source_size_bytes: int,
    semantics: dict[str, Any],
    request: dict[str, str],
) -> int:
    # False is one byte longer than true and max-int64 bounds artifact-size digits,
    # so this is an upper envelope for the final payload before conversion begins.
    capabilities = {
        key: False
        for key in (
            "atlas",
            "atlas_t",
            "lut",
            "ordered_channels",
            "slice",
            "thumbnail",
            "tile",
            "tile_t",
            "tile_z",
        )
    }
    digest = "0" * 64
    prospective = {
        "schema": SCHEMA,
        "conversion_contract": CONVERSION_CONTRACT,
        "conversion_spec": conversion_spec,
        "producer": producer,
        "source": {"sha256": source_sha256, "size_bytes": source_size_bytes},
        "semantics": semantics,
        "artifact": {
            "basename": f"{destination.stem}.sha256-{digest}{destination.suffix}",
            "size_bytes": 9_223_372_036_854_775_807,
            "sha256": digest,
        },
        "capabilities": capabilities,
    }
    if SCHEMA == SCHEMA_V2:
        prospective["request"] = request
    return len(encode_record(prospective))


def _run_strict_publication(
    target: DerivativeTarget,
    destination: Path,
    *,
    source_sha256: str,
    source_size_bytes: int,
    viewer_info_fn: ViewerInfoFn,
    source_viewer_info_fn: ViewerInfoFn | None,
    source_reader: str,
    conversion_spec: dict[str, Any],
    produce_fn: ProduceFn,
    workspace: Path,
    force: bool = False,
    force_id: str | None = None,
) -> dict[str, Any]:
    """Produce and atomically publish one source-bound derivative generation."""
    manifest_path = destination.with_suffix(".manifest.json")
    request = _publication_request({"force_id": force_id or ""})
    try:
        requested_spec = _pyramid_spec(
            conversion_spec,
            field="conversion_spec.requested",
            allow_auto_fmt=True,
        )
    except ValueError as exc:
        raise DeterministicDerivativeError("invalid_conversion_spec") from exc
    source_stat = target.verify_source(source_sha256, source_size_bytes)
    source_info, source_semantics = _read_semantic_viewer_info(
        source_viewer_info_fn or viewer_info_fn,
        str(target.source),
        role="source",
    )
    target.require_unchanged(source_stat)
    producer = _producer_from_source(source_info, source_semantics, source_reader)
    conversion_spec = _publication_conversion_spec(
        requested_spec,
        source_semantics,
        producer["reader"],
    )
    if (
        len(source_semantics["channels"]) > MAX_MANIFEST_CHANNELS
        or _prospective_manifest_size(
            destination=destination,
            conversion_spec=conversion_spec,
            producer=producer,
            source_sha256=source_sha256,
            source_size_bytes=source_size_bytes,
            semantics=source_semantics,
            request=request,
        )
        > MAX_MANIFEST_BYTES
    ):
        raise DeterministicDerivativeError("manifest_too_large")

    replay = None
    if not force or force_id is not None:
        replay = _load_replay(
            manifest_path,
            destination=destination,
            source_sha256=source_sha256,
            source_size_bytes=source_size_bytes,
            semantics=source_semantics,
            conversion_spec=conversion_spec,
            producer=producer,
            required_force_id=(force_id if force else None),
        )
    if replay is not None:
        replay_path, replay_manifest, replay_identity = replay
        try:
            replay_info = dict(viewer_info_fn(str(replay_path)))
            replay_semantics = _semantic_fingerprint(replay_info)
            replay_capabilities = _capabilities(replay_info, replay_semantics)
        except Exception:  # Invalid replay falls through to regeneration.
            replay_semantics = None
            replay_capabilities = None
        target.require_unchanged(source_stat)
        try:
            replay_generation_matches = (
                current_identity(replay_path, label="derivative artifact") == replay_identity
            )
        except OSError as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            replay_generation_matches = False
        except ValueError:
            replay_generation_matches = False
        if (
            not isinstance(replay_semantics, dict)
            or not _artifact_semantics_match(replay_semantics, source_semantics)
            or replay_capabilities != replay_manifest["capabilities"]
            or not replay_generation_matches
        ):
            replay = None
    if replay is not None:
        replay_path, _, replay_identity = replay
        with publication_lock(target):
            target.require_unchanged(source_stat)
            try:
                replay_current = (
                    current_identity(replay_path, label="derivative artifact") == replay_identity
                )
            except (FileNotFoundError, ValueError):
                replay_current = False
            if replay_current:
                return {
                    "resource_id": target.resource_id,
                    "derived_path": str(replay_path),
                    "manifest_path": str(manifest_path),
                    "status": "replayed",
                }

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = workspace / "artifact.tif"
    temp_path.touch(mode=0o600, exist_ok=False)
    manifest_temp: Path | None = None
    artifact_descriptor: int | None = None
    artifact_recovery: _ArtifactRecovery | None = None
    previous_manifest: _ManifestSnapshot | None = None
    publication_guard: Any | None = None
    publication_locked = False
    artifact_published = False
    publication_succeeded = False
    try:
        result = produce_fn(str(temp_path))
        if result.get("status") == "skipped_native_pyramid_no_manifest":
            with publication_lock(target):
                target.require_unchanged(source_stat)
                return result
        if result.get("source_reader") not in (None, producer["reader"]):
            raise DeterministicDerivativeError("producer_reader_mismatch")
        for result_key, producer_key in (
            ("series_count", "series_count"),
            ("series_index", "series_index"),
            ("series_name", "series_name"),
        ):
            if result_key in result and result[result_key] != producer[producer_key]:
                raise DeterministicDerivativeError("producer_scene_mismatch")
        effective_result = {
            key: result.get(key, conversion_spec["effective"][key])
            for key in ("tile_size", "compression", "layout", "fmt")
        }
        if (
            _pyramid_spec(
                effective_result,
                field="conversion_spec.effective",
            )
            != conversion_spec["effective"]
        ):
            raise DeterministicDerivativeError("effective_conversion_spec_mismatch")

        # Publication is fenced to the exact source generation observed before work.
        target.require_unchanged(source_stat)
        if not temp_path.exists():
            raise DeterministicDerivativeError("conversion_artifact_missing")
        try:
            artifact_identity = _normalize_regular_file_permissions(
                temp_path,
                label="temporary derivative artifact",
            )
        except OSError as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            raise DeterministicDerivativeError("conversion_artifact_changed") from exc
        derived_info, derived_semantics = _read_semantic_viewer_info(
            viewer_info_fn,
            str(temp_path),
            role="derived",
        )
        target.require_unchanged(source_stat)
        try:
            artifact_matches = (
                current_identity(temp_path, label="temporary derivative artifact")
                == artifact_identity
            )
        except OSError as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            artifact_matches = False
        if not artifact_matches:
            raise DeterministicDerivativeError("conversion_artifact_changed")
        if not _artifact_semantics_match(derived_semantics, source_semantics):
            raise DeterministicDerivativeError("derived_semantics_mismatch")

        try:
            artifact_descriptor, artifact_size, artifact_sha256 = (
                _open_digest_and_sync_regular_file(
                    temp_path,
                    label="temporary derivative artifact",
                    expected_identity=artifact_identity,
                )
            )
        except OSError as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            raise DeterministicDerivativeError("conversion_artifact_changed") from exc
        except ValueError as exc:
            raise DeterministicDerivativeError("conversion_artifact_changed") from exc
        artifact_path = destination.parent / (
            f"{destination.stem}.sha256-{artifact_sha256}{destination.suffix}"
        )
        manifest = {
            "schema": SCHEMA,
            "conversion_contract": CONVERSION_CONTRACT,
            "conversion_spec": conversion_spec,
            "producer": producer,
            "source": {
                "sha256": source_sha256,
                "size_bytes": source_size_bytes,
            },
            "semantics": source_semantics,
            "artifact": {
                "basename": artifact_path.name,
                "size_bytes": artifact_size,
                "sha256": artifact_sha256,
            },
            "capabilities": _capabilities(derived_info, derived_semantics),
        }
        if SCHEMA == SCHEMA_V2:
            manifest["request"] = request
        payload = encode_record(manifest)
        if len(payload) > MAX_MANIFEST_BYTES:
            raise DeterministicDerivativeError("manifest_too_large")
        previous_manifest = _prior_manifest_snapshot(
            manifest_path,
            destination=destination,
        )
        _write_publication_journal(
            destination,
            workspace,
            artifact_path,
            (previous_manifest.artifact.artifact_path if previous_manifest is not None else None),
            force_id=request["force_id"] if force else "",
            manifest_payload=payload,
        )
        manifest_temp = workspace / "manifest.tmp"
        try:
            write_new(manifest_temp, payload, mode=0o644)
        except OSError as exc:
            raise TransientDerivativeError("manifest_io_unavailable") from exc

        publication_guard = publication_lock(target)
        publication_guard.__enter__()
        publication_locked = True
        target.require_unchanged(source_stat)
        if previous_manifest is not None:
            try:
                _retain_artifact_recovery_link_quick(
                    previous_manifest.artifact,
                    link_path=workspace / "recovery.link",
                )
            except OSError as exc:
                if is_transient_io_error(exc):
                    raise TransientDerivativeError("artifact_io_unavailable") from exc
                raise DeterministicDerivativeError("immutable_artifact_conflict") from exc
            except ValueError as exc:
                raise DeterministicDerivativeError("immutable_artifact_conflict") from exc
        link_candidate = workspace / "publish.link"
        try:
            os.link(temp_path, link_candidate, follow_symlinks=False)
            if not same_open_file(artifact_descriptor, link_candidate):
                raise DeterministicDerivativeError("conversion_artifact_changed")

            # The staged descriptor was content-hashed before the lifecycle lock.
            # Replace any same-name entry with that exact inode rather than hashing
            # an existing artifact while deletion is waiting on this fence.
            os.replace(link_candidate, artifact_path)
            artifact_published = True
            if (
                previous_manifest is not None
                and previous_manifest.artifact.artifact_path == artifact_path
            ):
                _refresh_retained_recovery_after_owned_replacement(previous_manifest.artifact)
            if not same_open_file(artifact_descriptor, artifact_path):
                raise DeterministicDerivativeError("immutable_artifact_conflict")
        finally:
            link_candidate.unlink(missing_ok=True)
        try:
            fsync_directory(destination.parent)
        except OSError as exc:
            raise TransientDerivativeError("artifact_io_unavailable") from exc
        artifact_recovery = _ArtifactRecovery(
            artifact_path=artifact_path,
            link_path=temp_path,
            descriptor=artifact_descriptor,
            identity=FileIdentity.of(os.fstat(artifact_descriptor)),
            size_bytes=artifact_size,
            sha256=artifact_sha256,
        )
        if not _artifact_recovery_tracks_target_quick(artifact_recovery):
            raise DeterministicDerivativeError("conversion_artifact_changed")

        target.require_unchanged(source_stat)
        try:
            artifact_valid = (
                artifact_recovery is not None
                and _artifact_recovery_tracks_target_quick(artifact_recovery)
            )
        except OSError as exc:
            if is_transient_io_error(exc):
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            artifact_valid = False
        if not artifact_valid:
            raise DeterministicDerivativeError("conversion_artifact_changed")
        try:
            # The manifest is the commit record and therefore the final rename.
            os.replace(manifest_temp, manifest_path)
            manifest_temp = None
            target.require_unchanged(source_stat)
            try:
                artifact_valid = (
                    artifact_recovery is not None
                    and _artifact_recovery_tracks_target_quick(artifact_recovery)
                )
            except OSError as exc:
                raise TransientDerivativeError("artifact_io_unavailable") from exc
            if not artifact_valid:
                raise TransientDerivativeError("artifact_publication_changed")
            fsync_directory(destination.parent)
            # Keep rollout publications on the public v1 contract. The private
            # record is committed only after the manifest is durable, so it can
            # never authorize replay of an older manifest generation.
            _write_force_record(
                destination,
                request["force_id"] if force else "",
                payload,
            )
        except (DerivativeJobError, OSError, ValueError) as exc:
            if isinstance(exc, DerivativeJobError):
                raise
            if isinstance(exc, OSError) and is_transient_io_error(exc):
                raise TransientDerivativeError("manifest_io_unavailable") from exc
            raise DeterministicDerivativeError("conversion_artifact_changed") from exc

        publication_succeeded = True
        try:
            _remove_superseded_artifact_quick(
                previous_manifest.artifact if previous_manifest is not None else None,
                current_artifact=artifact_path,
            )
        except OSError as exc:
            raise TransientDerivativeError("artifact_reclamation_unavailable") from exc
        except ValueError as exc:
            raise DeterministicDerivativeError("immutable_artifact_conflict") from exc
        if publication_guard is not None:
            publication_guard.__exit__(None, None, None)
            publication_locked = False

        _cleanup_publication_workspace(destination)

        result.update(
            {
                "derived_path": str(artifact_path),
                "manifest_path": str(manifest_path),
                "status": "succeeded",
            }
        )
        return result
    finally:
        rollback_error: BaseException | None = None
        if publication_locked and publication_guard is not None:
            try:
                if artifact_published and not publication_succeeded:
                    _restore_manifest_snapshot_quick(
                        manifest_path,
                        previous_manifest,
                        current_artifact=artifact_recovery,
                    )
            except OSError as exc:
                rollback_error = TransientDerivativeError("manifest_rollback_unavailable")
                rollback_error.__cause__ = exc
            finally:
                publication_guard.__exit__(None, None, None)
                publication_locked = False
        if previous_manifest is not None:
            _release_artifact_recovery(previous_manifest.artifact)
        _release_artifact_recovery(artifact_recovery)
        if artifact_descriptor is not None:
            os.close(artifact_descriptor)
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)
        if manifest_temp is not None:
            with suppress(OSError):
                manifest_temp.unlink(missing_ok=True)
        with suppress(DerivativeJobError, OSError, ValueError):
            _cleanup_publication_workspace(destination)
        if rollback_error is not None:
            raise rollback_error


def run_strict_publication(
    *,
    resource_id: str,
    src_path: str,
    dst_path: str,
    source_sha256: str,
    source_size_bytes: int,
    viewer_info_fn: ViewerInfoFn,
    source_viewer_info_fn: ViewerInfoFn | None,
    source_reader: str,
    conversion_spec: dict[str, Any],
    produce_fn: ProduceFn,
    force: bool = False,
    force_id: str | None = None,
) -> dict[str, Any]:
    """Serialize work cross-process; fence only replay and final publication."""

    destination = Path(dst_path)
    target = pyramid_target(destination, Path(src_path))
    if target.resource_id != resource_id:
        raise DeterministicDerivativeError("publication_destination_invalid")
    with work_lock(target, "pyramid"):
        workspace = _open_publication_workspace(destination)
        return _run_strict_publication(
            target,
            destination,
            source_sha256=source_sha256,
            source_size_bytes=source_size_bytes,
            viewer_info_fn=viewer_info_fn,
            source_viewer_info_fn=source_viewer_info_fn,
            source_reader=source_reader,
            conversion_spec=conversion_spec,
            produce_fn=produce_fn,
            workspace=workspace,
            force=force,
            force_id=force_id,
        )
