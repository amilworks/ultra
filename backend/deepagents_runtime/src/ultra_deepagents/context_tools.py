from __future__ import annotations

import json
import logging
import math
import re
import shutil
from collections.abc import Iterable
from io import BufferedReader
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain.tools import ToolRuntime, tool

from ultra_deepagents.code_execution.git_staging import (
    GitStageError,
    GitStagingConfig,
    clone_repo_to_dir,
    repo_slug,
    validate_commit,
    validate_git_repo_url,
    validate_ref,
)
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run_folders import RunFolder, copy_open_file
from ultra_deepagents.tool_support import ToolFailure

logger = logging.getLogger(__name__)

# Uploads a mid-run steer attached, keyed by run id. AgentRunContext is frozen
# at run start, so files that arrive later need a second authority source —
# populated ONLY from control-plane steer rows (the trusted channel), never
# from ids the model produces in text. The worker event loop is single-
# threaded per process, so a plain dict is safe; entries are cleared when the
# run's execution ends.
_STEER_AUTHORIZED_FILE_IDS: dict[str, set[str]] = {}


def authorize_steer_files(run_id: str, file_ids: Iterable[str]) -> None:
    """Grant staging authority to uploads attached via a control-plane steer."""
    run_key = str(run_id or "").strip()
    if not run_key:
        return
    cleaned = {str(file_id or "").strip() for file_id in file_ids}
    cleaned.discard("")
    if not cleaned:
        return
    _STEER_AUTHORIZED_FILE_IDS.setdefault(run_key, set()).update(cleaned)


def steer_authorized_file_ids(run_id: str) -> frozenset[str]:
    return frozenset(_STEER_AUTHORIZED_FILE_IDS.get(str(run_id or "").strip(), ()))


def clear_steer_file_authorizations(run_id: str) -> None:
    _STEER_AUTHORIZED_FILE_IDS.pop(str(run_id or "").strip(), None)


def build_prior_artifact_manifest(context: AgentRunContext) -> dict[str, Any]:
    artifacts = []
    for descriptor in context.resource_descriptors:
        if str(descriptor.get("type") or "").strip() != "artifact":
            continue
        entry = _public_descriptor(descriptor)
        entry["access"] = (
            "remote_storage_uri"
            if str(entry.get("remote_storage_uri") or "").strip()
            else "stage_artifact_for_analysis"
        )
        artifacts.append(entry)
    return {
        "run_id": context.run_id,
        "thread_id": context.thread_id,
        "workspace_root": "/workspace",
        "artifact_root": "/outputs",
        "prior_artifacts": artifacts,
    }


def artifact_manifest_text(context: AgentRunContext) -> str:
    """Return durable prior-artifact context as compact JSON for the model."""
    return json.dumps(build_prior_artifact_manifest(context), indent=2, sort_keys=True)


def selected_upload_ids(context: AgentRunContext) -> list[str]:
    """The uploads a run may read: those of the request, then those of its steering messages."""
    return _unique_upload_file_ids(
        (*context.selected_file_ids, *sorted(steer_authorized_file_ids(context.run_id)))
    )


def stage_uploaded_files(
    context: AgentRunContext,
    *,
    upload_roots: Iterable[str | Path] = (),
    file_ids: Iterable[str] | str | None = None,
) -> dict[str, Any]:
    selected = selected_upload_ids(context)
    requested = _unique_upload_file_ids(file_ids if file_ids is not None else selected)
    selected_set = set(selected)
    rejected = [file_id for file_id in requested if file_id not in selected_set]
    if rejected:
        # The upload root is shared by workers, so a model-supplied id must never
        # become filesystem authority. Only ids catalog-authorized and stamped on
        # this run by the control plane may reach the host-side upload lookup.
        return {
            "ok": False,
            "error": "file_ids_not_selected",
            "staged_files": [],
            "missing_file_ids": [],
            "rejected_file_ids": rejected,
        }
    if not requested:
        return {
            "ok": False,
            "error": "no_file_ids",
            "staged_files": [],
            "missing_file_ids": [],
            "rejected_file_ids": [],
        }

    roots = resolved_upload_roots(upload_roots)
    staged_files: list[dict[str, Any]] = []
    missing: list[str] = []
    for file_id in requested:
        source = _find_uploaded_file(file_id, roots)
        if source is None:
            missing.append(file_id)
            continue
        target_name = _uploaded_original_name(source.name, file_id)
        name = f"staged_uploads/{_safe_path_token(file_id)}/{target_name}"
        staged_file = {"file_id": file_id, **_stage_upload(context, source, name)}
        if binding := _selected_resource_binding(context, file_id=file_id):
            staged_file.update(binding)
        staged_files.append(staged_file)

    return {
        "ok": len(staged_files) > 0 and not missing,
        "staged_files": staged_files,
        "missing_file_ids": missing,
        "rejected_file_ids": [],
    }


def stage_catalog_resources(
    context: AgentRunContext,
    *,
    upload_roots: Iterable[str | Path] = (),
    resources: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Copy readability-verified catalog resources into /workspace/staged_resources.

    ``resources`` are the control-plane-verified records (resource_id +
    original_name + source_type) returned by the resource-resolve endpoint, so
    the run owner's read access is already enforced there. Each resource is located
    in the shared upload store by id (same store ``stage_uploaded_files`` reads) and
    copied in — either a single-file blob OR a directory bundle (e.g. an OME-Zarr
    committed under ``bundles/{id}/``), which is staged as a whole tree
    (see :func:`_stage_upload`); resources with no locally stored
    file are reported under ``unavailable`` so the agent can fall back (e.g. to
    BisQue) instead of silently missing data. The resource id is re-validated against
    the safe id charset before it reaches any filesystem glob — defense-in-depth so
    the worker enforces its own invariant rather than trusting the upstream id shape.
    """
    roots = resolved_upload_roots(upload_roots)
    staged: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    for resource in resources:
        if not isinstance(resource, dict):
            continue
        resource_id = str(resource.get("resource_id") or "").strip()
        if not resource_id or not _safe_upload_file_id(resource_id):
            continue
        source = _find_uploaded_file(resource_id, roots)
        if source is None:
            unavailable.append(
                {
                    "resource_id": resource_id,
                    "original_name": _safe_path_token(str(resource.get("original_name") or "")),
                    "source_type": _bounded_metadata_string(resource.get("source_type"), 512),
                    "reason": "file_not_in_upload_store",
                }
            )
            continue
        target_name = _uploaded_original_name(source.name, resource_id)
        name = f"staged_resources/{_safe_path_token(resource_id)}/{target_name}"
        staged_resource = {
            "resource_id": resource_id,
            "original_name": target_name,
            **_stage_upload(context, source, name),
        }
        staged_resource.update(_catalog_resource_binding(resource, resource_id=resource_id))
        staged.append(staged_resource)
    return {
        "ok": len(staged) > 0,
        "staged_resources": staged,
        "unavailable": unavailable,
    }


def staged_upload_id(context: AgentRunContext, file: Path) -> str:
    """The id of the upload that a file of the run was copied from. Empty for any other file."""
    workspace = RunFolder(context.workspace_root).path
    if file.is_relative_to(workspace):
        match file.relative_to(workspace).parts:
            case ("staged_uploads" | "staged_resources", upload_id, _, *_):
                return upload_id
    return ""


def stage_git_repo(
    context: AgentRunContext,
    *,
    repo_url: str,
    ref: str = "",
    commit: str = "",
    config: GitStagingConfig,
) -> dict[str, Any]:
    """Clone an allowlisted public Git repo into /workspace/staged_repos/<slug>.

    Runs host-side in the worker (which has controlled egress); the model then
    runs the staged code in the sandbox (isolated by default — sandbox_network="none").
    All trust-boundary controls (https-only, host allowlist, no credentials,
    pinned/depth/size caps) live in :mod:`ultra_deepagents.code_execution.git_staging`.
    """
    if not config.enabled:
        return {"ok": False, "error": "git_staging_disabled"}
    try:
        url = validate_git_repo_url(repo_url, allowed_hosts=config.allowed_hosts)
        clean_ref = validate_ref(ref)
        clean_commit = validate_commit(commit)
    except GitStageError as exc:
        return {"ok": False, "error": exc.code, "message": exc.message}

    name = f"staged_repos/{repo_slug(url)}"
    workspace = RunFolder(context.workspace_root)
    try:
        with workspace.replace(name) as new:
            info = clone_repo_to_dir(url, new, ref=clean_ref, commit=clean_commit, config=config)
    except GitStageError as exc:
        # What git says can hold the path of the clone on this host.
        message = exc.message.replace(str(new), f"/workspace/{name}")
        return {"ok": False, "error": exc.code, "message": message, "repo_url": url}

    return {
        "ok": True,
        "repo_url": url,
        "ref": clean_ref or None,
        "resolved_commit": info["resolved_commit"],
        "file_count": info["file_count"],
        "total_bytes": info["total_bytes"],
        "staged_path": str(workspace.path / name),
        "sandbox_path": f"/workspace/{name}",
    }


def stage_git_repo_for_analysis_text(
    context: AgentRunContext,
    *,
    repo_url: str,
    ref: str = "",
    commit: str = "",
    config: GitStagingConfig,
) -> str:
    """Return model-visible git staging output with sandbox paths only."""
    return json.dumps(
        _public_stage_result(
            stage_git_repo(context, repo_url=repo_url, ref=ref, commit=commit, config=config)
        ),
        indent=2,
        sort_keys=True,
    )


def stage_artifact(
    context: AgentRunContext, *, artifact_id: str = "", path: str = ""
) -> dict[str, Any]:
    descriptor = _find_artifact_descriptor(context, artifact_id=artifact_id, path=path)
    if descriptor is None:
        return {
            "ok": False,
            "error": "artifact_not_found",
            "artifact_id": artifact_id,
            "path": path,
        }

    artifact = _public_descriptor(descriptor)
    try:
        source_name, source = _open_artifact(context, descriptor)
    except ToolFailure as failure:
        return {"ok": False, "error": failure.code, "artifact": artifact}

    run_id = _safe_path_token(str(descriptor.get("run_id") or "prior_run"))
    name = f"staged_artifacts/{run_id}/{_safe_path_token(source_name) or 'artifact'}"
    workspace = RunFolder(context.workspace_root)
    with source, workspace.replace(name) as new:
        copy_open_file(source, new)
    return {
        "ok": True,
        "artifact": artifact,
        "staged_path": str(workspace.path / name),
        "sandbox_path": f"/workspace/{name}",
    }


def stage_artifact_for_analysis_text(
    context: AgentRunContext,
    *,
    artifact_id: str = "",
    path: str = "",
) -> str:
    """Return model-visible artifact staging output with sandbox paths only."""
    return json.dumps(
        _public_stage_result(stage_artifact(context, artifact_id=artifact_id, path=path)),
        indent=2,
        sort_keys=True,
    )


def stage_uploaded_files_for_analysis_text(
    context: AgentRunContext,
    *,
    upload_roots: Iterable[str | Path] = (),
    file_ids: Iterable[str] | str | None = None,
) -> str:
    """Return model-visible upload staging output with sandbox paths only."""
    return json.dumps(
        _public_stage_result(
            stage_uploaded_files(context, upload_roots=upload_roots, file_ids=file_ids)
        ),
        indent=2,
        sort_keys=True,
    )


@tool
def artifact_manifest(runtime: ToolRuntime[AgentRunContext]) -> str:
    """List prior durable artifacts available to this run with IDs, paths, types, and checksums."""
    return artifact_manifest_text(runtime.context)


@tool
def stage_artifact_for_analysis(
    runtime: ToolRuntime[AgentRunContext],
    artifact_id: str = "",
    path: str = "",
) -> str:
    """Copy a prior artifact into /workspace/staged_artifacts so execute() code can read or modify it."""
    return stage_artifact_for_analysis_text(runtime.context, artifact_id=artifact_id, path=path)


def build_context_tools(upload_roots: Iterable[str | Path] = ()) -> list[Any]:
    resolved_upload_roots = tuple(upload_roots)

    @tool
    def stage_uploaded_files_for_analysis(
        runtime: ToolRuntime[AgentRunContext],
        file_ids: list[str] | str | None = None,
    ) -> str:
        """Copy selected uploaded files into /workspace/staged_uploads so execute() code can analyze them."""
        return stage_uploaded_files_for_analysis_text(
            runtime.context,
            upload_roots=resolved_upload_roots,
            file_ids=file_ids,
        )

    return [artifact_manifest, stage_artifact_for_analysis, stage_uploaded_files_for_analysis]


def build_git_tools(config: GitStagingConfig) -> list[Any]:
    """Tool surface for cloning an allowlisted public Git repo into the sandbox."""

    @tool
    def stage_git_repo_for_analysis(
        runtime: ToolRuntime[AgentRunContext],
        repo_url: str,
        ref: str = "",
        commit: str = "",
    ) -> str:
        """Clone a public Git repo (HTTPS, allowlisted host) into /workspace/staged_repos/<name> so execute() code can run that codebase on staged uploads/artifacts. Optionally pin ref (branch/tag) or commit (full SHA); the resolved commit SHA is returned for reproducibility. Public repos only — no credentials are sent."""
        return stage_git_repo_for_analysis_text(
            runtime.context,
            repo_url=repo_url,
            ref=ref,
            commit=commit,
            config=config,
        )

    return [stage_git_repo_for_analysis]


def _find_artifact_descriptor(
    context: AgentRunContext,
    *,
    artifact_id: str = "",
    path: str = "",
) -> dict[str, Any] | None:
    target_artifact_id = artifact_id.strip()
    target_path = path.strip()
    for descriptor in context.resource_descriptors:
        if str(descriptor.get("type") or "").strip() != "artifact":
            continue
        if (
            target_artifact_id
            and str(descriptor.get("artifact_id") or "").strip() == target_artifact_id
        ):
            return dict(descriptor)
        if target_path:
            candidate_paths = {
                str(descriptor.get("path") or "").strip(),
                str(descriptor.get("source_path") or "").strip(),
            }
            if target_path in candidate_paths:
                return dict(descriptor)
    return None


def _open_artifact(
    context: AgentRunContext, descriptor: dict[str, Any]
) -> tuple[str, BufferedReader]:
    """The name and the file of an artifact, by the path it was announced with, or else by its place
    in the folder of its run. No link is followed below the folder that holds all runs."""
    runs = RunFolder(Path(context.artifact_root).parent)
    announced = descriptor.get("source_path") or ""
    in_the_run = f"{descriptor.get('run_id') or ''}/{descriptor.get('path') or ''}"
    code = "artifact_source_not_resolved"
    for path in (announced, in_the_run):
        try:
            name = (runs.path / path).relative_to(runs.path)
            return name.name, runs.open(str(name))
        except ValueError:  # this is no path to a file of a run
            continue
        except OSError as error:
            code = "artifact_file_missing"
            logger.warning(
                "The file of an artifact cannot be opened.",
                extra={"run_id": context.run_id, "file": path, "error": str(error)},
            )
    raise ToolFailure(code)


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _public_descriptor(descriptor: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "type",
        "artifact_id",
        "output_id",
        "run_id",
        "kind",
        "title",
        "path",
        "relative_path",
        "mime_type",
        "size_bytes",
        "sha256",
        "tool_name",
        "deepagents_path",
        "remote_storage_uri",
    }
    return {key: value for key, value in descriptor.items() if key in allowed}


def _public_stage_result(result: dict[str, Any]) -> dict[str, Any]:
    public: dict[str, Any] = {}
    for key, value in result.items():
        if key in {"source_path", "storage_uri"}:
            continue
        if key == "artifact" and isinstance(value, dict):
            public[key] = _public_descriptor(value)
            continue
        if key in {"staged_files", "staged_resources"} and isinstance(value, list):
            public[key] = [_public_staged_file(item) for item in value if isinstance(item, dict)]
            continue
        if key == "staged_path":
            public[key] = _sandbox_path_or_value(result, value)
            continue
        public[key] = value
    return public


def _public_staged_file(item: dict[str, Any]) -> dict[str, Any]:
    public: dict[str, Any] = {}
    for key, value in item.items():
        if key in {"source_path", "storage_uri"}:
            continue
        if key == "staged_path":
            public[key] = _sandbox_path_or_value(item, value)
            continue
        public[key] = value
    return public


def _sandbox_path_or_value(payload: dict[str, Any], fallback: Any) -> Any:
    sandbox_path = str(payload.get("sandbox_path") or "").strip()
    if sandbox_path.startswith("/workspace/") or sandbox_path.startswith("/outputs/"):
        return sandbox_path
    return fallback


def _safe_path_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")


def _unique_upload_file_ids(file_ids: Iterable[str] | str) -> list[str]:
    if isinstance(file_ids, str):
        file_ids = _parse_upload_file_ids(file_ids)
    seen: set[str] = set()
    unique: list[str] = []
    for raw in file_ids:
        file_id = str(raw or "").strip()
        if not file_id or file_id in seen or not _safe_upload_file_id(file_id):
            continue
        seen.add(file_id)
        unique.append(file_id)
    return unique


def _safe_upload_file_id(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.:-]+", value))


def _selected_resource_binding(
    context: AgentRunContext,
    *,
    file_id: str,
) -> dict[str, Any]:
    """Return the bounded catalog binding stamped on this selected run input.

    The control plane is authoritative for the top-level checksum and byte size.
    """
    for descriptor in context.resource_descriptors:
        if str(descriptor.get("type") or "").strip() != "selected_resource":
            continue
        if str(descriptor.get("binding_schema") or "").strip() != "ultra.selected_resource.v1":
            continue
        if str(descriptor.get("authority") or "").strip() != "control_resource_catalog":
            continue
        resource_id = str(descriptor.get("resource_id") or "").strip()
        descriptor_file_id = str(descriptor.get("file_id") or "").strip()
        if resource_id != file_id or descriptor_file_id != file_id:
            continue

        return _bounded_catalog_binding(
            descriptor,
            resource_id=resource_id,
            binding_schema="ultra.selected_resource.v1",
        )
    return {}


def uploaded_file_name(context: AgentRunContext, file_id: str) -> str:
    """The name of a selected upload as its staged copy has it."""
    binding = _selected_resource_binding(context, file_id=file_id)
    return str(binding.get("original_name") or file_id)


def _catalog_resource_binding(resource: dict[str, Any], *, resource_id: str) -> dict[str, Any]:
    """Project a run-resolved catalog record into a bounded staging binding."""
    return _bounded_catalog_binding(
        resource,
        resource_id=resource_id,
        binding_schema="ultra.catalog_resource.v1",
    )


def _bounded_catalog_binding(
    descriptor: dict[str, Any],
    *,
    resource_id: str,
    binding_schema: str,
) -> dict[str, Any]:
    binding: dict[str, Any] = {
        "resource_id": resource_id,
        "binding_schema": binding_schema,
        "binding_authority": "control_resource_catalog",
    }
    sha256 = str(descriptor.get("sha256") or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", sha256):
        binding["sha256"] = sha256
    # A directory identity is catalog authority only when it is bound to the
    # same immutable top-level digest. Reconstruct the closed object instead of
    # forwarding arbitrary nested fields from a legacy/malformed descriptor.
    tree_identity = _bounded_tree_identity(descriptor.get("tree_identity"), sha256)
    if tree_identity:
        binding["tree_identity"] = tree_identity
    size_bytes = _safe_nonnegative_int(descriptor.get("size_bytes"))
    if size_bytes is not None:
        binding["size_bytes"] = size_bytes
    original_name = _bounded_metadata_string(descriptor.get("original_name"), 512)
    if original_name:
        binding["original_name"] = _safe_path_token(original_name) or "upload"
    for key in ("content_type", "resource_kind", "source_type"):
        value = _bounded_metadata_string(descriptor.get(key), 512)
        if value:
            binding[key] = value
    metadata = _public_selected_resource_metadata(descriptor.get("metadata"))
    if metadata:
        binding["metadata"] = metadata
    return binding


def _bounded_tree_identity(value: Any, expected_sha256: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        return {}
    manifest_sha256 = str(value.get("tree_manifest_sha256") or "").strip().lower()
    if manifest_sha256 != expected_sha256:
        return {}
    expected = {
        "schema": "ultra.resource-tree-identity.v1",
        "authority": "control_resource_catalog",
        "canonical_json_schema": "ultra.canonical-json.v1",
        "tree_manifest_schema": "ultra.tree-manifest.v1",
        "tree_manifest_path": ".ultra/tree-manifest.json",
        "tree_manifest_sha256": expected_sha256,
        "scope": "all_regular_files_except_tree_manifest",
    }
    if any(
        str(value.get(key) or "").strip() != expected_value
        for key, expected_value in expected.items()
    ):
        return {}
    return expected


def _public_selected_resource_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    public: dict[str, Any] = {}
    source = _safe_owner_declaration(value.get("source"), max_length=1024)
    if source:
        public["source"] = source
    for key in ("caption", "description"):
        scalar = _bounded_metadata_scalar(value.get(key), max_string=4096)
        if scalar is not None:
            public[key] = scalar
    descriptors = _bounded_string_list(value.get("scientific_descriptors"), max_items=256)
    if descriptors:
        public["scientific_descriptors"] = descriptors
    return public


def _bounded_metadata_string(value: Any, max_length: int) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > max_length:
        return ""
    return value


def _bounded_metadata_scalar(value: Any, *, max_string: int) -> Any | None:
    if isinstance(value, str):
        return _bounded_metadata_string(value, max_string) or None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _bounded_string_list(value: Any, *, max_items: int) -> list[str]:
    if not isinstance(value, list | tuple) or not value or len(value) > max_items:
        return []
    items = [_bounded_metadata_string(item, 512) for item in value]
    if any(not item for item in items):
        return []
    return items


def _safe_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    return None


def _safe_public_metadata_uri(value: Any) -> str:
    raw = _bounded_metadata_string(value, 4096)
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return ""
    return raw


def _safe_owner_declaration(value: Any, *, max_length: int) -> str:
    text = _bounded_metadata_string(value, max_length)
    if not text or any(character in text for character in "\r\n\t"):
        return ""
    lowered = text.lower()
    sensitive_phrases = (
        "password",
        "api key",
        "api_key",
        "access token",
        "bearer ",
        "secret",
        "credential",
        "confidential",
        "proprietary",
        "non-disclosure",
        "nondisclosure",
        "do not distribute",
        "private license",
        "license agreement",
        "license text",
        "commercial terms",
        "vendor terms",
        "eula",
    )
    if any(phrase in lowered for phrase in sensitive_phrases):
        return ""
    if "://" in text or lowered.startswith("www."):
        return _safe_public_metadata_uri(text)
    return text


def _parse_upload_file_ids(value: str) -> list[str]:
    stripped = value.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item is not None]
    if "," in stripped:
        return [token.strip() for token in stripped.split(",") if token.strip()]
    return [stripped]


def resolved_upload_roots(upload_roots: Iterable[str | Path]) -> tuple[Path, ...]:
    roots: list[Path] = []
    repo_root = Path(__file__).resolve().parents[4]
    for raw in upload_roots:
        value = str(raw or "").strip()
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = repo_root / path
        resolved = path.resolve()
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _find_uploaded_file(file_id: str, roots: tuple[Path, ...]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        # Single-file blob committed at the top of the upload root (the common case).
        for pattern in (file_id, f"{file_id}__*", f"{file_id}.*"):
            for candidate in sorted(root.glob(pattern)):
                path = candidate.expanduser().resolve()
                if path.is_file() and _is_under(path, root):
                    return path
        # Directory BUNDLE (e.g. an OME-Zarr: .zattrs/.zgroup + a multiscale chunk tree)
        # committed under {root}/bundles/{id}/{name}/ by the upload-bundle finalize path.
        # Without this branch every directory-format upload is invisible to staging and
        # reports "file_not_in_upload_store" even though the data is present on disk.
        bundles_root = (root / "bundles").resolve()
        bundle_dir = (root / "bundles" / file_id).resolve()
        if (
            bundle_dir.is_dir()
            and bundle_dir != bundles_root
            and _is_under(bundle_dir, bundles_root)
        ):
            members = sorted(p for p in bundle_dir.iterdir() if not p.name.startswith("."))
            # A bundle wraps exactly one member (the <name>.ome.zarr root); return that so the
            # staged tree is the zarr root itself, not an extra wrapper dir.
            if len(members) == 1:
                member = members[0].resolve()
                if _is_under(member, root):
                    return member
            return bundle_dir
    return None


def _uploaded_original_name(filename: str, file_id: str) -> str:
    prefix = f"{file_id}__"
    if filename.startswith(prefix):
        return _safe_path_token(filename[len(prefix) :]) or "upload"
    return _safe_path_token(filename) or "upload"


def _stage_upload(context: AgentRunContext, source: Path, name: str) -> dict[str, str]:
    """Copy an upload into the workspace: a file, or a folder such as an OME-Zarr as a whole."""
    workspace = RunFolder(context.workspace_root)
    is_folder = source.is_dir()
    with workspace.replace(name) as new:
        if is_folder:
            shutil.copytree(source, new)
        else:
            shutil.copy2(source, new)
    return {
        "source_path": str(source),
        "staged_path": str(workspace.path / name),
        "sandbox_path": f"/workspace/{name}",
        "kind": "directory" if is_folder else "file",
    }
