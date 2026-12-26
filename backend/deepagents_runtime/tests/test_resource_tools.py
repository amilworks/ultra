"""Catalog resource search + staging tool tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from tool_harness import FakeControlPlane, call_tool
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import (
    _public_stage_result,
    stage_catalog_resources,
    stage_uploaded_files,
)
from ultra_deepagents.resources.tools import build_resource_tools

_SEARCH = "/v2/runs/run-now/resource-search"
_RESOLVE = "/v2/runs/run-now/resource-resolve"


def _context(tmp: Path) -> AgentRunContext:
    ws = tmp / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    return AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="proj",
        thread_id="thread-now",
        run_id="run-now",
        goal="plot the middle slice of the norm CT scans",
        workspace_root=str(ws),
        run_lease_worker_id="worker-a",
        run_lease_token="lease-secret",
    )


def _call(name: str, tmp: Path, /, **arguments: Any) -> dict[str, Any]:
    settings = RuntimeSettings(
        openai_base_url="http://localhost:8001/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_worker_token="trace-worker-secret",
    )
    tools = build_resource_tools(settings, upload_roots=(str(tmp / "uploads"),))
    return json.loads(call_tool(tools, name, _context(tmp), **arguments))


def _hit(resource_id: str, name: str) -> dict[str, str]:
    return {
        "resource_id": resource_id,
        "original_name": name,
        "source_type": "upload",
        "lens_url": f"https://ultra.example.edu/?view=lens&resource={resource_id}",
    }


def test_a_search_is_made_for_the_run_and_its_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    found = {"resources": [_hit("file_norm_ct", "norm_ct_1.tiff")], "total_count": 7}
    control = FakeControlPlane(monkeypatch, {_SEARCH: found})

    answer = _call("search_resources", tmp_path, query=" norm ", kind="image", source=" ", limit=20)

    assert answer == {"ok": True, **found}
    assert control.sent == [
        (f"http://control.test{_SEARCH}", {"query": "norm", "limit": 20, "kind": "image"})
    ]
    headers = control.requests[0].headers
    assert {name: value for name, value in headers.items() if name.startswith("x-ultra-")} == {
        "x-ultra-worker-token": "trace-worker-secret",
        "x-ultra-run-id": "run-now",
        "x-ultra-user-id": "user-1",
        "x-ultra-org-id": "org-1",
        "x-ultra-worker-id": "worker-a",
        "x-ultra-run-lease-token": "lease-secret",
    }


def test_a_search_has_a_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    control = FakeControlPlane(monkeypatch, {_SEARCH: {"resources": [], "total_count": 0}})

    _call("search_resources", tmp_path, source="bisque_import")
    for limit in (0, -5, 5000):
        _call("search_resources", tmp_path, limit=limit)

    assert [body for _, body in control.sent] == [
        {"query": "", "limit": 50, "source": "bisque_import"},
        {"query": "", "limit": 50},
        {"query": "", "limit": 1},
        {"query": "", "limit": 100},
    ]


@pytest.mark.parametrize(
    ("answer", "code", "message"),
    [
        ((401, {"error": "invalid worker token"}), "catalog_refused", "invalid worker token"),
        ((404, {"error": "not found"}), "catalog_refused", "not found"),
        ((501, {"error": "no catalog here"}), "catalog_refused", "no catalog here"),
        ((500, {"error": "internal error"}), "catalog_unavailable", "internal error"),
        ((503, {"error": "starting"}), "catalog_unavailable", "starting"),
        (
            httpx.ConnectError("http://control.test refused"),
            "catalog_unavailable",
            "No answer from the control plane (ConnectError)",
        ),
        (
            httpx.ReadTimeout("http://control.test is slow"),
            "catalog_unavailable",
            "The control plane did not answer in time",
        ),
    ],
)
@pytest.mark.parametrize(
    ("name", "path", "arguments"),
    [
        ("search_resources", _SEARCH, {}),
        ("stage_resource_for_analysis", _RESOLVE, {"resource_ids": "file_a"}),
    ],
)
def test_a_failure_says_whether_the_catalog_refused_or_could_not_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    path: str,
    arguments: dict[str, str],
    answer: Any,
    code: str,
    message: str,
) -> None:
    FakeControlPlane(monkeypatch, {path: answer})

    assert _call(name, tmp_path, **arguments) == {
        "ok": False,
        "error": code,
        "message": message,
        "retryable": code == "catalog_unavailable",
    }


@pytest.mark.parametrize(
    "resource_ids", ["file_a, file_gone", '["file_a", "file_gone"]', ["file_a", " file_gone "]]
)
def test_staging_copies_what_the_owner_may_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resource_ids: Any
) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "file_a__a.tiff").write_bytes(b"TIFF")
    readable = [_hit("file_a", "a.tiff"), _hit("file_gone", "gone.tiff")]
    control = FakeControlPlane(
        monkeypatch, {_RESOLVE: {"resources": readable, "missing": ["file_other"]}}
    )

    answer = _call("stage_resource_for_analysis", tmp_path, resource_ids=resource_ids)

    assert control.sent == [
        (f"http://control.test{_RESOLVE}", {"resource_ids": ["file_a", "file_gone"]})
    ]
    assert answer["ok"] is True
    assert answer["missing"] == ["file_other"]
    (staged,) = answer["staged_resources"]
    assert staged["resource_id"] == "file_a"
    assert staged["sandbox_path"] == "/workspace/staged_resources/file_a/a.tiff"
    assert (tmp_path / "ws" / "staged_resources" / "file_a" / "a.tiff").read_bytes() == b"TIFF"
    # The link is for the reader of the answer. The bytes come from the upload store, by the id.
    assert staged["lens_url"] == readable[0]["lens_url"]
    # Unavailable records carry no link: there is nothing to open.
    (unavailable,) = answer["unavailable"]
    assert unavailable["resource_id"] == "file_gone"
    assert "lens_url" not in unavailable
    assert str(tmp_path) not in json.dumps(answer)


def test_staging_needs_an_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    control = FakeControlPlane(monkeypatch, {})

    assert _call("stage_resource_for_analysis", tmp_path, resource_ids=" , ") == {
        "ok": False,
        "error": "no_resource_ids",
        "retryable": False,
    }
    assert control.requests == []


def test_stage_catalog_resources_copies_owned_file_into_workspace(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    # Canonical upload storage: {resource_id}__{original_name}
    (uploads / "file_npm1__scan.tiff").write_bytes(b"TIFFDATA")
    context = _context(tmp_path)

    result = stage_catalog_resources(
        context,
        upload_roots=(str(uploads),),
        resources=[
            {
                "resource_id": "file_npm1",
                "original_name": "scan.tiff",
                "content_type": "image/tiff",
                "resource_kind": "image",
                "source_type": "upload",
                "sha256": "d" * 64,
                "size_bytes": 8,
                "metadata": {
                    "source": "upload_store",
                    "caption": "Owner-declared caption",
                    "credentials": {"token": "catalog-secret"},
                    "license_text": "private vendor license prose",
                },
            },
            {"resource_id": "file_gone", "original_name": "gone.tiff", "source_type": "upload"},
        ],
    )
    assert result["ok"] is True
    assert len(result["staged_resources"]) == 1
    staged = result["staged_resources"][0]
    assert staged["resource_id"] == "file_npm1"
    assert staged["binding_schema"] == "ultra.catalog_resource.v1"
    assert staged["binding_authority"] == "control_resource_catalog"
    assert staged["sha256"] == "d" * 64
    assert staged["size_bytes"] == 8
    assert staged["content_type"] == "image/tiff"
    assert staged["sandbox_path"] == "/workspace/staged_resources/file_npm1/scan.tiff"
    # The file is physically copied into the run workspace.
    copied = Path(context.workspace_root) / "staged_resources" / "file_npm1" / "scan.tiff"
    assert copied.read_bytes() == b"TIFFDATA"
    # A resource with no local file is reported, not silently dropped.
    assert result["unavailable"][0]["resource_id"] == "file_gone"

    # Model-visible projection redacts host paths to sandbox paths only.
    public = _public_stage_result(result)
    payload = json.dumps(public)
    assert str(uploads) not in payload
    assert str(tmp_path) not in payload
    assert public["staged_resources"][0]["staged_path"] == staged["sandbox_path"]
    assert "source_path" not in public["staged_resources"][0]
    assert "catalog-secret" not in payload
    assert "private vendor license prose" not in payload
    assert "f" * 64 not in payload


def test_stage_catalog_resources_copies_ome_zarr_bundle_directory(tmp_path):
    # OME-Zarr (and any folder-format upload) is committed as a DIRECTORY bundle under
    # {root}/bundles/{id}/{name}/, not a single blob. Staging must copytree the whole tree
    # into the sandbox so downstream code (otsu, etc.) can read the zarr. Regression for the
    # run that failed "file_not_in_upload_store" even though the bundle was present on disk.
    uploads = tmp_path / "uploads"
    bundle = uploads / "bundles" / "file_zarr1" / "scan.ome.zarr"
    (bundle / "0").mkdir(parents=True)
    (bundle / ".zgroup").write_text('{"zarr_format": 2}')
    (bundle / ".zattrs").write_text('{"multiscales": []}')
    (bundle / "0" / ".zarray").write_text('{"shape": [4, 4]}')
    (bundle / "0" / "0.0").write_bytes(b"CHUNK")
    context = _context(tmp_path)

    result = stage_catalog_resources(
        context,
        upload_roots=(str(uploads),),
        resources=[
            {
                "resource_id": "file_zarr1",
                "original_name": "scan.ome.zarr",
                "source_type": "upload",
                "sha256": "a" * 64,
                "size_bytes": 123,
                "tree_identity": {
                    "schema": "ultra.resource-tree-identity.v1",
                    "authority": "control_resource_catalog",
                    "canonical_json_schema": "ultra.canonical-json.v1",
                    "tree_manifest_schema": "ultra.tree-manifest.v1",
                    "tree_manifest_path": ".ultra/tree-manifest.json",
                    "tree_manifest_sha256": "a" * 64,
                    "scope": "all_regular_files_except_tree_manifest",
                },
            },
        ],
    )
    assert result["ok"] is True
    staged = result["staged_resources"][0]
    assert staged["kind"] == "directory"
    assert staged["sandbox_path"] == "/workspace/staged_resources/file_zarr1/scan.ome.zarr"
    assert staged["tree_identity"]["tree_manifest_sha256"] == "a" * 64
    # The whole zarr tree is physically copied into the run workspace.
    copied = Path(context.workspace_root) / "staged_resources" / "file_zarr1" / "scan.ome.zarr"
    assert copied.is_dir()
    assert (copied / ".zgroup").read_text() == '{"zarr_format": 2}'
    assert (copied / "0" / "0.0").read_bytes() == b"CHUNK"
    # Host paths stay redacted in the model-visible projection.
    public = _public_stage_result(result)
    assert str(uploads) not in json.dumps(public)
    assert public["staged_resources"][0]["kind"] == "directory"


def test_selected_bundle_tree_identity_survives_staging(tmp_path):
    uploads = tmp_path / "uploads"
    bundle = uploads / "bundles" / "file_zarr2" / "signals.zarr"
    bundle.mkdir(parents=True)
    (bundle / ".zattrs").write_text("{}")
    identity = {
        "schema": "ultra.resource-tree-identity.v1",
        "authority": "control_resource_catalog",
        "canonical_json_schema": "ultra.canonical-json.v1",
        "tree_manifest_schema": "ultra.tree-manifest.v1",
        "tree_manifest_path": ".ultra/tree-manifest.json",
        "tree_manifest_sha256": "b" * 64,
        "scope": "all_regular_files_except_tree_manifest",
    }
    descriptor = {
        "type": "selected_resource",
        "binding_schema": "ultra.selected_resource.v1",
        "authority": "control_resource_catalog",
        "resource_id": "file_zarr2",
        "file_id": "file_zarr2",
        "original_name": "signals.zarr",
        "sha256": "b" * 64,
        "size_bytes": 2,
        "tree_identity": identity,
    }
    context = replace(
        _context(tmp_path),
        selected_file_ids=("file_zarr2",),
        resource_descriptors=(descriptor,),
    )
    result = stage_uploaded_files(context, upload_roots=(uploads,))
    assert result["ok"] is True
    assert result["staged_files"][0]["tree_identity"] == identity

    # A nested digest that is not the catalog's top-level digest is denied.
    forged = {**descriptor, "tree_identity": {**identity, "tree_manifest_sha256": "c" * 64}}
    result = stage_uploaded_files(
        replace(context, resource_descriptors=(forged,)), upload_roots=(uploads,)
    )
    assert result["ok"] is True
    assert "tree_identity" not in result["staged_files"][0]


def test_stage_catalog_resources_rejects_unsafe_resource_id_before_glob(tmp_path):
    # Defense-in-depth: the worker enforces the safe-id charset itself, so a
    # malformed/traversal id never reaches the filesystem glob even if the control
    # plane were ever tricked into returning one.
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "secret__passwd").write_bytes(b"SECRET")
    context = _context(tmp_path)
    result = stage_catalog_resources(
        context,
        upload_roots=(str(uploads),),
        resources=[
            {"resource_id": "../../etc/secret", "original_name": "x", "source_type": "upload"},
            {"resource_id": "a/b", "original_name": "x", "source_type": "upload"},
            {"resource_id": "*", "original_name": "x", "source_type": "upload"},
        ],
    )
    # Every unsafe id is dropped; nothing staged, nothing globbed.
    assert result["staged_resources"] == []
    assert not (Path(context.workspace_root) / "staged_resources").exists() or not any(
        (Path(context.workspace_root) / "staged_resources").iterdir()
    )


def test_resource_tools_registered_only_for_authenticated_runs(tmp_path):
    import ultra_deepagents.agent as agent_module

    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "ws"),
        memory_root=str(tmp_path / "mem"),
        artifact_root=str(tmp_path / "art"),
    )

    def names_for(user_id: str) -> set[str]:
        captured: dict = {}
        orig = agent_module.create_deep_agent
        agent_module.create_deep_agent = lambda **k: captured.update(k) or "x"
        try:
            agent_module.build_research_agent(
                settings,
                model=object(),
                workspace_dir=tmp_path / "ws" / "r",
                context=AgentRunContext(
                    assistant_id="a",
                    org_id="o",
                    user_id=user_id,
                    project_id="p",
                    thread_id="t",
                    run_id="r",
                    goal="analyze my data",
                ),
            )
        finally:
            agent_module.create_deep_agent = orig
        return {getattr(t, "name", "") for t in captured["tools"]}

    authed = names_for("researcher-1")
    assert "search_resources" in authed
    assert "stage_resource_for_analysis" in authed

    anon = names_for("")
    assert "search_resources" not in anon
    assert "stage_resource_for_analysis" not in anon
