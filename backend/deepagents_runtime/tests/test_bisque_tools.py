from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_agent import agent_arguments
from langchain_core.tools import BaseTool
from tool_harness import FakeControlPlane, call_tool
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.agent.run_context import build_run_context_brief
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.bisque.tools import _metadata_filter_list, build_bisque_tools
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings

_SETTINGS = RuntimeSettings(
    openai_base_url="http://localhost:8001/v1",
    openai_model="deepseek_v4",
    control_base_url="http://control.test",
    control_worker_token="worker-secret",
    openai_api_key="should-not-leak",
)
_GRANTS = ("bisque.upload", "bisque.create_dataset")


def _context(**changes: Any) -> AgentRunContext:
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-bisque",
        goal="Work with my linked BisQue account.",
        remote_mutation_intents=_GRANTS,
        run_metadata={"bisque_session_id": "bisque_session_opaque"},
    )
    return replace(context, **changes)


@functools.cache
def _tools() -> list[BaseTool]:
    """The tools as registered for a run that may do everything."""
    return build_bisque_tools(_SETTINGS, context=_context())


def _call(name: str, context: AgentRunContext | None = None, /, **arguments: Any) -> dict[str, Any]:
    return json.loads(call_tool(_tools(), name, context or _context(), **arguments))


@pytest.mark.parametrize(
    "goal",
    [
        "Compute the XRD pattern and save durable outputs.",
        "Copy the CIF into /outputs, then inspect BisQue.",
        "Never copy the CIF to my linked BisQue account.",
        "Create a local BisQue dataset for offline use.",
        "Do not create a BisQue dataset.",
        "Upload the resulting plot to BisQue.",
        "Push the outputs to my linked BisQue account.",
        "Create a BisQue dataset grouping the uploaded results.",
    ],
)
@pytest.mark.parametrize(
    ("name", "arguments", "grant", "path"),
    [
        ("bisque_upload_files", {"file_ids": "f"}, "bisque.upload", "/v2/bisque/upload"),
        ("bisque_upload_workspace_files", {"paths": "a"}, "bisque.upload", "/v2/bisque/upload"),
        (
            "bisque_create_dataset",
            {"name": "set", "resource_uris": "uri"},
            "bisque.create_dataset",
            "/v2/bisque/datasets",
        ),
    ],
)
def test_a_change_in_bisque_needs_the_exact_grant_of_the_run(
    monkeypatch: pytest.MonkeyPatch,
    goal: str,
    name: str,
    arguments: dict[str, str],
    grant: str,
    path: str,
) -> None:
    control = FakeControlPlane(
        monkeypatch,
        {"/v2/bisque/upload": {"uploads": []}, "/v2/bisque/datasets": {"resource_uri": "uri"}},
    )
    artifact = {"type": "artifact", "artifact_id": "a"}
    context = _context(goal=goal, resource_descriptors=(artifact,))
    others = tuple(other for other in _GRANTS if other != grant)

    refused = _call(name, replace(context, remote_mutation_intents=others), **arguments)
    assert refused["error"] == "explicit_user_request_required"
    assert "outside the immutable capability" in refused["message"]
    assert control.requests == []

    _call(name, replace(context, remote_mutation_intents=(grant,)), **arguments)
    assert [request.url.path for request in control.requests] == [path]


def test_research_agent_registers_bisque_tools_for_selected_resource_context(monkeypatch):
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-bisque",
        goal="Analyze this BisQue image and save any derived outputs back to BisQue.",
        remote_mutation_intents=("bisque.upload", "bisque.create_dataset"),
        selected_resource_uris=("https://bisque.example.org/data_service/image/abc",),
    )

    build_research_agent(settings, model=object(), backend=object(), context=context)

    tool_names = {getattr(tool, "name", "") for tool in captured["tools"]}
    assert "bisque_search_resources" in tool_names
    assert "bisque_download_resource" in tool_names
    assert "bisque_upload_files" in tool_names
    assert "bisque_create_dataset" in tool_names
    assert "bisque_module_runs" in tool_names
    manifest_tool = next(
        tool
        for tool in captured["tools"]
        if getattr(tool, "name", "") == "tool_capability_manifest"
    )
    manifest = manifest_tool.invoke({})
    assert "bisque_search_resources" in manifest
    assert "bisque_download_resource" in manifest
    assert "bisque_upload_files" in manifest


def test_research_agent_omits_bisque_mutation_tools_without_exact_run_scope(monkeypatch):
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-bisque-read-only",
        goal="Inspect my linked BisQue account.",
        run_metadata={"bisque_session_id": "bisque_session_opaque"},
    )

    build_research_agent(settings, model=object(), backend=object(), context=context)

    tool_names = {getattr(tool, "name", "") for tool in captured["tools"]}
    assert "bisque_search_resources" in tool_names
    assert "bisque_download_resource" in tool_names
    assert "bisque_module_runs" in tool_names
    assert "bisque_upload_files" not in tool_names
    assert "bisque_upload_workspace_files" not in tool_names
    assert "bisque_create_dataset" not in tool_names


def test_research_agent_registers_bisque_tools_for_linked_account_followup(monkeypatch):
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-linked-followup",
        goal="Upload the updated overlay and report back to the account.",
        remote_mutation_intents=("bisque.upload",),
        run_metadata={"bisque_session_id": "bisque_session_opaque"},
    )

    build_research_agent(settings, model=object(), backend=object(), context=context)

    tool_names = {getattr(tool, "name", "") for tool in captured["tools"]}
    assert "bisque_search_resources" in tool_names
    assert "bisque_download_resource" in tool_names
    assert "bisque_upload_files" in tool_names


def test_run_context_brief_mentions_linked_bisque_account_without_session_id():
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-linked-followup",
        goal="Upload the updated overlay and report back to the account.",
        remote_mutation_intents=("bisque.upload",),
        run_metadata={"bisque_session_id": "bisque_session_secret"},
    )

    tools = agent_arguments(
        RuntimeSettings(openai_base_url="http://model.test/v1", openai_model="deepseek_v4"), context
    )["tools"]
    brief = build_run_context_brief(context, RunSurface.of(tools))

    assert "linked BisQue account" in brief
    assert "bisque_search_resources" in brief
    assert "bisque_download_resource" in brief
    assert "bisque_upload_files" in brief
    assert "bisque_session_secret" not in brief
    # scope='owner' is scoped to the user's BisQue resources; "my files" routes to
    # the Ultra catalog, which the brief advertises on its own line.
    assert "the user's own BisQue resources" in brief
    assert "the user's own resources" not in brief
    assert "search_resources; every hit carries a lens_url" in brief


def test_a_request_names_the_run_its_lease_and_the_linked_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/search": {"count": 0, "results": []}})

    _call(
        "bisque_search_resources",
        _context(run_lease_worker_id="worker-a", run_lease_token="lease-secret"),
    )

    headers = control.requests[0].headers
    assert {name: value for name, value in headers.items() if name.startswith("x-ultra-")} == {
        "x-ultra-worker-token": "worker-secret",
        "x-ultra-run-id": "run-bisque",
        "x-ultra-bisque-session-id": "bisque_session_opaque",
        "x-ultra-worker-id": "worker-a",
        "x-ultra-run-lease-token": "lease-secret",
        "x-ultra-user-id": "user-1",
        "x-ultra-org-id": "local-org",
    }
    assert "authorization" not in headers
    assert "should-not-leak" not in repr((headers, control.sent))


def test_a_run_without_a_linked_account_names_none(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/search": {"count": 0, "results": []}})

    _call("bisque_search_resources", _context(run_metadata={}))

    assert "x-ultra-bisque-session-id" not in control.requests[0].headers


def test_a_search_returns_what_the_control_plane_found(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {
        "count": 1,
        "results": [
            {"resource_uri": "https://bisque.example.org/data_service/00-A", "name": "prairie.jpg"}
        ],
    }
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/search": found})

    answer = _call(
        "bisque_search_resources", resource_type="image", tag_query="species:prairie_dog", limit=5
    )

    assert answer == found
    assert control.sent == [
        (
            "http://control.test/v2/bisque/search",
            {
                "resource_type": "image",
                "tag_query": "species:prairie_dog",
                "query": "",
                "limit": 5,
            },
        )
    ]


def test_a_search_sends_every_filter_that_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/search": {"count": 0, "results": []}})

    _call(
        "bisque_search_resources",
        resource_type=" dataset ",
        tag_order="@ts:desc",
        query="cells",
        scope="owner",
        sort="recent",
        name_contains="EnrNE_",
        extensions=["png"],
        limit=1000,
        offset=20,
        count_all=True,
    )

    assert control.sent[0][1] == {
        "resource_type": "dataset",
        "tag_query": "",
        "tag_order": "@ts:desc",
        "query": "cells",
        "limit": 100,
        "offset": 20,
        "scope": "owner",
        "sort": "recent",
        "name_contains": "EnrNE_",
        "extensions": ["png"],
        "count_all": True,
    }


def test_a_search_compares_numbers_in_metadata_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/search": {"count": 3, "results": []}})

    # Numeric value passed as an int and op upper-cased — both normalized.
    _call(
        "bisque_search_resources",
        resource_type="image",
        tag_query="modality:CT",
        metadata_filters=[{"tag": "age", "op": "GT", "value": 50}],
        scope="owner",
        count_all=True,
    )

    body = control.sent[0][1]
    assert body["metadata_filters"] == [{"tag": "age", "op": "gt", "value": "50"}]
    # The relational comparison must NOT be smuggled into tag_query, where BisQue
    # would compare it lexically.
    assert body["tag_query"] == "modality:CT"


def test_bisque_metadata_filter_list_parses_json_string_and_single_dict():
    assert _metadata_filter_list('[{"tag":"age","op":"gte","value":"50"}]') == [
        {"tag": "age", "op": "gte", "value": "50"}
    ]
    assert _metadata_filter_list({"tag": "modality", "value": "CT"}) == [
        {"tag": "modality", "op": "eq", "value": "CT"}
    ]
    assert _metadata_filter_list([{"op": "gt", "value": "1"}]) == []
    assert _metadata_filter_list(None) == []


def test_the_members_of_a_dataset_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    counted = {"dataset_uniq": "00-ds", "member_count": 2752, "members": []}
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/dataset-members": counted})

    answer = _call("bisque_dataset_members", dataset_uniq=" 00-ds ", limit=50, offset=100)

    assert answer == {"ok": True, **counted}
    assert control.sent == [
        (
            "http://control.test/v2/bisque/dataset-members",
            {"dataset_uniq": "00-ds", "limit": 50, "offset": 100},
        )
    ]


def test_the_annotations_of_an_image_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    counted = {"image_uniq": "00-ax", "annotation_count": 3, "gobject_types": ["Impala"]}
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/image-annotations": counted})

    assert _call("bisque_image_annotations", image_uniq="00-ax") == {"ok": True, **counted}
    assert control.sent == [
        ("http://control.test/v2/bisque/image-annotations", {"image_uniq": "00-ax"})
    ]


def test_the_annotations_of_a_dataset_may_take_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    counted = {
        "dataset_uniq": "00-ds",
        "member_count": 2752,
        "images_with_annotations": 7,
        "total_annotations": 15,
        "annotated_images": [],
    }
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/dataset-annotations": counted})

    assert _call("bisque_dataset_annotation_summary", dataset_uniq="00-ds") == {
        "ok": True,
        **counted,
    }
    _call("bisque_dataset_annotation_summary", dataset_uniq="00-ds", max_images=50)

    assert [body for _, body in control.sent] == [
        {"dataset_uniq": "00-ds"},
        {"dataset_uniq": "00-ds", "max_images": 50},
    ]
    assert control.requests[0].extensions["timeout"]["read"] >= 300.0


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("bisque_dataset_members", {}, "dataset_uniq_required"),
        ("bisque_image_annotations", {"image_uniq": " "}, "image_uniq_required"),
        ("bisque_dataset_annotation_summary", {}, "dataset_uniq_required"),
        ("bisque_download_resource", {}, "no_resources"),
        ("bisque_create_dataset", {"name": " ", "resource_uris": "uri"}, "dataset_name_required"),
        ("bisque_create_dataset", {"name": "set"}, "no_member_resource_uris"),
    ],
)
def test_a_tool_says_which_argument_is_missing(
    monkeypatch: pytest.MonkeyPatch, name: str, arguments: dict[str, str], code: str
) -> None:
    control = FakeControlPlane(monkeypatch, {})

    assert _call(name, **arguments) == {"ok": False, "error": code, "retryable": False}
    assert control.requests == []


def test_module_runs_are_listed_by_status(monkeypatch: pytest.MonkeyPatch) -> None:
    finished = {
        "resource_uri": "https://b/data_service/00-A",
        "resource_uniq": "00-A",
        "module_name": "nph_prediction_V2",
        "status": "FINISHED",
        "created_at": "2026-06-12T01:07:16",
        "client_view_url": "https://b/client_service/view?resource=https://b/data_service/00-A",
    }
    failed = {
        "resource_uri": "https://b/data_service/00-B",
        "name": "Segment3D",
        "status": "FAILED",
    }
    control = FakeControlPlane(
        monkeypatch, {"/v2/bisque/search": {"count": 3, "results": [finished, failed]}}
    )

    everything = _call("bisque_module_runs", mex_uri=" ")
    only_finished = _call("bisque_module_runs", status="finished")

    assert control.sent[0][1] == {
        "resource_type": "mex",
        "tag_query": "",
        "query": "",
        "scope": "owner",
        "sort": "recent",
        "limit": 25,
    }
    assert [run["module_name"] for run in everything["runs"]] == ["nph_prediction_V2", "Segment3D"]
    assert only_finished == {
        "ok": True,
        "count": 3,
        "runs": [
            {
                "mex_uri": finished["resource_uri"],
                "mex_uniq": "00-A",
                "module_name": "nph_prediction_V2",
                "status": "FINISHED",
                "created_at": "2026-06-12T01:07:16",
                "client_view_url": finished["client_view_url"],
            }
        ],
    }


def test_a_module_run_returns_its_outputs_for_download(monkeypatch: pytest.MonkeyPatch) -> None:
    run = {
        "resource_uri": "https://b/data_service/00-MEX",
        "resource_type": "mex",
        "status": "FINISHED",
        "outputs": [{"name": "Segmentation", "resource_uri": "https://b/data_service/00-SEG"}],
    }
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/module-run": run})

    assert _call("bisque_module_runs", mex_uri="00-MEX") == {"ok": True, **run}
    _call("bisque_module_runs", mex_uri="https://b/data_service/00-MEX")

    assert [body for _, body in control.sent] == [
        {"mex_uniq": "00-MEX"},
        {"mex_uri": "https://b/data_service/00-MEX"},
    ]


def _imported(body: dict[str, Any]) -> Any:
    """What the control plane answers to a download of one resource."""
    (resource,) = body["resources"]
    if resource.endswith("bad"):
        return 502, {
            "error": "BisQue upstream returned 500 Internal Server Error",
            "upstream_status": 500,
        }
    file = {"file_id": f"file-{resource[-1]}"}
    return {
        "file_count": 1,
        "uploaded": [file],
        "imports": [{"status": "imported", "resource_uri": resource, "uploaded": file}],
    }


def test_a_download_goes_on_after_a_resource_that_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/download": _imported})

    answer = _call(
        "bisque_download_resource",
        resource_uri="https://b/00-bad",
        resource_uris=["https://b/00-1", "https://b/00-bad"],
    )

    assert [body for _, body in control.sent] == [
        {"resources": ["https://b/00-bad"]},
        {"resources": ["https://b/00-1"]},
    ]
    imported = _imported({"resources": ["https://b/00-1"]})
    assert answer == {
        "ok": True,
        "file_count": 1,
        "failed_count": 1,
        "uploaded": imported["uploaded"],
        "imports": imported["imports"],
        "results": [
            {
                "resource_uri": "https://b/00-bad",
                "ok": False,
                "status": "failed",
                "error": "unavailable",
                "message": "BisQue upstream returned 500 Internal Server Error",
                "retryable": True,
            },
            {
                "resource_uri": "https://b/00-1",
                "ok": True,
                "status": "imported",
                "file_ids": ["file-1"],
                "response": imported,
            },
        ],
    }


def test_a_download_of_which_nothing_arrived_is_no_success(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeControlPlane(monkeypatch, {"/v2/bisque/download": _imported})

    answer = _call("bisque_download_resource", resource_uri="https://b/00-bad")

    assert (answer["ok"], answer["file_count"], answer["failed_count"]) == (False, 0, 1)


def test_a_download_takes_the_selected_resources_when_none_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/download": _imported})

    _call("bisque_download_resource", _context(selected_resource_uris=("https://b/00-7",)))

    assert control.sent[0][1] == {"resources": ["https://b/00-7"]}


@pytest.mark.parametrize(
    ("upstream", "code", "retryable"),
    [
        (404, "bisque_refused", False),
        (408, "unavailable", True),
        (429, "unavailable", True),
        (500, "unavailable", True),
    ],
)
def test_only_a_refusal_by_bisque_is_final(
    monkeypatch: pytest.MonkeyPatch, upstream: int, code: str, retryable: bool
) -> None:
    refusal = {"error": f"BisQue upstream returned {upstream}", "upstream_status": upstream}
    FakeControlPlane(monkeypatch, {"/v2/bisque/module-run": (502, refusal)})

    assert _call("bisque_module_runs", mex_uri="00-MEX") == {
        "ok": False,
        "error": code,
        "message": f"BisQue upstream returned {upstream}",
        "retryable": retryable,
    }


def test_files_and_artifacts_are_pushed_by_their_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    uploaded = {"count": 1, "uploads": [{"artifact_id": "artifact-1", "resource_uri": "uri"}]}
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/upload": uploaded})
    context = _context(selected_file_ids=("file-selected",))

    assert _call("bisque_upload_files", context, artifact_ids=["artifact-1"]) == uploaded
    _call("bisque_upload_files", context, file_ids=["file-1", " "])

    assert control.sent == [
        (
            "http://control.test/v2/bisque/upload",
            {"file_ids": ["file-selected"], "artifact_ids": ["artifact-1"]},
        ),
        ("http://control.test/v2/bisque/upload", {"file_ids": ["file-1"], "artifact_ids": []}),
    ]


def test_a_refused_upload_does_not_end_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # The model reads the reason and can go on another way, here with the files in the folder.
    refusal = {"error": "resource is a directory bundle, not a single file"}
    FakeControlPlane(monkeypatch, {"/v2/bisque/upload": (400, refusal)})

    assert _call("bisque_upload_files", file_ids=["file_zarr1"]) == {
        "ok": False,
        "error": "invalid_request",
        "message": "resource is a directory bundle, not a single file",
        "retryable": False,
    }


def test_a_dataset_groups_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = {"name": "outputs", "resource_uri": "https://b/00-DS", "member_count": 2}
    control = FakeControlPlane(monkeypatch, {"/v2/bisque/datasets": dataset})

    answer = _call(
        "bisque_create_dataset",
        name=" outputs ",
        resource_uris=["https://b/00-A", "https://b/00-B"],
    )

    assert answer == {"ok": True, **dataset}
    assert control.sent == [
        (
            "http://control.test/v2/bisque/datasets",
            {"name": "outputs", "resource_uris": ["https://b/00-A", "https://b/00-B"]},
        )
    ]


def _run_with_files(tmp_path: Path, **changes: Any) -> AgentRunContext:
    """A run with one figure in its workspace."""
    figure = tmp_path / "workspace" / "outputs" / "overlay.png"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"\x89PNG figure")
    (tmp_path / "artifacts").mkdir()
    return _context(
        workspace_root=str(tmp_path / "workspace"),
        artifact_root=str(tmp_path / "artifacts"),
        **changes,
    )


_STORED = {"file_count": 1, "uploaded": [{"file_id": "file-overlay"}]}
_VIEW = "https://bisque.example.org/client_service/view?resource=https://bisque.example.org/00-X"


def test_a_workspace_file_is_stored_and_then_pushed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    upload = {"file_id": "file-overlay", "resource_uri": "https://b/00-X", "client_view_url": _VIEW}
    pushed = {"count": 1, "uploads": [upload]}
    control = FakeControlPlane(monkeypatch, {"/v2/uploads": _STORED, "/v2/bisque/upload": pushed})

    answer = _call(
        "bisque_upload_workspace_files",
        _run_with_files(tmp_path),
        paths=["/workspace/outputs/overlay.png", "overlay.png"],
    )

    store, push = control.requests
    assert (store.url.path, push.url.path) == ("/v2/uploads", "/v2/bisque/upload")
    assert store.content.count(b"figure") == 1
    assert b'name="files"; filename="overlay.png"\r\nContent-Type: image/png' in store.content
    assert store.headers["x-ultra-bisque-session-id"] == "bisque_session_opaque"
    assert store.extensions["timeout"]["read"] == 120.0
    assert json.loads(push.content) == {"file_ids": ["file-overlay"], "artifact_ids": []}
    assert answer == {
        "ok": True,
        "missing_paths": [],
        "control_upload": _STORED,
        "uploaded_file_ids": ["file-overlay"],
        "bisque_upload_files": pushed,
        "pushed": [
            {
                "via": "workspace_file",
                # The link that opens in a browser, for the model to give to the user.
                "client_view_url": _VIEW,
                "resource_uri": "https://b/00-X",
                "name": "",
                "resource_uniq": "",
                "file_id": "file-overlay",
                "artifact_id": "",
            }
        ],
    }


def test_what_is_stored_is_reported_when_the_push_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    FakeControlPlane(
        monkeypatch,
        {"/v2/uploads": _STORED, "/v2/bisque/upload": (403, {"error": "not your file"})},
    )

    answer = _call(
        "bisque_upload_workspace_files",
        _run_with_files(tmp_path),
        paths=["overlay.png", "gone.png"],
    )

    failure = {
        "ok": False,
        "error": "access_denied",
        "message": "not your file",
        "retryable": False,
    }
    assert answer == {
        "ok": False,
        "error": "access_denied",
        "errors": ["access_denied", "unresolved_paths"],
        "missing_paths": ["gone.png"],
        "control_upload": _STORED,
        "uploaded_file_ids": ["file-overlay"],
        "bisque_upload_files": failure,
        "pushed": [],
    }


def test_an_upload_that_bisque_gave_no_address_is_no_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pushed = {"count": 1, "uploads": [{"file_id": "file-overlay", "resource_uri": ""}]}
    FakeControlPlane(monkeypatch, {"/v2/uploads": _STORED, "/v2/bisque/upload": pushed})

    answer = _call("bisque_upload_workspace_files", _run_with_files(tmp_path), paths="overlay.png")

    assert (answer["ok"], answer["pushed"]) == (False, [])


def _artifact(number: int, path: str, run_id: str) -> dict[str, str]:
    """An artifact of an earlier run, as the control plane describes it to this run."""
    file = f"/srv/artifacts/{run_id}/{path}"
    return {
        "type": "artifact",
        "artifact_id": f"artifact_{number}",
        "run_id": run_id,
        "path": path,
        "source_path": file,
        "storage_uri": f"file://{file}",
    }


@pytest.mark.parametrize(
    ("path", "artifact_id"),
    [
        ("outputs/scan.png", "artifact_2"),
        ("/outputs/scan.png", "artifact_2"),
        ("/workspace/outputs/scan.png", "artifact_2"),
        ("/outputs/figures/plot.png", "artifact_5"),
        ("artifact_3", "artifact_3"),
        ("/srv/artifacts/run_1/outputs/scan.png", "artifact_3"),
        ("scan.png", "artifact_1"),
        ("/outputs/old/plot.png", "artifact_4"),
    ],
)
def test_a_figure_of_an_earlier_turn_is_pushed_from_the_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str, artifact_id: str
) -> None:
    # The figure is not among the files of this run. The control plane has it, so it is not sent
    # again. The control plane names the newest artifacts first; its run ids are in no order.
    context = _run_with_files(
        tmp_path,
        resource_descriptors=(
            {"type": "selected_resource", "path": "outputs/scan.png"},
            _artifact(1, "figures/scan.png", "run_0"),
            _artifact(2, "outputs/scan.png", "run_f"),
            _artifact(3, "outputs/scan.png", "run_1"),
            _artifact(4, "outputs/plot.png", "run_1"),
            _artifact(5, "figures/plot.png", "run_1"),
        ),
    )
    upload = {
        "artifact_id": artifact_id,
        "resource_uri": "https://b/00-X",
        "client_view_url": _VIEW,
    }
    control = FakeControlPlane(
        monkeypatch, {"/v2/bisque/upload": {"count": 1, "uploads": [upload]}}
    )

    answer = _call("bisque_upload_workspace_files", context, paths=[path, path])

    assert control.sent == [
        (
            "http://control.test/v2/bisque/upload",
            {"file_ids": [], "artifact_ids": [artifact_id]},
        )
    ]
    assert answer["ok"] is True
    assert answer["artifact_ids"] == [artifact_id]
    assert answer["pushed"][0]["via"] == "durable_artifact"
    assert answer["pushed"][0]["client_view_url"] == _VIEW


@pytest.mark.parametrize("path", ["/outputs/nope.png", "/outputs/", "/", "/etc/hosts"])
def test_a_path_that_leads_nowhere_uploads_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
) -> None:
    control = FakeControlPlane(monkeypatch, {})
    # An artifact need not have a file of its own.
    context = _run_with_files(
        tmp_path, resource_descriptors=({"type": "artifact", "artifact_id": "artifact_1"},)
    )

    answer = _call("bisque_upload_workspace_files", context, paths=[path])

    assert answer["error"] == "no_resolvable_paths"
    assert "/workspace/outputs/figure.png" in answer["message"]
    assert control.requests == []
