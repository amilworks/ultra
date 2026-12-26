"""What the model gets of the agent's tools: how they are described, and how they fail.

``data/agent_tool_schemas.json`` records the name, the description and the parameters of every tool,
because the model acts on each word of them. After a change that is meant, write the file again with
``python tests/test_agent_tools.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz
import httpx
import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from PIL import Image
from tool_harness import FakeControlPlane, call_tool, fake_vision_endpoint
from ultra_deepagents.bisque.tools import build_bisque_tools
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.notes.tools import NOTE_TOOL_NAMES, build_notes_tools
from ultra_deepagents.papers.table_evidence import (
    DEPLOYMENT_ATTESTATION_SCHEMA,
    canonical_json_bytes,
)
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.resources.tools import build_resource_tools
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.vision import build_vision_tools

_SCHEMAS = Path(__file__).parent / "data" / "agent_tool_schemas.json"
_Run = tuple[AgentRunContext, list[BaseTool]]


def _run(folder: Path) -> _Run:
    """A run that may use every tool of the six packages, and its tools as registered."""
    (folder / "workspace").mkdir()
    Image.new("RGB", (60, 40)).save(folder / "workspace" / "figure.png")
    attestation = canonical_json_bytes(
        {
            "schema": DEPLOYMENT_ATTESTATION_SCHEMA,
            "authority": "ci",
            "request_model_id": "Qwen3.6-27B",
            "model_id": "Qwen3.6-27B",
            "model_revision": "release-1",
            "runtime_identity": "sha256:" + "a" * 64,
            "response_system_fingerprint": None,
        }
    )
    (folder / "attestation.json").write_bytes(attestation)
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-1",
        run_id="run-1",
        goal="Find my calibration note and add this result to the note.",
        remote_mutation_intents=("bisque.upload", "bisque.create_dataset"),
        selection_context={"note_access": {"mode": "search", "allow_append_proposal": True}},
        run_metadata={"model_notes_proposals_enabled": True},
        workspace_root=str(folder / "workspace"),
        artifact_root=str(folder / "outputs"),
        run_lease_worker_id="worker-1",
        run_lease_token="lease-secret",
    )
    settings = RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_worker_token="worker-secret",
        memory_root=str(folder),
        max_retries=0,
        qwen_vlm_enabled=True,
        qwen_vlm_base_url="http://vlm.test:8000/v1",
        qwen_vlm_api_key="vlm-secret",
        qwen_vlm_deployment_attestation_path=str(folder / "attestation.json"),
        qwen_vlm_deployment_attestation_sha256=hashlib.sha256(attestation).hexdigest(),
    )
    tools = [
        *build_bisque_tools(settings, context=context),
        *build_episodic_tools(settings),
        *build_resource_tools(settings),
        *build_paper_tools(cache_root=folder / "papers"),
        *build_notes_tools(settings, context=context),
        *build_vision_tools(
            settings,
            workspace_dir=context.workspace_root,
            artifact_dir=context.artifact_root,
            paper_context=context,
        ),
    ]
    return context, tools


def _schemas(folder: Path) -> str:
    _, tools = _run(folder)
    schemas = [convert_to_openai_tool(tool)["function"] for tool in tools]
    return json.dumps(schemas, indent=2, ensure_ascii=False) + "\n"


def test_the_model_gets_the_tools_as_recorded(tmp_path: Path) -> None:
    assert _schemas(tmp_path) == _SCHEMAS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    return _run(tmp_path_factory.mktemp("run"))


# Arguments with which each tool that needs the control plane asks it for something.
_ARGUMENTS: dict[str, dict[str, Any]] = {
    "bisque_search_resources": {},
    "bisque_dataset_members": {"dataset_uniq": "00-d"},
    "bisque_image_annotations": {"image_uniq": "00-i"},
    "bisque_dataset_annotation_summary": {"dataset_uniq": "00-d"},
    "bisque_download_resource": {"resource_uri": "00-r"},
    "bisque_module_runs": {},
    "bisque_upload_files": {"file_ids": "file_1"},
    "bisque_upload_workspace_files": {"paths": "/workspace/figure.png"},
    "bisque_create_dataset": {"name": "set", "resource_uris": "00-r"},
    "search_past_research": {},
    "search_resources": {},
    "stage_resource_for_analysis": {"resource_ids": "file_1"},
    "search_notes": {"query": "calibration"},
    "read_note": {"note_id": "note-1"},
    "propose_note_append": {
        "note_id": "note-1",
        "expected_revision": 1,
        "body_markdown": "0.4 µm",
        "read_token": "nread_1",
    },
}


@pytest.mark.parametrize(
    ("answer", "reason", "retryable"),
    [
        ((400, {"error": "the limit is too large"}), "the limit is too large", False),
        ((403, {"error": "not the owner"}), "not the owner", False),
        ((404, {"error": "no such thing"}), "no such thing", False),
        ((409, {"error": "still in progress"}), "still in progress", False),
        ((500, {"error": "internal error"}), "internal error", None),
        (httpx.ReadTimeout("http://control.test:8000 is slow"), "did not answer in time", True),
        (httpx.ConnectError("http://control.test:8000 refused"), "No answer", True),
    ],
    ids=["400", "403", "404", "409", "500", "timeout", "no connection"],
)
@pytest.mark.parametrize("name", _ARGUMENTS)
def test_the_model_reads_why_a_call_failed_but_no_address(
    monkeypatch: pytest.MonkeyPatch,
    run: _Run,
    name: str,
    answer: Any,
    reason: str,
    retryable: bool | None,
) -> None:
    context, tools = run
    control = FakeControlPlane(monkeypatch, defaultdict(lambda: answer))

    text = call_tool(tools, name, context, **_ARGUMENTS[name])

    failure = json.loads(text)
    if name == "bisque_download_resource":  # says for each resource how it went
        (failure,) = failure["results"]
    assert len(control.requests) == 1
    assert failure["ok"] is False
    assert re.fullmatch(r"[a-z][a-z0-9_]*", failure["error"])
    assert failure["error"] != "internal_error"  # a fault in the tool itself
    if name in NOTE_TOOL_NAMES:  # a reason could quote a private note
        assert "message" not in failure
    else:
        assert reason in failure["message"]
    if retryable is not None:  # the tools for resources take a 500 for a passing fault
        assert failure["retryable"] is retryable
    for hidden in ("control.test", "worker-secret", "lease-secret", context.workspace_root):
        assert hidden not in text


# Arguments with which each tool that needs the vision model asks it for something.
_VISION_ARGUMENTS: dict[str, dict[str, Any]] = {
    "inspect_images": {"question": "What is it?", "image_paths": ["/workspace/figure.png"]},
    "screen_images": {"question": "Is it a map?", "image_paths": ["/workspace/figure.png"]},
    "extract_paper_table_evidence": {
        "extraction_spec": {
            "identity_mode": "generic_unverified",
            "table_id": "table-1",
            "table_label": None,
            "page": 1,
            "minimum_rows": 1,
            "maximum_rows": 2,
            "minimum_columns": 1,
            "maximum_columns": 2,
            "expected_rows": [],
            "expected_columns": [],
            "source_region_px": None,
        },
    },
}


@pytest.mark.parametrize(
    ("answer", "code", "reason"),
    [
        ((400, {"error": {"message": "at most 4 images"}}), "vision_model_refused", "4 images"),
        ((403, "http://vlm.test:8000 forbids it"), "vision_model_refused", "HTTP 403"),
        ((404, {"error": {"message": "no such model"}}), "vision_model_refused", "such model"),
        ((409, {"error": {"message": "try later"}}), "vision_model_refused", "try later"),
        ((500, "http://vlm.test:8000 broke"), "vision_model_unavailable", "unavailable"),
        (httpx.ReadTimeout("http://vlm.test:8000"), "vision_model_timeout", "in time"),
        (httpx.ConnectError("http://vlm.test:8000"), "vision_model_unavailable", "unavailable"),
        ((200, "http://vlm.test:8000"), "vision_model_failed", "could not be read"),
    ],
    ids=["400", "403", "404", "409", "500", "timeout", "no connection", "no answer in it"],
)
def test_the_model_reads_why_the_vision_model_did_not_answer_but_no_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Any, code: str, reason: str
) -> None:
    requests = fake_vision_endpoint(monkeypatch, answer)
    context, tools = _run(tmp_path)
    with fitz.open() as paper:
        paper.new_page(width=300, height=200).insert_text((20, 40), "Table 1")
        paper.save(tmp_path / "workspace" / "alloy.pdf")
    ingested = call_tool(tools, "ingest_pdf_resource", context, path_or_uri="alloy.pdf")
    paper_id = json.loads(ingested)["paper_id"]

    for name, arguments in _VISION_ARGUMENTS.items():
        requests.clear()
        if name == "extract_paper_table_evidence":
            arguments = {**arguments, "paper_id": paper_id}
        text = call_tool(tools, name, context, **arguments)

        failure = json.loads(text)
        assert len(requests) == 1, name
        assert (failure["ok"], failure["error"], failure["retryable"]) == (False, code, False)
        assert reason in failure["message"]
        assert failure["message"].endswith("Proceed without the second opinion.")
        for hidden in ("vlm.test", "vlm-secret", str(tmp_path)):
            assert hidden not in text


def test_every_tool_has_a_test_of_its_failures(run: _Run) -> None:
    only_read_the_files_of_the_run = {
        "ingest_pdf_resource",
        "paper_manifest",
        "search_paper",
        "read_paper_pages",
        "read_paper_section",
        "bind_paper_text_literal",
        "render_paper_page",
    }
    asks_arxiv = {"ingest_arxiv_paper"}  # see test_paper_tools.py

    _, tools = run
    assert {tool.name for tool in tools} == (
        _ARGUMENTS.keys() | _VISION_ARGUMENTS.keys() | only_read_the_files_of_the_run | asks_arxiv
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        _SCHEMAS.write_text(_schemas(Path(name)), encoding="utf-8")
