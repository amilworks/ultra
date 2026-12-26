"""What the model gets of the agent's tools: how they are described, and how they fail.

``data/agent_tool_schemas.json`` records the name, the description and the parameters of every tool,
because the model acts on each word of them. After a change that is meant, write the file again with
``python tests/test_agent_tools.py``.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from tool_harness import FakeControlPlane, call_tool
from ultra_deepagents.bisque.tools import build_bisque_tools
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.notes.tools import NOTE_TOOL_NAMES, build_notes_tools
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.resources.tools import build_resource_tools
from ultra_deepagents.vision import build_vision_tools

_SCHEMAS = Path(__file__).parent / "data" / "agent_tool_schemas.json"
_Run = tuple[AgentRunContext, list[BaseTool]]


def _run(folder: Path) -> _Run:
    """A run that may use every tool of the six packages, and its tools as registered."""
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
        qwen_vlm_enabled=True,
        qwen_vlm_base_url="http://vlm.test/v1",
        qwen_vlm_api_key="vlm-secret",
        qwen_vlm_deployment_attestation_path=str(folder / "attestation.json"),
        qwen_vlm_deployment_attestation_sha256="0" * 64,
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
    folder = tmp_path_factory.mktemp("run")
    (folder / "workspace").mkdir()
    (folder / "workspace" / "figure.png").write_bytes(b"figure")
    return _run(folder)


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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        _SCHEMAS.write_text(_schemas(Path(name)), encoding="utf-8")
