"""What the model gets of the agent's tools.

``data/agent_tool_schemas.json`` records the name, the description and the parameters of every tool,
because the model acts on each word of them. After a change that is meant, write the file again with
``python tests/test_agent_tools.py``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from ultra_deepagents.bisque.tools import build_bisque_tools
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.notes.tools import build_notes_tools
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.resources.tools import build_resource_tools
from ultra_deepagents.vision import build_vision_tools

_SCHEMAS = Path(__file__).parent / "data" / "agent_tool_schemas.json"


def _registered_tools(folder: Path) -> list[BaseTool]:
    """Every tool of the six packages, as registered for a run that may use all of them."""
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
    return [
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


def _schemas(folder: Path) -> str:
    schemas = [convert_to_openai_tool(tool)["function"] for tool in _registered_tools(folder)]
    return json.dumps(schemas, indent=2, ensure_ascii=False) + "\n"


def test_the_model_gets_the_tools_as_recorded(tmp_path: Path) -> None:
    assert _schemas(tmp_path) == _SCHEMAS.read_text(encoding="utf-8")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        _SCHEMAS.write_text(_schemas(Path(name)), encoding="utf-8")
