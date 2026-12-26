"""A run is told about the tools and helpers it has, and about no others.

The real agent of each kind of run is built once, and a scripted model keeps what it is given.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Set
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from fake_agent import ScriptedModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.vision.tools import build_vision_tools

TABLE_TOOL = "extract_paper_table_evidence"
INGESTED = {"ingested_papers": [{"paper_id": "arxiv-1706-03762", "page_count": 15}]}
LINKED_BISQUE = {"bisque_session_id": "session-1"}


@dataclass(frozen=True)
class Run:
    goal: str
    context: dict[str, Any] = field(default_factory=dict)
    vision_model: bool = False
    # Whether the deployment offers the tool that reads tables in papers.
    table_tool: bool = False
    # What the prompt must speak about, because the run has it.
    told_about: Set[str] = frozenset()


def _notes(mode: str, *, append: bool = False) -> dict[str, Any]:
    notes = [{"note_id": "note-1", "revision": 1}] if mode == "selected" else []
    access = {"mode": mode, "notes": notes, "allow_append_proposal": append}
    return {
        "selection_context": {"note_access": access},
        "run_metadata": {"model_notes_proposals_enabled": append},
        "run_lease_worker_id": "worker-1",
        "run_lease_token": "lease-1",
    }


CATALOG = frozenset({"search_resources", "stage_resource_for_analysis", "search_past_research"})
PAPERS = frozenset({"paper_manifest", "search_paper", "read_paper_pages", "render_paper_page"})
BISQUE = frozenset({"bisque_search_resources", "bisque_download_resource", "bisque_module_runs"})

RUNS = {
    "plain": Run("What is a Voronoi diagram?", told_about=CATALOG),
    "anonymous": Run("What is a Voronoi diagram?", {"user_id": ""}),
    "coding": Run(
        "Write a script that analyses this table", told_about=CATALOG | {"code-runner", "task"}
    ),
    "vision": Run(
        "Describe this image",
        vision_model=True,
        told_about=CATALOG | {"vision-reasoner", "ocr-reader", "task"},
    ),
    "vision and coding": Run(
        "Write a script and look at the plot image",
        vision_model=True,
        told_about={"vision-reasoner", "ocr-reader", "code-runner", "qwen-code-runner"},
    ),
    "papers": Run("Summarize it", {"knowledge_context": INGESTED}, told_about=CATALOG | PAPERS),
    "papers and vision": Run(
        "Read the table on page 3",
        {"knowledge_context": INGESTED},
        vision_model=True,
        told_about=PAPERS | {"vision-reasoner"},
    ),
    "paper tables": Run(
        "Read the table on page 3",
        {"knowledge_context": INGESTED},
        vision_model=True,
        table_tool=True,
        told_about=PAPERS | {"vision-reasoner", TABLE_TOOL},
    ),
    "BisQue": Run(
        "List my BisQue datasets", {"run_metadata": LINKED_BISQUE}, told_about=CATALOG | BISQUE
    ),
    "BisQue upload": Run(
        "Upload the plot to BisQue",
        {"run_metadata": LINKED_BISQUE, "remote_mutation_intents": ("bisque.upload",)},
        told_about=BISQUE | {"bisque_upload_files", "bisque_upload_workspace_files"},
    ),
    "BisQue dataset": Run(
        "Create a BisQue dataset",
        {"run_metadata": LINKED_BISQUE, "remote_mutation_intents": ("bisque.create_dataset",)},
        told_about=BISQUE | {"bisque_create_dataset"},
    ),
    "git": Run("git clone https://github.com/a/b", told_about=CATALOG),
    "a selected Note": Run("What does it say?", _notes("selected"), told_about={"read_note"}),
    "Notes search": Run(
        "Find my calibration note", _notes("search"), told_about={"read_note", "search_notes"}
    ),
    "Notes append": Run(
        "Find my calibration note and add this result to the note.",
        _notes("search", append=True),
        told_about={"read_note", "search_notes", "propose_note_append"},
    ),
    "Notes without access": Run("What did I write in my notes about NPH?"),
}


@dataclass(frozen=True)
class BuiltRun:
    prompt: str
    tools: frozenset[str]
    helpers: dict[str, dict[str, Any]]
    # What the tools that were called answered.
    answers: dict[str, str]

    @property
    def names(self) -> frozenset[str]:
        return self.tools | frozenset(self.helpers)


def _tool_names(tools: Any) -> frozenset[str]:
    return frozenset(tool.name for tool in tools)


def _build(run: Run, folder: Path) -> BuiltRun:
    settings = RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_worker_token="worker-token",
        memory_root=str(folder / "memory"),
        # The product's skills have texts of their own, which are not written for one run.
        skills_root=str(folder),
        qwen_vlm_enabled=run.vision_model,
        qwen_vlm_base_url="http://vision.test/v1",
        qwen_vlm_api_key="key",
    )
    context = AgentRunContext(
        **{
            "assistant_id": "ultra-research-agent",
            "org_id": "org-1",
            "user_id": "user-1",
            "project_id": "project-1",
            "thread_id": "thread-1",
            "run_id": "run-1",
            "goal": run.goal,
            "workspace_root": str(folder / "workspace"),
            "artifact_root": str(folder / "outputs"),
        }
        | run.context
    )
    # Both ways to start a helper answer an unknown name with the names they accept.
    calls = [
        {"name": "tool_capability_manifest", "args": {}, "id": "manifest"},
        {"name": "task", "args": {"subagent_type": "nobody", "description": "x"}, "id": "task"},
        {"name": "map_task", "args": {"subagent_type": "nobody", "items": ["x"]}, "id": "map_task"},
    ]
    model = ScriptedModel(answers=[AIMessage("", tool_calls=calls), AIMessage("Done.")])
    helpers: list[dict[str, Any]] = []
    table_tool = StructuredTool.from_function(lambda: "", name=TABLE_TOOL, description="Tables.")

    def vision_tools(*args: Any, **kwargs: Any) -> list[Any]:
        tools = [tool for tool in build_vision_tools(*args, **kwargs) if tool.name != TABLE_TOOL]
        return [*tools, table_tool] if run.table_tool else tools

    def keep_helpers(**kwargs: Any) -> Any:
        helpers.extend(kwargs["subagents"])
        return create_deep_agent(**kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ultra_deepagents.agent.build.build_vision_tools", vision_tools)
        patch.setattr("ultra_deepagents.agent.build.create_deep_agent", keep_helpers)
        agent = build_research_agent(
            settings,
            model=model,
            workspace_dir=folder / "workspace",
            artifact_dir=folder / "outputs",
            context=context,
        )
    state = asyncio.run(agent.ainvoke({"messages": [HumanMessage(run.goal)]}, context=context))
    messages, tools = model.calls[0]
    return BuiltRun(
        prompt=messages[0].text,
        tools=_tool_names(tools),
        helpers={helper["name"]: helper for helper in helpers},
        answers={
            message.tool_call_id: message.text
            for message in state["messages"]
            if message.type == "tool"
        },
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, BuiltRun]:
    return {name: _build(run, tmp_path_factory.mktemp("run")) for name, run in RUNS.items()}


def _named(text: str, names: frozenset[str]) -> set[str]:
    """The tools and helpers among ``names`` that a text speaks about."""
    # A name that is also a plain word cannot be told from prose, except for "task".
    named = {
        name
        for name in names
        if not name.isalpha() and re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text)
    }
    return named | ({"task"} if re.search(r"\btask tool\b|`task`", text) else set())


@pytest.mark.parametrize("name", RUNS)
def test_every_tool_and_helper_that_a_prompt_names_exists_in_the_run(name, built):
    everything = frozenset().union(
        *(run.names for run in built.values()),
        *(
            _tool_names(helper["tools"])
            for run in built.values()
            for helper in run.helpers.values()
        ),
    )
    run = built[name]
    helper_tools = frozenset().union(*(_tool_names(h["tools"]) for h in run.helpers.values()))
    file_tools = run.tools & {"ls", "read_file", "write_file", "edit_file", "write_todos"}

    assert _named(run.prompt, everything) <= run.names | helper_tools
    assert RUNS[name].told_about <= _named(run.prompt, everything)
    for helper in run.helpers.values():
        assert _named(helper["description"], everything) <= run.names
        assert _named(helper["system_prompt"], everything) <= (
            _tool_names(helper["tools"]) | file_tools | frozenset(run.helpers)
        ), helper["name"]
        assert "MegaSeg" not in helper["description"] + helper["system_prompt"]
    assert "MegaSeg" not in run.prompt


@pytest.mark.parametrize("name", [name for name in RUNS if "Note" not in name])
def test_the_manifest_lists_the_helpers_that_the_tools_accept(name, built):
    run = built[name]
    manifest = json.loads(run.answers["manifest"])

    def accepted_by(tool: str) -> list[str]:
        return re.findall(r"`([\w-]+)`", run.answers[tool].partition("allowed types are")[2])

    assert sorted(manifest["map_task_targets"]) == sorted(accepted_by("map_task"))
    listed = {helper["name"] for helper in manifest["available_subagents"]}
    assert listed == set(run.helpers) == set(accepted_by("task"))
    builtin_tools = {tool["name"] for tool in manifest["deepagents_builtin_tools"]}
    assert builtin_tools | set(manifest["registered_tools"]) | {"tool_capability_manifest"} == (
        run.tools
    )


def test_two_tools_of_a_run_cannot_have_the_same_name():
    def named(name: str) -> StructuredTool:
        return StructuredTool.from_function(lambda: "", name=name, description=name)

    with pytest.raises(ValueError, match="with the name: read_note$"):
        RunSurface.of([named("read_note"), named("search_notes"), named("read_note")])
