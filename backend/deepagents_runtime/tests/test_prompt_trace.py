"""The trace of a run says which prompt its model got, without repeating it."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fake_agent import ScriptedModel
from langchain_core.messages import AIMessage
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

Event = dict[str, Any]

LOOK_AROUND = AIMessage("", tool_calls=[{"name": "ls", "args": {"path": "/"}, "id": "call-1"}])
ANSWER = AIMessage("Done.")
DYNAMICS_GOAL = "Compute Lyapunov exponents for the logistic map and classify its regimes."
PRO_MODE = {"workflow_hint": {"id": "pro_mode"}}
WITH_NOTES = {"selection_context": {"note_access": {"mode": "search"}}}


def _run(
    folder: Path,
    *answers: AIMessage,
    goal: str = "What is a Voronoi diagram?",
    run_id: str = "run-1",
    undeliverable: str = "",
    **job: Any,
) -> tuple[list[Event], ScriptedModel]:
    """Run the real agent; return the events that got through and the model that was asked.

    A model that has given all its answers fails, and the run with it.
    """
    model = ScriptedModel(answers=list(answers))
    events: list[Event] = []

    async def publish(event: Event) -> None:
        if event["event_kind"] == undeliverable:
            raise ConnectionError("The event stream is gone.")
        events.append(event)

    message = {"role": "user", "content": goal}
    envelope = {"run_id": run_id, "user_id": "user-1", "goal": goal, "messages": [message], **job}
    settings = RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(folder / "workspaces"),
        artifact_root=str(folder / "artifacts"),
        memory_root=str(folder / "memory"),
        title_generation_enabled=False,
    )
    with suppress(IndexError):
        asyncio.run(
            run_job(
                RunJobEnvelope.from_dict(envelope),
                settings,
                publish_event=publish,
                agent_factory=partial(build_research_agent, model=model),
            )
        )
    return events, model


def _record(events: list[Event]) -> dict[str, Any]:
    [event] = [event for event in events if event["event_kind"] == "trace.model.prompt"]
    return event["payload"]


def test_a_run_records_the_prompt_of_its_first_model_call(tmp_path):
    events, model = _run(tmp_path, LOOK_AROUND, ANSWER)
    record = _record(events)

    assert len(model.calls) == 2
    prompt = model.calls[0][0][0].text
    assert record["sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert record["characters"] == len(prompt)
    assert "Voronoi" in prompt
    assert "Voronoi" not in json.dumps(record)
    kinds = [event["event_kind"] for event in events]
    assert kinds.index("trace.model.prompt") < kinds.index("tool_call.started")


def test_equal_instructions_can_be_told_across_runs(tmp_path):
    first = _record(_run(tmp_path, ANSWER)[0])
    second = _record(_run(tmp_path, ANSWER, run_id="run-2")[0])
    coding = _record(_run(tmp_path, ANSWER, run_id="run-3", goal="Write a script")[0])

    assert first["sha256"] != second["sha256"]
    assert first["instructions_sha256"] == second["instructions_sha256"]
    assert first["instructions_sha256"] != coding["instructions_sha256"]


@pytest.mark.parametrize(
    ("goal", "job", "present", "absent"),
    [
        ("What is a bond?", {}, {"core", "sandbox", "run_context"}, {"code_delegation"}),
        ("Write a script", {}, {"code_delegation"}, {"results_contract"}),
        # The missing results make this run ask its model a second time.
        (DYNAMICS_GOAL, PRO_MODE, {"results_contract"}, {"notes_boundary"}),
        ("What does it say?", WITH_NOTES, {"notes_boundary", "run_context"}, {"sandbox"}),
    ],
)
def test_the_record_names_the_sections_of_the_prompt(tmp_path, goal, job, present, absent):
    sections = _record(_run(tmp_path, ANSWER, goal=goal, **job)[0])["sections"]

    assert present <= set(sections)
    assert absent.isdisjoint(sections)


def test_the_prompt_is_on_record_when_the_model_fails(tmp_path):
    events, _model = _run(tmp_path)

    assert _record(events)["characters"] > 0
    assert "run.completed" not in [event["event_kind"] for event in events]


def test_a_run_goes_on_when_its_prompt_cannot_be_recorded(tmp_path):
    events, _model = _run(tmp_path, ANSWER, undeliverable="trace.model.prompt")

    assert events[-1]["event_kind"] == "run.completed"
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
