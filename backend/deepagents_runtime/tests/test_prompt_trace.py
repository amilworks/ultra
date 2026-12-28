"""The trace of a run says which prompt its model got, without repeating it."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from functools import partial
from typing import Any

import pytest
from fake_agent import Published, ScriptedModel, run_job_with
from langchain_core.messages import AIMessage
from ultra_deepagents.agent import build_research_agent

LOOK_AROUND = AIMessage("", tool_calls=[{"name": "ls", "args": {"path": "/"}, "id": "call-1"}])
ANSWER = AIMessage("Done.")
DYNAMICS_GOAL = "Compute Lyapunov exponents for the logistic map and classify its regimes."
PRO_MODE = {"workflow_hint": {"id": "pro_mode"}}
WITH_NOTES = {"selection_context": {"note_access": {"mode": "search"}}}


def _run(
    *answers: AIMessage,
    goal: str = "What is a Voronoi diagram?",
    undeliverable: str = "",
    **job: Any,
) -> tuple[Published, ScriptedModel]:
    """Run the real agent; return the events that got through and the model that was asked.

    A model that has given all its answers fails, and the run with it.
    """
    model = ScriptedModel(answers=list(answers))
    events = Published()

    async def publish(event: dict[str, Any]) -> None:
        if event["event_kind"] == undeliverable:
            raise ConnectionError("The event stream is gone.")
        await events(event)

    with suppress(IndexError):
        run_job_with(partial(build_research_agent, model=model), publish, goal, job=job)
    return events, model


def _record(events: Published) -> dict[str, Any]:
    [event] = events.of("trace.model.prompt")
    return event["payload"]


def test_a_run_records_the_prompt_of_its_first_model_call():
    events, model = _run(LOOK_AROUND, ANSWER)
    record = _record(events)

    assert len(model.calls) == 2
    prompt = model.calls[0][0][0].text
    assert record["sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert record["characters"] == len(prompt)
    assert "Voronoi" in prompt
    assert "Voronoi" not in json.dumps(record)
    assert events.kinds.index("trace.model.prompt") < events.kinds.index("tool_call.started")


def test_equal_instructions_can_be_told_across_runs():
    first = _record(_run(ANSWER)[0])
    second = _record(_run(ANSWER, run_id="run-2")[0])
    coding = _record(_run(ANSWER, run_id="run-3", goal="Write a script")[0])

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
def test_the_record_names_the_sections_of_the_prompt(goal, job, present, absent):
    sections = _record(_run(ANSWER, goal=goal, **job)[0])["sections"]

    assert present <= set(sections)
    assert absent.isdisjoint(sections)


def test_the_prompt_is_on_record_when_the_model_fails():
    events, _model = _run()

    assert _record(events)["characters"] > 0
    assert "run.completed" not in events.kinds


def test_a_run_goes_on_when_its_prompt_cannot_be_recorded():
    events, _model = _run(ANSWER, undeliverable="trace.model.prompt")

    assert events[-1]["event_kind"] == "run.completed"
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
