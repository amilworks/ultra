"""One turn of a scripted agent: its events and what is left of it."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    Published,
    Turn,
    answer,
    run_of,
    text_delta,
    tool_finished,
    tool_started,
)
from ultra_deepagents.code_execution.progress import (
    ExecuteProgressEvent,
    current_execute_progress_sink,
)
from ultra_deepagents.run.errors import ModelProtocolLeakError
from ultra_deepagents.run.turn import TurnResult, take_turn
from ultra_deepagents.trace_lens_inputs import TraceLensInputCallback


def _play(turn: Turn, published: Published, **run: Any) -> TurnResult:
    request = [{"role": "user", "content": "Measure the sample."}]
    return asyncio.run(take_turn(run_of(FakeAgent(turn), published, **run), request))


def test_a_thought_goes_out_before_the_answer():
    published = Published()

    async def think_then_answer(call: AgentCall):
        await call.reason("Thinking about the request.")
        yield text_delta("The answer is 42.")

    _play(think_then_answer, published)

    assert published.kinds == ["trace.reasoning.delta", "message.delta"]
    thought, text = published
    assert thought["payload"]["status"] == "completed"
    assert thought["payload"]["text"] == "Thinking about the request."
    assert text["payload"]["text"] == "The answer is 42."
    # Both ways of publishing share one sequence.
    assert [event["sequence"] for event in published] == [1, 2]


def test_the_open_thought_of_a_failed_turn_goes_out():
    published = Published()

    async def fail(call: AgentCall):
        await call.reason("The sample is too thin.", finished=False)
        raise RuntimeError("graph failed")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="graph failed"):
        _play(fail, published)

    assert [event["payload"]["text"] for event in published] == ["The sample is too thin."]


def test_a_run_that_reads_notes_shows_only_its_answer():
    published = Published()
    sentinel = "NOTE_SENTINEL_COPIED_BY_THE_MODEL"
    callbacks: list[Any] = []

    async def think_then_work_then_answer(call: AgentCall):
        callbacks.extend(call.config["callbacks"])
        await call.reason(sentinel)
        yield tool_started("execute", "call-1", {"command": f"echo {sentinel}"})
        line = ExecuteProgressEvent(
            command=f"echo {sentinel}",
            stream="stdout",
            text=sentinel,
            elapsed_seconds=1,
            output_size_chars=len(sentinel),
            progress_index=1,
        )
        await asyncio.to_thread(current_execute_progress_sink(), line)
        yield tool_finished("call-1", sentinel)
        yield text_delta(sentinel, namespace=["general-purpose"])
        yield text_delta("Safe final response.")

    _play(think_then_work_then_answer, published, reads_notes=True, trace_lens_inputs_enabled=True)

    assert published.kinds == [
        "trace.reasoning.delta",
        "tool_call.started",
        "tool_call.progress",
        "tool_call.completed",
        "subagent.message.delta",
        "message.delta",
    ]
    *private, text = published
    assert all(event["payload"]["redacted"] is True for event in private)
    assert text["payload"]["text"] == "Safe final response."
    assert sentinel not in json.dumps(published)
    assert not any(isinstance(callback, TraceLensInputCallback) for callback in callbacks)


def test_protocol_text_ends_the_turn_before_it_is_shown():
    published = Published()

    result = _play(
        [
            text_delta("Computation verified. Now the figures.\n\n</｜DS"),
            text_delta('ML｜tool_calls>\n<｜DSML｜invoke name="execute">'),
        ],
        published,
    )

    assert isinstance(result.error, ModelProtocolLeakError)
    assert result.error.details["protocol"] == "deepseek_dsml"
    assert published.kinds == ["message.delta"]
    assert published[0]["payload"]["text"] == "Computation verified. Now the figures.\n\n"
    assert result.streamed_text == "Computation verified. Now the figures.\n\n"


def test_protocol_text_in_the_last_state_is_no_answer():
    published = Published()

    result = _play([answer("</｜DSML｜tool_calls>")], published)

    assert isinstance(result.error, ModelProtocolLeakError)
    assert not result.written_text
    assert published == []
