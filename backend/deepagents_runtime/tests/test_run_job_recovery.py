"""A run goes on when its model goes silent, its connection breaks, its agent repeats itself, or its
user has sent one more message."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    Published,
    answer,
    run_job_with,
    text_delta,
    tool_finished,
    tool_started,
)
from openai import APIConnectionError
from ultra_deepagents.run.errors import ModelStreamDisconnectedError
from ultra_deepagents.settings import RuntimeSettings
from worker_stand_ins import ControlPlane


def test_run_job_fails_terminal_when_deepagents_stream_goes_idle():
    async def silent_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-hang-1", {"command": "python plot.py"})
        yield tool_finished("call-hang-1", "script completed")
        await asyncio.Event().wait()

    events = Published()

    with pytest.raises(TimeoutError, match="Deep Agents stream produced no events"):
        run_job_with(
            FakeAgent(silent_after_a_tool),
            events,
            "Create a plot.",
            settings=RuntimeSettings(
                model_stream_idle_timeout_seconds=0.01, model_stream_idle_max_recoveries=0
            ),
        )

    assert events.kinds == [
        "run.started",
        "tool_call.started",
        "tool_call.completed",
        "trace.model.stalled",
        "run.failed",
    ]
    assert events[-2]["payload"]["idle_scope"] == "stream"
    assert events[-2]["payload"]["recoveries_exhausted"] is True
    assert "Deep Agents stream produced no events" in events[-1]["message"]


def test_run_job_does_not_label_underlying_timeout_as_idle_recovery():
    async def upstream_timeout(_call: AgentCall):
        raise TimeoutError("upstream subagent stream timed out")
        yield  # pragma: no cover

    events = Published()

    with pytest.raises(TimeoutError, match="upstream subagent stream timed out"):
        run_job_with(
            FakeAgent(upstream_timeout),
            events,
            "Run a delegated audit.",
            settings=RuntimeSettings(
                model_stream_idle_timeout_seconds=0.0, model_stream_idle_max_recoveries=2
            ),
        )

    assert events.kinds == ["run.started", "run.failed"]
    assert events[-1]["payload"]["error"] == "upstream subagent stream timed out"
    assert not any(
        event.get("payload", {}).get("reason") == "model_stream_idle" for event in events
    )


def test_run_job_recovers_from_one_idle_model_stream_before_failing():
    async def silent_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-plot-1", {"command": "python plot.py"})
        yield tool_finished("call-plot-1", "saved /workspace/outputs/plot.png")
        await asyncio.Event().wait()

    fake_agent = FakeAgent(
        silent_after_a_tool,
        [answer("Recovered from the idle stream and summarized the saved plot.")],
    )
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Run the analysis and explain it.",
        settings=RuntimeSettings(
            model_stream_idle_timeout_seconds=0.01, model_stream_idle_max_recoveries=1
        ),
    )

    [_, recovery] = fake_agent.calls
    assert "model stream went idle" in recovery.prompt
    assert "same workspace" in recovery.prompt
    # Steers away from re-running work that already produced its output.
    assert "do NOT re-run a step whose output already exists" in recovery.prompt
    assert "KNOWN failure" in recovery.prompt
    assert result == "Recovered from the idle stream and summarized the saved plot."
    assert events.kinds == [
        "run.started",
        "tool_call.started",
        "tool_call.completed",
        "trace.model.stalled",
        "trace.message.delta",
        "run.completed",
    ]
    assert events[3]["payload"]["idle_scope"] == "stream"
    assert events[4]["payload"]["recovery_index"] == 1
    assert events[4]["payload"]["reason"] == "model_stream_idle"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_recovers_reasoning_only_dead_open_model_stream():
    async def silent_after_reasoning(call: AgentCall):
        await call.reason("Reasoning without answering. " * 8, finished=False)
        await asyncio.Event().wait()
        yield  # pragma: no cover

    fake_agent = FakeAgent(
        silent_after_reasoning,
        [answer("Recovered and returned the complete delta-attention answer.")],
    )
    prompt = "Can you provide real computations for delta attention?"
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        prompt,
        settings=RuntimeSettings(
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
            model_stream_idle_max_recoveries=1,
        ),
    )

    assert len(fake_agent.calls) == 2
    assert result == "Recovered and returned the complete delta-attention answer."
    assert "model stream went idle" in fake_agent.calls[1].prompt
    [recovery] = events.of("trace.message.delta")
    assert recovery["payload"]["reason"] == "model_stream_idle"
    assert recovery["payload"]["timeout_seconds"] == 0.02
    [stalled] = events.of("trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_output"
    assert stalled["payload"]["output_classification"] == "reasoning_only"
    assert [event["payload"]["status"] for event in events.of("trace.reasoning.delta")] == [
        "running",
        "completed",
    ]
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_preserves_partial_response_across_idle_recovery():
    async def silent_after_text(_call: AgentCall):
        yield text_delta("First complete numerical section.")
        await asyncio.Event().wait()

    fake_agent = FakeAgent(silent_after_text, [answer("Second recovered numerical section.")])
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Return both numerical sections.",
        settings=RuntimeSettings(
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
            model_stream_idle_max_recoveries=1,
        ),
    )

    assert len(fake_agent.calls) == 2
    assert result == "First complete numerical section.\n\nSecond recovered numerical section."
    [stalled] = events.of("trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_output"
    assert stalled["payload"]["output_classification"] == "partial_response"
    assert stalled["payload"]["visible_response_observed"] is True
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_recovers_from_mid_stream_connection_drop():
    """The live 2026-08-16 failure: an ``httpx.ReadError`` in the middle of a turn."""

    async def drop_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-eig-1", {"command": "python eig.py"})
        yield tool_finished("call-eig-1", "eigenvalues: [-2.14, -0.87, 0.13, 1.02, 2.55, 3.31]")
        raise APIConnectionError(request=httpx.Request("POST", "http://example.test/v1"))

    recovered = (
        "Resumed after the connection drop: the eigenvalues are "
        "[-2.14, -0.87, 0.13, 1.02, 2.55, 3.31]."
    )
    fake_agent = FakeAgent(drop_after_a_tool, [answer(recovered)])
    prompt = "Compute the eigenvalues of the matrix and report them."
    events = Published()

    result = run_job_with(
        fake_agent, events, prompt, settings=RuntimeSettings(model_stream_idle_max_recoveries=1)
    )

    assert result == recovered
    [_, retry] = fake_agent.calls
    assert "transient provider connection drop" in retry.prompt
    assert "do NOT re-run a step whose output already exists" in retry.prompt
    [stalled] = events.of("trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_disconnect"
    [recovery] = events.of("trace.message.delta")
    assert recovery["payload"]["reason"] == "model_stream_disconnect"
    assert recovery["payload"]["recovery_index"] == 1
    # A pure transport drop is NOT a thinking-path collapse: no escalation.
    assert recovery["payload"]["thinking_fallback_armed"] is False
    assert events[-1]["event_kind"] == "run.completed"


def test_run_job_fails_after_exhausting_disconnect_recoveries():
    async def drop(_call: AgentCall):
        raise APIConnectionError(request=httpx.Request("POST", "http://example.test/v1"))
        yield  # pragma: no cover

    fake_agent = FakeAgent(drop, drop)
    events = Published()

    with pytest.raises(ModelStreamDisconnectedError):
        run_job_with(
            fake_agent,
            events,
            "anything",
            settings=RuntimeSettings(model_stream_idle_max_recoveries=1),
        )

    # initial attempt + exactly one bounded recovery, never an infinite loop
    assert len(fake_agent.calls) == 2


def _repeats(command: str, output: str):
    """A turn that runs one command again and again, then waits for the guard."""

    async def turn(_call: AgentCall):
        for index in range(10):
            yield tool_started("execute", f"call-{index}", {"command": command})
            yield tool_finished(f"call-{index}", output)
        await asyncio.Event().wait()

    return turn


def test_run_job_recovers_from_within_turn_progress_stall():
    """The 6.7M-token livelock class: a turn that keeps re-running the same command
    with unchanged output must be ENDED (not the run) and corrected via one
    injected prompt — the within-turn complement to the idle recovery above."""

    fake_agent = FakeAgent(
        _repeats("python run_experiment.py", "results.csv is empty"),
        [answer("Diagnosed the empty CSV and finalized with current results.")],
    )
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Run the analysis and explain it.",
        settings=RuntimeSettings(progress_stall_threshold=3, progress_stall_max_recoveries=1),
    )

    [_, recovery] = fake_agent.calls
    assert "Progress stall detected" in recovery.prompt
    assert "python run_experiment.py" in recovery.prompt
    assert "Do not re-run any repeated command" in recovery.prompt
    assert result == "Diagnosed the empty CSV and finalized with current results."
    stall_events = [
        event for event in events if event.get("payload", {}).get("reason") == "progress_stall"
    ]
    assert len(stall_events) == 1
    payload = stall_events[0]["payload"]
    assert payload["recovery_index"] == 1
    assert payload["recoveries_exhausted"] is False
    assert payload["stall_count"] == 3
    assert payload["repeated_commands"][0]["command"] == "python run_experiment.py"
    assert events[-1]["event_kind"] == "run.completed"
    # The turn was aborted at the threshold: 1 novel + 3 repeats = 4 exec pairs,
    # never the fake's full 10 (the guard, not the hang, ended the turn).
    assert len(events.of("tool_call.completed")) == 4


def test_run_job_progress_stall_recoveries_exhausted_fail_without_empty_success():
    """A model that ignores recovery is bounded and never reports empty success."""

    fake_agent = FakeAgent(*[_repeats("python broken.py", "no output")] * 4)
    events = Published()

    with pytest.raises(RuntimeError, match="without a user-visible response"):
        run_job_with(
            fake_agent,
            events,
            "Run the analysis.",
            settings=RuntimeSettings(progress_stall_threshold=3, progress_stall_max_recoveries=1),
        )

    stall_events = [
        event for event in events if event.get("payload", {}).get("reason") == "progress_stall"
    ]
    assert len(stall_events) >= 2
    assert stall_events[-1]["payload"]["recoveries_exhausted"] is True
    assert "finalizing the run honestly" in stall_events[-1]["message"]
    assert "run.completed" not in events.kinds
    assert events[-1]["event_kind"] == "run.failed"
    # Bounded: initial attempt + 1 recovery (+ possibly bounded completion-guard
    # continuations that re-trip the guard and exhaust immediately).
    assert len(fake_agent.calls) <= 4


def test_a_message_that_comes_as_a_run_ends_gets_an_answer():
    """The control plane has accepted it, so the run may not end without it."""
    barrier = "/v2/runs/run-1/steer/barrier"
    late = {"steer_id": "steer-1", "message_id": "message-1", "content": "And its unit?"}
    fake_agent = FakeAgent([answer("It grows.")], [answer("The unit is cells.")])
    events = Published()

    with ControlPlane() as control:
        control.plan("POST", barrier, (200, {"pending": [late]}), (200, {"pending": []}))
        result = run_job_with(
            fake_agent,
            events,
            "What does the curve show?",
            settings=RuntimeSettings(control_base_url=control.url, control_worker_token="token"),
        )

    # It accepts messages from the start of a run on, and is told after each turn to stop.
    assert [r.method for r in control.requests if r.path == barrier] == ["DELETE", "POST", "POST"]
    [_, second] = fake_agent.calls
    assert second.payload["messages"][-1]["id"] == "message-1"
    assert second.prompt.endswith("\nAnd its unit?")
    assert events.kinds == ["run.started", "trace.message.delta", "run.completed"]
    assert events[1]["payload"]["steer_ids"] == ["steer-1"]
    assert result == "It grows.\n\nThe unit is cells."
