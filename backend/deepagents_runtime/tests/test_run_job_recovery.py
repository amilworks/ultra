"""A run goes on when its model goes silent, its connection breaks or its agent repeats itself."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    TitleModel,
    answer,
    text_delta,
    tool_finished,
    tool_started,
)
from openai import APIConnectionError
from ultra_deepagents.run.errors import ModelStreamDisconnectedError
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


def test_run_job_fails_terminal_when_deepagents_stream_goes_idle(tmp_path: Path):
    async def silent_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-hang-1", {"command": "python plot.py"})
        yield tool_finished("call-hang-1", "script completed")
        await asyncio.Event().wait()

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=0.01,
            model_stream_idle_max_recoveries=0,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a plot.",
            messages=[{"role": "user", "content": "Create a plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(TimeoutError, match="Deep Agents stream produced no events"):
            await asyncio.wait_for(
                run_job(
                    job,
                    settings,
                    publish_event=publish,
                    agent_factory=lambda *_args, **_kwargs: FakeAgent(silent_after_a_tool),
                ),
                timeout=1.0,
            )
        return published

    events = asyncio.run(scenario())

    assert [event["event_kind"] for event in events] == [
        "run.started",
        "tool_call.started",
        "tool_call.completed",
        "trace.model.stalled",
        "run.failed",
    ]
    assert events[-2]["payload"]["idle_scope"] == "stream"
    assert events[-2]["payload"]["recoveries_exhausted"] is True
    assert "Deep Agents stream produced no events" in events[-1]["message"]


def test_run_job_does_not_label_underlying_timeout_as_idle_recovery(tmp_path: Path):
    async def upstream_timeout(_call: AgentCall):
        raise TimeoutError("upstream subagent stream timed out")
        yield  # pragma: no cover

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=0.0,
            model_stream_idle_max_recoveries=2,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Run a delegated audit.",
            messages=[{"role": "user", "content": "Run a delegated audit."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(TimeoutError, match="upstream subagent stream timed out"):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: FakeAgent(upstream_timeout),
            )
        return published

    events = asyncio.run(scenario())

    assert [event["event_kind"] for event in events] == ["run.started", "run.failed"]
    assert events[-1]["payload"]["error"] == "upstream subagent stream timed out"
    assert not any(
        event.get("payload", {}).get("reason") == "model_stream_idle" for event in events
    )


def test_run_job_recovers_from_one_idle_model_stream_before_failing(tmp_path: Path):
    async def silent_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-plot-1", {"command": "python plot.py"})
        yield tool_finished("call-plot-1", "saved /workspace/outputs/plot.png")
        await asyncio.Event().wait()

    async def scenario():
        fake_agent = FakeAgent(
            silent_after_a_tool,
            [answer("Recovered from the idle stream and summarized the saved plot.")],
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=0.01,
            model_stream_idle_max_recoveries=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Run the analysis and explain it.",
            messages=[{"role": "user", "content": "Run the analysis and explain it."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await asyncio.wait_for(
            run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: fake_agent,
            ),
            timeout=1.0,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    [_, recovery] = fake_agent.calls
    assert "model stream went idle" in recovery.prompt
    assert "same workspace" in recovery.prompt
    # Steers away from re-running work that already produced its output.
    assert "do NOT re-run a step whose output already exists" in recovery.prompt
    assert "KNOWN failure" in recovery.prompt
    assert result == "Recovered from the idle stream and summarized the saved plot."
    assert [event["event_kind"] for event in events] == [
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


def test_run_job_recovers_reasoning_only_dead_open_model_stream(tmp_path: Path):
    async def silent_after_reasoning(call: AgentCall):
        await call.reason("Reasoning without answering. " * 8, finished=False)
        await asyncio.Event().wait()
        yield  # pragma: no cover

    async def scenario():
        fake_agent = FakeAgent(
            silent_after_reasoning,
            [answer("Recovered and returned the complete delta-attention answer.")],
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
            model_stream_idle_max_recoveries=1,
        )
        prompt = "Can you provide real computations for delta attention?"
        job = RunJobEnvelope(
            run_id="run-reasoning-dead-open",
            thread_id="thread-reasoning-dead-open",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await asyncio.wait_for(
            run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: fake_agent,
            ),
            timeout=1.0,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    assert len(fake_agent.calls) == 2
    assert result == "Recovered and returned the complete delta-attention answer."
    assert "model stream went idle" in fake_agent.calls[1].prompt
    recovery = next(
        event for event in events if event.get("payload", {}).get("reason") == "model_stream_idle"
    )
    assert recovery["payload"]["timeout_seconds"] == 0.02
    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_output"
    assert stalled["payload"]["output_classification"] == "reasoning_only"
    assert [
        event["payload"]["status"]
        for event in events
        if event["event_kind"] == "trace.reasoning.delta"
    ] == ["running", "completed"]
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_preserves_partial_response_across_idle_recovery(tmp_path: Path):
    async def silent_after_text(_call: AgentCall):
        yield text_delta("First complete numerical section.")
        await asyncio.Event().wait()

    async def scenario():
        fake_agent = FakeAgent(silent_after_text, [answer("Second recovered numerical section.")])
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
            model_stream_idle_max_recoveries=1,
        )
        job = RunJobEnvelope(
            run_id="run-partial-response-idle",
            thread_id="thread-partial-response-idle",
            user_id="researcher-1",
            goal="Return both numerical sections.",
            messages=[{"role": "user", "content": "Return both numerical sections."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await asyncio.wait_for(
            run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: fake_agent,
            ),
            timeout=1.0,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    assert len(fake_agent.calls) == 2
    assert result == ("First complete numerical section.\n\nSecond recovered numerical section.")
    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_output"
    assert stalled["payload"]["output_classification"] == "partial_response"
    assert stalled["payload"]["visible_response_observed"] is True
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_recovers_from_mid_stream_connection_drop(tmp_path: Path):
    """The live 2026-08-16 failure: an ``httpx.ReadError`` in the middle of a turn."""

    async def drop_after_a_tool(_call: AgentCall):
        yield tool_started("execute", "call-eig-1", {"command": "python eig.py"})
        yield tool_finished("call-eig-1", "eigenvalues: [-2.14, -0.87, 0.13, 1.02, 2.55, 3.31]")
        raise APIConnectionError(request=httpx.Request("POST", "http://example.test/v1"))

    recovered = (
        "Resumed after the connection drop: the eigenvalues are "
        "[-2.14, -0.87, 0.13, 1.02, 2.55, 3.31]."
    )

    async def scenario():
        fake_agent = FakeAgent(drop_after_a_tool, [answer(recovered)])
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
        )
        prompt = "Compute the eigenvalues of the matrix and report them."
        job = RunJobEnvelope(
            run_id="run-disconnect-recovery",
            thread_id="thread-disconnect-recovery",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    assert result == recovered
    [_, retry] = fake_agent.calls
    assert "transient provider connection drop" in retry.prompt
    assert "do NOT re-run a step whose output already exists" in retry.prompt
    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_disconnect"
    recovery = next(
        event
        for event in events
        if event.get("payload", {}).get("reason") == "model_stream_disconnect"
    )
    assert recovery["payload"]["recovery_index"] == 1
    # A pure transport drop is NOT a thinking-path collapse: no escalation.
    assert recovery["payload"]["thinking_fallback_armed"] is False
    assert events[-1]["event_kind"] == "run.completed"


def test_run_job_fails_after_exhausting_disconnect_recoveries(tmp_path: Path):
    async def drop(_call: AgentCall):
        raise APIConnectionError(request=httpx.Request("POST", "http://example.test/v1"))
        yield  # pragma: no cover

    async def scenario():
        fake_agent = FakeAgent(drop, drop)
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
        )
        job = RunJobEnvelope(
            run_id="run-disconnect-exhausted",
            thread_id="thread-disconnect-exhausted",
            user_id="researcher-1",
            goal="anything",
            messages=[{"role": "user", "content": "anything"}],
        )
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(ModelStreamDisconnectedError):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: fake_agent,
            )
        return fake_agent

    fake_agent = asyncio.run(scenario())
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


def test_run_job_recovers_from_within_turn_progress_stall(tmp_path: Path):
    """The 6.7M-token livelock class: a turn that keeps re-running the same command
    with unchanged output must be ENDED (not the run) and corrected via one
    injected prompt — the within-turn complement to the idle recovery above."""

    async def scenario():
        fake_agent = FakeAgent(
            _repeats("python run_experiment.py", "results.csv is empty"),
            [answer("Diagnosed the empty CSV and finalized with current results.")],
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            progress_stall_threshold=3,
            progress_stall_max_recoveries=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Run the analysis and explain it.",
            messages=[{"role": "user", "content": "Run the analysis and explain it."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await asyncio.wait_for(
            run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: fake_agent,
            ),
            timeout=2.0,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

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
    tool_completed = [e for e in events if e["event_kind"] == "tool_call.completed"]
    assert len(tool_completed) == 4


def test_run_job_progress_stall_recoveries_exhausted_fail_without_empty_success(
    tmp_path: Path,
):
    """A model that ignores recovery is bounded and never reports empty success."""

    async def scenario():
        fake_agent = FakeAgent(*[_repeats("python broken.py", "no output")] * 4)
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            progress_stall_threshold=3,
            progress_stall_max_recoveries=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Run the analysis.",
            messages=[{"role": "user", "content": "Run the analysis."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(RuntimeError, match="without a user-visible response"):
            await asyncio.wait_for(
                run_job(
                    job,
                    settings,
                    publish_event=publish,
                    agent_factory=lambda *_args, **_kwargs: fake_agent,
                ),
                timeout=2.0,
            )
        return published, fake_agent

    events, fake_agent = asyncio.run(scenario())

    stall_events = [
        event for event in events if event.get("payload", {}).get("reason") == "progress_stall"
    ]
    assert len(stall_events) >= 2
    assert stall_events[-1]["payload"]["recoveries_exhausted"] is True
    assert "finalizing the run honestly" in stall_events[-1]["message"]
    kinds = [event["event_kind"] for event in events]
    assert "run.completed" not in kinds
    assert kinds[-1] == "run.failed"
    # Bounded: initial attempt + 1 recovery (+ possibly bounded completion-guard
    # continuations that re-trip the guard and exhaust immediately).
    assert len(fake_agent.calls) <= 4
