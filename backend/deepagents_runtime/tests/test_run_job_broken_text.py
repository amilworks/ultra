"""A model that thinks in circles or writes control tokens: nobody sees it, and the run goes on."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fake_agent import AgentCall, FakeAgent, TitleModel, answer, text_delta
from langchain_core.messages import HumanMessage
from ultra_deepagents.model import build_chat_model
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


async def _degenerate_reasoning(call: AgentCall):
    await call.reason(*["the — wait — the — — continue — " * 24] * 8)
    yield  # pragma: no cover


def test_run_job_aborts_degenerate_reasoning_and_returns_full_recovery(tmp_path: Path):
    async def scenario():
        fake_agent = FakeAgent(
            _degenerate_reasoning, [answer("Recovered with one complete, coherent answer.")]
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
        )
        prompt = "Can you provide real computations for delta attention?"
        job = RunJobEnvelope(
            run_id="run-degenerate-reasoning",
            thread_id="thread-degenerate-reasoning",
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

    assert len(fake_agent.calls) == 2
    assert "malformed repetitive token loop" in fake_agent.calls[1].prompt
    assert result == "Recovered with one complete, coherent answer."
    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "reasoning_quality"
    assert stalled["payload"]["quality_signal"] == "dashlike_density"
    assert stalled["payload"]["recoveries_exhausted"] is False
    recovery = next(
        event
        for event in events
        if event.get("payload", {}).get("reason") == "reasoning_degeneration"
    )
    assert recovery["payload"]["recovery_index"] == 1
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result
    assert not any(event["event_kind"] == "run.failed" for event in events)


def test_run_job_aborts_repeated_word_reasoning_and_returns_full_recovery(tmp_path: Path):
    async def repeated_reasoning(call: AgentCall):
        await call.reason(("Retrieval Retrieval Retrieval Retrieval | Delta " * 180).strip())
        yield  # pragma: no cover

    async def scenario():
        fake_agent = FakeAgent(
            repeated_reasoning, [answer("Recovered with a coherent explanation of the plot.")]
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
        )
        prompt = "Explain the delta-attention retrieval calculation."
        job = RunJobEnvelope(
            run_id="run-repeated-reasoning",
            thread_id="thread-repeated-reasoning",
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

    assert len(fake_agent.calls) == 2
    assert result == "Recovered with a coherent explanation of the plot."
    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "reasoning_quality"
    assert stalled["payload"]["quality_signal"] == "lexical_repetition"
    assert stalled["payload"]["quality_max_repeated_trigram"] >= 48
    assert stalled["payload"]["quality_token_diversity"] <= 0.08
    assert "Retrieval Retrieval Retrieval" not in json.dumps(events)
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def _thinks_first() -> bool:
    """Whether the model would think before its answer if the run asked it now."""
    model = build_chat_model(RuntimeSettings(openai_model="deepseek_v4"))
    return "extra_body" not in model._get_request_payload([HumanMessage("Hello.")])


def _agent_that_goes_in_circles(thinks_first: list[bool]) -> FakeAgent:
    """Its first thought degenerates, its second turn has an answer."""

    async def degenerate(call: AgentCall):
        thinks_first.append(_thinks_first())
        async for event in _degenerate_reasoning(call):
            yield event

    async def recover(_call: AgentCall):
        thinks_first.append(_thinks_first())
        yield answer("Recovered with one complete, coherent answer.")

    return FakeAgent(degenerate, recover)


def test_a_run_goes_on_without_thinking_after_a_degenerate_thought(tmp_path: Path):
    """Only that run: the next one of the same worker thinks again."""

    first_run: list[bool] = []
    fresh_run: list[bool] = []

    async def scenario():
        fake_agent = _agent_that_goes_in_circles(first_run)
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
        )
        prompt = "Can you provide real computations for delta attention?"
        job = RunJobEnvelope(
            run_id="run-fallback-escalation",
            thread_id="thread-fallback-escalation",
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

        fresh_agent = _agent_that_goes_in_circles(fresh_run)
        fresh_job = RunJobEnvelope(
            run_id="run-fallback-reset",
            thread_id="thread-fallback-reset",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        await run_job(
            fresh_job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fresh_agent,
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Recovered with one complete, coherent answer."
    assert first_run == [True, False]
    assert fresh_run == [True, False]
    recovery = next(
        event
        for event in events
        if event.get("payload", {}).get("reason") == "reasoning_degeneration"
    )
    assert recovery["payload"]["thinking_fallback_armed"] is True


def test_a_run_goes_on_thinking_when_the_setting_says_so(tmp_path: Path):
    thinks_first: list[bool] = []

    async def scenario():
        fake_agent = _agent_that_goes_in_circles(thinks_first)
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_max_recoveries=1,
            degeneration_thinking_fallback=False,
        )
        prompt = "Can you provide real computations for delta attention?"
        job = RunJobEnvelope(
            run_id="run-fallback-disabled",
            thread_id="thread-fallback-disabled",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
        return published

    events = asyncio.run(scenario())

    assert thinks_first == [True, True]
    recovery = next(
        event
        for event in events
        if event.get("payload", {}).get("reason") == "reasoning_degeneration"
    )
    assert recovery["payload"]["thinking_fallback_armed"] is False


def test_run_job_recovers_malformed_protocol_after_idle_budget_is_exhausted(tmp_path: Path):
    """Exact live failure shape: two dead-open turns, then raw DSML text."""

    async def silent(_call: AgentCall):
        await asyncio.Event().wait()
        yield  # pragma: no cover

    async def scenario():
        fake_agent = FakeAgent(
            silent,
            silent,
            [
                text_delta("Computation verified. Now the figures.\n\n</｜DS"),
                text_delta('ML｜tool_calls>\n<｜DSML｜invoke name="execute">'),
            ],
            [
                answer(
                    "For q=(1,0), k=(1,0), and v=(2,3), the retrieval is (2,3); the delta "
                    "update subtracts the current prediction before adding the residual "
                    "outer product."
                )
            ],
        )
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_stream_idle_timeout_seconds=0.01,
            model_stream_idle_max_recoveries=2,
            model_protocol_max_recoveries=1,
        )
        prompt = "Can you provide real computations for delta attention?"
        job = RunJobEnvelope(
            run_id="run-malformed-protocol",
            thread_id="thread-malformed-protocol",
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

    assert len(fake_agent.calls) == 4
    assert "malformed internal tool protocol" in fake_agent.calls[-1].prompt
    assert "DSML" not in json.dumps(fake_agent.calls[-1].payload["messages"][:-1])
    assert result.startswith("For q=(1,0), k=(1,0), and v=(2,3)")
    stalled = [event for event in events if event["event_kind"] == "trace.model.stalled"]
    assert [event["payload"]["idle_scope"] for event in stalled] == [
        "stream",
        "stream",
        "model_protocol",
    ]
    protocol_stall = stalled[-1]
    assert protocol_stall["payload"]["quality_signal"] == "deepseek_dsml_control_token"
    assert protocol_stall["payload"]["recoveries_exhausted"] is False
    protocol_recovery = next(
        event for event in events if event.get("payload", {}).get("reason") == "model_protocol_leak"
    )
    assert protocol_recovery["payload"]["recovery_index"] == 1
    terminal = events[-1]
    assert terminal["event_kind"] == "run.completed"
    assert terminal["payload"]["response_text"] == result
    assert "DSML" not in result
    assert "tool_calls" not in result
    assert "DSML" not in json.dumps(events)
    assert not any(event["event_kind"] == "run.failed" for event in events)


def test_run_job_fails_closed_instead_of_completing_with_protocol_text(tmp_path: Path):
    agent = FakeAgent(
        [text_delta("Results follow.\n\n</｜DS"), text_delta("ML｜tool_calls>")],
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            model_protocol_max_recoveries=0,
        )
        job = RunJobEnvelope(
            run_id="run-malformed-protocol-exhausted",
            thread_id="thread-malformed-protocol-exhausted",
            user_id="researcher-1",
            goal="Return the calculation.",
            messages=[{"role": "user", "content": "Return the calculation."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(
            RuntimeError,
            match="malformed internal tool protocol text",
        ):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: agent,
            )
        return published

    events = asyncio.run(scenario())

    stalled = next(event for event in events if event["event_kind"] == "trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_protocol"
    assert stalled["payload"]["recoveries_exhausted"] is True
    assert events[-1]["event_kind"] == "run.failed"
    assert not any(event["event_kind"] == "run.completed" for event in events)
    visible = "".join(
        str(event.get("payload", {}).get("text") or "")
        for event in events
        if event["event_kind"] == "message.delta"
    )
    assert visible == "Results follow.\n\n"
    assert "DSML" not in visible
    assert "DSML" not in json.dumps(events)


def test_run_job_quarantines_legacy_protocol_response_from_model_history(tmp_path: Path):
    async def scenario():
        agent = FakeAgent([answer("The first plot shows the retrieval residual.")])
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=0,
        )
        job = RunJobEnvelope(
            run_id="run-legacy-protocol-history",
            thread_id="thread-legacy-protocol-history",
            user_id="researcher-1",
            goal="Explain the first plot.",
            messages=[
                {"role": "user", "content": "Compute delta attention."},
                {
                    "role": "assistant",
                    "content": (
                        "Computation verified.\n\n</｜DSML｜tool_calls>"
                        '<｜DSML｜invoke name="execute">'
                    ),
                },
                {"role": "user", "content": "Explain the first plot."},
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published, agent

    result, events, agent = asyncio.run(scenario())

    assert result == "The first plot shows the retrieval residual."
    messages = agent.calls[0].payload["messages"]
    assert [message["role"] for message in messages] == ["user", "user"]
    assert "DSML" not in json.dumps(messages)
    quarantine = next(
        event for event in events if event["event_kind"] == "trace.history.quarantined"
    )
    assert quarantine["payload"] == {
        "reason": "model_protocol",
        "message_count": 1,
    }
    assert events[-1]["event_kind"] == "run.completed"
