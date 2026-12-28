"""A model that thinks in circles or writes control tokens: nobody sees it, and the run goes on."""

from __future__ import annotations

import asyncio
import json

import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    Published,
    TitleModel,
    answer,
    run_job_with,
    text_delta,
)
from langchain_core.messages import HumanMessage
from ultra_deepagents.model import build_chat_model
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


async def _degenerate_reasoning(call: AgentCall):
    await call.reason(*["the — wait — the — — continue — " * 24] * 8)
    yield  # pragma: no cover


def test_run_job_aborts_degenerate_reasoning_and_returns_full_recovery():
    fake_agent = FakeAgent(
        _degenerate_reasoning, [answer("Recovered with one complete, coherent answer.")]
    )
    prompt = "Can you provide real computations for delta attention?"
    events = Published()

    result = run_job_with(
        fake_agent, events, prompt, settings=RuntimeSettings(model_stream_idle_max_recoveries=1)
    )

    assert len(fake_agent.calls) == 2
    assert "malformed repetitive token loop" in fake_agent.calls[1].prompt
    assert result == "Recovered with one complete, coherent answer."
    [stalled] = events.of("trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "reasoning_quality"
    assert stalled["payload"]["quality_signal"] == "dashlike_density"
    assert stalled["payload"]["recoveries_exhausted"] is False
    [recovery] = events.of("trace.message.delta")
    assert recovery["payload"]["reason"] == "reasoning_degeneration"
    assert recovery["payload"]["recovery_index"] == 1
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result
    assert "run.failed" not in events.kinds


def test_run_job_aborts_repeated_word_reasoning_and_returns_full_recovery():
    async def repeated_reasoning(call: AgentCall):
        await call.reason(("Retrieval Retrieval Retrieval Retrieval | Delta " * 180).strip())
        yield  # pragma: no cover

    fake_agent = FakeAgent(
        repeated_reasoning, [answer("Recovered with a coherent explanation of the plot.")]
    )
    prompt = "Explain the delta-attention retrieval calculation."
    events = Published()

    result = run_job_with(
        fake_agent, events, prompt, settings=RuntimeSettings(model_stream_idle_max_recoveries=1)
    )

    assert len(fake_agent.calls) == 2
    assert result == "Recovered with a coherent explanation of the plot."
    [stalled] = events.of("trace.model.stalled")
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


def test_a_run_goes_on_without_thinking_after_a_degenerate_thought():
    """Only that run: the next one of the same worker thinks again."""
    first_run: list[bool] = []
    next_run: list[bool] = []
    events = Published()

    async def one_after_the_other() -> list[str]:
        # In one context, where thinking that stays off would be seen.
        return [
            await run_job(
                RunJobEnvelope(run_id=run_id, thread_id="thread-1", user_id="ada", goal="Compute."),
                RuntimeSettings(model_stream_idle_max_recoveries=1),
                publish_event=events,
                agent_factory=lambda *_args, seen=thinks_first, **_kwargs: (
                    _agent_that_goes_in_circles(seen)
                ),
                title_model_factory=lambda _settings: TitleModel(),
            )
            for run_id, thinks_first in (("run-1", first_run), ("run-2", next_run))
        ]

    results = asyncio.run(one_after_the_other())

    assert results == ["Recovered with one complete, coherent answer."] * 2
    assert first_run == [True, False]
    assert next_run == [True, False]
    recoveries = [event["payload"] for event in events.of("trace.message.delta")]
    assert [recovery["reason"] for recovery in recoveries] == ["reasoning_degeneration"] * 2
    assert [recovery["thinking_fallback_armed"] for recovery in recoveries] == [True, True]


def test_a_run_goes_on_thinking_when_the_setting_says_so():
    thinks_first: list[bool] = []
    events = Published()

    run_job_with(
        _agent_that_goes_in_circles(thinks_first),
        events,
        "Can you provide real computations for delta attention?",
        settings=RuntimeSettings(
            model_stream_idle_max_recoveries=1, degeneration_thinking_fallback=False
        ),
    )

    assert thinks_first == [True, True]
    [recovery] = events.of("trace.message.delta")
    assert recovery["payload"]["reason"] == "reasoning_degeneration"
    assert recovery["payload"]["thinking_fallback_armed"] is False


def test_run_job_recovers_malformed_protocol_after_idle_budget_is_exhausted():
    """Exact live failure shape: two dead-open turns, then raw DSML text."""

    async def silent(_call: AgentCall):
        await asyncio.Event().wait()
        yield  # pragma: no cover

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
    prompt = "Can you provide real computations for delta attention?"
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        prompt,
        settings=RuntimeSettings(
            model_stream_idle_timeout_seconds=0.01,
            model_stream_idle_max_recoveries=2,
            model_protocol_max_recoveries=1,
        ),
    )

    assert len(fake_agent.calls) == 4
    assert "malformed internal tool protocol" in fake_agent.calls[-1].prompt
    assert "DSML" not in json.dumps(fake_agent.calls[-1].payload["messages"][:-1])
    assert result.startswith("For q=(1,0), k=(1,0), and v=(2,3)")
    stalled = events.of("trace.model.stalled")
    assert [event["payload"]["idle_scope"] for event in stalled] == [
        "stream",
        "stream",
        "model_protocol",
    ]
    protocol_stall = stalled[-1]
    assert protocol_stall["payload"]["quality_signal"] == "deepseek_dsml_control_token"
    assert protocol_stall["payload"]["recoveries_exhausted"] is False
    protocol_recovery = events.of("trace.message.delta")[-1]
    assert protocol_recovery["payload"]["reason"] == "model_protocol_leak"
    assert protocol_recovery["payload"]["recovery_index"] == 1
    terminal = events[-1]
    assert terminal["event_kind"] == "run.completed"
    assert terminal["payload"]["response_text"] == result
    assert "DSML" not in result
    assert "tool_calls" not in result
    assert "DSML" not in json.dumps(events)
    assert "run.failed" not in events.kinds


def test_run_job_fails_closed_instead_of_completing_with_protocol_text():
    agent = FakeAgent([text_delta("Results follow.\n\n</｜DS"), text_delta("ML｜tool_calls>")])
    events = Published()

    with pytest.raises(RuntimeError, match="malformed internal tool protocol text"):
        run_job_with(
            agent,
            events,
            "Return the calculation.",
            settings=RuntimeSettings(model_protocol_max_recoveries=0),
        )

    [stalled] = events.of("trace.model.stalled")
    assert stalled["payload"]["idle_scope"] == "model_protocol"
    assert stalled["payload"]["recoveries_exhausted"] is True
    assert events[-1]["event_kind"] == "run.failed"
    assert "run.completed" not in events.kinds
    visible = "".join(
        str(event.get("payload", {}).get("text") or "") for event in events.of("message.delta")
    )
    assert visible == "Results follow.\n\n"
    assert "DSML" not in visible
    assert "DSML" not in json.dumps(events)


def test_run_job_quarantines_legacy_protocol_response_from_model_history():
    agent = FakeAgent([answer("The first plot shows the retrieval residual.")])
    events = Published()

    result = run_job_with(
        agent,
        events,
        "Explain the first plot.",
        job={
            "messages": [
                {"role": "user", "content": "Compute delta attention."},
                {
                    "role": "assistant",
                    "content": (
                        "Computation verified.\n\n</｜DSML｜tool_calls>"
                        '<｜DSML｜invoke name="execute">'
                    ),
                },
                {"role": "user", "content": "Explain the first plot."},
            ]
        },
        settings=RuntimeSettings(completion_max_continuations=0),
    )

    assert result == "The first plot shows the retrieval residual."
    messages = agent.calls[0].payload["messages"]
    assert [message["role"] for message in messages] == ["user", "user"]
    assert "DSML" not in json.dumps(messages)
    [quarantine] = events.of("trace.history.quarantined")
    assert quarantine["payload"] == {"reason": "model_protocol", "message_count": 1}
    assert events[-1]["event_kind"] == "run.completed"
