from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest
from fake_agent import AgentCall, FakeAgent, answer, text_delta, tool_finished, tool_started
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from ultra_deepagents import runner
from ultra_deepagents.code_execution.progress import ExecuteProgressEvent
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
    ReasoningEventStreamer,
    ReasoningQualityGuard,
)
from ultra_deepagents.run.command_progress import CommandProgress
from ultra_deepagents.run.errors import AgentStreamIdleTimeoutError, ModelProtocolLeakError
from ultra_deepagents.run.events import RunEventSequencer
from ultra_deepagents.runner import _stream_agent_attempt
from ultra_deepagents.trace_lens_inputs import TraceLensInputCallback


def _context() -> AgentRunContext:
    return AgentRunContext(
        assistant_id="assistant_test",
        org_id="org_test",
        user_id="user_test",
        project_id="project_test",
        thread_id="thread_reasoning_test",
        run_id="run_reasoning_test",
        goal="Explain the result.",
        workspace_root="/tmp/ws",
        artifact_root="/tmp/art",
    )


def _notes_context() -> AgentRunContext:
    return replace(
        _context(),
        selection_context={
            "note_access": {
                "mode": "selected",
                "notes": [{"note_id": "note-private", "revision": 1}],
            }
        },
    )


def _reasoning_chunk(text: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(
        message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": text})
    )


def _content_chunk(text: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content=text))


def _streamer(published: list[dict[str, Any]]) -> ReasoningEventStreamer:
    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    return ReasoningEventStreamer(
        context=_context(),
        sequencer=RunEventSequencer("run_reasoning_test"),
        publish_event=publish_event,
    )


def test_streamer_coalesces_thinking_and_closes_on_first_answer_token():
    published: list[dict[str, Any]] = []
    streamer = _streamer(published)
    long_thought = "Weighing the estimator variance against bias. " * 5  # > 160 chars

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await streamer.on_llm_new_token("", chunk=_reasoning_chunk(long_thought), run_id=run_id)
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Settling on the answer."), run_id=run_id
        )
        await streamer.on_llm_new_token("The", chunk=_content_chunk("The"), run_id=run_id)
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    kinds = [event["event_kind"] for event in published]
    assert kinds == ["trace.reasoning.delta", "trace.reasoning.delta"]
    first, second = published
    assert first["payload"]["status"] == "running"
    assert first["payload"]["text"] == long_thought
    assert second["payload"]["status"] == "completed"
    assert second["payload"]["text"] == "Settling on the answer."
    assert [event["sequence"] for event in published] == [1, 2]
    assert streamer.observed_chars == len(long_thought) + len("Settling on the answer.")


def test_streamer_emits_content_free_reasoning_for_notes_enabled_runs():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    streamer = ReasoningEventStreamer(
        context=_notes_context(),
        sequencer=RunEventSequencer("run_reasoning_test"),
        publish_event=publish_event,
        redact_content=True,
    )
    sentinel = "NOTE_SENTINEL_REASONING_MUST_NOT_PERSIST"

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await streamer.on_llm_new_token(
            "",
            chunk=_reasoning_chunk(sentinel),
            run_id=run_id,
        )
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert len(published) == 1
    event = published[0]
    assert event["message"] is None
    assert event["payload"] == {
        "source": "coordinator",
        "status": "completed",
        "redacted": True,
        "reasoning_chars": len(sentinel),
    }
    assert sentinel not in json.dumps(published)


def test_streamer_closes_round_on_model_end_before_tools():
    published: list[dict[str, Any]] = []
    streamer = _streamer(published)

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Need to check the profile first."), run_id=run_id
        )
        # Tool-calling rounds end without any visible content tokens.
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert [event["event_kind"] for event in published] == ["trace.reasoning.delta"]
    assert published[0]["payload"]["status"] == "completed"
    assert published[0]["payload"]["text"] == "Need to check the profile first."


def test_streamer_accepts_real_coordinator_callback_metadata():
    published: list[dict[str, Any]] = []
    streamer = _streamer(published)

    async def scenario() -> None:
        run_id = uuid4()
        # Metadata shape observed live from the deepagents coordinator graph.
        await streamer.on_chat_model_start(
            {},
            [],
            run_id=run_id,
            metadata={
                "lc_agent_name": "ultra-research-agent",
                "langgraph_node": "model",
                "langgraph_checkpoint_ns": "model:deddceff-29e3-3a52-0140-a1a58a08ca3b",
            },
        )
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Coordinator thinking."), run_id=run_id
        )
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert [event["event_kind"] for event in published] == ["trace.reasoning.delta"]


def test_streamer_ignores_subagent_model_calls():
    published: list[dict[str, Any]] = []
    streamer = _streamer(published)

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start(
            {},
            [],
            run_id=run_id,
            metadata={"lc_agent_name": "code-runner"},
        )
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Subagent private thinking."), run_id=run_id
        )
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert published == []


def test_streamer_never_splices_overlapping_coordinator_calls():
    published: list[dict[str, Any]] = []
    streamer = _streamer(published)

    async def scenario() -> None:
        first_run = uuid4()
        second_run = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=first_run, metadata={})
        await streamer.on_chat_model_start({}, [], run_id=second_run, metadata={})
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("First model thought."), run_id=first_run
        )
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Second model thought."), run_id=second_run
        )
        await streamer.on_llm_end(None, run_id=second_run)
        await streamer.on_llm_end(None, run_id=first_run)

    asyncio.run(scenario())

    assert [event["payload"]["text"] for event in published] == [
        "Second model thought.",
        "First model thought.",
    ]
    assert all(event["payload"]["status"] == "completed" for event in published)


def test_reasoning_quality_guard_rejects_observed_dash_token_loop():
    guard = ReasoningQualityGuard()
    bad_fragment = "the — wait — the — — continue — " * 24

    async def scenario() -> None:
        run_id = uuid4()
        await guard.on_chat_model_start({}, [], run_id=run_id, metadata={})
        for _ in range(8):
            await guard.on_llm_new_token(
                "",
                chunk=_reasoning_chunk(bad_fragment),
                run_id=run_id,
            )

    with pytest.raises(ReasoningDegenerationError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.verdict.signal == "dashlike_density"
    assert exc_info.value.verdict.window_chars >= 512
    assert exc_info.value.verdict.dashlike_count >= 32
    assert exc_info.value.reasoning_chars >= 512


def test_reasoning_quality_guard_rejects_observed_retrieval_token_loop():
    guard = ReasoningQualityGuard()
    repeated = ("Retrieval Retrieval Retrieval Retrieval | Delta " * 180).strip()

    async def scenario() -> None:
        run_id = uuid4()
        await guard.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await guard.on_llm_new_token(
            "",
            chunk=_reasoning_chunk(repeated),
            run_id=run_id,
        )

    with pytest.raises(ReasoningDegenerationError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.verdict.signal == "lexical_repetition"
    assert exc_info.value.verdict.max_repeated_trigram >= 48
    assert exc_info.value.verdict.token_diversity <= 0.08
    assert exc_info.value.reasoning_chars >= 2048


def test_reasoning_quality_guard_allows_coherent_scientific_reasoning():
    guard = ReasoningQualityGuard()
    coherent = (
        "Compare the measured estimate with the independent calculation, retain units, "
        "and report the uncertainty. The first result—while preliminary—agrees with the "
        "replicate. "
    ) * 30

    async def scenario() -> None:
        run_id = uuid4()
        await guard.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await guard.on_llm_new_token(
            "",
            chunk=_reasoning_chunk(coherent),
            run_id=run_id,
        )
        await guard.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())


def test_streamer_swallows_publish_failures():
    events_seen = 0

    async def failing_publish(_event: dict[str, Any]) -> None:
        nonlocal events_seen
        events_seen += 1
        raise RuntimeError("nats down")

    streamer = ReasoningEventStreamer(
        context=_context(),
        sequencer=RunEventSequencer("run_reasoning_test"),
        publish_event=failing_publish,
    )

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await streamer.on_llm_new_token("", chunk=_reasoning_chunk("Thought."), run_id=run_id)
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert events_seen == 1


def test_execute_progress_streamer_publishes_threaded_tool_progress():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def scenario() -> None:
        streamer = CommandProgress(
            context=_context(),
            sequencer=RunEventSequencer("run_reasoning_test"),
            publish_event=publish_event,
        )
        streamer.bind_tool_event(
            {
                "event_kind": "tool_call.started",
                "payload": {
                    "tool_name": "execute",
                    "status": "started",
                    "tool_call_id": "call-exec-1",
                },
                "agent_role": "code-runner",
                "scope_id": "code-runner:execute",
            }
        )
        await asyncio.to_thread(
            streamer.emit_sync,
            ExecuteProgressEvent(
                command="python run_full_experiment.py",
                stream="stdout",
                text="[17/192] condition ok",
                elapsed_seconds=42.5,
                output_size_chars=2048,
                progress_index=3,
                suppressed_line_count=2,
            ),
        )

    asyncio.run(scenario())

    assert [event["event_kind"] for event in published] == ["tool_call.progress"]
    event = published[0]
    assert event["sequence"] == 1
    assert event["payload"]["tool_name"] == "execute"
    assert event["payload"]["status"] == "progress"
    assert event["payload"]["tool_call_id"] == "call-exec-1"
    assert event["payload"]["text"] == "[17/192] condition ok"
    assert event["payload"]["stream"] == "stdout"
    assert event["payload"]["command_preview"] == "python run_full_experiment.py"
    assert event["payload"]["progress_index"] == 3
    assert event["payload"]["suppressed_line_count"] == 2
    assert event["agent_role"] == "code-runner"
    assert event["scope_id"] == "code-runner:execute"


def test_execute_progress_streamer_redacts_notes_enabled_output():
    published: list[dict[str, Any]] = []
    sentinel = "NOTE_SENTINEL_IN_SUBPROCESS_OUTPUT"

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def scenario() -> None:
        streamer = CommandProgress(
            context=_notes_context(),
            sequencer=RunEventSequencer("run_reasoning_test"),
            publish_event=publish_event,
        )
        streamer.bind_tool_event(
            {
                "event_kind": "tool_call.started",
                "payload": {
                    "tool_name": "execute",
                    "status": "started",
                    "tool_call_id": "call-exec-notes",
                },
            }
        )
        await asyncio.to_thread(
            streamer.emit_sync,
            ExecuteProgressEvent(
                command=f"printf {sentinel}",
                stream="stdout",
                text=sentinel,
                elapsed_seconds=1,
                output_size_chars=len(sentinel),
                progress_index=1,
                suppressed_line_count=0,
            ),
        )

    asyncio.run(scenario())

    assert len(published) == 1
    event = published[0]
    assert event["message"] == ""
    assert event["payload"] == {
        "tool_name": "execute",
        "status": "progress",
        "redacted": True,
        "progress_kind": "output",
        "progress_index": 1,
        "tool_call_id": "call-exec-notes",
    }
    assert sentinel not in json.dumps(published)


def test_stream_agent_attempt_publishes_reasoning_before_answer():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def think_then_answer(call: AgentCall):
        await call.reason("Thinking about the request.")
        yield text_delta("The answer is 42.")

    agent = FakeAgent(think_then_answer)

    async def scenario() -> None:
        await _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Explain the result."}],
            context=_context(),
            sequencer=RunEventSequencer("run_reasoning_test"),
            publish_event=publish_event,
        )

    asyncio.run(scenario())

    kinds = [event["event_kind"] for event in published]
    assert kinds == ["trace.reasoning.delta", "message.delta"]
    assert published[0]["payload"]["status"] == "completed"
    assert published[0]["payload"]["text"] == "Thinking about the request."
    assert published[1]["payload"]["text"] == "The answer is 42."
    # Sequences stay strictly increasing across both publish paths.
    assert [event["sequence"] for event in published] == [1, 2]


def test_stream_agent_attempt_publishes_pending_reasoning_of_a_failed_turn():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def failing_turn(call: AgentCall):
        await call.reason("The sample is too thin.", finished=False)
        raise RuntimeError("graph failed")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="graph failed"):
        asyncio.run(
            _stream_agent_attempt(
                FakeAgent(failing_turn),
                messages=[{"role": "user", "content": "Measure the sample."}],
                context=_context(),
                sequencer=RunEventSequencer("run_reasoning_test"),
                publish_event=publish_event,
            )
        )

    assert [event["payload"]["text"] for event in published] == ["The sample is too thin."]


def test_stream_agent_attempt_redacts_notes_reasoning_and_disables_input_trace():
    published: list[dict[str, Any]] = []
    sentinel = "NOTE_SENTINEL_ONLY_IN_PRIVATE_REASONING"

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def think_then_answer(call: AgentCall):
        await call.reason(sentinel)
        yield text_delta("Safe final response.")

    agent = FakeAgent(think_then_answer)

    async def scenario() -> None:
        await _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Use my attached note."}],
            context=_notes_context(),
            sequencer=RunEventSequencer("run_reasoning_test"),
            publish_event=publish_event,
            trace_lens_inputs_enabled=True,
        )

    asyncio.run(scenario())

    assert [event["event_kind"] for event in published] == [
        "trace.reasoning.delta",
        "message.delta",
    ]
    reasoning = published[0]
    assert reasoning["message"] is None
    assert reasoning["payload"]["redacted"] is True
    assert "text" not in reasoning["payload"]
    assert published[1]["payload"]["text"] == "Safe final response."
    assert sentinel not in json.dumps(published)
    callbacks = agent.calls[0].config["callbacks"]
    assert not any(isinstance(callback, TraceLensInputCallback) for callback in callbacks)


def test_stream_agent_attempt_rejects_split_deepseek_protocol_before_it_reaches_ui():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    agent = FakeAgent(
        [
            text_delta("Computation verified. Now the figures.\n\n</｜DS"),
            text_delta('ML｜tool_calls>\n<｜DSML｜invoke name="execute">'),
        ]
    )

    async def scenario() -> None:
        await _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Explain delta attention."}],
            context=_context(),
            sequencer=RunEventSequencer("run_protocol_leak_test"),
            publish_event=publish_event,
        )

    with pytest.raises(ModelProtocolLeakError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.protocol == "deepseek_dsml"
    visible = "".join(
        str(event.get("payload", {}).get("text") or "")
        for event in published
        if event.get("event_kind") == "message.delta"
    )
    assert visible == "Computation verified. Now the figures.\n\n"
    assert "DSML" not in visible
    assert "tool_calls" not in visible


def test_stream_agent_attempt_rejects_protocol_found_only_in_final_state():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def scenario() -> None:
        await _stream_agent_attempt(
            FakeAgent([answer("</｜DSML｜tool_calls>")]),
            messages=[{"role": "user", "content": "Return the calculation."}],
            context=_context(),
            sequencer=RunEventSequencer("run_protocol_final_state_test"),
            publish_event=publish_event,
        )

    with pytest.raises(ModelProtocolLeakError):
        asyncio.run(scenario())

    assert not any(event.get("event_kind") == "message.delta" for event in published)


def test_idle_watchdog_fires_during_an_active_tool_call(monkeypatch):
    """Regression for the 1h43m hang: a tool that STARTS but never finishes (the live
    33-started/32-completed signature) must still trip the idle watchdog. The old
    `and not active_tool_calls` gate disarmed the watchdog for exactly this case.
    The recovery works in the same workspace, so a sandbox command must not go on."""
    killed_sandboxes: list[str] = []
    monkeypatch.setattr(runner, "kill_sandbox_containers_for_run", killed_sandboxes.append)
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def hanging_tool(_call: AgentCall):
        # a tool call STARTS -> active_tool_calls becomes non-empty
        yield tool_started("read_file", "call-1", {"path": "/workspace/x"})
        # ...then the tool never returns: the stream goes permanently silent
        # (an uncancellable to_thread blocked in httpx, exactly the live incident).
        await asyncio.Event().wait()

    async def scenario() -> None:
        await _stream_agent_attempt(
            FakeAgent(hanging_tool),
            messages=[{"role": "user", "content": "read it"}],
            context=_context(),
            sequencer=RunEventSequencer("run_hang_test"),
            publish_event=publish_event,
            model_stream_idle_timeout_seconds=0.5,  # short for the test; prod is 3600
        )

    with pytest.raises(AgentStreamIdleTimeoutError):
        asyncio.run(scenario())

    # The tool genuinely STARTED (active_tool_calls was populated), proving the watchdog
    # fired DURING an active tool call — not merely on an already-empty stream.
    assert any(e.get("event_kind") == "tool_call.started" for e in published)
    assert killed_sandboxes == ["run_reasoning_test"]


def test_model_output_idle_watchdog_recovers_reasoning_only_dead_open_stream():
    """Reasoning callbacks are activity even though v3 does not yield them.

    Once that output stops, a provider connection that stays open must recover
    on the short model-output bound instead of waiting for the one-hour hard
    stream ceiling.
    """
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def dead_open_after_reasoning(call: AgentCall):
        await call.reason("Reasoning without a final answer. " * 8, finished=False)
        await asyncio.Event().wait()
        yield  # pragma: no cover

    async def scenario() -> None:
        await _stream_agent_attempt(
            FakeAgent(dead_open_after_reasoning),
            messages=[{"role": "user", "content": "Explain delta attention."}],
            context=_context(),
            sequencer=RunEventSequencer("run_dead_open_reasoning_test"),
            publish_event=publish_event,
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.05,
        )

    with pytest.raises(AgentStreamIdleTimeoutError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.timeout_seconds == pytest.approx(0.05)
    assert any(event.get("event_kind") == "trace.reasoning.delta" for event in published)


def test_model_output_idle_watchdog_does_not_cut_off_active_tool():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def long_tool_then_answer(call: AgentCall):
        await call.reason("I should run the calculation. " * 8, finished=False)
        yield tool_started("execute", "tool-call-1", {"command": "python calculation.py"})
        await asyncio.sleep(0.08)
        yield tool_finished("tool-call-1", "42")
        yield text_delta("The computed answer is 42.")

    async def scenario() -> Any:
        return await _stream_agent_attempt(
            FakeAgent(long_tool_then_answer),
            messages=[{"role": "user", "content": "Compute the answer."}],
            context=_context(),
            sequencer=RunEventSequencer("run_active_tool_output_idle_test"),
            publish_event=publish_event,
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
        )

    result = asyncio.run(scenario())

    assert result.streamed_response_text == "The computed answer is 42."
    assert [
        event["event_kind"]
        for event in published
        if str(event.get("event_kind") or "").startswith("tool_call.")
    ] == ["tool_call.started", "tool_call.completed"]
    assert not [event for event in published if event.get("event_kind") == "run.failed"]


def test_model_output_idle_watchdog_rearms_after_last_tool_completes():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def long_tool_then_dead_open(call: AgentCall):
        await call.reason("I should run the long calculation. " * 8, finished=False)
        yield tool_started("execute", "tool-call-1", {"command": "python calculation.py"})
        # This exceeds the short deadline but remains protected while
        # the tool is active.
        await asyncio.sleep(0.08)
        yield tool_finished("tool-call-1", "42")
        # The provider never resumes after receiving the tool result.
        await asyncio.Event().wait()

    async def scenario() -> None:
        await _stream_agent_attempt(
            FakeAgent(long_tool_then_dead_open),
            messages=[{"role": "user", "content": "Compute the answer."}],
            context=_context(),
            sequencer=RunEventSequencer("run_post_tool_dead_open_test"),
            publish_event=publish_event,
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.02,
        )

    with pytest.raises(AgentStreamIdleTimeoutError) as exc_info:
        asyncio.run(scenario())

    assert exc_info.value.timeout_seconds == pytest.approx(0.02)
    assert exc_info.value.idle_scope == "model_output"
    assert [
        event["event_kind"]
        for event in published
        if str(event.get("event_kind") or "").startswith("tool_call.")
    ] == ["tool_call.started", "tool_call.completed"]


def test_model_output_idle_watchdog_tracks_continuing_raw_reasoning():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def long_reasoning_then_answer(call: AgentCall):
        for index in range(6):
            await call.reason(f"reasoning chunk {index} ")
            await asyncio.sleep(0.02)
        yield text_delta("Reasoning completed safely.")

    async def scenario() -> Any:
        return await _stream_agent_attempt(
            FakeAgent(long_reasoning_then_answer),
            messages=[{"role": "user", "content": "Think carefully."}],
            context=_context(),
            sequencer=RunEventSequencer("run_continuing_reasoning_test"),
            publish_event=publish_event,
            model_stream_idle_timeout_seconds=1.0,
            model_output_idle_timeout_seconds=0.04,
        )

    result = asyncio.run(scenario())

    assert result.streamed_response_text == "Reasoning completed safely."
    assert any(event.get("event_kind") == "trace.reasoning.delta" for event in published)


def test_summary_of_the_context_is_activity_but_no_answer():
    published: list[dict[str, Any]] = []

    async def publish_event(event: dict[str, Any]) -> None:
        published.append(event)

    async def long_summary_then_answer(_call: AgentCall):
        yield text_delta("What the helper did.", namespace=["tools:1"], lc_source="summarization")
        yield tool_started("execute", "tool-call-1", {"command": "python calculation.py"})
        yield tool_finished("tool-call-1", "42")
        for _ in range(15):
            yield text_delta("What happened so far. ", lc_source="summarization")
            await asyncio.sleep(0.02)
        yield text_delta("The computed answer is 42.")

    async def scenario() -> Any:
        return await _stream_agent_attempt(
            FakeAgent(long_summary_then_answer),
            messages=[{"role": "user", "content": "Compute the answer."}],
            context=_context(),
            sequencer=RunEventSequencer("run_context_summary_test"),
            publish_event=publish_event,
            model_output_idle_timeout_seconds=0.1,
        )

    result = asyncio.run(scenario())

    assert result.streamed_response_text == "The computed answer is 42."
    assert [event["event_kind"] for event in published] == [
        "tool_call.started",
        "tool_call.completed",
        "message.delta",
    ]


def test_thinking_fallback_contextvar_survives_child_tasks_and_resets():
    """The runner arms the fallback in the recovery handler and the retry
    attempt's child tasks / to_thread hops must observe it (contextvar
    propagation), while a fresh run's reset must clear it."""
    import asyncio

    from ultra_deepagents.model import (
        arm_thinking_fallback,
        reset_thinking_fallback,
        thinking_fallback_armed,
    )

    async def scenario() -> tuple[bool, bool, bool]:
        reset_thinking_fallback()
        before = thinking_fallback_armed()
        arm_thinking_fallback()

        async def child() -> bool:
            return thinking_fallback_armed()

        in_child_task = await asyncio.create_task(child())
        in_thread = await asyncio.to_thread(thinking_fallback_armed)
        reset_thinking_fallback()
        return before, in_child_task and in_thread, thinking_fallback_armed()

    before, propagated, after_reset = asyncio.run(scenario())
    assert before is False
    assert propagated is True
    assert after_reset is False


def test_bare_tool_markup_flood_trips_protocol_guard():
    """The production leak variant WITHOUT the DSML prefix — floods of bare
    invoke/tool_calls tags — must trip the guard even though no DSML marker
    ever appears."""
    from ultra_deepagents.run.errors import ModelProtocolLeakError
    from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard

    guard = ProtocolLeakGuard()
    # Condensed verbatim shape from the observed production response.
    flood = (
        '<invoke name="read_file">\n</invoke>\n' * 6 + "</tool_calls>\n<tool>\n</tool>\n</invoke>\n"
    )
    with pytest.raises(ModelProtocolLeakError) as excinfo:
        for chunk in [flood[i : i + 37] for i in range(0, len(flood), 37)]:
            guard.feed(chunk)
    assert excinfo.value.protocol == "bare_tool_markup"
    assert excinfo.value.signal == "tool_markup_flood"


def test_bare_tool_markup_validate_catches_trailing_flood_in_long_answer():
    from ultra_deepagents.run.errors import ModelProtocolLeakError
    from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard

    long_valid_answer = "The delta rule updates W by an outer product correction. " * 200
    flood = '<invoke name="read_file">\n</invoke>\n' * 10
    with pytest.raises(ModelProtocolLeakError):
        ProtocolLeakGuard.validate(long_valid_answer + flood)


def test_isolated_tool_markup_mentions_do_not_trip_guard():
    """Prose that legitimately QUOTES a tag or two must stream unharmed."""
    from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard

    guard = ProtocolLeakGuard()
    prose = (
        'In Anthropic\'s dialect a call looks like <invoke name="read_file"> '
        "followed by </invoke>, whereas OpenAI uses JSON tool_calls. "
        "The retrieval MAE was 4.07 for the delta rule versus 5.62 additive, "
        "a ratio of 1.38, computed over 64 probes with d=32. " * 8
    )
    released = "".join(guard.feed(prose[i : i + 53]) for i in range(0, len(prose), 53))
    released += guard.finish()
    assert released == prose
    ProtocolLeakGuard.validate(prose)


def test_scientific_html_and_inequalities_do_not_trip_guard():
    from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard

    guard = ProtocolLeakGuard()
    prose = (
        "For d<32 the bound tightens; note x < y > z comparisons and HTML like "
        "<table><tr><td>4.07</td></tr></table> or <b>bold</b> markup. " * 20
    )
    released = "".join(guard.feed(prose[i : i + 41]) for i in range(0, len(prose), 41))
    released += guard.finish()
    assert released == prose
    ProtocolLeakGuard.validate(prose)
