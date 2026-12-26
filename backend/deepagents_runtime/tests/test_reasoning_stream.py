"""What the model thinks, as events, and the check that ends a thought gone wrong."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest
from fake_agent import BARE_RUN, Published
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
    ReasoningEventStreamer,
    ReasoningQualityGuard,
)
from ultra_deepagents.run.events import PublishEvent, RunEmitter, RunEventSequencer


def _reasoning_chunk(text: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(
        message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": text})
    )


def _content_chunk(text: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content=text))


def _emitter(publish: PublishEvent) -> RunEmitter:
    return RunEmitter(BARE_RUN, RunEventSequencer("run"), publish)


def test_streamer_coalesces_thinking_and_closes_on_first_answer_token():
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published))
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
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published), redacted=True)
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
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published))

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
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published))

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


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "lc_agent_name": "code-runner",
            "langgraph_node": "model",
            "langgraph_checkpoint_ns": "tools:0c4d|model:9a1e",
        },
        {"langgraph_node": "tools", "langgraph_checkpoint_ns": "tools:0c4d"},
    ],
    ids=["subagent", "tool"],
)
def test_streamer_shows_no_thoughts_but_those_of_the_coordinator(metadata: dict[str, Any]):
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published))

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata=metadata)
        await streamer.on_llm_new_token(
            "", chunk=_reasoning_chunk("Not for the user."), run_id=run_id
        )
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert published == []


def test_streamer_never_splices_overlapping_coordinator_calls():
    published = Published()
    streamer = ReasoningEventStreamer(_emitter(published))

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
    assert exc_info.value.observed_chars >= 512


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
    assert exc_info.value.observed_chars >= 2048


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

    streamer = ReasoningEventStreamer(_emitter(failing_publish))

    async def scenario() -> None:
        run_id = uuid4()
        await streamer.on_chat_model_start({}, [], run_id=run_id, metadata={})
        await streamer.on_llm_new_token("", chunk=_reasoning_chunk("Thought."), run_id=run_id)
        await streamer.on_llm_end(None, run_id=run_id)

    asyncio.run(scenario())

    assert events_seen == 1
