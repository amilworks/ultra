"""How the tokens of a run's model calls are read, added up and named."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fake_agent import FakeAgent, TitleModel, answer, model_finished, text_delta
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run.usage import TokenUsage, usage_event_id
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ({"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}, TokenUsage(8, 2, 10)),
        ({"input_tokens": 8, "output_tokens": 2}, TokenUsage(8, 2, 10)),
        ({"total_tokens": 10}, TokenUsage(0, 0, 10)),
        ({"input_tokens": "8", "output_tokens": -2, "total_tokens": None}, TokenUsage(8, 0, 8)),
        ({"input_tokens": "many"}, TokenUsage()),
        (None, TokenUsage()),
    ],
)
def test_reads_what_a_provider_reports(reported: Any, expected: TokenUsage) -> None:
    assert TokenUsage.read(reported) == expected


def test_only_a_call_that_took_tokens_counts() -> None:
    assert not TokenUsage(model="deepseek_v4")
    assert TokenUsage(total_tokens=1)


def test_a_sum_has_the_first_model_that_is_known() -> None:
    first = TokenUsage.read({"input_tokens": 8, "output_tokens": 2, "model": " deepseek_v4 "})
    usage = TokenUsage() + first + TokenUsage(1, 1, 2, model="qwen3-vl")

    assert usage.payload() == {
        "input_tokens": 9,
        "output_tokens": 3,
        "total_tokens": 12,
        "model": "deepseek_v4",
    }
    assert "model" not in TokenUsage(1, 1, 2).payload()


def test_a_model_call_has_the_same_id_in_every_attempt() -> None:
    assert usage_event_id("run-1", model_finished(step="model:4f2")) == "run-1:model:model:4f2"


def test_a_long_step_name_becomes_a_short_id() -> None:
    step = "|".join(["tools:4f2"] * 40)
    first, second = (
        usage_event_id("run-1", model_finished(step=name)) for name in (step, f"{step}|model:1")
    )

    assert first != second
    assert max(len(first), len(second)) < 60


def _two_model_calls_agent() -> FakeAgent:
    """Usage is reported per model call and must be summed for the run."""
    return FakeAgent(
        [
            model_finished(usage=(100, 20), step="model:call-1"),
            text_delta("Hello"),
            model_finished(usage=(50, 10), step="model:call-2"),
            answer("Hello from the model."),
        ]
    )


def test_run_job_completed_event_carries_summed_token_usage(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Say hello.",
            messages=[{"role": "user", "content": "Say hello."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: _two_model_calls_agent(),
        )
        return published

    events = asyncio.run(scenario())

    completed = events[-1]
    assert completed["event_kind"] == "run.completed"
    assert completed["payload"]["response_text"] == "Hello from the model."
    assert completed["payload"]["usage"] == {
        "input_tokens": 150,
        "output_tokens": 30,
        "total_tokens": 180,
        "model": "deepseek_v4",
    }
    usage_events = [event for event in events if event["event_kind"] == "run.token_usage"]
    assert [event["payload"]["usage_event_id"] for event in usage_events] == [
        "run-1:model:model:call-1",
        "run-1:model:model:call-2",
    ]
    assert all(event["payload"]["usage_event_id"] != event["event_id"] for event in usage_events)
    assert [event["payload"]["total_tokens"] for event in usage_events] == [120, 60]
    assert all(event["message"] == "" for event in usage_events)


def test_run_job_scopes_subagent_token_usage_events(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Analyze the staged data.",
            messages=[{"role": "user", "content": "Analyze the staged data."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [
                    model_finished(usage=(30, 12), namespace=["data-analyst"]),
                    answer("Analysis complete."),
                ]
            ),
        )
        return published

    events = asyncio.run(scenario())

    usage_event = next(event for event in events if event["event_kind"] == "run.token_usage")
    assert usage_event["agent_role"] == "data-analyst"
    assert usage_event["node_name"] == "data-analyst:model"
    assert usage_event["payload"]["subagent_name"] == "data-analyst"
    assert usage_event["payload"]["namespace"] == ["data-analyst"]
    assert usage_event["payload"]["total_tokens"] == 42


def test_run_job_captures_v3_message_finish_token_usage(tmp_path: Path):
    first_call = model_finished(usage=(6940, 20), step="model:aaaa1111-2222")
    agent = FakeAgent(
        [
            first_call,
            # A helper's model call streams under its own namespace.
            model_finished(usage=(500, 40), step="model:bbbb1111-2222", namespace=["data-analyst"]),
            # The same call again, as after a redelivery.
            first_call,
            answer("Done."),
        ]
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            model_provider_id="self-hosted-vllm",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Analyze the staged data.",
            messages=[{"role": "user", "content": "Analyze the staged data."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return published

    events = asyncio.run(scenario())

    usage_events = [event for event in events if event["event_kind"] == "run.token_usage"]
    # Two distinct model calls captured; the redelivered duplicate dedupes by
    # the checkpoint-ns-derived usage_event_id.
    ids = [event["payload"]["usage_event_id"] for event in usage_events]
    assert len(usage_events) == 3
    assert ids[0] == ids[2] != ids[1]
    assert {event["payload"]["provider"] for event in usage_events} == {"self-hosted-vllm"}
    # Coordinator call is unscoped; the subagent call is scoped by namespace.
    scoped = {
        event["payload"]["usage_event_id"]: event["payload"].get("subagent_name")
        for event in usage_events
    }
    assert scoped[ids[1]] == "data-analyst"

    completed = events[-1]
    assert completed["event_kind"] == "run.completed"
    # 6960 (coordinator) + 540 (subagent) + 6960 (duplicate, still summed in the
    # attempt total) — the control plane dedupes persistence by usage_event_id.
    assert completed["payload"]["usage"]["total_tokens"] == 14460
    assert completed["payload"]["usage"]["model"] == "deepseek_v4"


def test_run_job_completed_usage_includes_prior_persisted_usage(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Say hello.",
            messages=[{"role": "user", "content": "Say hello."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: _two_model_calls_agent(),
            prior_usage={
                "input_tokens": 25,
                "output_tokens": 5,
                "total_tokens": 30,
                "model": "deepseek_v4",
            },
        )
        return published

    events = asyncio.run(scenario())

    completed = events[-1]
    assert completed["event_kind"] == "run.completed"
    assert completed["payload"]["usage"] == {
        "input_tokens": 175,
        "output_tokens": 35,
        "total_tokens": 210,
        "model": "deepseek_v4",
    }
