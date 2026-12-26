"""What a run sends, from its start to its end: its text, its tools, its helpers, its title."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    TitleModel,
    answer,
    model_finished,
    subagent_started,
    text_delta,
    tool_finished,
    tool_started,
)
from langchain_core.messages import ToolMessage
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


async def _run_fake_job(tmp_path: Path, *, user_profile=None, **settings):
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        **settings,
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

    agent = FakeAgent([text_delta("Hello")])
    await run_job(
        job,
        settings,
        publish_event=publish,
        agent_factory=lambda *_args, **_kwargs: agent,
        user_profile=user_profile,
    )
    [call] = agent.calls
    assert call.context.run_id == "run-1"
    assert call.prompt == "Say hello."
    return published


def test_run_job_streams_started_delta_and_completed(tmp_path: Path):
    events = asyncio.run(_run_fake_job(tmp_path))

    assert [event["event_kind"] for event in events] == [
        "run.started",
        "message.delta",
        "run.completed",
    ]
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert [event["event_id"] for event in events] == [
        "evt_run-1_000001",
        "evt_run-1_000002",
        "evt_run-1_000003",
    ]
    assert events[1]["payload"]["text"] == "Hello"
    assert events[-1]["payload"]["response_text"] == "Hello"


def test_run_job_streams_deepagents_v3_raw_protocol_messages(tmp_path: Path):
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

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [
                    text_delta("Hello"),
                    text_delta(" subagent scratch", namespace=["general-purpose"]),
                ]
            ),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Hello"
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "message.delta",
        "subagent.message.delta",
        "run.completed",
    ]
    assert events[1]["payload"]["text"] == "Hello"
    assert events[2]["payload"]["text"] == " subagent scratch"
    assert events[2]["payload"]["source"] == "general-purpose"
    assert events[-1]["payload"]["response_text"] == "Hello"


def test_run_job_publishes_tool_lifecycle_without_polluting_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image_id = "sha256:" + "b" * 64
    monkeypatch.setattr(
        "ultra_deepagents.run.setup.resolve_docker_image_id",
        lambda _image_ref: image_id,
    )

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
            goal="Run analysis.",
            messages=[{"role": "user", "content": "Run analysis."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [
                    tool_started("execute", "tool-run-1", {"command": "python analysis.py"}),
                    tool_finished(
                        "tool-run-1",
                        "analysis complete\nsaved plot.png\n[Command succeeded with exit code 0]",
                    ),
                    answer("Finished analysis."),
                ]
            ),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Finished analysis."
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "tool_call.started",
        "tool_call.completed",
        "run.completed",
    ]
    assert events[1]["payload"]["tool_name"] == "execute"
    assert events[1]["payload"]["command"] == "python analysis.py"
    assert events[1]["payload"]["tool_call_id"] == "tool-run-1"
    assert events[1]["payload"]["runtime_image_digest"] == image_id
    assert events[2]["payload"]["output_preview"] == (
        "analysis complete\nsaved plot.png\n[Command succeeded with exit code 0]"
    )
    assert events[2]["payload"]["exit_code"] == 0
    assert events[2]["payload"]["runtime_image_digest"] == image_id
    assert events[-1]["payload"]["response_text"] == "Finished analysis."


def test_run_job_publishes_deepagents_tools_protocol_events(tmp_path: Path):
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
            goal="Write analysis code.",
            messages=[{"role": "user", "content": "Write analysis code."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [
                    tool_started(
                        "write_file",
                        "call-write-1",
                        {"file_path": "/workspace/analysis.py", "content": "print('hello')"},
                    ),
                    tool_finished(
                        "call-write-1",
                        ToolMessage(
                            "Updated file /workspace/analysis.py", tool_call_id="call-write-1"
                        ),
                    ),
                    answer("Saved the analysis script."),
                ]
            ),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Saved the analysis script."
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "tool_call.started",
        "tool_call.completed",
        "run.completed",
    ]
    assert events[1]["payload"]["tool_name"] == "write_file"
    assert events[1]["payload"]["file_path"] == "/workspace/analysis.py"
    assert events[1]["payload"]["tool_call_id"] == "call-write-1"
    assert events[2]["payload"]["tool_name"] == "write_file"
    assert events[2]["payload"]["output_preview"] == "Updated file /workspace/analysis.py"
    assert events[-1]["payload"]["response_text"] == "Saved the analysis script."


def test_run_job_scopes_subagent_tool_events_in_stream(tmp_path: Path):
    helper = ["data-analyst"]
    agent = FakeAgent(
        [
            text_delta("Delegating"),
            tool_started(
                "task",
                "task-call-1",
                {
                    "subagent_type": "data-analyst",
                    "description": "Inspect the staged data and summarize shape.",
                },
            ),
            tool_started(
                "execute",
                "execute-call-1",
                {"command": "python inspect_data.py"},
                namespace=helper,
            ),
            text_delta(" saw 128 rows", namespace=helper),
            tool_finished("execute-call-1", "shape=(128, 6)", namespace=helper),
            tool_finished("task-call-1", "Data analyst inspected staged data: shape=(128, 6)."),
            text_delta(" and reconciling."),
        ]
    )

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

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == " and reconciling."
    execute_started = next(
        event
        for event in events
        if event["event_kind"] == "tool_call.started" and event["payload"]["tool_name"] == "execute"
    )
    assert execute_started["agent_role"] == "data-analyst"
    assert execute_started["node_name"] == "data-analyst:tool:execute"
    assert execute_started["payload"]["subagent_name"] == "data-analyst"
    assert execute_started["payload"]["namespace"] == ["data-analyst"]
    assert execute_started["payload"]["tool_call_id"] == "execute-call-1"

    subagent_delta = next(
        event for event in events if event["event_kind"] == "subagent.message.delta"
    )
    assert subagent_delta["agent_role"] == "data-analyst"
    assert subagent_delta["payload"]["text"] == " saw 128 rows"

    task_started = next(
        event
        for event in events
        if event["event_kind"] == "tool_call.started" and event["payload"]["tool_name"] == "task"
    )
    assert task_started["agent_role"] == "tool"
    assert task_started["payload"]["subagent_type"] == "data-analyst"
    assert events[-1]["payload"]["response_text"] == " and reconciling."


def test_run_job_names_the_subagent_of_a_dynamic_namespace(tmp_path: Path):
    dynamic_namespace = "tools:f9fde1a0-7bf1-5231-cabb-b5815b5fbb51"
    helper = [dynamic_namespace]
    agent = FakeAgent(
        [
            tool_started(
                "task",
                "task-call-1",
                {
                    "subagent_type": "code-runner",
                    "description": "Compute the requested statistics.",
                },
            ),
            subagent_started("code-runner", helper),
            tool_started(
                "execute",
                "execute-call-1",
                {"command": "python compute_stats.py"},
                namespace=helper,
            ),
            text_delta(" computed regression", namespace=helper),
            model_finished(usage=(12, 4), namespace=helper),
            tool_finished("execute-call-1", "mean_y=4.0 slope=0.6 intercept=2.2", namespace=helper),
            tool_finished("task-call-1", "code-runner computed the statistics."),
            text_delta(" done"),
        ]
    )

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
            goal="Compute statistics.",
            messages=[{"role": "user", "content": "Compute statistics."}],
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
        return result, published

    result, events = asyncio.run(scenario())

    assert result == " done"
    task_started = next(
        event
        for event in events
        if event["event_kind"] == "tool_call.started" and event["payload"]["tool_name"] == "task"
    )
    assert task_started["payload"]["subagent_type"] == "code-runner"

    execute_started = next(
        event
        for event in events
        if event["event_kind"] == "tool_call.started" and event["payload"]["tool_name"] == "execute"
    )
    assert execute_started["agent_role"] == "code-runner"
    assert execute_started["node_name"] == "code-runner:tool:execute"
    assert execute_started["payload"]["subagent_name"] == "code-runner"
    assert execute_started["payload"]["namespace"] == [dynamic_namespace]

    subagent_delta = next(
        event for event in events if event["event_kind"] == "subagent.message.delta"
    )
    assert subagent_delta["agent_role"] == "code-runner"
    assert subagent_delta["node_name"] == "code-runner"
    assert subagent_delta["payload"]["source"] == "code-runner"
    assert subagent_delta["payload"]["namespace"] == [dynamic_namespace]

    usage_event = next(event for event in events if event["event_kind"] == "run.token_usage")
    assert usage_event["agent_role"] == "code-runner"
    assert usage_event["node_name"] == "code-runner:model"
    assert usage_event["payload"]["subagent_name"] == "code-runner"
    assert usage_event["payload"]["namespace"] == [dynamic_namespace]


def test_run_job_replay_produces_same_event_ids_for_deduplication(tmp_path: Path):
    first = asyncio.run(_run_fake_job(tmp_path))
    replay = asyncio.run(_run_fake_job(tmp_path))

    assert [event["event_id"] for event in replay] == [event["event_id"] for event in first]


def test_run_job_publishes_failed_terminal_event_on_agent_error(tmp_path: Path):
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
            goal="Fail cleanly.",
            messages=[{"role": "user", "content": "Fail cleanly."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        def failing_agent_factory(*_args, **_kwargs):
            raise RuntimeError("sandbox unavailable")

        with pytest.raises(RuntimeError, match="sandbox unavailable"):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=failing_agent_factory,
            )
        return published

    events = asyncio.run(scenario())

    assert [event["event_kind"] for event in events] == ["run.started", "run.failed"]
    assert events[-1]["payload"]["error"] == "sandbox unavailable"


def test_run_job_passes_configured_langgraph_recursion_limit(tmp_path: Path):
    agent = FakeAgent([answer("Hello with high recursion limit.")])

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            langgraph_recursion_limit=1234,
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

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert agent.calls[0].config["recursion_limit"] == 1234
    assert agent.calls[0].config["configurable"]["thread_id"] == "run-1"
    assert result == "Hello with high recursion limit."
    assert [event["event_kind"] for event in events] == ["run.started", "run.completed"]
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_writes_the_profile_of_the_user_into_their_memory(tmp_path: Path):
    memory = tmp_path / "memory"

    asyncio.run(
        _run_fake_job(tmp_path, memory_root=str(memory), user_profile={"display_name": "Dr. Test"})
    )

    profile = memory / "users" / "researcher-1" / "user_profile.md"
    assert "Dr. Test" in profile.read_text()


def test_run_job_includes_generated_conversation_title_in_completed_event(tmp_path: Path):
    title_model = TitleModel("RareSpot Prairie Dog Analysis")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            title_generation_enabled=True,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Run RareSpot on this prairie dog image and summarize burrow detections.",
            messages=[
                {
                    "role": "user",
                    "content": "Run RareSpot on this prairie dog image and summarize burrow detections.",
                }
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [answer("RareSpot completed with burrow overlays.")]
            ),
            title_model_factory=lambda _settings: title_model,
        )
        return published

    events = asyncio.run(scenario())

    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["conversation_title"] == "RareSpot Prairie Dog Analysis"
    assert events[-1]["payload"]["title_generation"] == {
        "strategy": "llm",
        "model": "deepseek_v4",
    }
    # The title call runs concurrently with the run, so its prompt contains
    # only the request — never the assistant result.
    [asked] = title_model.asked
    assert "Run RareSpot on this prairie dog image" in asked
    assert "RareSpot completed with burrow overlays." not in asked


def test_notes_run_title_generation_never_receives_note_derived_answer(tmp_path: Path):
    sentinel = "NOTE_ONLY_SENTINEL_MUST_STAY_OUT_OF_TITLE"
    title_model = TitleModel("Data Analysis")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            title_generation_enabled=True,
        )
        job = RunJobEnvelope(
            run_id="run-notes-title",
            thread_id="thread-notes-title",
            user_id="researcher-1",
            goal="Use my attached note as context.",
            messages=[{"role": "user", "content": "Use my attached note as context."}],
            selection_context={
                "note_access": {
                    "mode": "selected",
                    "notes": [{"note_id": "note-private", "revision": 1}],
                }
            },
        )
        published: list[dict[str, Any]] = []

        async def publish(event):
            published.append(event)

        response = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent([text_delta(sentinel)]),
            title_model_factory=lambda _settings: title_model,
        )
        return response, published

    response, events = asyncio.run(scenario())

    assert response == sentinel
    [asked] = title_model.asked
    assert sentinel not in asked
    completed = events[-1]
    assert completed["event_kind"] == "run.completed"
    assert completed["payload"]["response_text"] == sentinel
    assert sentinel not in completed["payload"]["conversation_title"]


def test_notes_run_ignores_checkpoint_and_steering_while_general_run_retains_them(
    tmp_path: Path,
    monkeypatch,
):
    factory_kwargs: dict[str, dict[str, Any]] = {}
    hydrated_runs: list[str] = []
    steering_inbox_runs: list[str] = []

    class TrackingCheckpointer:
        async def hydrate(self, run_id: str) -> bool:
            hydrated_runs.append(run_id)
            return False

    class EmptySteeringInbox:
        async def reopen_barrier(self) -> None:
            return None

        async def close_barrier(self) -> list[dict[str, Any]]:
            return []

    def build_inbox(_settings, *, run_id: str):
        steering_inbox_runs.append(run_id)
        return EmptySteeringInbox()

    def agent_factory(_settings, **kwargs):
        context = kwargs["context"]
        factory_kwargs[context.run_id] = kwargs
        return FakeAgent([text_delta("done")])

    monkeypatch.setattr("ultra_deepagents.run.setup.build_steering_inbox", build_inbox)
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        memory_root=str(tmp_path / "memory"),
        title_generation_enabled=False,
    )
    notes_job = RunJobEnvelope(
        run_id="run-notes-private-state",
        thread_id="thread-notes-private-state",
        user_id="researcher-1",
        goal="Use my Note.",
        messages=[{"role": "user", "content": "Use my Note."}],
        selection_context={
            "note_access": {
                "mode": "selected",
                "notes": [{"note_id": "note-private", "revision": 1}],
            }
        },
    )
    general_job = RunJobEnvelope(
        run_id="run-general-durable-state",
        thread_id="thread-general-durable-state",
        user_id="researcher-1",
        goal="Analyze this.",
        messages=[{"role": "user", "content": "Analyze this."}],
    )
    checkpointer = TrackingCheckpointer()

    async def scenario() -> None:
        async def publish(_event):
            return None

        await run_job(
            notes_job,
            settings,
            publish_event=publish,
            agent_factory=agent_factory,
            checkpointer=checkpointer,
        )
        await run_job(
            general_job,
            settings,
            publish_event=publish,
            agent_factory=agent_factory,
            checkpointer=checkpointer,
        )

    asyncio.run(scenario())

    assert factory_kwargs[notes_job.run_id]["checkpointer"] is None
    assert factory_kwargs[notes_job.run_id]["steering_inbox"] is None
    assert notes_job.run_id not in hydrated_runs
    assert notes_job.run_id not in steering_inbox_runs

    assert factory_kwargs[general_job.run_id]["checkpointer"] is checkpointer
    assert factory_kwargs[general_job.run_id]["steering_inbox"] is not None
    assert hydrated_runs == [general_job.run_id]
    assert steering_inbox_runs == [general_job.run_id]


def test_notes_run_failure_redacts_exception(tmp_path: Path):
    sentinel = "NOTE_SENTINEL_ECHOED_BY_PROVIDER_ERROR"

    async def failing_turn(_call: AgentCall):
        raise RuntimeError(sentinel)
        yield  # pragma: no cover

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            title_generation_enabled=False,
        )
        job = RunJobEnvelope(
            run_id="run-notes-failed",
            thread_id="thread-notes-failed",
            user_id="researcher-1",
            goal="Use my attached note as context.",
            messages=[{"role": "user", "content": "Use my attached note as context."}],
            selection_context={
                "note_access": {
                    "mode": "selected",
                    "notes": [{"note_id": "note-private", "revision": 1}],
                }
            },
        )
        published: list[dict[str, Any]] = []

        async def publish(event):
            published.append(event)

        with pytest.raises(RuntimeError, match=sentinel):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: FakeAgent(failing_turn),
            )
        return published

    events = asyncio.run(scenario())

    failed = events[-1]
    assert failed["event_kind"] == "run.failed"
    assert failed["message"] == "Notes-enabled run failed."
    assert failed["payload"] == {
        "error": "Notes-enabled run failed.",
        "error_type": "RuntimeError",
        "redacted": True,
    }
    assert sentinel not in json.dumps(events)
