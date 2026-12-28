"""What a run sends, from its start to its end: its text, its tools, its helpers, its title."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_agent import (
    AgentCall,
    Checkpointer,
    FakeAgent,
    Published,
    TitleModel,
    answer,
    model_finished,
    run_job_with,
    subagent_started,
    text_delta,
    tool_finished,
    tool_started,
)
from langchain_core.messages import ToolMessage
from ultra_deepagents.settings import RuntimeSettings

# What a job says when its reader has attached a note.
WITH_A_NOTE = {
    "selection_context": {
        "note_access": {
            "mode": "selected",
            "notes": [{"note_id": "note-private", "revision": 1}],
        }
    }
}


def test_run_job_streams_started_delta_and_completed():
    agent = FakeAgent([text_delta("Hello")])
    events = Published()

    run_job_with(agent, events, "Say hello.")

    [call] = agent.calls
    assert call.context.run_id == "run-1"
    assert call.prompt == "Say hello."
    assert events.kinds == ["run.started", "message.delta", "run.completed"]
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert [event["event_id"] for event in events] == [
        "evt_run-1_000001",
        "evt_run-1_000002",
        "evt_run-1_000003",
    ]
    assert events[1]["payload"]["text"] == "Hello"
    assert events[-1]["payload"]["response_text"] == "Hello"


def test_run_job_streams_deepagents_v3_raw_protocol_messages():
    agent = FakeAgent(
        [
            text_delta("Hello"),
            text_delta(" subagent scratch", namespace=["general-purpose"]),
        ]
    )
    events = Published()

    result = run_job_with(agent, events, "Say hello.")

    assert result == "Hello"
    assert events.kinds == [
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
    monkeypatch: pytest.MonkeyPatch,
):
    image_id = "sha256:" + "b" * 64
    monkeypatch.setattr(
        "ultra_deepagents.run.setup.resolve_docker_image_id",
        lambda _image_ref: image_id,
    )

    agent = FakeAgent(
        [
            tool_started("execute", "tool-run-1", {"command": "python analysis.py"}),
            tool_finished(
                "tool-run-1",
                "analysis complete\nsaved plot.png\n[Command succeeded with exit code 0]",
            ),
            answer("Finished analysis."),
        ]
    )
    events = Published()

    result = run_job_with(agent, events, "Run analysis.")

    assert result == "Finished analysis."
    assert events.kinds == [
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


def test_run_job_publishes_deepagents_tools_protocol_events():
    agent = FakeAgent(
        [
            tool_started(
                "write_file",
                "call-write-1",
                {"file_path": "/workspace/analysis.py", "content": "print('hello')"},
            ),
            tool_finished(
                "call-write-1",
                ToolMessage("Updated file /workspace/analysis.py", tool_call_id="call-write-1"),
            ),
            answer("Saved the analysis script."),
        ]
    )
    events = Published()

    result = run_job_with(agent, events, "Write analysis code.")

    assert result == "Saved the analysis script."
    assert events.kinds == [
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


def test_run_job_scopes_subagent_tool_events_in_stream():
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
    events = Published()

    result = run_job_with(agent, events, "Analyze the staged data.")

    assert result == " and reconciling."
    [task_started, execute_started] = events.of("tool_call.started")
    assert task_started["agent_role"] == "tool"
    assert task_started["payload"]["tool_name"] == "task"
    assert task_started["payload"]["subagent_type"] == "data-analyst"
    assert execute_started["agent_role"] == "data-analyst"
    assert execute_started["node_name"] == "data-analyst:tool:execute"
    assert execute_started["payload"]["subagent_name"] == "data-analyst"
    assert execute_started["payload"]["namespace"] == ["data-analyst"]
    assert execute_started["payload"]["tool_call_id"] == "execute-call-1"

    [subagent_delta] = events.of("subagent.message.delta")
    assert subagent_delta["agent_role"] == "data-analyst"
    assert subagent_delta["payload"]["text"] == " saw 128 rows"
    assert events[-1]["payload"]["response_text"] == " and reconciling."


def test_run_job_names_the_subagent_of_a_dynamic_namespace():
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
    events = Published()

    result = run_job_with(agent, events, "Compute statistics.")

    assert result == " done"
    [task_started, execute_started] = events.of("tool_call.started")
    assert task_started["payload"]["tool_name"] == "task"
    assert task_started["payload"]["subagent_type"] == "code-runner"
    assert execute_started["agent_role"] == "code-runner"
    assert execute_started["node_name"] == "code-runner:tool:execute"
    assert execute_started["payload"]["subagent_name"] == "code-runner"
    assert execute_started["payload"]["namespace"] == [dynamic_namespace]

    [subagent_delta] = events.of("subagent.message.delta")
    assert subagent_delta["agent_role"] == "code-runner"
    assert subagent_delta["node_name"] == "code-runner"
    assert subagent_delta["payload"]["source"] == "code-runner"
    assert subagent_delta["payload"]["namespace"] == [dynamic_namespace]

    [usage_event] = events.of("run.token_usage")
    assert usage_event["agent_role"] == "code-runner"
    assert usage_event["node_name"] == "code-runner:model"
    assert usage_event["payload"]["subagent_name"] == "code-runner"
    assert usage_event["payload"]["namespace"] == [dynamic_namespace]


def test_run_job_replay_produces_same_event_ids_for_deduplication():
    first, replay = Published(), Published()

    for events in (first, replay):
        run_job_with(FakeAgent([text_delta("Hello")]), events, "Say hello.")

    assert len(first) == 3
    assert [event["event_id"] for event in replay] == [event["event_id"] for event in first]


def test_run_job_publishes_failed_terminal_event_on_agent_error():
    def failing_agent_factory(*_args, **_kwargs):
        raise RuntimeError("sandbox unavailable")

    events = Published()

    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        run_job_with(failing_agent_factory, events, "Fail cleanly.")

    assert events.kinds == ["run.started", "run.failed"]
    assert events[-1]["payload"]["error"] == "sandbox unavailable"


def test_run_job_passes_configured_langgraph_recursion_limit():
    agent = FakeAgent([answer("Hello with high recursion limit.")])
    events = Published()

    result = run_job_with(
        agent, events, "Say hello.", settings=RuntimeSettings(langgraph_recursion_limit=1234)
    )

    assert agent.calls[0].config["recursion_limit"] == 1234
    assert agent.calls[0].config["configurable"]["thread_id"] == "run-1"
    assert result == "Hello with high recursion limit."
    assert events.kinds == ["run.started", "run.completed"]
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_writes_the_profile_of_the_user_into_their_memory(tmp_path: Path):
    memory = tmp_path / "memory"

    run_job_with(
        FakeAgent([text_delta("Hello")]),
        Published(),
        "Say hello.",
        settings=RuntimeSettings(memory_root=str(memory)),
        user_profile={"display_name": "Dr. Test"},
    )

    profile = memory / "users" / "researcher-1" / "user_profile.md"
    assert "Dr. Test" in profile.read_text()


def test_run_job_includes_generated_conversation_title_in_completed_event():
    title_model = TitleModel("RareSpot Prairie Dog Analysis")

    agent = FakeAgent([answer("RareSpot completed with burrow overlays.")])
    events = Published()

    run_job_with(
        agent,
        events,
        "Run RareSpot on this prairie dog image and summarize burrow detections.",
        title_model_factory=lambda _settings: title_model,
    )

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


def test_notes_run_title_generation_never_receives_note_derived_answer():
    sentinel = "NOTE_ONLY_SENTINEL_MUST_STAY_OUT_OF_TITLE"
    title_model = TitleModel("Data Analysis")
    events = Published()

    response = run_job_with(
        FakeAgent([text_delta(sentinel)]),
        events,
        "Use my attached note as context.",
        job=WITH_A_NOTE,
        title_model_factory=lambda _settings: title_model,
    )

    assert response == sentinel
    [asked] = title_model.asked
    assert sentinel not in asked
    completed = events[-1]
    assert completed["event_kind"] == "run.completed"
    assert completed["payload"]["response_text"] == sentinel
    assert sentinel not in completed["payload"]["conversation_title"]


def test_notes_run_ignores_checkpoint_and_steering_while_general_run_retains_them(monkeypatch):
    factory_kwargs: dict[str, dict[str, Any]] = {}
    steering_inbox_runs: list[str] = []

    class EmptySteeringInbox:
        async def reopen_barrier(self) -> None:
            return None

        async def close_barrier(self) -> list[dict[str, Any]]:
            return []

    def build_inbox(_settings, *, run_id: str):
        steering_inbox_runs.append(run_id)
        return EmptySteeringInbox()

    def agent_factory(_settings, **kwargs):
        factory_kwargs[kwargs["context"].run_id] = kwargs
        return FakeAgent([text_delta("done")])

    monkeypatch.setattr("ultra_deepagents.run.setup.build_steering_inbox", build_inbox)
    checkpointer = Checkpointer()

    run_job_with(
        agent_factory,
        Published(),
        "Use my Note.",
        job={"run_id": "run-notes", **WITH_A_NOTE},
        checkpointer=checkpointer,
    )
    run_job_with(
        agent_factory,
        Published(),
        "Analyze this.",
        job={"run_id": "run-general"},
        checkpointer=checkpointer,
    )

    assert factory_kwargs["run-notes"]["checkpointer"] is None
    assert factory_kwargs["run-notes"]["steering_inbox"] is None
    assert factory_kwargs["run-general"]["checkpointer"] is checkpointer
    assert factory_kwargs["run-general"]["steering_inbox"] is not None
    assert checkpointer.calls == [("hydrate", "run-general")]
    assert steering_inbox_runs == ["run-general"]


def test_notes_run_failure_redacts_exception():
    sentinel = "NOTE_SENTINEL_ECHOED_BY_PROVIDER_ERROR"

    async def failing_turn(_call: AgentCall):
        raise RuntimeError(sentinel)
        yield  # pragma: no cover

    events = Published()

    with pytest.raises(RuntimeError, match=sentinel):
        run_job_with(
            FakeAgent(failing_turn), events, "Use my attached note as context.", job=WITH_A_NOTE
        )

    failed = events[-1]
    assert failed["event_kind"] == "run.failed"
    assert failed["message"] == "Notes-enabled run failed."
    assert failed["payload"] == {
        "error": "Notes-enabled run failed.",
        "error_type": "RuntimeError",
        "redacted": True,
    }
    assert sentinel not in json.dumps(events)
