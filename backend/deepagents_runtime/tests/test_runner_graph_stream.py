"""The runner on a real compiled graph.

The other runner tests script the stream; these fail when LangGraph changes it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from deepagents import create_deep_agent
from fake_agent import ScriptedModel
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from ultra_deepagents import runner
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.map_task import build_map_task_tool
from ultra_deepagents.progress_guard import ProgressStallDetector
from ultra_deepagents.run.errors import AgentProgressStalledError
from ultra_deepagents.run.events import RunEventSequencer
from ultra_deepagents.runner import _stream_agent_attempt


def _context() -> AgentRunContext:
    return AgentRunContext(
        assistant_id="assistant-1",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-1",
        run_id="run-1",
        goal="Measure the sample.",
    )


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _calls(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[_call(name, call_id, **args)])


@tool
def measure(length: int) -> str:
    """Measure a sample."""
    return f"{length} nm"


@pytest.fixture
def killed_sandboxes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The runs whose sandbox containers were removed."""
    run_ids: list[str] = []
    monkeypatch.setattr(runner, "kill_sandbox_containers_for_run", run_ids.append)
    return run_ids


def test_events_of_a_compiled_agent_become_run_events(killed_sandboxes):
    agent = create_agent(
        ScriptedModel(
            answers=[
                _calls("measure", "call-1", length=42),
                _calls("measure", "call-2", length="unknown"),
                AIMessage(
                    "The sample is 42 nm long.",
                    usage_metadata={"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
                ),
            ]
        ),
        tools=[measure],
        name="ultra-research-agent",
    )
    events: list[dict[str, Any]] = []

    async def publish(event: dict[str, Any]) -> None:
        events.append(event)

    result = asyncio.run(
        _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Measure the sample."}],
            context=_context(),
            sequencer=RunEventSequencer("run-1"),
            publish_event=publish,
        )
    )

    assert result.final_response_text == "The sample is 42 nm long."
    assert result.streamed_response_text == "The sample is 42 nm long."
    assert result.usage == {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}
    assert [event["event_kind"] for event in events] == [
        "tool_call.started",
        "tool_call.completed",
        "tool_call.started",
        "tool_call.failed",
        "message.delta",
        "run.token_usage",
    ]
    assert [event["payload"]["tool_call_id"] for event in events[:4]] == [
        "call-1",
        "call-1",
        "call-2",
        "call-2",
    ]
    completed, failed = events[1]["payload"], events[3]["payload"]
    assert completed["output_preview"] == "42 nm"
    assert "valid integer" in failed["error"]
    assert killed_sandboxes == []


def test_events_of_subagents_carry_the_name_of_the_subagent(tmp_path):
    analyst = {
        "name": "analyst",
        "description": "Measures samples.",
        "system_prompt": "Measure what you are asked to.",
        "tools": [measure],
        "model": ScriptedModel(
            answers=[
                _calls("measure", "call-3", length=42),
                AIMessage("It is 42 nm long."),
                AIMessage("The first is short."),
                AIMessage("The second is long."),
            ]
        ),
    }
    coordinator = ScriptedModel(
        answers=[
            _calls("task", "call-1", subagent_type="typist", description="There is no typist."),
            _calls("task", "call-2", subagent_type="analyst", description="Measure the sample."),
            _calls(
                "map_task",
                "call-4",
                subagent_type="analyst",
                items=["the first", "the second"],
                max_concurrency=1,
            ),
            AIMessage("Done."),
        ]
    )
    agent = create_deep_agent(
        coordinator,
        tools=[build_map_task_tool([analyst], model=coordinator, workspace_dir=tmp_path)],
        subagents=[analyst],
        context_schema=AgentRunContext,
        name="ultra-research-agent",
    )
    events: list[dict[str, Any]] = []

    async def publish(event: dict[str, Any]) -> None:
        events.append(event)

    asyncio.run(
        _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Measure the samples."}],
            context=_context(),
            sequencer=RunEventSequencer("run-1"),
            publish_event=publish,
        )
    )

    assert [
        (event["event_kind"], event["agent_role"])
        for event in events
        if event["payload"].get("namespace")
    ] == [
        ("tool_call.started", "analyst"),
        ("tool_call.completed", "analyst"),
        ("subagent.message.delta", "analyst"),
        ("subagent.message.delta", "analyst"),
        ("subagent.message.delta", "analyst"),
    ]


class _LongWatch:
    """A turn of three parallel calls: a tool that takes a step every millisecond
    until somebody stops it, and two equal commands that end while it works."""

    def __init__(self) -> None:
        self.steps = 0
        watching = asyncio.Event()

        @tool
        async def execute(command: str) -> str:
            """Run a command."""
            await watching.wait()
            return "exit code 0"

        @tool
        async def watch_reaction() -> str:
            """Watch a reaction until it ends."""
            watching.set()
            for _ in range(2_000):
                self.steps += 1
                await asyncio.sleep(0.001)
            return "The reaction ended."

        calls = [
            _call("execute", "call-1", command="python fit.py"),
            _call("execute", "call-2", command="python fit.py"),
            _call("watch_reaction", "call-3"),
        ]
        self._agent = create_agent(
            ScriptedModel(answers=[AIMessage("", tool_calls=calls), AIMessage("Done.")]),
            tools=[execute, watch_reaction],
            name="ultra-research-agent",
        )

    async def turn(
        self, publish: Callable[[dict[str, Any]], Awaitable[None]], *, stall_threshold: int = 0
    ) -> None:
        await _stream_agent_attempt(
            self._agent,
            messages=[{"role": "user", "content": "Watch the reaction."}],
            context=_context(),
            sequencer=RunEventSequencer("run-1"),
            publish_event=publish,
            progress_detector=ProgressStallDetector(stall_threshold),
        )

    async def assert_stopped(self) -> None:
        steps = self.steps
        assert steps > 0
        await asyncio.sleep(0.05)
        assert self.steps == steps


def test_stall_guard_stops_the_other_tools_of_the_turn(killed_sandboxes):
    watch = _LongWatch()

    async def publish(_event: dict[str, Any]) -> None:
        pass

    async def scenario() -> None:
        with pytest.raises(AgentProgressStalledError):
            await watch.turn(publish, stall_threshold=1)
        await watch.assert_stopped()

    asyncio.run(scenario())
    assert killed_sandboxes == ["run-1"]


def test_failed_turn_stops_its_tools():
    watch = _LongWatch()

    async def publish(event: dict[str, Any]) -> None:
        if event["event_kind"] == "tool_call.completed":
            raise ConnectionError("event stream offline")

    async def scenario() -> None:
        with pytest.raises(ConnectionError):
            await watch.turn(publish)
        await watch.assert_stopped()

    asyncio.run(scenario())


def test_canceled_turn_stops_its_tools():
    watch = _LongWatch()

    async def scenario() -> None:
        publishing = asyncio.Event()

        async def publish(event: dict[str, Any]) -> None:
            if event["event_kind"] == "tool_call.completed":
                publishing.set()
                await asyncio.Event().wait()

        turn = asyncio.create_task(watch.turn(publish))
        await publishing.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await watch.assert_stopped()

    asyncio.run(scenario())
