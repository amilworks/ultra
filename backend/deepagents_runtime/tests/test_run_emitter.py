"""The events of a run: what each kind says, and how the emitter numbers and sends them."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run import events
from ultra_deepagents.run.events import RunEmitter, RunEventSequencer


class Stream:
    """The stream of a run's events, which can be down."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.down = False
        self.sequencer = RunEventSequencer("run-1")
        context = AgentRunContext(
            assistant_id="ultra-research",
            org_id="allen",
            user_id="researcher-1",
            project_id="project-1",
            thread_id="thread-1",
            run_id="run-1",
        )
        self.emit = RunEmitter(context, self.sequencer, self._publish)

    async def _publish(self, event: dict[str, Any]) -> None:
        await asyncio.sleep(0)
        if self.down:
            raise ConnectionError("The event stream is gone.")
        self.sent.append(event)

    @property
    def numbers(self) -> list[int]:
        return [event["sequence"] for event in self.sent]


@pytest.fixture
def stream() -> Stream:
    return Stream()


def test_an_event_gets_the_run_the_time_a_number_and_an_id(stream: Stream) -> None:
    asyncio.run(stream.emit.send(events.message_delta("hello")))

    (event,) = stream.sent
    assert event.pop("ts").endswith("Z")
    assert event == {
        "run_id": "run-1",
        "thread_id": "thread-1",
        "sequence": 1,
        "event_id": "evt_run-1_000001",
        "event_kind": "message.delta",
        "event_type": "message",
        "node_name": "coordinator",
        "agent_role": "coordinator",
        "level": "info",
        "message": "hello",
        "payload": {"text": "hello", "source": "coordinator"},
    }


def test_the_next_event_gets_the_number_of_one_that_could_not_be_offered(stream: Stream) -> None:
    async def scenario() -> None:
        await stream.emit.send(events.message_delta("one"))
        stream.down = True
        await stream.emit.offer(events.message_delta("lost"))
        stream.down = False
        await stream.emit.send(events.message_delta("two"))

    asyncio.run(scenario())

    assert stream.numbers == [1, 2]


def test_a_number_is_spent_once_a_later_event_has_the_next_one(stream: Stream) -> None:
    async def scenario() -> None:
        stream.down = True
        lost = asyncio.create_task(stream.emit.offer(events.message_delta("lost")))
        await asyncio.sleep(0)
        stream.sequencer.next_sequence()
        await lost
        stream.down = False
        await stream.emit.send(events.message_delta("three"))

    asyncio.run(scenario())

    assert stream.numbers == [3]


def test_a_run_ends_when_an_event_that_it_needs_cannot_be_sent(stream: Stream) -> None:
    stream.down = True

    with pytest.raises(ConnectionError):
        asyncio.run(stream.emit.send(events.message_delta("lost")))

    assert stream.sequencer.sequence == 1


def test_a_tool_call_has_its_name_and_its_status() -> None:
    event = events.tool_call("execute", "started", {"command": "python analysis.py"})

    assert event["event_kind"] == "tool_call.started"
    assert event["node_name"] == "tool:execute"
    assert event["payload"] == {
        "tool_name": "execute",
        "status": "started",
        "command": "python analysis.py",
    }


def test_the_text_of_a_subagent_stays_apart_from_the_answer() -> None:
    event = events.subagent_message_delta(
        "literature-reviewer",
        "Found the methods section.",
        task_id="task-paper-1",
        payload={"namespace": ["literature-reviewer"]},
    )

    assert event["event_kind"] == "subagent.message.delta"
    assert event["event_type"] == "subagent_message"
    assert event["node_name"] == "literature-reviewer"
    assert event["task_id"] == "task-paper-1"
    assert event["agent_role"] == "literature-reviewer"
    assert event["message"] == "Found the methods section."
    assert event["payload"] == {
        "source": "literature-reviewer",
        "text": "Found the methods section.",
        "namespace": ["literature-reviewer"],
    }


def test_the_text_of_a_subagent_can_be_left_out() -> None:
    sentinel = "NOTE_SENTINEL_IN_SUBAGENT_MESSAGE"
    event = events.subagent_message_delta(
        "general-purpose",
        sentinel,
        task_id="task-private",
        payload={"namespace": ["general-purpose"], "preview": sentinel},
        redacted=True,
    )

    assert event["message"] is None
    assert event["payload"] == {"source": "general-purpose", "redacted": True}
    assert sentinel not in str(event)


def test_an_artifact_has_its_id_its_path_and_its_title() -> None:
    event = events.artifact_created(
        artifact_id="artifact-1",
        path="/workspace/outputs/plot.png",
        title="QC Plot",
        payload={"mime_type": "image/png"},
    )

    assert event["event_kind"] == "artifact.created"
    assert event["node_name"] == "artifact"
    assert event["payload"] == {
        "artifact_id": "artifact-1",
        "path": "/workspace/outputs/plot.png",
        "title": "QC Plot",
        "mime_type": "image/png",
    }


def test_the_last_event_says_how_the_run_ended() -> None:
    completed = events.run_completed("final answer")
    failed = events.run_failed(RuntimeError("boom"))

    assert completed["event_kind"] == "run.completed"
    assert completed["message"] == "final answer"
    assert completed["level"] == "info"
    assert completed["payload"] == {"response_text": "final answer"}

    assert failed["event_kind"] == "run.failed"
    assert failed["message"] == "boom"
    assert failed["level"] == "error"
    assert failed["payload"] == {"error": "boom", "error_type": "RuntimeError"}
