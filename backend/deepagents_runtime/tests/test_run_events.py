"""The events that the chat worker sends: their numbers, their IDs and their way."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from ultra_deepagents.run_contract import ENDING_EVENTS
from ultra_deepagents.run_events import RunEvents, event_message
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

SETTINGS = RuntimeSettings(
    openai_base_url="http://example.test/v1", openai_model="test-model", nats_event_partitions=64
)


@pytest.fixture
def sent() -> list[dict[str, Any]]:
    return []


@pytest.fixture
def events(sent: list[dict[str, Any]]) -> RunEvents:
    async def send(event: dict[str, Any]) -> None:
        sent.append(event)

    job = RunJobEnvelope(run_id="run-1", thread_id="thread-1", user_id="user-1", goal="count")
    return RunEvents(job, send, worker_id="worker-1")


@pytest.mark.parametrize("last", sorted(ENDING_EVENTS))
def test_no_heartbeat_follows_the_last_event(
    events: RunEvents, sent: list[dict[str, Any]], last: str
) -> None:
    async def scenario() -> None:
        await events.heartbeat()
        await events.publish(events.sequencer.stamp({"run_id": "run-1", "event_kind": last}))
        await events.heartbeat()

    asyncio.run(scenario())

    assert events.ended
    assert [(event["event_kind"], event["sequence"]) for event in sent] == [
        ("run.heartbeat", 1),
        (last, 2),
    ]


def test_a_number_that_an_event_brings_is_not_given_again(
    events: RunEvents, sent: list[dict[str, Any]]
) -> None:
    async def scenario() -> None:
        await events.publish({"event_id": "evt-1", "event_kind": "run.started", "sequence": 41})
        await events.completed("done")

    asyncio.run(scenario())

    assert [event["sequence"] for event in sent] == [41, 42]


@pytest.mark.parametrize(
    ("event", "message_id"),
    [
        ({"event_id": "evt-1", "run_id": "run-1", "sequence": 3}, "event:evt-1"),
        ({"run_id": "run-1", "sequence": 3}, "event:run-1:3"),
    ],
)
def test_jetstream_knows_an_event_that_is_sent_twice(event: dict, message_id: str) -> None:
    _subject, _data, headers = event_message(event, SETTINGS)

    assert headers == {"Nats-Msg-Id": message_id}


def test_all_events_of_a_run_go_through_the_partition_that_the_control_plane_reads() -> None:
    subjects = {
        event_message({"run_id": "foobar", "sequence": sequence}, SETTINGS)[0]
        for sequence in range(1, 4)
    }

    # FNV-1a of "foobar" is 0xBF9CF968 in every language.
    assert subjects == {f"ultra.runs.events.p.{0xBF9CF968 % 64}"}


def test_a_nul_character_stays_visible_and_does_not_reach_postgresql() -> None:
    line = "/workspace/train.py\x00155:def train():"
    event = {
        "event_id": "evt-1",
        "message": line,
        "payload": {"text": line, "nested": ["safe", {"key\x00suffix": ("value\x00suffix",)}]},
    }

    _subject, data, _headers = event_message(event, SETTINGS)

    visible = "/workspace/train.py\\0155:def train():"
    assert b"\\u0000" not in data
    assert json.loads(data) == {
        "event_id": "evt-1",
        "message": visible,
        "payload": {"text": visible, "nested": ["safe", {"key\\0suffix": ["value\\0suffix"]}]},
    }
