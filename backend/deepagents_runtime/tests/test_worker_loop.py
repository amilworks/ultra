"""The loop that all queue workers share, with a stand-in for NATS."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from typing import Any

import nats
import pytest
from nats.errors import ConnectionClosedError
from nats.js.api import AckPolicy, ConsumerConfig
from nats.js.errors import FetchTimeoutError
from ultra_deepagents.worker import loop as loop_module
from ultra_deepagents.worker.loop import Ack, Delivery, Drop, Outcome, Retry, WorkerLoop
from worker_stand_ins import NATS, Message, until

CONSUMER = ConsumerConfig(
    durable_name="worker",
    filter_subject="ultra.jobs",
    ack_policy=AckPolicy.EXPLICIT,
    ack_wait=30.0,
    max_deliver=20,
    max_ack_pending=4,
)


@pytest.fixture(autouse=True)
def short_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop_module, "_FIRST_PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(loop_module, "_IDLE_PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(loop_module, "_REQUEST_SECONDS", 0.05)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> NATS:
    server = NATS()
    monkeypatch.setattr(nats, "connect", server.connect)
    return server


async def acknowledge(_delivery: Delivery) -> Outcome:
    return Ack()


@contextlib.asynccontextmanager
async def working(
    handle: Callable[[Delivery], Awaitable[Outcome]] = acknowledge, **options: Any
) -> AsyncIterator[None]:
    """A loop at work. It is told to stop, and ends, when the block is left."""
    running = asyncio.create_task(
        WorkerLoop("nats://test", "ULTRA_RUNS", CONSUMER, handle, **options).run()
    )
    try:
        yield
    finally:
        running.cancel()
        await asyncio.wait([running])


def run(scenario: Callable[[], Coroutine[Any, Any, None]]) -> None:
    asyncio.run(scenario())


# --------------------------------------------------------------- answers


@pytest.mark.parametrize(
    ("outcome", "answer"),
    [
        (Ack(), "ack"),
        (Retry(5.0), "nak 5.0"),
        (Retry(0.0), "nak 1.0"),
        (Drop("no such model"), "term"),
        (ValueError("a bug"), "nak 30.0"),
    ],
)
def test_every_outcome_has_its_answer(server: NATS, outcome: Any, answer: str) -> None:
    message = Message({"job_id": "job-1"}, attempt=3)
    server.jobs.append(message)
    deliveries = []

    async def handle(delivery: Delivery) -> Outcome:
        deliveries.append(delivery)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def scenario() -> None:
        async with working(handle):
            await until(lambda: message.answers)

    run(scenario)

    assert message.answers == [answer]
    assert deliveries == [Delivery({"job_id": "job-1"}, attempt=3)]


@pytest.mark.parametrize("data", [b"", b"{", b"\xff", b'["job-1"]', b"[" * 100_000])
def test_a_message_that_cannot_be_read_is_logged_and_dropped(
    server: NATS, caplog: pytest.LogCaptureFixture, data: bytes
) -> None:
    message = Message(data)
    server.jobs.append(message)

    async def scenario() -> None:
        async with working():
            await until(lambda: message.answers)

    run(scenario)

    assert message.answers == ["term"]
    dropped = [r for r in caplog.records if r.message == "A job was dropped."]
    assert [(r.levelname, r.reason, r.sequence) for r in dropped] == [
        ("ERROR", "the message is not a JSON object", 1)
    ]


@pytest.mark.parametrize("confirmed", [True, False])
def test_the_step_after_an_ack_knows_whether_the_server_confirmed_it(
    server: NATS, monkeypatch: pytest.MonkeyPatch, confirmed: bool
) -> None:
    message = Message({})
    server.jobs.append(message)
    told = []

    async def ack_sync() -> None:
        if not confirmed:
            raise ConnectionClosedError

    async def after(confirmed: bool) -> None:
        told.append(confirmed)

    async def handle(_delivery: Delivery) -> Outcome:
        return Ack(after)

    async def scenario() -> None:
        async with working(handle):
            await until(lambda: told)

    monkeypatch.setattr(message, "ack_sync", ack_sync)
    run(scenario)

    assert told == [confirmed]


def test_the_deadline_of_a_job_in_hand_is_extended(
    server: NATS, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    extended, not_extended = Message({"n": 1}), Message({"n": 2})
    server.jobs += [extended, not_extended]
    done = asyncio.Event()

    async def handle(_delivery: Delivery) -> Outcome:
        await done.wait()
        return Ack()

    async def fail() -> None:
        raise ConnectionClosedError

    async def scenario() -> None:
        async with working(handle, concurrency=2, extend_every=0.01):
            await until(lambda: extended.extended >= 3 and len(caplog.records) >= 3)
            done.set()
            await until(lambda: extended.answers and not_extended.answers)
            after_the_answer = extended.extended
            await asyncio.sleep(0.03)
            assert extended.extended == after_the_answer

    monkeypatch.setattr(not_extended, "in_progress", fail)
    caplog.set_level(logging.WARNING)
    run(scenario)

    assert "ConnectionClosedError" in caplog.records[0].error


def test_no_more_jobs_run_at_once_than_allowed(server: NATS) -> None:
    messages = [Message({"n": n}) for n in range(5)]
    server.jobs += messages
    at_once = 0
    most_at_once = 0

    async def handle(_delivery: Delivery) -> Outcome:
        nonlocal at_once, most_at_once
        at_once += 1
        most_at_once = max(most_at_once, at_once)
        await asyncio.sleep(0.03)
        at_once -= 1
        return Ack()

    async def scenario() -> None:
        async with working(handle, concurrency=2):
            await until(lambda: all(message.answers for message in messages))

    run(scenario)

    assert most_at_once == 2


# ------------------------------------------------ connection and consumer


@pytest.mark.parametrize(
    "no_job", [asyncio.TimeoutError, nats.errors.TimeoutError, FetchTimeoutError]
)
def test_a_request_that_brings_no_job_is_no_trouble(
    server: NATS, caplog: pytest.LogCaptureFixture, no_job: type[Exception]
) -> None:
    """These are OSErrors, as a lost connection is."""
    server.no_job = no_job
    message = Message({})
    requests = 0

    async def count_request() -> None:
        nonlocal requests
        requests += 1

    async def scenario() -> None:
        async with working(on_idle=count_request):
            await until(lambda: requests == 2)
            server.jobs.append(message)
            await until(lambda: message.answers)

    run(scenario)

    assert "Cannot take jobs" not in caplog.text


def test_jobs_are_taken_again_after_the_connection_was_closed_for_good(
    server: NATS, caplog: pytest.LogCaptureFixture
) -> None:
    in_hand, later = Message({"n": 1}), Message({"n": 2})
    server.jobs.append(in_hand)
    done = asyncio.Event()

    async def handle(delivery: Delivery) -> Outcome:
        if delivery.payload == {"n": 1}:
            await done.wait()
        return Ack()

    async def scenario() -> None:
        async with working(handle, concurrency=2):
            await until(lambda: not server.jobs)
            server.connections[0].is_closed = True
            server.jobs.append(later)
            await until(lambda: later.answers)
            # A job in hand does not suffer from it.
            assert in_hand.answers == []
            done.set()
            await until(lambda: in_hand.answers)

    run(scenario)

    assert "Cannot take jobs" in caplog.text
    assert len(server.connections) == 2
    assert (in_hand.answers, later.answers) == (["ack"], ["ack"])


def test_no_job_is_requested_while_the_client_reconnects(server: NATS) -> None:
    message = Message({})

    async def scenario() -> None:
        async with working():
            await until(lambda: server.consumer)
            server.connections[0].is_reconnecting = True
            await asyncio.sleep(0.1)  # the open request ends
            server.jobs.append(message)
            await asyncio.sleep(0.05)
            assert server.jobs == [message]
            server.connections[0].is_reconnecting = False
            await until(lambda: message.answers)

    run(scenario)

    assert len(server.connections) == 1


def test_the_worker_waits_for_the_stream(server: NATS, caplog: pytest.LogCaptureFixture) -> None:
    message = Message({})
    server.jobs.append(message)
    server.has_stream = False

    async def scenario() -> None:
        async with working():
            await until(lambda: len(caplog.records) >= 3)
            server.has_stream = True
            await until(lambda: message.answers)

    run(scenario)

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert {r.message for r in warnings} == {"Cannot take jobs. Trying again."}
    pauses = [r.pause_seconds for r in warnings]
    assert pauses[:3] == [0.01, 0.02, 0.04]


def test_a_lost_consumer_is_made_again(server: NATS) -> None:
    message = Message({})

    async def scenario() -> None:
        async with working():
            await until(lambda: server.consumer)
            server.consumer = None
            server.jobs.append(message)
            await until(lambda: message.answers)

    run(scenario)

    assert server.consumer == CONSUMER


@pytest.mark.parametrize(
    ("existing", "updates"),
    [(CONSUMER, 0), (CONSUMER.evolve(max_waiting=512), 0), (CONSUMER.evolve(ack_wait=300.0), 1)],
)
def test_the_consumer_gets_the_settings_that_changed(
    server: NATS, existing: ConsumerConfig, updates: int
) -> None:
    message = Message({})
    server.jobs.append(message)
    server.consumer = existing

    async def scenario() -> None:
        async with working():
            await until(lambda: message.answers)

    run(scenario)

    assert server.consumer_updates == updates
    assert server.consumer.ack_wait == 30.0


def test_the_client_never_gives_up_and_repeats_no_error(
    server: NATS, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    options: dict[str, Any] = {}

    async def connect(url: str, **given: Any) -> Any:
        options.update(given)
        return await server.connect(url)

    async def scenario() -> None:
        async with working():
            await until(lambda: options)
            for _attempt in range(3):
                await options["error_cb"](ConnectionRefusedError("NATS is away"))
            await options["reconnected_cb"]()
            await options["error_cb"](ConnectionRefusedError("NATS is away"))

    monkeypatch.setattr(nats, "connect", connect)
    run(scenario)

    assert options["max_reconnect_attempts"] == -1
    errors = [r.error for r in caplog.records if r.message == "NATS reports an error."]
    assert errors == ["ConnectionRefusedError('NATS is away')"] * 2


# ---------------------------------------------------------------- stopping


def test_a_worker_that_stops_returns_the_job_in_hand(server: NATS) -> None:
    message = Message({})
    server.jobs.append(message)
    cleaned_up = []

    async def handle(_delivery: Delivery) -> Outcome:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.01)
            cleaned_up.append(True)
        return Ack()

    async def scenario() -> None:
        async with working(handle):
            await until(lambda: not server.jobs)
        # Later than its last request stays open, or that request would bring the job back.
        assert message.answers == ["nak 3.0"]
        assert cleaned_up
        assert server.connections[0].is_closed

    run(scenario)


def test_a_worker_that_drains_lets_the_job_in_hand_end(server: NATS) -> None:
    message = Message({})
    server.jobs.append(message)
    done = asyncio.Event()

    async def handle(_delivery: Delivery) -> Outcome:
        await done.wait()
        return Ack()

    async def scenario() -> None:
        asyncio.get_running_loop().call_later(0.1, done.set)
        async with working(handle, on_stop="drain"):
            await until(lambda: not server.jobs)
        assert message.answers == ["ack"]

    run(scenario)


def test_a_job_that_comes_while_the_worker_stops_is_returned(
    server: NATS, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_module, "_REQUEST_SECONDS", 2.0)
    monkeypatch.setattr(loop_module, "_LATE_JOB_SECONDS", 2.0)
    message = Message({})

    async def scenario() -> None:
        async with working():
            await until(lambda: server.consumer)
            await asyncio.sleep(0.02)
            asyncio.get_running_loop().call_later(0.01, server.jobs.append, message)
        assert message.answers == ["nak 3.0"]

    run(scenario)


def test_an_answer_on_its_way_is_not_cut_off_by_a_stop(
    server: NATS, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = Message({})
    server.jobs.append(message)
    answering = asyncio.Event()

    async def slow_ack() -> None:
        answering.set()
        await asyncio.sleep(0.05)
        message.answers.append("ack")

    async def scenario() -> None:
        async with working():
            await answering.wait()
        assert message.answers == ["ack"]

    monkeypatch.setattr(message, "ack", slow_ack)
    run(scenario)
