"""The loop of a queue worker: connect to NATS, take jobs, answer for each of them, stop.

The control plane owns the stream. A worker waits for it, and owns only its consumer.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import nats
import nats.errors
from nats.aio.client import Client
from nats.aio.msg import Msg
from nats.js import JetStreamContext
from nats.js.api import ConsumerConfig
from nats.js.errors import NotFoundError

logger = logging.getLogger(__name__)

T = TypeVar("T")

# How long a request for a job stays open on the server.
_REQUEST_SECONDS = 2.0
# Longer than that: the last request of a worker that stops must not bring back the job it returned.
_STOP_RETRY_SECONDS = _REQUEST_SECONDS + 1.0
_ERROR_RETRY_SECONDS = 30.0
_MIN_RETRY_SECONDS = 1.0
_IDLE_PAUSE_SECONDS = 0.2
_FIRST_PAUSE_SECONDS = 1.0
_LONGEST_PAUSE_SECONDS = 30.0
# Trouble after this long is a new problem, not the last one again.
_STABLE_SECONDS = 60.0
_LATE_JOB_SECONDS = 0.1
_CONSUMER_SETTINGS = ("filter_subject", "ack_policy", "ack_wait", "max_deliver", "max_ack_pending")


@dataclass(frozen=True)
class Delivery:
    payload: dict[str, Any]
    attempt: int  # 1 the first time


@dataclass(frozen=True)
class Ack:
    """The job is settled. ``after`` runs next, and is told whether the server confirmed the ACK."""

    after: Callable[[bool], Awaitable[None]] | None = None


@dataclass(frozen=True)
class Retry:
    """Deliver the job again after ``delay`` seconds, to this worker or another one."""

    delay: float


@dataclass(frozen=True)
class Drop:
    """Never deliver the job again: no try can succeed."""

    reason: str


Outcome = Ack | Retry | Drop


class WorkerLoop:
    """Runs ``handle`` for every job of a consumer until cancelled, however often NATS goes away.

    Then it cancels the jobs in hand and returns them (``retry``) or lets them end (``drain``).
    ``on_connect`` gets every new connection. ``on_idle`` is called while there are no jobs.
    """

    # JetStream on the current connection, for jobs that publish.
    js: JetStreamContext

    def __init__(
        self,
        url: str,
        stream: str,
        consumer: ConsumerConfig,
        handle: Callable[[Delivery], Awaitable[Outcome]],
        *,
        concurrency: int = 1,
        extend_every: float | None = None,
        on_stop: Literal["retry", "drain"] = "retry",
        on_connect: Callable[[Client], Awaitable[None]] | None = None,
        on_idle: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._url = url
        self._stream = stream
        self._consumer = consumer
        self._handle = handle
        self._concurrency = concurrency
        self._extend_every = extend_every or (consumer.ack_wait or 30.0) / 3
        self._on_stop = on_stop
        self._on_connect = on_connect
        self._on_idle = on_idle
        self.stopping = False
        self._nc: Client | None = None
        self._subscription: Any = None
        self._request: asyncio.Task[list[Msg]] | None = None
        self._jobs: set[asyncio.Task[None]] = set()
        self._last_error = ""

    @property
    def jobs_in_hand(self) -> int:
        return len(self._jobs)

    async def run(self) -> None:
        pause = _FIRST_PAUSE_SECONDS
        try:
            while True:
                started = time.monotonic()
                try:
                    if self._nc is None or self._nc.is_closed:
                        self._nc = await self._connect()
                    await self._update_consumer()
                    await self._take_jobs()
                except (nats.errors.Error, OSError) as error:
                    if time.monotonic() - started > _STABLE_SECONDS:
                        pause = _FIRST_PAUSE_SECONDS
                    logger.warning(
                        "Cannot take jobs. Trying again.",
                        extra={"error": repr(error), "pause_seconds": pause},
                    )
                await asyncio.sleep(pause)
                pause = min(pause * 2, _LONGEST_PAUSE_SECONDS)
        finally:
            await self._stop()

    async def _connect(self) -> Client:
        # The client finds back to a server that was away, however long, and then sends what jobs
        # answered meanwhile. It closes for good only when the server refuses it.
        nc = await nats.connect(
            self._url,
            name=self._consumer.durable_name,
            max_reconnect_attempts=-1,
            error_cb=self._log_error,
            disconnected_cb=self._log_lost_connection,
            reconnected_cb=self._log_connection,
        )
        try:
            self.js = nc.jetstream()
            self._subscription = await self.js.pull_subscribe_bind(
                durable=self._consumer.durable_name, stream=self._stream
            )
            if self._on_connect is not None:
                await self._on_connect(nc)
        except Exception:
            await hang_up(nc)
            raise
        return nc

    async def _update_consumer(self) -> None:
        """Create the consumer, or bring its settings up to date."""
        consumer = self._consumer.durable_name or ""
        wanted = {name: getattr(self._consumer, name) for name in _CONSUMER_SETTINGS}
        wanted = {name: value for name, value in wanted.items() if value is not None}
        try:
            current = (await self.js.consumer_info(self._stream, consumer)).config
        except NotFoundError:
            current = None
        if current is None or any(getattr(current, k) != v for k, v in wanted.items()):
            await self.js.add_consumer(self._stream, self._consumer)
        logger.info(
            "Waiting for jobs.",
            extra={
                "stream": self._stream,
                "consumer": consumer,
                "concurrency": self._concurrency,
                **wanted,
            },
        )

    async def _take_jobs(self) -> None:
        while True:
            if len(self._jobs) >= self._concurrency:
                await asyncio.wait(self._jobs, return_when=asyncio.FIRST_COMPLETED)
            elif self._nc is not None and self._nc.is_reconnecting:
                await asyncio.sleep(_FIRST_PAUSE_SECONDS)
            elif messages := await self._request_job():
                job = asyncio.create_task(self._work(messages[0]))
                self._jobs.add(job)
                job.add_done_callback(self._forget)
            else:
                if self._on_idle is not None and not self._jobs:
                    await self._on_idle()
                # The server can also refuse a request at once.
                await asyncio.sleep(_IDLE_PAUSE_SECONDS)

    async def _request_job(self) -> list[Msg]:
        # A task of its own: the server can still answer a request whose caller was cancelled.
        self._request = asyncio.create_task(self._subscription.fetch(1, timeout=_REQUEST_SECONDS))
        messages: list[Msg] = []
        with contextlib.suppress(asyncio.TimeoutError):
            messages = await asyncio.shield(self._request)
        self._request = None
        return messages

    async def _work(self, message: Msg) -> None:
        extending = asyncio.create_task(self._extend_deadline(message))
        try:
            outcome = await self._outcome(message)
        finally:
            extending.cancel()
        confirmed = await finish(self._answer(message, outcome))
        if isinstance(outcome, Ack) and outcome.after is not None:
            await outcome.after(confirmed)

    async def _outcome(self, message: Msg) -> Outcome:
        try:
            payload = json.loads(message.data)
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict):
            return Drop("the message is not a JSON object")
        try:
            return await self._handle(Delivery(payload, message.metadata.num_delivered))
        except asyncio.CancelledError:
            return Retry(_STOP_RETRY_SECONDS)
        except Exception:
            logger.exception("A job ended with an unexpected error.", extra=_about(message))
            return Retry(_ERROR_RETRY_SECONDS)

    async def _extend_deadline(self, message: Msg) -> None:
        """Keep the server from delivering a job again that is still in hand."""
        while True:
            await asyncio.sleep(self._extend_every)
            try:
                await message.in_progress()
            except Exception as error:
                logger.warning(
                    "The deadline of a job was not extended. It may be delivered again.",
                    extra={**_about(message), "error": repr(error)},
                )

    async def _answer(self, message: Msg, outcome: Outcome) -> bool:
        """Tell the server what became of a job. True when it has confirmed an ACK."""
        try:
            if isinstance(outcome, Retry):
                await message.nak(delay=max(outcome.delay, _MIN_RETRY_SECONDS))
            elif isinstance(outcome, Drop):
                logger.error(
                    "A job was dropped.", extra={**_about(message), "reason": outcome.reason}
                )
                await message.term()
            elif outcome.after is None:
                await message.ack()
            else:
                await message.ack_sync()
                return True
        except Exception as error:
            logger.warning(
                "The answer to a job did not reach NATS. The job will be delivered again.",
                extra={**_about(message), "error": repr(error)},
            )
        return False

    def _forget(self, job: asyncio.Task[None]) -> None:
        self._jobs.discard(job)
        if not job.cancelled() and (error := job.exception()) is not None:
            logger.error("The step after a job has failed.", exc_info=error)

    async def _stop(self) -> None:
        self.stopping = True
        if self._on_stop == "retry":
            for job in self._jobs:
                job.cancel()
        elif self._jobs:
            logger.info("Finishing the jobs in hand.", extra={"jobs": len(self._jobs)})
        late_job = asyncio.create_task(self._return_late_job())
        if self._jobs:
            await asyncio.wait(self._jobs)
        await asyncio.wait([late_job], timeout=_LATE_JOB_SECONDS)
        if self._nc is not None:
            await hang_up(self._nc)

    async def _return_late_job(self) -> None:
        """Return what the last request still brings. Unread, it would wait for its deadline."""
        if self._request is not None:
            with contextlib.suppress(Exception):
                for message in await self._request:
                    await self._answer(message, Retry(_STOP_RETRY_SECONDS))

    async def _log_error(self, error: Exception) -> None:
        # The client reports the same error with every attempt to reach the server.
        if repr(error) != self._last_error:
            self._last_error = repr(error)
            logger.warning("NATS reports an error.", extra={"error": repr(error)})

    async def _log_lost_connection(self) -> None:
        if not self.stopping:
            logger.warning("The connection to NATS is lost. Jobs in hand go on.")

    async def _log_connection(self) -> None:
        self._last_error = ""
        logger.info("The connection to NATS is back.")


def _about(message: Msg) -> dict[str, Any]:
    """Which message a log line is about, so that it can be looked up in the stream."""
    return {
        "subject": message.subject,
        "sequence": message.metadata.sequence.stream,
        "attempt": message.metadata.num_delivered,
    }


async def hang_up(nc: Client) -> None:
    """Close the connection once the server has read everything, or after about two seconds.

    ``Client.drain`` also waits until every message is read, and a worker that stops reads no more.
    """
    with contextlib.suppress(Exception):
        if nc.is_connected:
            await nc.flush(timeout=1)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(nc.close(), timeout=1)


async def finish(work: Coroutine[Any, Any, T]) -> T:
    """Let ``work`` end although the caller is cancelled meanwhile, and only then pass that on."""
    task = asyncio.create_task(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return task.result()
