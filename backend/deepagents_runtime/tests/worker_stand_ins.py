"""Stand-ins for what the queue workers talk to: NATS, the control plane and Docker."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from email.message import Message as Headers
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nats
import pytest
from nats.errors import ConnectionClosedError
from nats.js.api import ConsumerConfig
from nats.js.errors import NotFoundError, ServiceUnavailableError
from ultra_deepagents.worker.loop import WorkerLoop


async def until(condition: Callable[[], object]) -> None:
    """Wait for this, but not for longer than five seconds."""

    async def wait() -> None:
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout=5)


class Message:
    """One delivery of a job. ``answers`` holds what the worker told the server about it."""

    subject = "ultra.runs.jobs"

    def __init__(self, job: Any, *, attempt: int = 1) -> None:
        self.data = job if isinstance(job, bytes) else json.dumps(job).encode()
        self.metadata = SimpleNamespace(
            num_delivered=attempt, sequence=SimpleNamespace(stream=1, consumer=1)
        )
        self.answers: list[str] = []
        self.extended = 0

    def _answer(self, answer: str) -> None:
        self.answers.append(answer)

    async def ack(self) -> None:
        self._answer("ack")

    async def ack_sync(self, timeout: float = 1.0) -> None:
        self._answer("ack")

    async def nak(self, delay: float | None = None) -> None:
        self._answer(f"nak {delay}")

    async def term(self) -> None:
        self._answer("term")

    async def in_progress(self) -> None:
        self.extended += 1


class NATS:
    """A server whose one consumer hands out ``jobs``. ``connect`` stands in for ``nats.connect``."""

    def __init__(self, *jobs: Message) -> None:
        self.jobs = list(jobs)
        self.has_stream = True
        self.consumer: ConsumerConfig | None = None
        self.consumer_updates = 0
        self.connections: list[Connection] = []
        # nats-py ends a request that brought no job with this one or with its own subclass.
        self.no_job: type[Exception] = asyncio.TimeoutError
        self.takes_events = True
        self.published: list[Any] = []
        # JetStream stores one of the messages that have the same ID.
        self.message_ids: list[str | None] = []
        self._subscribers: dict[str, Callable[[Any], Awaitable[None]]] = {}

    async def connect(self, _url: str, **_options: Any) -> Connection:
        self.connections.append(Connection(self))
        return self.connections[-1]

    async def send(self, subject: str, data: bytes) -> None:
        await self._subscribers[subject](SimpleNamespace(subject=subject, data=data))


def settle(loop: WorkerLoop, *messages: Message) -> None:
    """Let a loop work until it has answered these messages and has nothing in hand."""

    async def work() -> None:
        running = asyncio.create_task(loop.run())
        try:
            await until(lambda: all(m.answers for m in messages) and not loop.jobs_in_hand)
        finally:
            running.cancel()
            await asyncio.wait([running], timeout=5)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nats, "connect", NATS(*messages).connect)
        asyncio.run(work())


class Connection:
    """One connection, which is also its own JetStream context and its own pull subscription."""

    def __init__(self, server: NATS) -> None:
        self._server = server
        self.is_reconnecting = False
        self.is_closed = False

    @property
    def is_connected(self) -> bool:
        return not (self.is_reconnecting or self.is_closed)

    def jetstream(self) -> Connection:
        return self

    async def consumer_info(self, _stream: str, _durable: str) -> SimpleNamespace:
        if self._server.consumer is None:
            raise NotFoundError
        return SimpleNamespace(config=self._server.consumer)

    async def add_consumer(self, _stream: str, config: ConsumerConfig) -> None:
        if not self._server.has_stream:
            raise NotFoundError
        self._server.consumer = config
        self._server.consumer_updates += 1

    async def pull_subscribe_bind(self, **_options: Any) -> Connection:
        return self

    async def subscribe(self, subject: str, cb: Callable[[Any], Awaitable[None]]) -> Connection:
        self._server._subscribers[subject] = cb
        return self

    async def publish(
        self, _subject: str, payload: bytes, headers: dict[str, str] | None = None, **_options: Any
    ) -> None:
        if not self._server.takes_events:
            raise ServiceUnavailableError
        self._server.published.append(json.loads(payload))
        self._server.message_ids.append((headers or {}).get("Nats-Msg-Id"))

    async def fetch(self, batch: int, timeout: float) -> list[Message]:
        deadline = time.monotonic() + timeout
        while True:
            if self.is_closed:
                raise ConnectionClosedError
            if self._server.consumer is None:
                raise ServiceUnavailableError
            if self._server.jobs:
                return [self._server.jobs.pop(0)]
            if time.monotonic() > deadline:
                raise self._server.no_job
            await asyncio.sleep(0.005)

    async def flush(self, timeout: float) -> None:
        pass

    async def close(self) -> None:
        self.is_closed = True


@dataclass(frozen=True)
class Request:
    method: str
    path: str
    query: str
    body: Any
    headers: Headers


# For ``ControlPlane.plan``: the connection ends, and the request has no answer.
NO_ANSWER = (0, None)


class ControlPlane(ThreadingHTTPServer):
    """Answers as the control plane does for a run or a job that goes on, and keeps the requests."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ControlPlaneHandler)
        self.requests: list[Request] = []
        self._planned: dict[tuple[str, str], list[tuple[int, Any]]] = {}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def __enter__(self) -> ControlPlane:
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *_error: object) -> None:
        self.shutdown()
        self.server_close()

    def plan(self, method: str, path: str, *answers: tuple[int, Any]) -> None:
        """Give the next requests for ``path`` these answers, as status and body."""
        self._planned.setdefault((method, path), []).extend(answers)

    def answer(self, method: str, path: str) -> tuple[int, Any]:
        if planned := self._planned.get((method, path)):
            return planned.pop(0)
        if path.endswith("/lease"):
            run_id = path.split("/")[-2]
            return 200, {"run_id": run_id, "worker_id": "worker-1", "lease_token": "lease-1"}
        if path.endswith("/events"):
            return 200, {"events": []}
        return 200, {"status": "running"} if "/runs/" in path else {}

    def sent(self, method: str, path: str) -> list[Any]:
        """The bodies of the requests that were made with ``method`` for ``path``."""
        return [r.body for r in self.requests if (r.method, r.path) == (method, path)]


class _ControlPlaneHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        pass

    def _reply(self) -> None:
        path, _, query = self.path.partition("?")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "null")
        self.server.requests.append(Request(self.command, path, query, body, self.headers))
        status, answer = self.server.answer(self.command, path)
        if (status, answer) == NO_ANSWER:
            self.close_connection = True
            return
        content = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = do_PATCH = do_DELETE = _reply  # noqa: N815


_DOCKER = """\
#!/bin/sh
echo "$@" >> "{folder}/calls"
case "$*" in
  "run "*" -lc true") exit 0 ;;
  "run "*) : > "{folder}/running"
           echo "the command runs"
           while [ -e "{folder}/running" ]; do sleep 0.05; done
           exit 137 ;;
  "ps "*ultra.sandbox.run=*|"ps "*name=*) [ ! -e "{folder}/running" ] || echo container-1 ;;
  "rm "*) [ ! -e "{folder}/refuses" ] && rm -f "{folder}/running" ;;
esac
"""


class Docker:
    """A ``docker`` command whose one container runs until it is removed. Put ``path`` in PATH.

    Its client can be killed without it, as with the real one. The command ``true`` ends at once.
    """

    def __init__(self, folder: Path) -> None:
        self.path = folder
        command = folder / "docker"
        command.write_text(_DOCKER.format(folder=folder))
        command.chmod(0o755)

    def refuse_removal(self) -> None:
        (self.path / "refuses").touch()

    def calls(self, name: str) -> list[str]:
        """What was asked of ``docker <name>``."""
        log = self.path / "calls"
        lines = log.read_text().splitlines() if log.exists() else []
        return [line for line in lines if line.split()[0] == name]

    @property
    def running(self) -> bool:
        return (self.path / "running").exists()
