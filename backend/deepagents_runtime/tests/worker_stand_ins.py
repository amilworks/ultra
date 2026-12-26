"""Stand-ins for what the queue workers talk to: NATS, the control plane and Docker."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nats.js.errors import NotFoundError


class Message:
    """One delivery of a job. ``answers`` holds what the worker told the server about it."""

    def __init__(self, job: Any, *, attempt: int = 1) -> None:
        self.data = job if isinstance(job, bytes) else json.dumps(job).encode()
        self.metadata = SimpleNamespace(num_delivered=attempt)
        self.answers: list[str] = []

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
        pass


class NATS:
    """A server with one consumer that hands out ``jobs`` in turn."""

    is_connected = True

    def __init__(self, *jobs: Message) -> None:
        self.jobs = list(jobs)

    async def connect(self, _url: str) -> NATS:
        return self

    def jetstream(self) -> NATS:
        return self

    async def add_stream(self, **_config: Any) -> None:
        pass

    async def consumer_info(self, _stream: str, _durable: str) -> None:
        raise NotFoundError

    async def add_consumer(self, _stream: str, config: Any) -> None:
        pass

    async def pull_subscribe(self, *_args: Any, **_config: Any) -> NATS:
        return self

    async def subscribe(self, _subject: str, cb: Callable[[Any], Awaitable[None]]) -> NATS:
        return self

    async def publish(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def unsubscribe(self) -> None:
        pass

    async def flush(self, timeout: float) -> None:
        pass

    async def close(self) -> None:
        pass

    async def fetch(self, batch: int, timeout: float) -> list[Message]:
        if not self.jobs:
            await asyncio.sleep(timeout)
            raise asyncio.TimeoutError
        taken, self.jobs = self.jobs[:batch], self.jobs[batch:]
        return taken


class ControlPlane(ThreadingHTTPServer):
    """Answers as the control plane does for a run or a job that goes on, and keeps the requests."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ControlPlaneHandler)
        self.requests: list[tuple[str, str, dict[str, Any]]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def __enter__(self) -> ControlPlane:
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *_error: object) -> None:
        self.shutdown()
        self.server_close()

    def sent(self, method: str, path: str) -> list[dict[str, Any]]:
        """The bodies of the requests that were made with ``method`` for ``path``."""
        return [body for how, where, body in self.requests if (how, where) == (method, path)]


class _ControlPlaneHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        pass

    def _reply(self) -> None:
        path = self.path.partition("?")[0]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
        self.server.requests.append((self.command, path, body))
        answer: dict[str, Any] = {}
        if path.endswith("/lease"):
            run_id = path.split("/")[-2]
            answer = {"run_id": run_id, "worker_id": "worker-1", "lease_token": "lease-1"}
        elif path.endswith("/events"):
            answer = {"events": []}
        elif "/runs/" in path:
            answer = {"status": "running"}
        content = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = do_PATCH = do_DELETE = _reply  # noqa: N815


_DOCKER = """\
#!/bin/sh
echo "$@" >> "{folder}/calls"
case "$1" in
  run) : > "{folder}/running"
       while [ -e "{folder}/running" ]; do sleep 0.05; done
       exit 137 ;;
  ps) case "$*" in *ultra.sandbox.run=*) [ -e "{folder}/running" ] && echo container-1 ;; esac ;;
  rm) rm -f "{folder}/running" ;;
esac
"""


class Docker:
    """A ``docker`` command whose one container runs until it is removed. Put ``path`` in PATH."""

    def __init__(self, folder: Path) -> None:
        self.path = folder
        command = folder / "docker"
        command.write_text(_DOCKER.format(folder=folder))
        command.chmod(0o755)

    def calls(self, name: str) -> list[str]:
        """What was asked of ``docker <name>``."""
        log = self.path / "calls"
        lines = log.read_text().splitlines() if log.exists() else []
        return [line for line in lines if line.split()[0] == name]

    @property
    def running(self) -> bool:
        return (self.path / "running").exists()
