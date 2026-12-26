"""The one client for the control plane: what it sends, what it returns, and how it fails.

A real HTTP server on the loopback interface answers, so connections, timeouts, redirects and
cookies are the real ones.
"""

from __future__ import annotations

import io
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from ultra_deepagents import control_plane
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.control_plane import (
    Conflict,
    ControlPlane,
    ControlPlaneError,
    Identity,
    Refused,
    TimedOut,
    Unavailable,
    is_temporary,
    with_retries,
)
from ultra_deepagents.settings import RuntimeSettings

TOKEN = "worker-secret"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        pass

    def _reply(self) -> None:
        server: Any = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        headers = {name.lower(): value for name, value in self.headers.items()}
        server.requests.append((self.command, self.path, headers, body))
        time.sleep(server.delay)
        if self.path == server.held_path:
            server.release.wait(30)
        self.send_response(server.status)
        for name, value in {"Content-Length": str(len(server.body)), **server.headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(server.body)

    do_GET = do_POST = do_PATCH = do_DELETE = _reply  # noqa: N815


class _Server(ThreadingHTTPServer):
    """Gives every request the same prepared answer, and keeps the requests."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []
        self.connections = 0
        self.delay = 0.0
        self.held_path = ""  # requests for this path get no answer before `release` is set
        self.release = threading.Event()
        self.answer({})

    def answer(self, body: Any, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.headers = headers or {}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def get_request(self) -> Any:
        self.connections += 1
        return super().get_request()

    def handle_error(self, *_args: Any) -> None:
        pass  # a client that stopped waiting


@pytest.fixture
def server() -> Iterator[_Server]:
    with _Server() as running:
        threading.Thread(target=running.serve_forever, args=(0.02,), daemon=True).start()
        yield running
        running.shutdown()


def _context() -> AgentRunContext:
    return AgentRunContext(
        assistant_id="assistant",
        org_id="org-1",
        user_id="user-1",
        project_id="project",
        thread_id="thread",
        run_id="run-1",
        run_lease_worker_id="worker-1",
        run_lease_token="lease-1",
    )


def _control(server: _Server, **identity: str) -> ControlPlane:
    return ControlPlane(server.url, TOKEN, Identity(**identity))


def _unused_address() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _sent_identity(server: _Server) -> dict[str, str]:
    _, _, headers, _ = server.requests[-1]
    return {name: value for name, value in headers.items() if name.startswith("x-ultra-")}


def test_a_run_sends_its_owner_its_lease_and_the_worker_token(server: _Server) -> None:
    settings = RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="model",
        control_base_url=server.url + "/",
        control_worker_token=TOKEN,
    )

    ControlPlane.for_run(settings, _context()).request("GET", "/v2/runs/run-1")

    assert server.requests[-1][:2] == ("GET", "/v2/runs/run-1")
    assert _sent_identity(server) == {
        "x-ultra-worker-token": TOKEN,
        "x-ultra-user-id": "user-1",
        "x-ultra-org-id": "org-1",
        "x-ultra-run-id": "run-1",
        "x-ultra-worker-id": "worker-1",
        "x-ultra-run-lease-token": "lease-1",
    }


def test_only_the_parts_of_an_identity_that_are_set_are_sent(server: _Server) -> None:
    _control(server).request("GET", "/v2/x")
    assert _sent_identity(server) == {"x-ultra-worker-token": TOKEN}

    identity = Identity(user_id="user-1", org_id=" ", role="researcher")
    control = ControlPlane(server.url, " ", identity)
    control.request("GET", "/v2/x", headers={"X-Ultra-Training-Lease": "lease-2"})
    assert _sent_identity(server) == {
        "x-ultra-user-id": "user-1",
        "x-ultra-role": "researcher",
        "x-ultra-training-lease": "lease-2",
    }


def test_a_body_is_sent_as_json_and_the_answer_is_parsed(server: _Server) -> None:
    control = _control(server)
    server.answer({"lease": "é"})

    assert control.request("PATCH", "/v2/x?limit=5", {"note": "ü"}) == {"lease": "é"}
    method, path, headers, body = server.requests[-1]
    assert (method, path) == ("PATCH", "/v2/x?limit=5")
    assert headers["content-type"] == "application/json"
    assert json.loads(body) == {"note": "ü"}

    server.answer(b"")
    assert control.request("DELETE", "/v2/x") is None
    _, _, headers, body = server.requests[-1]
    assert body == b"" and "content-type" not in headers


def test_a_path_never_changes_the_host(server: _Server) -> None:
    for path in ("/v2/x", "v2/x", "//v2/x"):
        _control(server).request("GET", path)

    assert [path for _, path, _, _ in server.requests] == ["/v2/x"] * 3


def test_files_are_sent_as_a_multipart_form(server: _Server) -> None:
    _control(server).request(
        "POST", "/v2/uploads", files=[("files", ("a.txt", io.BytesIO(b"payload"), "text/plain"))]
    )

    _, _, headers, body = server.requests[-1]
    assert headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="files"; filename="a.txt"' in body
    assert b"Content-Type: text/plain" in body and b"payload" in body


@pytest.mark.parametrize(
    ("status", "body", "kind", "reason", "retryable"),
    [
        (400, {"error": "limit must be\n positive"}, Refused, "limit must be positive", False),
        (401, b"", Refused, "Unauthorized", False),
        (404, {"error": "run not found"}, Refused, "run not found", False),
        (409, {"error": "lease is held"}, Conflict, "lease is held", False),
        (429, {"error": "x" * 900}, Refused, "x" * 500, False),
        (500, {"error": "internal error"}, Refused, "internal error", False),
        (501, {"detail": "BisQue is not configured"}, Refused, "BisQue is not configured", False),
        (502, b"<html>gateway</html>", Unavailable, "Bad Gateway", True),
        (503, ["busy"], Unavailable, "Service Unavailable", True),
        (504, {"error": ""}, Unavailable, "Gateway Timeout", True),
    ],
)
def test_a_failure_has_a_type_and_the_reason_the_server_gave(
    server: _Server,
    status: int,
    body: Any,
    kind: type[ControlPlaneError],
    reason: str,
    retryable: bool,
) -> None:
    server.answer(body, status)

    with pytest.raises(ControlPlaneError) as raised:
        _control(server).request("GET", "/v2/x")

    error = raised.value
    assert type(error) is kind
    assert (error.status, error.reason, error.retryable) == (status, reason, retryable)
    assert str(error) == f"{reason} (HTTP {status})"


def test_a_failure_carries_the_rest_of_the_answer_and_the_wait_it_asks_for(server: _Server) -> None:
    server.answer({"error": "busy", "code": "note_search_timeout"}, 503, {"Retry-After": "7"})
    with pytest.raises(Unavailable) as raised:
        _control(server).request("GET", "/v2/x")
    assert raised.value.retry_after == 7.0
    assert raised.value.body["code"] == "note_search_timeout"
    assert "note_search_timeout" not in str(raised.value)

    server.answer({}, 503, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
    with pytest.raises(Unavailable) as raised:
        _control(server).request("GET", "/v2/x")
    assert raised.value.retry_after is None


def test_no_answer_in_time_is_told_from_no_connection(server: _Server) -> None:
    server.delay = 0.5
    with pytest.raises(TimedOut) as slow:
        _control(server).request("GET", "/v2/x", timeout=0.05)
    assert slow.value.status is None and slow.value.retryable

    with pytest.raises(Unavailable) as gone:
        ControlPlane(_unused_address(), TOKEN, Identity()).request("GET", "/v2/x")
    assert not isinstance(gone.value, TimedOut)
    assert gone.value.status is None and gone.value.retryable


def test_no_failure_names_the_address_or_the_token(server: _Server) -> None:
    control = _control(server, lease_token="lease-1")
    failures = []
    for status in (302, 403, 500, 503):
        server.answer({}, status)
        with pytest.raises(ControlPlaneError) as raised:
            control.request("GET", "/v2/x")
        failures.append(raised.value)
    server.delay = 0.5
    for unanswered in (control, ControlPlane(_unused_address(), TOKEN, Identity())):
        with pytest.raises(Unavailable) as raised:
            unanswered.request("GET", "/v2/x", timeout=0.05)
        failures.append(raised.value)

    for error in failures:
        # A log line with a traceback would also print an error of httpx behind this one.
        assert error.__cause__ is None
        assert error.__suppress_context__ or error.__context__ is None
        for private in ("127.0.0.1", "/v2/x", TOKEN, "lease-1"):
            assert private not in f"{error} {error!r}"
    assert "lease-1" not in repr(Identity(lease_token="lease-1"))


def test_a_success_that_cannot_be_read_is_not_an_answer(server: _Server) -> None:
    server.answer(b"<html>welcome</html>")

    with pytest.raises(Unavailable) as raised:
        _control(server).request("GET", "/v2/x")

    assert raised.value.status == 200


def test_a_redirect_is_not_followed(server: _Server) -> None:
    server.answer({}, 307, {"Location": f"{server.url}/elsewhere"})

    with pytest.raises(Refused):
        _control(server).request("POST", "/v2/x", {})

    assert [path for _, path, _, _ in server.requests] == ["/v2/x"]


def test_requests_share_connections_but_no_cookies(server: _Server) -> None:
    server.answer({}, 200, {"Set-Cookie": "session=user-1; Path=/"})

    for user in ("user-1", "user-2", "user-3"):
        _control(server, user_id=user).request("GET", "/v2/x")

    assert server.connections == 1
    assert all("cookie" not in headers for _, _, headers, _ in server.requests)
    assert [headers["x-ultra-user-id"] for _, _, headers, _ in server.requests] == [
        "user-1",
        "user-2",
        "user-3",
    ]


def test_a_request_never_waits_for_another_to_finish(server: _Server) -> None:
    control = _control(server)
    server.held_path = "/v2/slow"
    held_calls = 120

    with ThreadPoolExecutor(held_calls) as threads:
        held = [threads.submit(control.request, "GET", "/v2/slow") for _ in range(held_calls)]
        try:
            _wait_until(lambda: len(server.requests) == held_calls)
            assert control.request("PATCH", "/v2/lease", {}, timeout=5.0) == {}
        finally:
            server.release.set()
        assert all(call.result() == {} for call in held)

    assert server.connections == held_calls + 1


def test_threads_that_arrive_together_share_one_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(control_plane, "_client", None)
    together = threading.Barrier(8)

    def first_use(_: int) -> int:
        together.wait()
        return id(control_plane._http())

    with ThreadPoolExecutor(8) as threads:
        assert len(set(threads.map(first_use, range(8)))) == 1


def test_a_forked_child_does_not_use_its_parents_connections(server: _Server) -> None:
    _control(server).request("GET", "/v2/x")

    with control_plane._client_guard:  # another thread is about to send at this moment
        child = os.fork()
        if child == 0:
            is_new = control_plane._client is None and not control_plane._client_guard.locked()
            os._exit(0 if is_new else 1)

    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert control_plane._client is not None


def test_a_download_returns_the_bytes_and_their_type(server: _Server) -> None:
    server.answer(b"\x89PNG", headers={"Content-Type": "image/PNG; charset=binary"})
    control = _control(server)

    content = control.download("/v2/frame", max_bytes=4, headers={"Accept": "image/png"})

    assert content == (b"\x89PNG", "image/png")
    assert server.requests[-1][2]["accept"] == "image/png"
    assert server.requests[-1][2]["x-ultra-worker-token"] == TOKEN


def test_a_download_fails_like_any_other_request(server: _Server) -> None:
    control = _control(server)
    server.answer(b"12345")
    with pytest.raises(Refused, match="larger than 4 bytes"):
        control.download("/v2/frame", max_bytes=4)

    server.answer({"error": "upload not found"}, 404)
    with pytest.raises(Refused, match="upload not found"):
        control.download("/v2/frame", max_bytes=4)

    server.delay = 0.5
    with pytest.raises(TimedOut):
        control.download("/v2/frame", max_bytes=4, timeout=0.05)


def test_a_fault_of_the_server_is_temporary_and_a_refusal_is_not() -> None:
    temporary = [Unavailable(None, "no connection"), Refused(429, "slow down"), Refused(500, "x")]
    final = [Refused(400, "no such status"), Refused(404, "not found"), Conflict(409, "taken")]

    assert all(is_temporary(error) for error in temporary)
    assert not any(is_temporary(error) for error in final)


class _Calls:
    """Fails with each error in turn, and then succeeds."""

    def __init__(self, *errors: ControlPlaneError) -> None:
        self.errors = list(errors)
        self.count = 0

    def __call__(self) -> str:
        self.count += 1
        if self.errors:
            raise self.errors.pop(0)
        return "done"


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr(control_plane.time, "sleep", waited.append)
    return waited


def test_retries_wait_longer_each_time_and_as_long_as_the_server_asks(pauses: list[float]) -> None:
    call = _Calls(TimedOut(None, "slow"), Unavailable(503, "busy", retry_after=4.0))
    assert with_retries(call) == "done"
    assert (call.count, pauses) == (3, [0.5, 4.0])

    pauses.clear()
    call = _Calls(Unavailable(503, "busy", retry_after=3600.0))
    assert with_retries(call) == "done"
    assert pauses == [30.0]


def test_retries_end_with_the_last_failure(pauses: list[float]) -> None:
    call = _Calls(*(Unavailable(None, f"attempt {n}") for n in (1, 2, 3)))
    with pytest.raises(Unavailable, match="attempt 3"):
        with_retries(call, attempts=3, pause=1.0)
    assert pauses == [1.0, 2.0]


def test_only_a_failure_worth_another_try_is_retried(pauses: list[float]) -> None:
    call = _Calls(Conflict(409, "held"))
    with pytest.raises(Conflict):
        with_retries(call)
    assert (call.count, pauses) == (1, [])

    call = _Calls(Refused(500, "internal error"))
    assert with_retries(call, retry_if=lambda error: (error.status or 0) >= 500) == "done"
    assert call.count == 2
