"""The one client for the Go control plane.

``ControlPlane`` is synchronous and safe to share between threads. Code on an event loop calls it
with ``await asyncio.to_thread(control.request, ...)``; a lease renewal that must go on while the
loop is busy calls it from its own thread.

Every failure is a ``ControlPlaneError``. Nothing is sent twice unless the caller asks for it with
``with_retries``.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import IO, Any, TypeVar

import httpx

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings

_CONNECT_TIMEOUT_SECONDS = 10.0
_MAX_REASON_CHARS = 500
_LONGEST_PAUSE_SECONDS = 30.0

_T = TypeVar("_T")


class ControlPlaneError(Exception):
    """The control plane did not do what was asked.

    ``status`` is None when there was no answer. ``reason`` is the server's own explanation, and
    ``body`` the rest of its JSON answer. The error's text is made from the status and the reason
    only, so it holds no address, token or header.
    """

    retryable = False

    def __init__(
        self,
        status: int | None,
        reason: str,
        *,
        body: Mapping[str, Any] | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(reason if status is None else f"{reason} (HTTP {status})")
        self.status = status
        self.reason = reason
        self.body = dict(body or {})
        self.retry_after = retry_after


class Conflict(ControlPlaneError):  # noqa: N818 - named for what the server answered
    """409: another worker holds the lease, or the state has moved on."""


class Refused(ControlPlaneError):  # noqa: N818 - named for what the server answered
    """Any other answer that is not a success, such as 400, 403, 404, 429 or 500."""


class Unavailable(ControlPlaneError):  # noqa: N818 - named for what the server answered
    """No usable answer: no connection, a broken one, or 502, 503 or 504. Asking again may help."""

    retryable = True


class TimedOut(Unavailable):
    """No answer in time. The request may have been carried out all the same."""


@dataclass(frozen=True)
class Identity:
    """Whom a request is made for. Only the parts that are set are sent."""

    user_id: str = ""
    org_id: str = ""
    role: str = ""
    run_id: str = ""
    worker_id: str = ""
    lease_token: str = field(default="", repr=False)

    @classmethod
    def of_run(cls, context: AgentRunContext) -> Identity:
        """The run, its owner, and the lease this worker holds on it."""
        return cls(
            user_id=context.user_id,
            org_id=context.org_id,
            run_id=context.run_id,
            worker_id=context.run_lease_worker_id,
            lease_token=context.run_lease_token,
        )

    def headers(self) -> dict[str, str]:
        parts = {
            "X-Ultra-User-Id": self.user_id,
            "X-Ultra-Org-Id": self.org_id,
            "X-Ultra-Role": self.role,
            "X-Ultra-Run-Id": self.run_id,
            "X-Ultra-Worker-Id": self.worker_id,
            "X-Ultra-Run-Lease-Token": self.lease_token,
        }
        return {name: value.strip() for name, value in parts.items() if value.strip()}


class ControlPlane:
    """The control plane as one identity sees it. Cheap to make: every instance shares one pool."""

    def __init__(self, base_url: str, worker_token: str, identity: Identity) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = identity.headers()
        if worker_token.strip():
            self._headers["X-Ultra-Worker-Token"] = worker_token.strip()

    @classmethod
    def for_run(cls, settings: RuntimeSettings, context: AgentRunContext) -> ControlPlane:
        return cls(
            settings.control_base_url, settings.control_worker_token, Identity.of_run(context)
        )

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        files: list[tuple[str, tuple[str, IO[bytes], str]]] | None = None,
        timeout: float = 30.0,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """Send one request and return its JSON answer, or None when the answer is empty.

        ``path`` is sent as it is, so the caller quotes what may hold special characters. ``files``
        is sent as a multipart form, as ``(field, (name, open file, media type))``. ``timeout`` is in
        seconds and bounds each wait for the server, not the whole exchange.
        """
        with self._answer(method, path, timeout, headers, json=body, files=files) as answer:
            if not answer.read():
                return None
        try:
            return answer.json()
        except ValueError:
            raise Unavailable(
                answer.status_code, "The control plane's answer could not be read"
            ) from None

    def download(
        self,
        path: str,
        *,
        max_bytes: int,
        timeout: float = 30.0,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[bytes, str]:
        """Return a file and its media type. A file of more than ``max_bytes`` is refused."""
        content = bytearray()
        with self._answer("GET", path, timeout, headers) as answer:
            for chunk in answer.iter_bytes():
                content += chunk
                if len(content) > max_bytes:
                    raise Refused(answer.status_code, f"The file is larger than {max_bytes} bytes")
        media_type = answer.headers.get("Content-Type", "").partition(";")[0]
        return bytes(content), media_type.strip().lower()

    @contextmanager
    def _answer(
        self,
        method: str,
        path: str,
        timeout: float,
        headers: Mapping[str, str] | None,
        **content: Any,
    ) -> Iterator[httpx.Response]:
        """The open answer to one request, once it is known to be a success."""
        try:
            with _http().stream(
                method,
                f"{self._base_url}/{path.lstrip('/')}",
                headers={**self._headers, **(headers or {})},
                timeout=httpx.Timeout(timeout, connect=min(timeout, _CONNECT_TIMEOUT_SECONDS)),
                **content,
            ) as answer:
                if not answer.is_success:
                    answer.read()
                    raise _failure(answer)
                yield answer
        # The text of httpx's own errors can name the address, so none of it is passed on.
        except (httpx.ReadTimeout, httpx.WriteTimeout):
            raise TimedOut(None, "The control plane did not answer in time") from None
        except httpx.HTTPError as error:
            raise Unavailable(
                None, f"No answer from the control plane ({type(error).__name__})"
            ) from None


def is_temporary(error: ControlPlaneError) -> bool:
    """No answer, too many requests, or a fault of the server: the same request may succeed later.

    Wider than ``retryable``, for a worker that must not lose a job because a database restarts.
    """
    return error.retryable or error.status == 429 or (error.status or 0) >= 500


def with_retries(
    call: Callable[[], _T],
    *,
    attempts: int = 3,
    pause: float = 0.5,
    retry_if: Callable[[ControlPlaneError], bool] = lambda error: error.retryable,
) -> _T:
    """Return ``call()``, trying again after a failure that ``retry_if`` accepts.

    Only for a request that may safely arrive twice. The wait grows with every attempt, and is
    longer when the control plane asks for more time.
    """
    for attempt in range(1, attempts):
        try:
            return call()
        except ControlPlaneError as error:
            if not retry_if(error):
                raise
            wait = max(pause * attempt, error.retry_after or 0.0)
        time.sleep(min(wait, _LONGEST_PAUSE_SECONDS))
    return call()


_client: httpx.Client | None = None
_client_guard = threading.Lock()


def _http() -> httpx.Client:
    """The connections that all requests of this process share.

    Their number has no limit: a lease renewal must never wait for a slow tool call to finish. No
    cookie is kept, because the next request may be for another user.
    """
    global _client
    with _client_guard:
        if _client is None:
            _client = httpx.Client(
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
                cookies=CookieJar(DefaultCookiePolicy(allowed_domains=())),
            )
        return _client


def _forget_connections() -> None:
    """A forked child must not talk on its parent's connections, or wait for its parent's lock."""
    global _client, _client_guard
    _client, _client_guard = None, threading.Lock()


os.register_at_fork(after_in_child=_forget_connections)


def _failure(answer: httpx.Response) -> ControlPlaneError:
    try:
        body = answer.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    said = " ".join(str(body.get("error") or body.get("detail") or "").split())
    reason = said[:_MAX_REASON_CHARS] or answer.reason_phrase or "No reason was given"
    kinds = {409: Conflict, 502: Unavailable, 503: Unavailable, 504: Unavailable}
    # The date form of Retry-After is not used by the control plane.
    retry_after = answer.headers.get("Retry-After", "")
    return kinds.get(answer.status_code, Refused)(
        answer.status_code,
        reason,
        body=body,
        retry_after=float(retry_after) if retry_after.isdecimal() else None,
    )
