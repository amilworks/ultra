"""What the chat worker asks the control plane about a run: status, owner, messages, events, lease.

Most requests have the short ``control_status_timeout_seconds``, because the job goes on without the
answer, or the question is asked again soon.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import quote

from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError, Identity
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.worker.lease import ACQUIRE_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

CONTROL_PLANE_RUN_NOT_FOUND_STATUS = "not_found"
_EVENTS_PER_PAGE = 500
_MESSAGES_TIMEOUT_SECONDS = 30.0

# Whose job is in hand. Without a worker token the control plane shows a run only to its user.
# Tasks and threads that a job starts inherit the value.
job_user_id: contextvars.ContextVar[str] = contextvars.ContextVar("ultra_job_user_id", default="")


@dataclass(frozen=True)
class ControlPlaneRunLease:
    run_id: str
    worker_id: str
    lease_token: str


async def fetch_control_plane_run_status(run_id: str, settings: RuntimeSettings) -> str | None:
    """The status of the run, ``not_found`` when there is no such run, or None when unknown."""
    if not settings.control_base_url:
        return None
    try:
        run = await asyncio.to_thread(_request, settings, "GET", run_id)
    except ControlPlaneError as error:
        # An unknown caller gets a 404 for every run. Only to a known one it says that the run does
        # not exist, and that its job can be given up.
        if error.status == 404 and _has_identity(settings):
            return CONTROL_PLANE_RUN_NOT_FOUND_STATUS
        logger.warning(
            "The status of a run is unknown. Its job goes on.",
            extra={"run_id": run_id, "error": str(error)},
        )
        return None
    status = run.get("status") if isinstance(run, dict) else None
    return str(status or "").strip().lower() or None


async def fetch_control_plane_user_profile(
    run_id: str, settings: RuntimeSettings
) -> dict[str, Any] | None:
    """What the owner of the run says about themselves. None when it is empty or unknown."""
    if not settings.control_base_url or not _has_identity(settings):
        return None
    try:
        answer = await asyncio.to_thread(_request, settings, "GET", run_id, "/user-profile")
    except ControlPlaneError as error:
        logger.warning(
            "The profile of a run's owner is unknown. Its job goes on without it.",
            extra={"run_id": run_id, "error": str(error)},
        )
        return None
    profile = answer.get("profile") if isinstance(answer, dict) else None
    if isinstance(profile, dict) and any(str(value or "").strip() for value in profile.values()):
        return profile
    return None


async def fetch_control_plane_run_messages(
    lease: ControlPlaneRunLease, settings: RuntimeSettings
) -> list[dict[str, Any]]:
    """The chat of a run whose job came without it. Only the worker that has the run gets it.

    No messages are a ``ValueError``: the agent would take the goal for all that was said.
    """
    job = await asyncio.to_thread(
        _request,
        settings,
        "GET",
        lease.run_id,
        "/job",
        timeout=_MESSAGES_TIMEOUT_SECONDS,
        lease=lease,
    )
    messages = RunJobEnvelope.from_dict(job).messages if isinstance(job, dict) else []
    if not messages:
        raise ValueError("the control plane has no messages for this run")
    return messages


async def fetch_control_plane_run_events_snapshot(
    run_id: str, settings: RuntimeSettings
) -> tuple[int, dict[str, Any] | None]:
    """The highest number that a worker gave an event of this run, and the tokens used so far.

    Both come from one pass, because a long run has very many events. The number is 0 only when no
    worker has reported an event yet. An answer that cannot be right is a ``ValueError``: with a
    guess, new events would take the numbers of stored ones.
    """
    if not settings.control_base_url:
        return 0, None
    return await asyncio.to_thread(_read_events_snapshot, run_id, settings)


def _read_events_snapshot(
    run_id: str, settings: RuntimeSettings
) -> tuple[int, dict[str, Any] | None]:
    highest = 0
    # By their id, because the same usage can be reported twice.
    usage: dict[str, dict[str, Any]] = {}
    for event in _stored_events(run_id, settings):
        # The control plane's own events have no number from a worker.
        highest = max(highest, event.get("source_sequence") or 0)
        payload = event.get("payload")
        if event.get("event_kind") == "run.token_usage" and isinstance(payload, dict):
            usage_id = str(payload.get("usage_event_id") or event.get("event_id") or "").strip()
            if usage_id:
                usage.setdefault(usage_id, payload)
    return highest, _total_usage(usage.values()) if _has_identity(settings) else None


def _stored_events(run_id: str, settings: RuntimeSettings) -> Iterator[dict[str, Any]]:
    after = 0
    while True:
        query = f"limit={_EVENTS_PER_PAGE}&after_sequence={after}"
        page = _request(settings, "GET", run_id, f"/events?{query}")
        events = page.get("events") if isinstance(page, dict) else None
        if not isinstance(events, list) or not all(map(_is_event, events)):
            raise ValueError("the stored events of a run cannot be read")
        yield from events
        if not events:
            return
        last = max(event["sequence"] for event in events)
        if last <= after:
            raise ValueError("the stored events of a run do not go on after the last page")
        if len(events) < _EVENTS_PER_PAGE:
            return
        after = last


def _is_event(event: Any) -> bool:
    return (
        isinstance(event, dict)
        and _is_event_number(event.get("sequence"))
        and (event.get("source_sequence") is None or _is_event_number(event["source_sequence"]))
    )


def _is_event_number(value: Any) -> bool:
    return type(value) is int and value > 0


def _total_usage(reports: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    total: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    model = ""
    for report in reports:
        read = _tokens(report.get("input_tokens"))
        written = _tokens(report.get("output_tokens"))
        total["input_tokens"] += read
        total["output_tokens"] += written
        total["total_tokens"] += _tokens(report.get("total_tokens")) or read + written
        model = model or str(report.get("model") or "").strip()
    if not any(total.values()):
        return None
    return {**total, "model": model} if model else total


def _tokens(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


async def acquire_control_plane_run_lease(
    run_id: str, settings: RuntimeSettings
) -> ControlPlaneRunLease | None:
    """Raises ``Conflict`` while another worker has the run. None without a control plane."""
    if not settings.control_base_url:
        return None
    lease = await asyncio.to_thread(
        _request,
        settings,
        "POST",
        run_id,
        "/lease",
        {
            "worker_id": settings.worker_id,
            "ttl_seconds": settings.control_run_lease_ttl_seconds,
        },
        ACQUIRE_TIMEOUT_SECONDS,
    )
    fields = lease if isinstance(lease, dict) else {}
    return ControlPlaneRunLease(
        fields.get("run_id", ""), fields.get("worker_id", ""), fields.get("lease_token", "")
    )


def renew_control_plane_run_lease(lease: ControlPlaneRunLease, settings: RuntimeSettings) -> None:
    """Raises ``Conflict`` when the run is over, or another worker has it. Called from a thread."""
    if settings.control_base_url:
        _request(
            settings,
            "PATCH",
            lease.run_id,
            "/lease",
            {
                "lease_token": lease.lease_token,
                "ttl_seconds": settings.control_run_lease_ttl_seconds,
            },
        )


async def release_control_plane_run_lease(
    lease: ControlPlaneRunLease, settings: RuntimeSettings
) -> None:
    if settings.control_base_url:
        await asyncio.to_thread(
            _request,
            settings,
            "DELETE",
            lease.run_id,
            "/lease",
            {"lease_token": lease.lease_token},
        )


def _has_identity(settings: RuntimeSettings) -> bool:
    return bool(settings.control_worker_token.strip() or job_user_id.get())


def _request(
    settings: RuntimeSettings,
    method: str,
    run_id: str,
    rest: str = "",
    body: Any = None,
    timeout: float | None = None,
    lease: ControlPlaneRunLease | None = None,
) -> Any:
    identity = Identity(user_id=job_user_id.get())
    if lease is not None:
        identity = replace(
            identity,
            run_id=lease.run_id,
            worker_id=lease.worker_id,
            lease_token=lease.lease_token,
        )
    control = ControlPlane(settings.control_base_url, settings.control_worker_token, identity)
    return control.request(
        method,
        f"/v2/runs/{quote(run_id, safe='')}{rest}",
        body,
        timeout=timeout or settings.control_status_timeout_seconds,
    )
