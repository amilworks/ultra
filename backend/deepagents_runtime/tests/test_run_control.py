"""What the chat worker asks the control plane about a run, over a real connection."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any

import pytest
from ultra_deepagents.control_plane import Conflict, Unavailable
from ultra_deepagents.run_control import (
    ControlPlaneRunLease,
    acquire_control_plane_run_lease,
    fetch_control_plane_run_events_snapshot,
    fetch_control_plane_run_messages,
    fetch_control_plane_run_status,
    fetch_control_plane_user_profile,
    job_user_id,
    release_control_plane_run_lease,
    renew_control_plane_run_lease,
)
from ultra_deepagents.settings import RuntimeSettings
from worker_stand_ins import ControlPlane

RUN = "/v2/runs/run-1"


@pytest.fixture
def control() -> Iterator[ControlPlane]:
    with ControlPlane() as server:
        yield server


def _settings(control_base_url: str, **changes: Any) -> RuntimeSettings:
    return RuntimeSettings(
        **{
            "openai_base_url": "http://model.test/v1",
            "openai_model": "model",
            "control_base_url": control_base_url,
            "control_worker_token": "token-1",
            "worker_id": "worker-1",
            **changes,
        }
    )


def test_a_request_names_the_worker_and_the_user_of_the_job(control: ControlPlane) -> None:
    async def scenario() -> str | None:
        job_user_id.set("bisque:researcher")
        return await fetch_control_plane_run_status("run with space", _settings(control.url))

    assert asyncio.run(scenario()) == "running"

    [request] = control.requests
    assert (request.method, request.path) == ("GET", "/v2/runs/run%20with%20space")
    assert request.headers["X-Ultra-Worker-Token"] == "token-1"
    assert request.headers["X-Ultra-User-Id"] == "bisque:researcher"


@pytest.mark.parametrize(
    ("token", "answer", "expected"),
    [
        ("token-1", (404, {"error": "not found"}), "not_found"),
        # An unknown caller gets this for every run. As an answer it would drop the job.
        ("", (404, {"error": "not found"}), None),
        ("token-1", (500, {"error": "the store is not ready"}), None),
        ("token-1", (200, []), None),
    ],
)
def test_a_run_is_missing_only_when_the_control_plane_knows_who_asks(
    control: ControlPlane, token: str, answer: tuple[int, Any], expected: str | None
) -> None:
    control.plan("GET", RUN, answer)

    status = fetch_control_plane_run_status(
        "run-1", _settings(control.url, control_worker_token=token)
    )

    assert asyncio.run(status) == expected


def test_a_job_does_not_wait_long_for_a_slow_control_plane(control: ControlPlane) -> None:
    control.answer = lambda *_: time.sleep(1.0) or (200, {"status": "succeeded"})  # type: ignore[method-assign]
    settings = _settings(control.url, control_status_timeout_seconds=0.1)
    started = time.monotonic()

    assert asyncio.run(fetch_control_plane_run_status("run-1", settings)) is None
    assert time.monotonic() - started < 0.8


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ((200, {"profile": {"occupation": "ecologist", "about": ""}}), "ecologist"),
        ((200, {"profile": {"occupation": " ", "about": ""}}), None),
        ((200, {"profile": None}), None),
        ((503, {"error": "the store is not ready"}), None),
    ],
)
def test_a_run_goes_on_without_a_profile(
    control: ControlPlane, answer: tuple[int, Any], expected: str | None
) -> None:
    control.plan("GET", f"{RUN}/user-profile", answer)

    profile = asyncio.run(fetch_control_plane_user_profile("run-1", _settings(control.url)))

    assert (profile or {}).get("occupation") == expected


def test_the_messages_of_a_run_are_for_the_worker_that_has_it(control: ControlPlane) -> None:
    messages = [{"role": "user", "content": "A long story."}]
    control.plan("GET", f"{RUN}/job", (200, {"run_id": "run-1", "messages": messages}))
    lease = ControlPlaneRunLease("run-1", "worker-1", "lease-1")

    fetched = asyncio.run(fetch_control_plane_run_messages(lease, _settings(control.url)))

    assert fetched == messages
    [request] = control.requests
    assert request.headers["X-Ultra-Worker-Token"] == "token-1"
    assert request.headers["X-Ultra-Run-Id"] == "run-1"
    assert request.headers["X-Ultra-Worker-Id"] == "worker-1"
    assert request.headers["X-Ultra-Run-Lease-Token"] == "lease-1"


@pytest.mark.parametrize("job", [{}, {"messages": []}, {"messages": "a story"}, [], None])
def test_a_chat_without_messages_is_not_taken_for_an_answer(
    control: ControlPlane, job: Any
) -> None:
    control.plan("GET", f"{RUN}/job", (200, job))
    lease = ControlPlaneRunLease("run-1", "worker-1", "lease-1")

    with pytest.raises(ValueError):
        asyncio.run(fetch_control_plane_run_messages(lease, _settings(control.url)))


def _usage(sequence: int, usage_id: str, **tokens: Any) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "event_kind": "run.token_usage",
        "event_id": f"event-{sequence}",
        "payload": {"usage_event_id": usage_id, "model": "deepseek_v4", **tokens},
    }


def test_the_stored_events_are_read_once_for_the_last_number_and_the_tokens(
    control: ControlPlane,
) -> None:
    first_page = [
        _usage(1, "usage-1", input_tokens=100, output_tokens=20, total_tokens=120),
        _usage(2, "usage-1", input_tokens=100, output_tokens=20, total_tokens=120),
        *({"sequence": number, "source_sequence": number} for number in range(3, 501)),
    ]
    second_page = [
        # A worker's numbers can be ahead of the numbers in the store.
        {"sequence": 501, "source_sequence": 900},
        _usage(503, "usage-2", input_tokens=50, output_tokens=10),
        # The control plane's own events have no number from a worker.
        {"sequence": 1013, "event_kind": "run.requeued"},
    ]
    path = f"{RUN}/events"
    control.plan("GET", path, (200, {"events": first_page}), (200, {"events": second_page}))

    highest, usage = asyncio.run(
        fetch_control_plane_run_events_snapshot("run-1", _settings(control.url))
    )

    assert highest == 900
    assert usage == {
        "input_tokens": 150,
        "output_tokens": 30,
        "total_tokens": 180,
        "model": "deepseek_v4",
    }
    assert [request.query for request in control.requests] == [
        "limit=500&after_sequence=0",
        "limit=500&after_sequence=500",
    ]


def test_a_run_without_events_starts_with_the_first_number(control: ControlPlane) -> None:
    snapshot = fetch_control_plane_run_events_snapshot("run-1", _settings(control.url))

    assert asyncio.run(snapshot) == (0, None)


@pytest.mark.parametrize(
    "page",
    [
        "not-an-object",
        {},
        {"events": "not-a-list"},
        {"events": [{"sequence": 1}, "not-an-event"]},
        {"events": [{"sequence": 0, "source_sequence": 9}]},
        {"events": [{"sequence": 1, "source_sequence": "9"}]},
        {"events": [{"sequence": 1, "source_sequence": True}]},
    ],
)
def test_events_that_cannot_be_right_are_not_guessed_at(control: ControlPlane, page: Any) -> None:
    control.plan("GET", f"{RUN}/events", (200, page))

    with pytest.raises(ValueError):
        asyncio.run(fetch_control_plane_run_events_snapshot("run-1", _settings(control.url)))


def test_a_page_of_events_that_comes_again_does_not_go_on_forever(control: ControlPlane) -> None:
    page = {"events": [{"sequence": number} for number in range(1, 501)]}
    control.plan("GET", f"{RUN}/events", (200, page), (200, page))

    with pytest.raises(ValueError):
        asyncio.run(fetch_control_plane_run_events_snapshot("run-1", _settings(control.url)))


def test_events_that_the_control_plane_cannot_give_are_no_empty_list(control: ControlPlane) -> None:
    control.plan("GET", f"{RUN}/events", (503, {"error": "the store is not ready"}))

    with pytest.raises(Unavailable):
        asyncio.run(fetch_control_plane_run_events_snapshot("run-1", _settings(control.url)))


def test_a_lease_is_taken_renewed_and_released(control: ControlPlane) -> None:
    settings = _settings(control.url, control_run_lease_ttl_seconds=600.0)

    async def scenario() -> ControlPlaneRunLease:
        lease = await acquire_control_plane_run_lease("run-1", settings)
        assert lease is not None
        renew_control_plane_run_lease(lease, settings)
        await release_control_plane_run_lease(lease, settings)
        return lease

    assert asyncio.run(scenario()) == ControlPlaneRunLease("run-1", "worker-1", "lease-1")
    assert [(r.method, r.path, r.body) for r in control.requests] == [
        ("POST", f"{RUN}/lease", {"worker_id": "worker-1", "ttl_seconds": 600.0}),
        ("PATCH", f"{RUN}/lease", {"lease_token": "lease-1", "ttl_seconds": 600.0}),
        ("DELETE", f"{RUN}/lease", {"lease_token": "lease-1"}),
    ]


def test_a_lease_that_comes_slowly_is_not_lost(control: ControlPlane) -> None:
    answer = control.answer
    control.answer = lambda *request: time.sleep(0.4) or answer(*request)  # type: ignore[method-assign]
    settings = _settings(control.url, control_status_timeout_seconds=0.1)

    lease = asyncio.run(acquire_control_plane_run_lease("run-1", settings))

    assert lease == ControlPlaneRunLease("run-1", "worker-1", "lease-1")


def test_a_lease_of_another_worker_is_a_conflict(control: ControlPlane) -> None:
    held = (409, {"error": "conflict"})
    control.plan("POST", f"{RUN}/lease", held)
    control.plan("PATCH", f"{RUN}/lease", held)
    settings = _settings(control.url)

    with pytest.raises(Conflict):
        asyncio.run(acquire_control_plane_run_lease("run-1", settings))
    with pytest.raises(Conflict):
        renew_control_plane_run_lease(ControlPlaneRunLease("run-1", "worker-1", "old"), settings)


def test_without_a_control_plane_nothing_is_asked(caplog: pytest.LogCaptureFixture) -> None:
    settings = _settings("")
    lease = ControlPlaneRunLease("run-1", "worker-1", "lease-1")

    async def scenario() -> list[Any]:
        return [
            await fetch_control_plane_run_status("run-1", settings),
            await fetch_control_plane_user_profile("run-1", settings),
            await fetch_control_plane_run_events_snapshot("run-1", settings),
            await acquire_control_plane_run_lease("run-1", settings),
            await release_control_plane_run_lease(lease, settings),
        ]

    assert asyncio.run(scenario()) == [None, None, (0, None), None, None]
    renew_control_plane_run_lease(lease, settings)
    assert not caplog.records
