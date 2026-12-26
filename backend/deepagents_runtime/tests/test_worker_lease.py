"""The thread that keeps the lease on a job."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from collections.abc import Callable

import pytest
from ultra_deepagents.control_plane import Conflict, Unavailable
from ultra_deepagents.worker.lease import LeaseKeepalive, renewal_interval
from worker_stand_ins import until


def _keep(renew: Callable[[], None], **options: object) -> LeaseKeepalive:
    return LeaseKeepalive("job-1", renew, **{"every": 0.01, "on_lost": lambda: None, **options})


def test_a_lease_is_renewed_while_the_event_loop_is_busy() -> None:
    renewals: list[None] = []

    async def scenario() -> int:
        keepalive = _keep(lambda: renewals.append(None))
        time.sleep(0.2)
        renewed_meanwhile = len(renewals)
        await keepalive.stop()
        return renewed_meanwhile

    assert asyncio.run(scenario()) >= 2


def test_the_renewals_know_whose_job_it_is() -> None:
    owner: contextvars.ContextVar[str] = contextvars.ContextVar("owner", default="")
    seen: list[str] = []

    async def scenario() -> None:
        owner.set("user-1")
        keepalive = _keep(lambda: seen.append(owner.get()))
        await until(lambda: bool(seen))
        await keepalive.stop()

    asyncio.run(scenario())
    assert set(seen) == {"user-1"}


def test_a_conflict_ends_the_renewals_and_is_reported_once() -> None:
    calls: list[str] = []

    def renew() -> None:
        calls.append("renew")
        raise Conflict(409, "already exists")

    async def scenario() -> LeaseKeepalive:
        keepalive = _keep(
            renew,
            on_lost=lambda: calls.append("lost"),
            each_time=lambda: calls.append("heartbeat"),
        )
        await until(lambda: "lost" in calls)
        await asyncio.sleep(0.05)
        await keepalive.stop()
        return keepalive

    assert asyncio.run(scenario()).lost
    assert calls == ["renew", "lost"]


@pytest.mark.parametrize("failure", [Unavailable(None, "no connection"), KeyError("lease_token")])
def test_any_other_failure_does_not_lose_the_lease(failure: Exception) -> None:
    calls: list[str] = []

    def renew() -> None:
        calls.append("renew")
        raise failure

    async def scenario() -> LeaseKeepalive:
        keepalive = _keep(
            renew,
            on_lost=lambda: calls.append("lost"),
            each_time=lambda: calls.append("heartbeat"),
        )
        await until(lambda: len(calls) >= 6)
        await keepalive.stop()
        return keepalive

    assert not asyncio.run(scenario()).lost
    assert calls[:6] == ["renew", "heartbeat"] * 3


def test_no_renewal_follows_after_the_stop() -> None:
    started, finish = threading.Event(), threading.Event()
    finished: list[None] = []

    def renew() -> None:
        started.set()
        finish.wait(5)
        finished.append(None)

    async def scenario() -> None:
        keepalive = _keep(renew)
        await asyncio.to_thread(started.wait, 5)
        stopping = asyncio.create_task(keepalive.stop())
        await asyncio.sleep(0.05)
        assert not stopping.done()  # a renewal is under way
        finish.set()
        await stopping
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert len(finished) == 1


def test_renewals_come_several_times_before_a_lease_runs_out() -> None:
    assert renewal_interval(600) == 60
    assert renewal_interval(40) == 10
    assert renewal_interval(600, longest=5) == 5
    assert renewal_interval(0) == 0.1
