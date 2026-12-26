"""What the control plane learns about a worker that is alive."""

from __future__ import annotations

import asyncio

from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.worker.heartbeat import Heartbeat
from worker_stand_ins import ControlPlane

PATH = "/v2/workers/heartbeat"


def _heartbeat(control_base_url: str, *, interval: float = 30.0) -> Heartbeat:
    settings = RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="model",
        control_base_url=control_base_url,
        control_worker_token="token-1",
        worker_heartbeat_interval_seconds=interval,
    )
    return Heartbeat(
        settings, worker_id="worker-1", worker_kind="training", metadata=lambda: {"active_tasks": 1}
    )


def test_a_heartbeat_names_the_worker_and_its_job() -> None:
    with ControlPlane() as control:
        _heartbeat(control.url).send("busy", "job-1")

    [request] = control.requests
    assert (request.method, request.path) == ("POST", PATH)
    assert request.headers["X-Ultra-Worker-Token"] == "token-1"
    assert request.body.pop("hostname") and request.body.pop("version")
    assert request.body == {
        "worker_id": "worker-1",
        "worker_kind": "training",
        "status": "busy",
        "current_run_id": "job-1",
        "metadata": {"active_tasks": 1},
    }


def test_a_heartbeat_is_sent_once_and_may_fail() -> None:
    with ControlPlane() as control:
        control.plan("POST", PATH, (503, {"error": "the store is not ready"}))
        _heartbeat(control.url).send("busy", "job-1")

    assert len(control.requests) == 1


def test_a_worker_without_jobs_reports_in_its_interval() -> None:
    async def ask_twice(heartbeat: Heartbeat) -> None:
        await heartbeat.idle()
        await heartbeat.idle()

    with ControlPlane() as control:
        asyncio.run(ask_twice(_heartbeat(control.url)))
        assert [body["status"] for body in control.sent("POST", PATH)] == ["idle"]
        asyncio.run(ask_twice(_heartbeat(control.url, interval=0)))
        assert len(control.requests) == 1


def test_without_a_control_plane_there_is_nobody_to_tell(caplog) -> None:
    _heartbeat("").send("busy", "job-1")

    assert caplog.records == []
