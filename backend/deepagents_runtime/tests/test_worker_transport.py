"""What the chat worker makes of a job: its answers to NATS, its events, its lease, its checkpoint."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import nats
import nats.errors
import pytest
import ultra_deepagents.nats_worker as nats_worker_module
from fake_agent import Checkpointer, Published
from nats.js.api import AckPolicy
from ultra_deepagents.nats_worker import (
    NATSDeepAgentsWorker,
    build_job_consumer_config,
    job_ack_extension_interval,
    try_acquire_run_lock,
)
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run_control import ControlPlaneRunLease
from ultra_deepagents.run_events import EventPublishError
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from worker_stand_ins import NATS, NO_ANSWER, ControlPlane, Message, until

JOB = {"run_id": "run-1", "thread_id": "thread-1", "user_id": "user-1", "goal": "Count the cells."}
STARTED = {
    "event_id": "evt-run-1-started",
    "sequence": 5,
    "run_id": "run-1",
    "thread_id": "thread-1",
    "event_kind": "run.started",
    "payload": {},
}

# What the control plane is asked about the run of that job, and two of its answers.
RUN = "/v2/runs/run-1"
EVENTS = f"{RUN}/events"
LEASE = f"{RUN}/lease"
UP_TO_EVENT_42 = (200, {"events": [{"sequence": 1, "source_sequence": 42}]})
LEASE_MOVED = (409, {"error": "lease moved to another worker"})

# How often a worker renews its lease, extends the deadline of its job and sends a heartbeat of the
# run: here so often that no test has to wait for it.
OFTEN = {"worker_ack_progress_interval_seconds": 0.01}


@pytest.fixture
def control() -> Iterator[ControlPlane]:
    with ControlPlane() as server:
        yield server


async def _answers(*_args: Any, **_kwargs: Any) -> str:
    """An agent that is done at once."""
    return "There are 12 cells."


async def _must_not_start(*_args: Any, **_kwargs: Any) -> str:
    """The agent of a job that must not be done."""
    pytest.fail("the worker has started the agent")


def _settings(control: ControlPlane | None = None, **values: Any) -> RuntimeSettings:
    """Those of a worker with this control plane, or with none."""
    return RuntimeSettings(
        control_base_url=control.url if control else "", worker_id="worker-1", **values
    )


def _worker(
    run_job: Callable[..., Awaitable[str]],
    control: ControlPlane | None = None,
    *,
    checkpointer: Checkpointer | None = None,
    **settings: Any,
) -> NATSDeepAgentsWorker:
    worker = NATSDeepAgentsWorker(_settings(control, **settings), run_job_func=run_job)
    worker._checkpointer = checkpointer
    return worker


async def _deliver(worker: NATSDeepAgentsWorker, message: Message, server: NATS) -> None:
    """Let the worker deal with one delivery, as its loop does."""
    worker.loop.js = await server.connect("")
    await worker.loop._work(message)


async def _end_of(delivery: asyncio.Task[None]) -> None:
    """Wait for it, but never cancel it: to the worker, that is somebody who ends the run."""
    await until(delivery.done)
    await delivery


def _do_job(
    worker: NATSDeepAgentsWorker, message: Message | None = None, server: NATS | None = None
) -> tuple[Message, Published]:
    """Deliver a job to the worker. Returns the delivery, and the events that the worker sent."""
    message, server = message or Message(JOB), server or NATS()

    async def scenario() -> None:
        await _end_of(asyncio.create_task(_deliver(worker, message, server)))

    asyncio.run(scenario())
    return message, Published(server.published)


def _status(status: str) -> tuple[int, Any]:
    """How the control plane tells that a run has this status."""
    return (404, {"error": "not found"}) if status == "not_found" else (200, {"status": status})


def _lease_requests(control: ControlPlane) -> list[tuple[str, str | None]]:
    """What the worker did with its lease, as method and token."""
    return [(r.method, r.body.get("lease_token")) for r in control.requests if r.path == LEASE]


def _skipped(control_status: str, stage: str) -> dict[str, Any]:
    """The event of a worker that does not do a job, because its run is over."""
    return {
        "event_id": "evt_run-1_worker_skipped",
        "sequence": 1,
        "run_id": "run-1",
        "thread_id": "thread-1",
        "event_kind": "run.worker_skipped",
        "event_type": "run",
        "node_name": "worker",
        "agent_role": "worker",
        "level": "warning",
        "message": "Worker skipped job because the control plane run is not runnable.",
        "payload": {
            "ack_action": "ack",
            "control_status": control_status,
            "reason": "control_plane_not_runnable",
            "stage": stage,
            "worker_id": "worker-1",
        },
    }


def _is_locked(settings: RuntimeSettings) -> bool:
    """Whether a worker has the run in hand."""
    lock = try_acquire_run_lock(settings, "run-1")
    if lock is not None:
        lock.release()
    return lock is None


def test_run_job_envelope_preserves_control_plane_context(tmp_path: Path):
    job = RunJobEnvelope.from_dict(
        {
            "run_id": "run-1",
            "thread_id": "thread-1",
            "user_id": "researcher-1",
            "goal": "Train a model.",
            "messages": [{"role": "user", "content": "Train a model."}],
            "file_ids": ["file-1"],
            "resource_uris": ["resource://file-1"],
            "dataset_uris": ["dataset://cells"],
            "selected_tool_names": ["python"],
            "knowledge_context": {"active_paper": "arxiv:2509.26626"},
            "workflow_hint": {"kind": "training"},
            "selection_context": {"source": "chat"},
            "reasoning_mode": "deep",
            "budgets": {"max_runtime_seconds": 0},
            "benchmark": {"suite": "autonomy"},
            "metadata": {
                "principal": {"org_id": "allen", "role": "researcher"},
                "runtime_facts": {
                    "current_datetime_utc": "2026-06-25T00:42:05Z",
                    "current_date_utc": "Thursday, June 25, 2026",
                    "user_timezone": "America/Los_Angeles",
                    "product_name": "Ultra",
                    "public_url": "https://ultra.example.edu",
                },
            },
        }
    )

    context = job.to_context(
        artifact_root=str(tmp_path / "artifacts"),
        workspace_root=str(tmp_path / "workspace"),
        run_lease_worker_id="worker-secret-id",
        run_lease_token="lease-secret-token",
    )

    assert context.run_id == "run-1"
    assert context.thread_id == "thread-1"
    assert context.user_id == "researcher-1"
    assert context.org_id == "allen"
    assert context.goal == "Train a model."
    assert context.selected_file_ids == ("file-1",)
    assert context.selected_resource_uris == ("resource://file-1",)
    assert context.selected_dataset_uris == ("dataset://cells",)
    assert context.allowed_tool_packs == ("python",)
    assert context.knowledge_context == {"active_paper": "arxiv:2509.26626"}
    assert context.workflow_hint == {"kind": "training"}
    assert context.selection_context == {"source": "chat"}
    assert context.reasoning_mode == "deep"
    assert context.budget == {"max_runtime_seconds": 0}
    assert context.benchmark == {"suite": "autonomy"}
    assert context.runtime_facts == {
        "current_datetime_utc": "2026-06-25T00:42:05Z",
        "current_date_utc": "Thursday, June 25, 2026",
        "user_timezone": "America/Los_Angeles",
        "product_name": "Ultra",
        "public_url": "https://ultra.example.edu",
    }
    assert context.auth_claims["role"] == "researcher"
    assert context.run_lease_worker_id == "worker-secret-id"
    assert context.run_lease_token == "lease-secret-token"
    assert "worker-secret-id" not in repr(context)
    assert "lease-secret-token" not in repr(context)


def test_run_job_envelope_uses_only_typed_remote_mutation_scope(tmp_path: Path):
    job = RunJobEnvelope.from_dict(
        {
            "run_id": "run-mutation",
            "thread_id": "thread-mutation",
            "user_id": "researcher-1",
            "goal": "Upload the selected result and create a BisQue dataset.",
            "remote_mutation_intents": [
                "bisque.create_dataset",
                "bisque.upload",
                "bisque.upload",
            ],
            "metadata": {
                "principal": {"org_id": "allen", "role": "researcher"},
                "remote_mutation_intents": ["attacker.arbitrary_write"],
            },
        }
    )

    assert job.remote_mutation_intents == (
        "bisque.upload",
        "bisque.create_dataset",
    )
    context = job.to_context(
        artifact_root=str(tmp_path / "artifacts"),
        workspace_root=str(tmp_path / "workspace"),
    )
    assert context.remote_mutation_intents == (
        "bisque.upload",
        "bisque.create_dataset",
    )
    assert "remote_mutation_intents" not in context.run_metadata


@pytest.mark.parametrize(
    "raw_scope",
    ["bisque.upload", ["bisque.upload", "unknown.write"], ["bisque.upload", 1]],
)
def test_run_job_envelope_fails_closed_for_malformed_remote_mutation_scope(raw_scope):
    job = RunJobEnvelope.from_dict(
        {
            "run_id": "run-malformed",
            "thread_id": "thread-malformed",
            "user_id": "researcher-1",
            "goal": "Upload the selected result to BisQue.",
            "remote_mutation_intents": raw_scope,
        }
    )

    assert job.remote_mutation_intents == ()


def test_run_job_envelope_ignores_fields_it_does_not_know():
    payload = {
        "run_id": "run-1",
        "thread_id": "thread-1",
        "user_id": "researcher-1",
        "goal": "Train a model.",
    }

    # Jobs queued by an older control plane can still carry a retired field.
    older = {**payload, "evaluation_profile": "materials_cleanroom_v1"}

    assert RunJobEnvelope.from_dict(older) == RunJobEnvelope.from_dict(payload)


def test_job_consumer_config_uses_long_running_ack_settings():
    settings = RuntimeSettings(
        nats_worker_durable="worker-a",
        nats_jobs_subject="ultra.test.jobs",
        worker_ack_wait_seconds=300.0,
        worker_ack_progress_interval_seconds=60.0,
        worker_max_deliver=7,
        worker_max_concurrency=3,
    )

    config = build_job_consumer_config(settings)

    assert config.durable_name == "worker-a"
    assert config.filter_subject == "ultra.test.jobs"
    assert config.ack_policy == AckPolicy.EXPLICIT
    assert config.ack_wait == 300.0
    assert config.max_deliver == 7
    assert config.max_ack_pending == 3
    assert job_ack_extension_interval(settings) == 60.0


def test_job_ack_extension_interval_stays_below_ack_wait_for_long_running_leases():
    settings = RuntimeSettings(
        worker_ack_wait_seconds=300.0, worker_ack_progress_interval_seconds=600.0
    )

    assert job_ack_extension_interval(settings) == 150.0


def test_worker_acks_failed_job_without_crashing_loop():
    async def run_job(*_args, **_kwargs):
        raise RuntimeError("agent failed")

    message, events = _do_job(_worker(run_job))

    assert message.answers == ["ack"]
    assert events == [
        {
            "event_id": "evt_run-1_worker_failed",
            "sequence": 1,
            "run_id": "run-1",
            "thread_id": "thread-1",
            "event_kind": "run.failed",
            "event_type": "run",
            "node_name": "coordinator",
            "agent_role": "coordinator",
            "level": "error",
            "message": "Run failed.",
            "payload": {
                "error": "agent failed",
                "error_type": "RuntimeError",
                "stage": "worker",
            },
        }
    ]


def test_worker_redacts_notes_failure_fallback_and_logs(caplog):
    sentinel = "NOTE_SENTINEL_IN_WORKER_EXCEPTION"
    note_access = {"mode": "selected", "notes": [{"note_id": "note-private", "revision": 1}]}

    async def run_job(*_args, **_kwargs):
        raise RuntimeError(sentinel)

    with caplog.at_level("ERROR"):
        message, events = _do_job(
            _worker(run_job), Message({**JOB, "selection_context": {"note_access": note_access}})
        )

    assert message.answers == ["ack"]
    assert events[-1]["payload"] == {
        "error": "Notes-enabled run failed.",
        "error_type": "RuntimeError",
        "stage": "worker",
        "redacted": True,
    }
    assert sentinel not in json.dumps(events)
    assert sentinel not in caplog.text


def test_worker_does_not_publish_fallback_failure_after_terminal_event_then_cleanup_error():
    async def run_job(*_args, publish_event, **_kwargs):
        await publish_event(
            {
                "event_id": "evt-run-1-completed",
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.completed",
                "payload": {"response_text": "done"},
            }
        )
        raise RuntimeError("cleanup failed after terminal event")

    message, events = _do_job(_worker(run_job))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.completed"]
    assert events[0]["event_id"] == "evt-run-1-completed"


def test_worker_publishes_fallback_failure_after_nonterminal_event_then_error():
    async def run_job(*_args, publish_event, **_kwargs):
        await publish_event(STARTED)
        raise RuntimeError("agent failed after start")

    message, events = _do_job(_worker(run_job))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.started", "run.failed"]
    assert [event["sequence"] for event in events] == [5, 6]
    assert events[-1]["event_id"] == "evt_run-1_worker_failed"
    assert events[-1]["payload"]["error"] == "agent failed after start"


def test_worker_publishes_completion_if_runner_returns_without_terminal_event():
    async def run_job(*_args, publish_event, **_kwargs):
        await publish_event(STARTED)
        return "runner returned a final answer"

    message, events = _do_job(_worker(run_job))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.started", "run.completed"]
    assert [event["sequence"] for event in events] == [5, 6]
    assert events[-1]["event_id"] == "evt_run-1_worker_completed"
    assert events[-1]["payload"]["response_text"] == "runner returned a final answer"


def test_worker_seeds_sequence_floor_without_checkpointer(control: ControlPlane):
    control.plan("GET", EVENTS, UP_TO_EVENT_42)

    message, events = _do_job(_worker(_answers, control))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.completed"]
    assert events[-1]["sequence"] == 43


@pytest.mark.parametrize(
    "answer",
    [
        NO_ANSWER,
        (404, {"error": "not found"}),
        (429, {"error": "too many requests"}),
        (500, {"error": "the store is not ready"}),
    ],
)
def test_worker_waits_without_compute_when_resume_snapshot_is_temporarily_unavailable(
    monkeypatch, control: ControlPlane, answer: tuple[int, Any]
):
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _attempt: 0.005)
    control.plan("GET", EVENTS, *[answer] * 6, UP_TO_EVENT_42)
    asked_before: list[int] = []

    async def run_job(*_args, **_kwargs):
        asked_before.append(len(control.sent("GET", EVENTS)))
        return "safe resumed compute"

    message, events = _do_job(_worker(run_job, control, **OFTEN))

    assert asked_before == [7]
    assert message.answers == ["ack"]
    assert message.extended > 0
    assert events.kinds == ["run.completed"]
    assert events[0]["sequence"] == 43


@pytest.mark.parametrize("answer", [(401, {"error": "unauthorized"}), (200, {"events": None})])
def test_worker_redelivers_nonretryable_snapshot_authority_failure(
    control: ControlPlane, answer: tuple[int, Any]
):
    control.plan("GET", EVENTS, answer)

    message, events = _do_job(_worker(_must_not_start, control))

    assert len(control.sent("GET", EVENTS)) == 1
    assert message.answers == ["nak 60.0"]
    assert events == []


def test_worker_redelivers_after_transient_snapshot_authority_budget_expires(
    monkeypatch, control: ControlPlane
):
    monkeypatch.setattr(nats_worker_module, "_AUTHORITY_WAIT_SECONDS", 0)
    control.plan("GET", EVENTS, (500, {"error": "the store is not ready"}))

    message, events = _do_job(_worker(_must_not_start, control))

    assert message.answers == ["nak 60.0"]
    assert events == []


@pytest.mark.parametrize(
    ("mode", "ending"),
    [
        ("success", "run.completed"),
        ("failure", "run.failed"),
        ("canceled", "run.canceled"),
    ],
)
def test_worker_clears_checkpoint_runtime_state_after_terminal_job(mode: str, ending: str):
    checkpointer = Checkpointer()
    given: list[Any] = []

    async def run_job(*_args, **kwargs):
        given.append(kwargs["checkpointer"])
        if mode == "failure":
            raise RuntimeError("agent failed")
        return "ok"

    worker = _worker(run_job, checkpointer=checkpointer)
    if mode == "canceled":
        worker._canceled_run_reasons["run-1"] = "user requested cancel"

    message, events = _do_job(worker)

    assert message.answers == ["ack"]
    assert checkpointer.calls == [("delete", "run-1")]
    assert events.kinds == [ending]
    assert given == ([] if mode == "canceled" else [checkpointer])


def test_worker_retains_checkpoint_when_terminal_ack_fails_then_cleans_on_redelivery(
    control: ControlPlane,
):
    class LostAck(Message):
        async def ack_sync(self, timeout: float = 1.0) -> None:
            self.answers.append("lost ack")
            raise nats.errors.TimeoutError

    checkpointer = Checkpointer()
    started: list[str] = []

    async def run_job(job: RunJobEnvelope, *_args, **_kwargs):
        started.append(job.run_id)
        return "ok"

    worker = _worker(run_job, control, checkpointer=checkpointer)
    first, _events = _do_job(worker, LostAck(JOB))
    assert first.answers == ["lost ack"]
    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1")]

    control.plan("GET", RUN, _status("succeeded"))
    second, _events = _do_job(worker)

    assert started == ["run-1"]
    assert second.answers == ["ack"]
    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1"), ("delete", "run-1")]


def test_completed_checkpoint_waits_for_terminal_ingest_without_restarting_graph(
    control: ControlPlane,
):
    checkpointer = Checkpointer()
    started: list[str] = []

    async def run_job(job: RunJobEnvelope, *_args, **_kwargs):
        started.append(job.run_id)
        # Let several enabled heartbeat intervals elapse before completed-state
        # reconciliation returns. The run has not signaled event authority,
        # so no heartbeat may claim the terminal event's source sequence.
        await asyncio.sleep(0.05)
        raise CheckpointReconciliationPendingError(
            "completed checkpoint is awaiting terminal reconciliation"
        )

    worker = _worker(run_job, control, checkpointer=checkpointer, **OFTEN)
    first, first_events = _do_job(worker)
    control.plan("GET", RUN, _status("succeeded"))
    second, second_events = _do_job(worker)

    assert started == ["run-1"]
    assert first.answers == ["nak 1.0"]
    assert first_events == []
    assert second.answers == ["ack"]
    assert second_events.kinds == ["run.worker_skipped"]
    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1"), ("delete", "run-1")]


def test_worker_periodically_reaps_abandoned_checkpoints():
    checkpointer = Checkpointer()
    worker = _worker(
        _must_not_start, checkpointer=checkpointer, checkpoint_retention_seconds=72 * 3600
    )
    # More often than a deployment may ask for.
    worker.settings = worker.settings.model_copy(update={"checkpoint_gc_interval_seconds": 0.01})

    async def scenario() -> None:
        reaping = asyncio.create_task(worker._checkpoint_gc_loop())
        await until(lambda: len(checkpointer.calls) >= 2)
        reaping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reaping

    asyncio.run(scenario())

    assert checkpointer.calls[:2] == [("gc", 72 * 3600), ("gc", 72 * 3600)]


def test_worker_flushes_then_clears_resumable_checkpoint_from_memory():
    checkpointer = Checkpointer()
    worker = _worker(_must_not_start, checkpointer=checkpointer)

    asyncio.run(worker._release_checkpointer_thread("run-1"))

    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1")]


def test_worker_retains_freshest_runtime_checkpoint_when_flush_fails():
    checkpointer = Checkpointer(saves=False)
    worker = _worker(_must_not_start, checkpointer=checkpointer)

    asyncio.run(worker._release_checkpointer_thread("run-1"))

    assert checkpointer.calls == [("flush", "run-1")]


def _do_job_of_a_long_chat(
    control: ControlPlane | None,
) -> tuple[Message, list[RunJobEnvelope], Published]:
    """Deliver a job without its messages. Returns it, the jobs an agent got, and the events."""
    started: list[RunJobEnvelope] = []

    async def run_job(job: RunJobEnvelope, *_args: Any, **_kwargs: Any) -> str:
        started.append(job)
        return "ok"

    message = Message({**JOB, "goal": "Go on.", "messages_omitted": True})
    _message, events = _do_job(_worker(run_job, control), message)
    return message, started, events


def test_worker_with_the_lease_gets_the_chat_that_was_too_long_for_the_queue(
    monkeypatch, control: ControlPlane
):
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _attempt: 0.002)
    chat = [{"role": "user", "content": "A long story."}, {"role": "user", "content": "Go on."}]
    not_now = (503, {"error": "the store is not ready"})
    control.plan("GET", f"{RUN}/job", not_now, (200, {"messages": chat}))

    message, started, _events = _do_job_of_a_long_chat(control)

    assert message.answers == ["ack"]
    assert [(job.goal, job.messages) for job in started] == [("Go on.", chat)]
    asked = [r for r in control.requests if r.path == f"{RUN}/job"]
    assert [r.headers["X-Ultra-Run-Lease-Token"] for r in asked] == ["lease-1", "lease-1"]


@pytest.mark.parametrize(
    "answer",
    [
        (503, {"error": "the store is not ready"}),
        (401, {"error": "active run lease required"}),
        (200, {"run_id": "run-1", "messages": []}),
    ],
)
def test_worker_with_the_lease_does_not_start_without_the_chat(
    monkeypatch, control: ControlPlane, answer: tuple[int, Any]
):
    monkeypatch.setattr(nats_worker_module, "_AUTHORITY_WAIT_SECONDS", 0)
    control.plan("GET", f"{RUN}/job", answer)

    message, started, events = _do_job_of_a_long_chat(control)

    assert len(control.sent("GET", f"{RUN}/job")) == 1
    assert (message.answers, started, events) == (["nak 60.0"], [], [])


def test_worker_without_a_control_plane_does_not_start_a_run_without_its_chat():
    message, started, events = _do_job_of_a_long_chat(None)

    assert (message.answers, started, events) == (["nak 60.0"], [], [])


@pytest.mark.parametrize(
    ("answer", "deleted"),
    [
        ((404, {"error": "not found"}), True),
        ((404, None), False),  # not from the control plane, which gives a reason
        ((503, {"error": "the store is not ready"}), False),
        ((200, {"released": True}), False),
    ],
)
def test_worker_with_the_lease_removes_the_files_of_a_deleted_run(
    tmp_path: Path, control: ControlPlane, answer: tuple[int, Any], deleted: bool
):
    workspaces, artifacts = tmp_path / "workspaces", tmp_path / "artifacts"
    folders = [
        root / each for root in (workspaces, artifacts) for each in ("run-1", ".private/run-1")
    ]
    of_another_run = workspaces / "run-2" / "notes.txt"

    async def run_job(*_args: Any, **_kwargs: Any) -> str:
        for file in (*(folder / "figure.png" for folder in folders), of_another_run):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"content")
        return "ok"

    control.plan("DELETE", LEASE, answer)

    message, _events = _do_job(
        _worker(run_job, control, workspace_root=str(workspaces), artifact_root=str(artifacts))
    )

    assert message.answers == ["ack"]
    assert [folder.exists() for folder in folders] == [not deleted] * 4
    assert of_another_run.exists()


def test_worker_claims_and_releases_control_plane_run_lease_around_compute(control: ControlPlane):
    during_the_run: list[tuple[str, str | None]] = []
    given: dict[str, Any] = {}

    async def run_job(*_args, **kwargs):
        during_the_run.extend(_lease_requests(control))
        given.update(kwargs)
        return "ok"

    message, _events = _do_job(_worker(run_job, control))

    assert message.answers == ["ack"]
    assert during_the_run == [("POST", None)]
    assert _lease_requests(control) == [("POST", None), ("DELETE", "lease-1")]
    assert given["run_lease_worker_id"] == "worker-1"
    assert given["run_lease_token"] == "lease-1"


def test_worker_retries_optional_control_plane_lease_before_snapshot_or_compute(
    monkeypatch, control: ControlPlane
):
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _attempt: 0)
    leases = [None, None, ControlPlaneRunLease("run-1", "worker-1", "lease-1")]
    snapshots_before: list[int] = []

    async def acquire_lease(_run_id, _settings):
        snapshots_before.append(len(control.sent("GET", EVENTS)))
        return leases.pop(0)

    worker = NATSDeepAgentsWorker(
        _settings(control), run_job_func=_answers, run_lease_func=acquire_lease
    )

    message, events = _do_job(worker)

    assert snapshots_before == [0, 0, 0]
    assert len(control.sent("GET", EVENTS)) == 1
    assert events.kinds == ["run.completed"]
    assert message.answers == ["ack"]


def test_worker_retries_required_transient_lease_failure_in_same_delivery(
    monkeypatch, control: ControlPlane
):
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _attempt: 0.005)
    control.plan("POST", LEASE, *[NO_ANSWER] * 6)

    message, _events = _do_job(_worker(_answers, control, **OFTEN))

    assert len(control.sent("POST", LEASE)) == 7
    assert message.extended > 0
    assert message.answers == ["ack"]


def test_worker_rejects_nonretryable_required_lease_failure_without_compute(control: ControlPlane):
    control.plan("POST", LEASE, (401, {"error": "unauthorized"}))

    message, events = _do_job(_worker(_must_not_start, control))

    assert len(control.sent("POST", LEASE)) == 1
    assert message.answers == ["nak 60.0"]
    assert events == []


@pytest.mark.parametrize(
    "wrong",
    [{"run_id": "run-2"}, {"worker_id": "worker-2"}, {"lease_token": ""}, {"lease_token": 123}],
)
def test_worker_rejects_malformed_or_mismatched_lease_authority(
    control: ControlPlane, wrong: dict[str, Any]
):
    lease = {"run_id": "run-1", "worker_id": "worker-1", "lease_token": "lease-1", **wrong}
    control.plan("POST", LEASE, (200, lease))

    message, events = _do_job(_worker(_must_not_start, control))

    assert message.answers == ["nak 60.0"]
    assert events == []


def test_worker_releases_late_lease_despite_repeated_cancellation(control: ControlPlane):
    acquisition_started, grant_lease = threading.Event(), threading.Event()
    release_started, finish_release = threading.Event(), threading.Event()
    lease_requests: list[tuple[str, str | None]] = []

    def request_lease() -> ControlPlaneRunLease:
        lease_requests.append(("POST", None))
        acquisition_started.set()
        assert grant_lease.wait(timeout=5)
        return ControlPlaneRunLease("run-1", "worker-1", "late-token")

    def request_release(lease: ControlPlaneRunLease) -> None:
        lease_requests.append(("DELETE", lease.lease_token))
        release_started.set()
        assert finish_release.wait(timeout=5)

    worker = NATSDeepAgentsWorker(
        _settings(control),
        run_job_func=_must_not_start,
        run_lease_func=lambda _run_id, _settings: asyncio.to_thread(request_lease),
        release_run_lease_func=lambda lease, _settings: asyncio.to_thread(request_release, lease),
    )
    checkpointer = worker._checkpointer = Checkpointer()
    message, server = Message(JOB), NATS()

    async def scenario() -> None:
        delivery = asyncio.create_task(_deliver(worker, message, server))
        await until(acquisition_started.is_set)
        worker.loop.stopping = True
        # Repeated shutdown/cancel signals while the retained POST is still in
        # flight must not cancel its cleanup waiter or leak the returned lease.
        for _ in range(4):
            delivery.cancel()
            await asyncio.sleep(0)
        grant_lease.set()
        await until(release_started.is_set)
        # The compensating DELETE is also a to_thread call and needs the same
        # protection from repeated cancellation.
        for _ in range(3):
            delivery.cancel()
            await asyncio.sleep(0)
        finish_release.set()
        await _end_of(delivery)

    asyncio.run(scenario())

    assert server.published == []
    assert lease_requests == [("POST", None), ("DELETE", "late-token")]
    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1")]
    assert message.answers == ["nak 3.0"]
    assert not _is_locked(worker.settings)


def test_worker_naks_when_control_plane_run_lease_is_held(control: ControlPlane):
    control.plan("POST", LEASE, (409, {"error": "run already leased"}))

    message, events = _do_job(_worker(_must_not_start, control))

    assert message.answers == ["nak 60.0"]
    assert events == []


def test_worker_naks_and_stops_compute_when_control_plane_run_lease_is_lost(control: ControlPlane):
    compute_cancelled = asyncio.Event()

    async def run_job(*_args, **_kwargs):
        # The run is handed to another worker, and this one must stop.
        control.plan("PATCH", LEASE, LEASE_MOVED)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            compute_cancelled.set()
            raise

    message, events = _do_job(_worker(run_job, control, **OFTEN))

    assert compute_cancelled.is_set()
    taken, *renewals, given_back = _lease_requests(control)
    assert taken == ("POST", None)
    assert set(renewals) == {("PATCH", "lease-1")}
    assert given_back == ("DELETE", "lease-1")
    # Another worker picks the run up, and says how it ends.
    assert message.answers == ["nak 1.0"]
    assert events == []


def test_worker_without_the_lease_says_nothing_about_a_canceled_run(control: ControlPlane):
    async def run_job(*_args, **_kwargs):
        worker._canceled_run_reasons["run-1"] = "user stop"
        control.plan("PATCH", LEASE, LEASE_MOVED)
        await asyncio.Event().wait()

    worker = _worker(run_job, control, **OFTEN)

    message, events = _do_job(worker)

    assert events == []
    assert message.answers == ["nak 1.0"]


def test_worker_keeps_computing_through_transient_lease_renewal_outage(control: ControlPlane):
    # A control-plane replica restart must not abort hours of compute: the
    # stored lease stays valid for its TTL, so failed renewals are retried
    # until the validity window closes instead of cancelling the job.
    control.plan("PATCH", LEASE, *[NO_ANSWER] * 10)

    async def run_job(*_args, **_kwargs):
        await until(lambda: len(control.sent("PATCH", LEASE)) >= 3)
        return "completed despite renewal outage"

    message, events = _do_job(_worker(run_job, control, **OFTEN))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.completed"]
    assert events[0]["payload"]["response_text"] == "completed despite renewal outage"


def test_worker_publishes_run_heartbeat_during_silent_long_running_compute():
    server = NATS()

    async def run_job(*_args, on_event_emission_ready, **_kwargs):
        on_event_emission_ready()
        await until(lambda: server.published)
        return "finished after heartbeat"

    worker = _worker(run_job, **OFTEN)
    message, events = _do_job(worker, server=server)

    assert message.answers == ["ack"]
    assert events[0]["event_kind"] == "run.heartbeat"
    assert events[0]["event_id"] == "evt_run-1_worker_heartbeat_000001"
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == "finished after heartbeat"
    sequences = [event["sequence"] for event in events]
    assert sequences == sorted(sequences)
    assert len(sequences) == len(set(sequences))


def test_resumed_worker_heartbeat_id_uses_the_seeded_sequence_floor(control: ControlPlane):
    control.plan("GET", EVENTS, UP_TO_EVENT_42)
    server = NATS()

    async def run_job(*_args, on_event_emission_ready, **_kwargs):
        on_event_emission_ready()
        await until(lambda: server.published)
        return "finished after resumed heartbeat"

    worker = _worker(run_job, control, **OFTEN)
    message, events = _do_job(worker, server=server)

    assert message.answers == ["ack"]
    assert events[0]["event_kind"] == "run.heartbeat"
    assert events[0]["sequence"] == 43
    assert events[0]["event_id"] == "evt_run-1_worker_heartbeat_000043"
    assert server.message_ids[0] == "event:evt_run-1_worker_heartbeat_000043"


def test_worker_posts_control_plane_heartbeats_around_compute(control: ControlPlane):
    path = "/v2/workers/heartbeat"
    during_the_run: list[str] = []

    async def run_job(*_args, **_kwargs):
        during_the_run.extend(heartbeat["status"] for heartbeat in control.sent("POST", path))
        return "ok"

    message, _events = _do_job(_worker(run_job, control))

    assert message.answers == ["ack"]
    assert during_the_run == ["busy"]
    heartbeats = control.sent("POST", path)
    assert [(h["worker_id"], h["status"], h["current_run_id"]) for h in heartbeats] == [
        ("worker-1", "busy", "run-1"),
        ("worker-1", "idle", None),
    ]
    assert [h["metadata"] for h in heartbeats] == [
        {"active_tasks": 1, "max_concurrency": 64},
        {"active_tasks": 0, "max_concurrency": 64},
    ]


def test_worker_naks_job_when_fallback_failed_event_publish_fails():
    async def run_job(*_args, **_kwargs):
        raise RuntimeError("agent failed")

    server = NATS()
    server.takes_events = False

    message, _events = _do_job(_worker(run_job), server=server)

    assert message.answers == ["nak 60.0"]


def test_worker_naks_job_when_event_publish_fails():
    async def run_job(*_args, publish_event, **_kwargs):
        await publish_event(STARTED)
        return "ok"

    server = NATS()
    server.takes_events = False

    message, _events = _do_job(_worker(run_job), server=server)

    assert message.answers == ["nak 60.0"]


def _deliver_again_during_the_run(*, to_another_worker: bool) -> tuple[Message, Message]:
    """Deliver a job a second time while its run is in hand. Returns both deliveries."""
    started, go_on = asyncio.Event(), asyncio.Event()
    first, second = Message(JOB), Message(JOB)
    runs: list[str] = []

    async def run_job(job: RunJobEnvelope, *_args, **_kwargs):
        runs.append(job.run_id)
        started.set()
        await go_on.wait()
        return "ok"

    worker, other = _worker(run_job), _worker(run_job)

    async def scenario() -> None:
        running = asyncio.create_task(_deliver(worker, first, NATS()))
        await until(started.is_set)
        again = _deliver(other if to_another_worker else worker, second, NATS())
        await _end_of(asyncio.create_task(again))
        go_on.set()
        await _end_of(running)

    asyncio.run(scenario())
    assert runs == ["run-1"]
    return first, second


def test_worker_naks_duplicate_delivery_for_active_run_without_starting_second_compute():
    first, duplicate = _deliver_again_during_the_run(to_another_worker=False)

    assert first.answers == ["ack"]
    assert duplicate.answers == ["nak 60.0"]


def test_worker_naks_cross_worker_duplicate_delivery_for_locked_run():
    first, duplicate = _deliver_again_during_the_run(to_another_worker=True)

    assert first.answers == ["ack"]
    assert duplicate.answers == ["nak 60.0"]


def _run_forever_with(worker: NATSDeepAgentsWorker, server: NATS, scenario: Any) -> None:
    """Run the worker against a stand-in for NATS until ``scenario`` has ended."""

    async def run() -> None:
        running = asyncio.create_task(worker.run_forever())
        try:
            await scenario()
        finally:
            running.cancel()
            await asyncio.wait([running], timeout=5)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nats, "connect", server.connect)
        patch.setattr(nats_worker_module, "reap_orphaned_sandbox_containers", lambda **_: [])
        asyncio.run(run())


def _worker_with_a_long_run() -> tuple[NATSDeepAgentsWorker, asyncio.Event]:
    started = asyncio.Event()

    async def run_job(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    return _worker(run_job), started


def test_worker_shutdown_naks_active_job_without_marking_user_canceled():
    message = Message(JOB)
    server = NATS(message)
    worker, started = _worker_with_a_long_run()

    _run_forever_with(worker, server, lambda: until(started.is_set))

    # The delay outlasts the last request for a job of the worker that stops. Sent again
    # at once, the job would come back to that worker and be lost until its deadline.
    assert message.answers == ["nak 3.0"]
    assert server.published == []


@pytest.mark.parametrize("window", ["busy_heartbeat", "snapshot"])
def test_worker_shutdown_during_authority_startup_retains_checkpoint_and_redelivers(
    control: ControlPlane, window: str
):
    entered = asyncio.Event()

    class WindowWorker(NATSDeepAgentsWorker):
        async def _post_worker_heartbeat(self, status, *, current_run_id=None):
            if window == "busy_heartbeat" and status == "busy":
                entered.set()
                await asyncio.Event().wait()

        async def _run_events_snapshot(self, _run_id):
            if window == "snapshot":
                entered.set()
                await asyncio.Event().wait()
            return 0, None

    worker = WindowWorker(_settings(control), run_job_func=_must_not_start)
    checkpointer = worker._checkpointer = Checkpointer()
    message, server = Message(JOB), NATS()

    async def scenario() -> None:
        delivery = asyncio.create_task(_deliver(worker, message, server))
        await until(entered.is_set)
        worker.loop.stopping = True
        delivery.cancel()
        await _end_of(delivery)

    asyncio.run(scenario())

    assert server.published == []
    assert message.answers == ["nak 3.0"]
    assert checkpointer.calls == [("flush", "run-1"), ("clear", "run-1")]
    assert _lease_requests(control) == [("POST", None), ("DELETE", "lease-1")]
    assert worker._active_tasks == {}
    assert not _is_locked(worker.settings)


def test_worker_saves_the_checkpoint_before_it_releases_the_lease(control: ControlPlane):
    async def run_job(*_args, **_kwargs):
        raise EventPublishError("NATS is away")

    async def release_lease(_lease, _settings):
        steps.append("lease released")

    worker = NATSDeepAgentsWorker(
        _settings(control), run_job_func=run_job, release_run_lease_func=release_lease
    )
    checkpointer = worker._checkpointer = Checkpointer()
    message = Message(JOB)
    steps: list[Any] = []
    checkpointer.calls = message.answers = steps

    _do_job(worker, message)

    # The next worker starts from what this one has saved.
    assert steps == [("flush", "run-1"), ("clear", "run-1"), "lease released", "nak 60.0"]


@pytest.mark.parametrize(("who_cancels", "answer"), [("user", "ack"), ("shutdown", "nak 3.0")])
def test_worker_gives_back_the_lease_when_a_cancel_comes_during_the_clean_up(
    control: ControlPlane, who_cancels: str, answer: str
):
    cleaning_up, go_on = asyncio.Event(), asyncio.Event()

    class SlowWorker(NATSDeepAgentsWorker):
        async def _post_worker_heartbeat(self, status, *, current_run_id=None):
            if status == "idle":
                cleaning_up.set()
                await go_on.wait()

    worker = SlowWorker(_settings(control), run_job_func=_answers)
    message, server = Message(JOB), NATS()

    async def scenario() -> None:
        delivery = asyncio.create_task(_deliver(worker, message, server))
        await until(cleaning_up.is_set)
        if who_cancels == "user":
            await worker._handle_cancel_payload({"run_id": "run-1"})
        else:
            worker.loop.stopping = True
            delivery.cancel()
        await asyncio.sleep(0.01)
        go_on.set()
        await _end_of(delivery)

    asyncio.run(scenario())

    assert _lease_requests(control) == [("POST", None), ("DELETE", "lease-1")]
    assert [event["event_kind"] for event in server.published] == ["run.completed"]
    assert message.answers == [answer]
    assert not _is_locked(worker.settings)


def test_worker_cancels_the_run_that_a_cancel_message_names():
    message = Message(JOB)
    server = NATS(message)
    worker, started = _worker_with_a_long_run()

    async def scenario() -> None:
        await until(started.is_set)
        await server.send(worker.settings.nats_cancel_subject, b"not a cancel")
        await server.send(
            worker.settings.nats_cancel_subject, b'{"run_id":"run-1","reason":"user stop"}'
        )
        await until(lambda: message.answers)

    _run_forever_with(worker, server, scenario)

    assert message.answers == ["ack"]
    assert [(e["event_kind"], e["payload"]) for e in server.published] == [
        ("run.canceled", {"reason": "user stop"})
    ]


def test_worker_cancel_signal_cancels_active_run_and_publishes_canceled():
    async def run_job(*_args, publish_event, **_kwargs):
        await publish_event(STARTED)
        await worker._handle_cancel_payload({"run_id": "run-1", "reason": "user stop"})
        await asyncio.Event().wait()

    worker = _worker(run_job)

    message, events = _do_job(worker)

    assert message.answers == ["ack"]
    assert events[-1]["event_kind"] == "run.canceled"
    assert events[-1]["event_id"] == "evt_run-1_canceled"
    assert events[-1]["sequence"] == 6
    assert events[-1]["payload"]["reason"] == "user stop"


def test_worker_does_not_start_previously_canceled_run():
    worker = _worker(_must_not_start)
    asyncio.run(worker._handle_cancel_payload({"run_id": "run-1", "reason": "pre-canceled"}))

    message, events = _do_job(worker)

    assert message.answers == ["ack"]
    assert events.kinds == ["run.canceled"]
    assert events[-1]["event_id"] == "evt_run-1_canceled"


def test_worker_acks_terminal_control_plane_run_without_starting_compute(control: ControlPlane):
    control.plan("GET", RUN, _status("canceled"))
    checkpointer = Checkpointer()

    message, events = _do_job(_worker(_must_not_start, control, checkpointer=checkpointer))

    assert message.answers == ["ack"]
    assert checkpointer.calls == [("delete", "run-1")]
    assert events == [_skipped("canceled", "initial_status_check")]


def test_fresh_worker_initializes_checkpoint_store_after_terminal_ack_for_cleanup(
    control: ControlPlane,
):
    control.plan("GET", RUN, _status("succeeded"))
    checkpointer, message = Checkpointer(), Message(JOB)
    steps: list[Any] = []
    checkpointer.calls = message.answers = steps

    class FreshWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            assert self._checkpointer is None
            steps.append("checkpoints opened")
            self._checkpointer = checkpointer
            return checkpointer

    _do_job(FreshWorker(_settings(control), run_job_func=_must_not_start), message)

    # Until the ACK is confirmed, the job can come again and need its checkpoint.
    assert steps == ["ack", "checkpoints opened", ("delete", "run-1")]


def test_the_lock_of_a_run_is_not_in_the_folder_that_its_code_can_write(tmp_path: Path):
    settings = _settings(workspace_root=str(tmp_path))
    workspace = tmp_path / "run-1"
    workspace.mkdir()

    lock = try_acquire_run_lock(settings, "run-1")

    assert lock is not None
    assert try_acquire_run_lock(settings, "run-1") is None
    assert list(workspace.iterdir()) == []
    lock.release()
    next_lock = try_acquire_run_lock(settings, "run-1")
    assert next_lock is not None
    next_lock.release()


def test_worker_rechecks_control_plane_status_after_acquiring_run_lock(control: ControlPlane):
    control.plan("GET", RUN, _status("running"), _status("canceled"))

    message, events = _do_job(_worker(_must_not_start, control))

    assert message.answers == ["ack"]
    assert events == [_skipped("canceled", "pre_compute_recheck")]


def test_worker_starts_compute_when_initial_control_status_lookup_fails():
    async def status_lookup_fails(_run_id, _settings):
        raise RuntimeError("control plane temporarily unavailable")

    worker = NATSDeepAgentsWorker(
        _settings(), run_job_func=_answers, run_status_func=status_lookup_fails
    )

    message, events = _do_job(worker)

    assert message.answers == ["ack"]
    assert events.kinds == ["run.completed"]


def test_worker_starts_compute_when_rechecked_control_status_lookup_fails():
    asked: list[str] = []

    async def status_lookup_fails_on_recheck(run_id, _settings):
        asked.append(run_id)
        if len(asked) == 2:
            raise RuntimeError("control plane temporarily unavailable")

    worker = NATSDeepAgentsWorker(
        _settings(), run_job_func=_answers, run_status_func=status_lookup_fails_on_recheck
    )

    message, events = _do_job(worker)

    assert asked == ["run-1", "run-1"]
    assert message.answers == ["ack"]
    assert events.kinds == ["run.completed"]


def test_worker_status_monitor_cancels_active_run_when_control_plane_becomes_terminal(
    control: ControlPlane,
):
    async def run_job(*_args, **_kwargs):
        control.plan("GET", RUN, _status("canceled"))
        await asyncio.Event().wait()

    message, events = _do_job(_worker(run_job, control, control_status_poll_interval_seconds=0.01))

    assert message.answers == ["ack"]
    assert events.kinds == ["run.canceled"]
    assert events[-1]["event_id"] == "evt_run-1_canceled"


@pytest.mark.parametrize("terminal_status", ["failed", "succeeded", "not_found"])
def test_worker_status_monitor_stops_without_publishing_cancel_for_non_cancel_terminal_status(
    control: ControlPlane, terminal_status: str
):
    async def run_job(*_args, **_kwargs):
        control.plan("GET", RUN, _status(terminal_status))
        await asyncio.Event().wait()

    message, events = _do_job(_worker(run_job, control, control_status_poll_interval_seconds=0.01))

    assert message.answers == ["ack"]
    assert events == [_skipped(terminal_status, "status_monitor")]


def test_worker_acks_missing_control_plane_run_without_starting_compute(control: ControlPlane):
    control.plan("GET", RUN, _status("not_found"))

    message, events = _do_job(_worker(_must_not_start, control))

    assert message.answers == ["ack"]
    assert events == [_skipped("not_found", "initial_status_check")]


@pytest.mark.parametrize(
    "payload",
    [
        b"not-json",
        b'{"thread_id":"thread-1","user_id":"user-1","goal":"no run"}',
    ],
)
def test_worker_drops_a_job_that_no_try_can_run(payload: bytes):
    message, events = _do_job(_worker(_must_not_start), Message(payload))

    assert message.answers == ["term"]
    assert events == []
