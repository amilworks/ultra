from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import nats
import pytest
import ultra_deepagents.nats_worker as nats_worker_module
from fake_agent import TitleModel
from nats.js.api import AckPolicy
from ultra_deepagents.control_plane import Conflict, ControlPlaneError, Refused, Unavailable
from ultra_deepagents.nats_worker import (
    NATSDeepAgentsWorker,
    build_job_consumer_config,
    job_ack_extension_interval,
    try_acquire_run_lock,
)
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run_control import ControlPlaneRunLease
from ultra_deepagents.run_events import EventPublishError
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from worker_stand_ins import NATS, ControlPlane, Message, until

_REAL_RUN_EVENTS_SNAPSHOT = NATSDeepAgentsWorker._run_events_snapshot
_REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY = NATSDeepAgentsWorker._acquire_run_lease_for_delivery


@pytest.fixture(autouse=True)
def _make_worker_transport_tests_independent_of_control_plane(monkeypatch, request):
    """Most transport tests exercise one lifecycle branch, not HTTP replay.

    Resume-specific tests restore or override the real method explicitly. This
    keeps the rest hermetic now that production correctly waits for durable
    event authority instead of degrading to a fresh floor on connection error.
    """

    async def empty_snapshot(_self, _run_id):
        return 0, None

    async def no_control_plane_lease(_self, _run_id):
        return None

    # For the runs that get no title model from their test.
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )
    monkeypatch.setattr(NATSDeepAgentsWorker, "_run_events_snapshot", empty_snapshot)
    if "lease" not in request.node.name:
        monkeypatch.setattr(
            NATSDeepAgentsWorker,
            "_acquire_run_lease_for_delivery",
            no_control_plane_lease,
        )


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
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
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
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        worker_ack_wait_seconds=300.0,
        worker_ack_progress_interval_seconds=600.0,
    )

    assert job_ack_extension_interval(settings) == 150.0


class FakeNATSMessage(Message):
    """A delivery whose answers the tests count."""

    @property
    def acked(self) -> int:
        return self.answers.count("ack")

    @property
    def nak_delays(self) -> list[float]:
        return [float(a.removeprefix("nak ")) for a in self.answers if a.startswith("nak ")]

    @property
    def naked(self) -> int:
        return len(self.nak_delays)


async def _deliver(worker: NATSDeepAgentsWorker, message: Message, js: Any) -> None:
    """Let the worker deal with one delivery, as its loop does."""
    worker.loop.js = js
    await worker.loop._work(message)


class FailingAckNATSMessage(FakeNATSMessage):
    def __init__(self, payload: bytes):
        super().__init__(payload)
        self.ack_attempts = 0

    async def ack_sync(self, timeout: float = 1.0):
        self.ack_attempts += 1
        raise RuntimeError("simulated acknowledgement loss")


class CapturingJetStream:
    def __init__(self):
        self.published = []

    async def publish(self, subject: str, payload: bytes, **kwargs):
        self.published.append((subject, payload, kwargs.get("headers") or {}))


class HeartbeatCapturingJetStream(CapturingJetStream):
    def __init__(self):
        super().__init__()
        self.heartbeat_seen = asyncio.Event()

    async def publish(self, subject: str, payload: bytes, **kwargs):
        await super().publish(subject, payload, **kwargs)
        event = json.loads(payload.decode("utf-8"))
        if event.get("event_kind") == "run.heartbeat":
            self.heartbeat_seen.set()


class FailingJetStream:
    async def publish(self, subject: str, payload: bytes, **_kwargs):
        raise RuntimeError("nats publish unavailable")


def _published_events(js: CapturingJetStream):
    return [json.loads(payload.decode("utf-8")) for _subject, payload, _headers in js.published]


def _published_headers(js: CapturingJetStream):
    return [headers for _subject, _payload, headers in js.published]


def _assert_worker_skipped_event(
    event,
    *,
    run_id: str,
    thread_id: str,
    control_status: str,
    stage: str,
):
    assert event == {
        "event_id": f"evt_{run_id}_worker_skipped",
        "sequence": 1,
        "run_id": run_id,
        "thread_id": thread_id,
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
            "worker_id": RuntimeSettings().worker_id,
        },
    }


def test_worker_acks_failed_job_without_crashing_loop():
    async def failing_run_job(*_args, **_kwargs):
        raise RuntimeError("agent failed")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=failing_run_job)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"fail"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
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

    async def failing_run_job(*_args, **_kwargs):
        raise RuntimeError(sentinel)

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=failing_run_job)
        message = FakeNATSMessage(
            json.dumps(
                {
                    "run_id": "run-notes-failed",
                    "thread_id": "thread-notes-failed",
                    "user_id": "user-1",
                    "goal": "Use my attached note.",
                    "selection_context": {
                        "note_access": {
                            "mode": "selected",
                            "notes": [{"note_id": "note-private", "revision": 1}],
                        }
                    },
                }
            ).encode()
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    with caplog.at_level("ERROR"):
        message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert events[-1]["payload"] == {
        "error": "Notes-enabled run failed.",
        "error_type": "RuntimeError",
        "stage": "worker",
        "redacted": True,
    }
    assert sentinel not in json.dumps(events)
    assert sentinel not in caplog.text


def test_worker_does_not_publish_fallback_failure_after_terminal_event_then_cleanup_error():
    async def run_job_publishes_terminal_then_raises(*_args, **kwargs):
        await kwargs["publish_event"](
            {
                "event_id": "evt-run-1-completed",
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.completed",
                "payload": {"response_text": "done"},
            }
        )
        raise RuntimeError("cleanup failed after terminal event")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_publishes_terminal_then_raises,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"finish"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert [event["event_kind"] for event in events] == ["run.completed"]
    assert events[0]["event_id"] == "evt-run-1-completed"


def test_worker_publishes_fallback_failure_after_nonterminal_event_then_error():
    async def run_job_publishes_nonterminal_then_raises(*_args, **kwargs):
        await kwargs["publish_event"](
            {
                "event_id": "evt-run-1-started",
                "sequence": 5,
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.started",
                "payload": {},
            }
        )
        raise RuntimeError("agent failed after start")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_publishes_nonterminal_then_raises,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"fail"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert [event["event_kind"] for event in events] == ["run.started", "run.failed"]
    assert [event["sequence"] for event in events] == [5, 6]
    assert events[-1]["event_id"] == "evt_run-1_worker_failed"
    assert events[-1]["payload"]["error"] == "agent failed after start"


def test_worker_publishes_completion_if_runner_returns_without_terminal_event():
    async def run_job_returns_without_terminal(*_args, **kwargs):
        await kwargs["publish_event"](
            {
                "event_id": "evt-run-1-started",
                "sequence": 5,
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.started",
                "payload": {},
            }
        )
        return "runner returned a final answer"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_returns_without_terminal,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"finish"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert [event["event_kind"] for event in events] == ["run.started", "run.completed"]
    assert [event["sequence"] for event in events] == [5, 6]
    assert events[-1]["event_id"] == "evt_run-1_worker_completed"
    assert events[-1]["payload"]["response_text"] == "runner returned a final answer"


def test_worker_seeds_sequence_floor_without_checkpointer():
    async def run_job_returns_without_terminal(*_args, **_kwargs):
        return "runner returned after redelivery"

    class SnapshotWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            return None

        async def _run_events_snapshot(self, run_id: str):
            assert run_id == "run-redelivered"
            return 42, None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=0,
        )
        worker = SnapshotWorker(
            settings,
            run_job_func=run_job_returns_without_terminal,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-redelivered","thread_id":"thread-1","user_id":"user-1","goal":"finish"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert [event["event_kind"] for event in events] == ["run.completed"]
    assert events[-1]["sequence"] == 43


@pytest.mark.parametrize(
    "failure",
    [
        Unavailable(None, "connection refused"),
        Refused(404, "not found"),
        Refused(429, "too many requests"),
        Refused(500, "the store is not ready"),
    ],
)
def test_worker_waits_without_compute_when_resume_snapshot_is_temporarily_unavailable(
    monkeypatch,
    failure: ControlPlaneError,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_run_events_snapshot",
        _REAL_RUN_EVENTS_SNAPSHOT,
    )
    run_job_calls = 0
    snapshot_calls = 0
    js = CapturingJetStream()

    async def run_job_starts_after_snapshot(*_args, **_kwargs):
        nonlocal run_job_calls
        assert snapshot_calls == 7
        run_job_calls += 1
        return "safe resumed compute"

    async def snapshot_temporarily_unavailable(_run_id, _settings):
        nonlocal snapshot_calls
        snapshot_calls += 1
        if snapshot_calls <= 6:
            assert _published_events(js) == []
            raise failure
        return 42, None

    async def run_status(_run_id, _settings):
        return None

    async def run_lease(_run_id, _settings):
        return None

    async def user_profile(_run_id, _settings):
        return None

    monkeypatch.setattr(
        nats_worker_module,
        "fetch_control_plane_run_events_snapshot",
        snapshot_temporarily_unavailable,
    )
    monkeypatch.setattr(
        nats_worker_module,
        "_authority_retry_delay",
        lambda _attempt: 0.002,
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            worker_ack_progress_interval_seconds=0.001,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_starts_after_snapshot,
            run_status_func=run_status,
            run_lease_func=run_lease,
            user_profile_func=user_profile,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-redelivered","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert snapshot_calls == 7
    assert run_job_calls == 1
    assert message.acked == 1
    assert message.naked == 0
    assert message.extended > 0
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["sequence"] >= 43


@pytest.mark.parametrize(
    "failure",
    [
        Refused(401, "unauthorized"),
        ValueError("malformed authority page"),
    ],
)
def test_worker_redelivers_nonretryable_snapshot_authority_failure(
    monkeypatch,
    failure,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_run_events_snapshot",
        _REAL_RUN_EVENTS_SNAPSHOT,
    )
    run_job_calls = 0

    async def fail_snapshot(_run_id, _settings):
        raise failure

    async def run_job(*_args, **_kwargs):
        nonlocal run_job_calls
        run_job_calls += 1

    monkeypatch.setattr(
        nats_worker_module,
        "fetch_control_plane_run_events_snapshot",
        fail_snapshot,
    )
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
    )
    worker = NATSDeepAgentsWorker(settings, run_job_func=run_job)
    message = FakeNATSMessage(
        b'{"run_id":"run-authority","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )
    js = CapturingJetStream()

    asyncio.run(_deliver(worker, message, js))

    assert run_job_calls == 0
    assert message.acked == 0
    assert message.naked == 1
    assert _published_events(js) == []


def test_worker_redelivers_after_transient_snapshot_authority_budget_expires(monkeypatch):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_run_events_snapshot",
        _REAL_RUN_EVENTS_SNAPSHOT,
    )

    async def fail_snapshot(_run_id, _settings):
        raise Refused(500, "the store is not ready")

    monkeypatch.setattr(
        nats_worker_module, "fetch_control_plane_run_events_snapshot", fail_snapshot
    )
    monkeypatch.setattr(nats_worker_module, "_AUTHORITY_WAIT_SECONDS", 0)
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
    )
    worker = NATSDeepAgentsWorker(settings, run_job_func=lambda *_args, **_kwargs: None)
    message = FakeNATSMessage(
        b'{"run_id":"run-budget","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )

    asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert message.acked == 0
    assert message.naked == 1


@pytest.mark.parametrize("mode", ["success", "failure", "canceled"])
def test_worker_clears_checkpoint_runtime_state_after_terminal_job(mode: str, tmp_path: Path):
    class CleanupTrackingCheckpointer:
        def __init__(self) -> None:
            self.cleared: list[str] = []

        def clear_thread(self, thread_id: str) -> None:
            self.cleared.append(thread_id)

    checkpointer = CleanupTrackingCheckpointer()
    run_job_calls = 0

    async def run_job_func(*_args, **kwargs):
        nonlocal run_job_calls
        run_job_calls += 1
        assert kwargs["checkpointer"] is checkpointer
        if mode == "failure":
            raise RuntimeError("agent failed")
        return "ok"

    async def run_status(_run_id, _settings):
        return None

    async def run_lease(_run_id, _settings):
        return None

    class CleanupWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            return checkpointer

        async def _run_events_snapshot(self, run_id: str):
            assert run_id == "run-cleanup"
            return 0, None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / f"workspaces-{mode}"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = CleanupWorker(
            settings,
            run_job_func=run_job_func,
            run_status_func=run_status,
            run_lease_func=run_lease,
        )
        worker._checkpointer = checkpointer
        if mode == "canceled":
            worker._canceled_run_reasons["run-cleanup"] = "user requested cancel"
        message = FakeNATSMessage(
            b'{"run_id":"run-cleanup","thread_id":"thread-1","user_id":"user-1","goal":"cleanup"}'
        )
        js = CapturingJetStream()
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert checkpointer.cleared == ["run-cleanup"]
    if mode == "canceled":
        assert run_job_calls == 0
        assert [event["event_kind"] for event in events] == ["run.canceled"]
    elif mode == "failure":
        assert run_job_calls == 1
        assert [event["event_kind"] for event in events] == ["run.failed"]
    else:
        assert run_job_calls == 1
        assert [event["event_kind"] for event in events] == ["run.completed"]


def test_worker_retains_checkpoint_when_terminal_ack_fails_then_cleans_on_redelivery(
    tmp_path: Path,
):
    calls: list[tuple[str, str]] = []
    compute_calls = 0
    terminal = False

    class TrackingCheckpointer:
        async def flush(self, run_id: str) -> bool:
            calls.append(("flush", run_id))
            return True

        def clear_thread(self, run_id: str) -> None:
            calls.append(("clear", run_id))

        async def delete_thread(self, run_id: str) -> None:
            calls.append(("delete", run_id))

    checkpointer = TrackingCheckpointer()

    async def run_job_func(*_args, **_kwargs):
        nonlocal compute_calls, terminal
        compute_calls += 1
        terminal = True
        return "ok"

    async def run_status(_run_id, _settings):
        return "succeeded" if terminal else None

    async def run_lease(_run_id, _settings):
        return None

    class TrackingWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            return checkpointer

        async def _run_events_snapshot(self, run_id: str):
            assert run_id == "run-ack-loss"
            return 0, None

    async def scenario():
        worker = TrackingWorker(
            RuntimeSettings(
                openai_base_url="http://example.test/v1",
                openai_model="deepseek_v4",
                workspace_root=str(tmp_path / "workspaces"),
                worker_ack_progress_interval_seconds=0,
            ),
            run_job_func=run_job_func,
            run_status_func=run_status,
            run_lease_func=run_lease,
        )
        worker._checkpointer = checkpointer
        payload = (
            b'{"run_id":"run-ack-loss","thread_id":"thread-1",'
            b'"user_id":"user-1","goal":"resume safely"}'
        )
        first = FailingAckNATSMessage(payload)
        await _deliver(worker, first, CapturingJetStream())
        second = FakeNATSMessage(payload)
        await _deliver(worker, second, CapturingJetStream())
        return first, second

    first, second = asyncio.run(scenario())

    assert compute_calls == 1
    assert first.ack_attempts == 1
    assert first.acked == 0
    assert second.acked == 1
    assert calls == [
        ("flush", "run-ack-loss"),
        ("clear", "run-ack-loss"),
        ("delete", "run-ack-loss"),
    ]


def test_completed_checkpoint_waits_for_terminal_ingest_without_restarting_graph(
    tmp_path: Path,
):
    calls: list[tuple[str, str]] = []
    run_job_calls = 0
    control_status = "running"

    class TrackingCheckpointer:
        async def flush(self, run_id: str) -> bool:
            calls.append(("flush", run_id))
            return True

        def clear_thread(self, run_id: str) -> None:
            calls.append(("clear", run_id))

        async def delete_thread(self, run_id: str) -> None:
            calls.append(("delete", run_id))

    checkpointer = TrackingCheckpointer()

    async def completed_checkpoint_guard(*_args, **_kwargs):
        nonlocal run_job_calls
        run_job_calls += 1
        # Let several enabled heartbeat intervals elapse before completed-state
        # reconciliation returns. The run has not signaled event authority,
        # so no heartbeat may claim the terminal event's source sequence.
        await asyncio.sleep(0.05)
        raise CheckpointReconciliationPendingError(
            "completed checkpoint is awaiting terminal reconciliation"
        )

    async def run_status(_run_id, _settings):
        return control_status

    class ReconciliationWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            self._checkpointer = checkpointer
            return checkpointer

    async def scenario():
        nonlocal control_status
        worker = ReconciliationWorker(
            RuntimeSettings(
                openai_base_url="http://example.test/v1",
                openai_model="deepseek_v4",
                workspace_root=str(tmp_path / "workspaces-terminal-lag"),
                worker_ack_wait_seconds=1.0,
                worker_ack_progress_interval_seconds=0.01,
            ),
            run_job_func=completed_checkpoint_guard,
            run_status_func=run_status,
        )
        payload = (
            b'{"run_id":"run-terminal-lag","thread_id":"thread-1",'
            b'"user_id":"user-1","goal":"do not replay"}'
        )
        first = FakeNATSMessage(payload)
        first_events = CapturingJetStream()
        await _deliver(worker, first, first_events)
        control_status = "succeeded"
        second = FakeNATSMessage(payload)
        second_events = CapturingJetStream()
        await _deliver(worker, second, second_events)
        return first, second, _published_events(first_events), _published_events(second_events)

    first, second, first_events, second_events = asyncio.run(scenario())

    assert run_job_calls == 1
    assert first.acked == 0
    assert first.naked == 1
    assert first_events == []
    assert second.acked == 1
    assert second.naked == 0
    assert [event["event_kind"] for event in second_events] == ["run.worker_skipped"]
    assert calls == [
        ("flush", "run-terminal-lag"),
        ("clear", "run-terminal-lag"),
        ("delete", "run-terminal-lag"),
    ]


def test_worker_periodically_reaps_abandoned_checkpoints():
    class TrackingCheckpointer:
        def __init__(self) -> None:
            self.retentions: list[int] = []
            self.reaped_twice = asyncio.Event()

        async def gc(self, retention_seconds: int) -> int:
            self.retentions.append(retention_seconds)
            if len(self.retentions) >= 2:
                self.reaped_twice.set()
            return 1

    checkpointer = TrackingCheckpointer()

    class CheckpointGCWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            return checkpointer

    async def scenario() -> list[int]:
        settings = RuntimeSettings(checkpoint_retention_seconds=72 * 3600)
        # More often than a deployment may ask for.
        often = settings.model_copy(update={"checkpoint_gc_interval_seconds": 0.01})
        worker = CheckpointGCWorker(often)
        task = asyncio.create_task(worker._checkpoint_gc_loop())
        await asyncio.wait_for(checkpointer.reaped_twice.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return checkpointer.retentions

    assert asyncio.run(scenario())[:2] == [72 * 3600, 72 * 3600]


def test_worker_flushes_then_clears_resumable_checkpoint_from_memory():
    calls: list[tuple[str, str]] = []

    class TrackingCheckpointer:
        async def flush(self, run_id: str) -> bool:
            calls.append(("flush", run_id))
            return True

        def clear_thread(self, run_id: str) -> None:
            calls.append(("clear", run_id))

    worker = NATSDeepAgentsWorker(
        RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
        )
    )
    worker._checkpointer = TrackingCheckpointer()

    asyncio.run(worker._release_checkpointer_thread("run-resumable"))

    assert calls == [("flush", "run-resumable"), ("clear", "run-resumable")]


def test_worker_retains_freshest_runtime_checkpoint_when_flush_fails():
    calls: list[tuple[str, str]] = []

    class FailingFlushCheckpointer:
        async def flush(self, run_id: str) -> bool:
            calls.append(("flush", run_id))
            return False

        def clear_thread(self, run_id: str) -> None:
            calls.append(("clear", run_id))

    worker = NATSDeepAgentsWorker(
        RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
        )
    )
    worker._checkpointer = FailingFlushCheckpointer()

    asyncio.run(worker._release_checkpointer_thread("run-flush-failed"))

    assert calls == [("flush", "run-flush-failed")]


def _deliver_a_long_chat(
    tmp_path: Path, control_url: str
) -> tuple[FakeNATSMessage, list[RunJobEnvelope], list[dict[str, Any]]]:
    """Deliver a job without its messages. Returns it, the jobs an agent got, and the events."""
    started: list[RunJobEnvelope] = []

    async def run_job(job: RunJobEnvelope, *_args: Any, **_kwargs: Any) -> str:
        started.append(job)
        return "ok"

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url=control_url,
        workspace_root=str(tmp_path / "workspaces"),
        worker_id="worker-1",
        worker_ack_progress_interval_seconds=30.0,
    )
    worker = NATSDeepAgentsWorker(settings, run_job_func=run_job)
    message = FakeNATSMessage(
        b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"Go on.",'
        b'"messages_omitted":true}'
    )
    js = CapturingJetStream()
    asyncio.run(_deliver(worker, message, js))
    return message, started, _published_events(js)


def test_worker_with_the_lease_gets_the_chat_that_was_too_long_for_the_queue(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _attempt: 0.002)
    chat = [{"role": "user", "content": "A long story."}, {"role": "user", "content": "Go on."}]

    with ControlPlane() as control:
        not_now = (503, {"error": "the store is not ready"})
        control.plan("GET", "/v2/runs/run-1/job", not_now, (200, {"messages": chat}))
        message, started, _events = _deliver_a_long_chat(tmp_path, control.url)

    assert message.answers == ["ack"]
    assert [(job.goal, job.messages) for job in started] == [("Go on.", chat)]
    asked = [r for r in control.requests if r.path == "/v2/runs/run-1/job"]
    assert [r.headers["X-Ultra-Run-Lease-Token"] for r in asked] == ["lease-1", "lease-1"]


@pytest.mark.parametrize(
    "answer",
    [
        (503, {"error": "the store is not ready"}),
        (401, {"error": "active run lease required"}),
        (200, {"run_id": "run-1", "messages": []}),
    ],
)
def test_worker_with_the_lease_does_not_start_without_the_chat(monkeypatch, tmp_path: Path, answer):
    monkeypatch.setattr(nats_worker_module, "_AUTHORITY_WAIT_SECONDS", 0)

    with ControlPlane() as control:
        control.plan("GET", "/v2/runs/run-1/job", answer)
        message, started, events = _deliver_a_long_chat(tmp_path, control.url)

    assert started == []
    assert events == []
    assert message.acked == 0
    assert [delay > 0 for delay in message.nak_delays] == [True]


def test_worker_without_a_control_plane_does_not_start_a_run_without_its_chat(tmp_path: Path):
    message, started, events = _deliver_a_long_chat(tmp_path, "")

    assert (started, events, message.acked, message.naked) == ([], [], 0, 1)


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
    tmp_path: Path, answer: tuple[int, Any], deleted: bool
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

    with ControlPlane() as control:
        control.plan("DELETE", "/v2/runs/run-1/lease", answer)
        worker = NATSDeepAgentsWorker(
            RuntimeSettings(
                openai_base_url="http://example.test/v1",
                openai_model="deepseek_v4",
                control_base_url=control.url,
                workspace_root=str(workspaces),
                artifact_root=str(artifacts),
                worker_id="worker-1",
            ),
            run_job_func=run_job,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"Draw it."}'
        )
        asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert message.answers == ["ack"]
    assert [folder.exists() for folder in folders] == [not deleted] * 4
    assert of_another_run.exists()


def test_worker_claims_and_releases_control_plane_run_lease_around_compute(tmp_path: Path):
    calls: list[tuple[str, str]] = []
    run_job_kwargs: dict[str, Any] = {}

    async def run_job_returns(*_args, **kwargs):
        calls.append(("run_job", "run-1"))
        run_job_kwargs.update(kwargs)
        return "ok"

    async def acquire_lease(run_id, settings):
        calls.append(("acquire", run_id))
        return ControlPlaneRunLease(
            run_id=run_id,
            worker_id="worker-a",
            lease_token="lease-token-1",
        )

    def renew_lease_sync(lease, settings):
        calls.append(("renew", lease.lease_token))
        return lease

    async def release_lease(lease, settings):
        calls.append(("release", lease.lease_token))

    async def run_status(_run_id, _settings):
        return None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_returns,
            run_status_func=run_status,
            run_lease_func=acquire_lease,
            lease_renew_sync_func=renew_lease_sync,
            release_run_lease_func=release_lease,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"lease"}'
        )
        await _deliver(worker, message, CapturingJetStream())
        return message

    message = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert calls == [
        ("acquire", "run-1"),
        ("run_job", "run-1"),
        ("release", "lease-token-1"),
    ]
    assert run_job_kwargs["run_lease_worker_id"] == "worker-a"
    assert run_job_kwargs["run_lease_token"] == "lease-token-1"


def test_worker_retries_optional_control_plane_lease_before_snapshot_or_compute(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )
    monkeypatch.setattr(
        nats_worker_module,
        "_authority_retry_delay",
        lambda _attempt: 0,
    )
    lease_calls = 0
    snapshot_calls = 0
    compute_calls = 0

    async def acquire_lease(run_id, _settings):
        nonlocal lease_calls
        lease_calls += 1
        if lease_calls <= 2:
            return None
        return ControlPlaneRunLease(run_id, "worker-a", "lease-token")

    async def release_lease(_lease, _settings):
        return None

    class SnapshotWorker(NATSDeepAgentsWorker):
        async def _run_events_snapshot(self, _run_id):
            nonlocal snapshot_calls
            snapshot_calls += 1
            assert lease_calls == 3
            return 0, None

    async def run_job(*_args, **_kwargs):
        nonlocal compute_calls
        compute_calls += 1
        return "ok"

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        worker_id="worker-a",
        workspace_root=str(tmp_path / "workspaces"),
    )
    worker = SnapshotWorker(
        settings,
        run_job_func=run_job,
        run_lease_func=acquire_lease,
        release_run_lease_func=release_lease,
    )
    message = FakeNATSMessage(
        b'{"run_id":"run-lease-retry","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )

    asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert lease_calls == 3
    assert snapshot_calls == 1
    assert compute_calls == 1
    assert message.acked == 1
    assert message.naked == 0


def test_worker_retries_required_transient_lease_failure_in_same_delivery(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )
    monkeypatch.setattr(nats_worker_module, "_authority_retry_delay", lambda _: 0.002)
    calls = 0

    async def acquire_lease(run_id, _settings):
        nonlocal calls
        calls += 1
        if calls <= 6:
            raise Unavailable(None, "connection refused")
        return ControlPlaneRunLease(run_id, "worker-a", "lease-token")

    async def release_lease(_lease, _settings):
        return None

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_run_lease_required=True,
        worker_id="worker-a",
        workspace_root=str(tmp_path / "workspaces"),
        worker_ack_progress_interval_seconds=0.001,
    )
    worker = NATSDeepAgentsWorker(
        settings,
        run_job_func=lambda *_args, **_kwargs: asyncio.sleep(0, result="ok"),
        run_lease_func=acquire_lease,
        release_run_lease_func=release_lease,
    )
    message = FakeNATSMessage(
        b'{"run_id":"run-required-lease","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )

    asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert calls == 7
    assert message.extended > 0
    assert message.acked == 1
    assert message.naked == 0


def test_worker_rejects_nonretryable_required_lease_failure_without_compute(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )
    lease_calls = 0
    compute_calls = 0

    async def acquire_lease(_run_id, _settings):
        nonlocal lease_calls
        lease_calls += 1
        raise Refused(401, "unauthorized")

    async def run_job(*_args, **_kwargs):
        nonlocal compute_calls
        compute_calls += 1
        return "unsafe"

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_run_lease_required=True,
        worker_id="worker-a",
        workspace_root=str(tmp_path / "workspaces"),
    )
    worker = NATSDeepAgentsWorker(
        settings,
        run_job_func=run_job,
        run_lease_func=acquire_lease,
    )
    message = FakeNATSMessage(
        b'{"run_id":"run-lease-auth","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )
    js = CapturingJetStream()

    asyncio.run(_deliver(worker, message, js))

    assert lease_calls == 1
    assert compute_calls == 0
    assert message.acked == 0
    assert message.naked == 1
    assert _published_events(js) == []


@pytest.mark.parametrize(
    "lease",
    [
        ControlPlaneRunLease("wrong-run", "worker-a", "token"),
        ControlPlaneRunLease("run-malformed-lease", "wrong-worker", "token"),
        ControlPlaneRunLease("run-malformed-lease", "worker-a", ""),
        ControlPlaneRunLease("run-malformed-lease", "worker-a", 123),
    ],
)
def test_worker_rejects_malformed_or_mismatched_lease_authority(
    monkeypatch,
    tmp_path: Path,
    lease,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )

    async def acquire_lease(_run_id, _settings):
        return lease

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        worker_id="worker-a",
        workspace_root=str(tmp_path / "workspaces"),
    )
    worker = NATSDeepAgentsWorker(settings, run_lease_func=acquire_lease)
    message = FakeNATSMessage(
        b'{"run_id":"run-malformed-lease","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
    )
    js = CapturingJetStream()

    asyncio.run(_deliver(worker, message, js))

    assert message.acked == 0
    assert message.naked == 1
    assert _published_events(js) == []


def test_worker_releases_late_lease_despite_repeated_cancellation(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )
    acquisition_started = threading.Event()
    grant_lease = threading.Event()
    release_started = threading.Event()
    finish_release = threading.Event()
    lease_requests: list[tuple[str, str | None]] = []
    deleted: list[str] = []
    compute_calls = 0

    def request_lease() -> ControlPlaneRunLease:
        lease_requests.append(("POST", None))
        acquisition_started.set()
        assert grant_lease.wait(timeout=1.0)
        return ControlPlaneRunLease("run-late-lease", "worker-a", "late-token")

    def request_release(lease: ControlPlaneRunLease) -> None:
        lease_requests.append(("DELETE", lease.lease_token))
        release_started.set()
        assert finish_release.wait(timeout=1.0)

    class CleanupTrackingWorker(NATSDeepAgentsWorker):
        async def _delete_checkpointer_thread(self, run_id):
            deleted.append(run_id)

    async def run_job(*_args, **_kwargs):
        nonlocal compute_calls
        compute_calls += 1
        return "unsafe"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
        )
        worker = CleanupTrackingWorker(
            settings,
            run_job_func=run_job,
            run_lease_func=lambda _run_id, _settings: asyncio.to_thread(request_lease),
            release_run_lease_func=lambda lease, _settings: asyncio.to_thread(
                request_release, lease
            ),
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-late-lease","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
        )
        js = CapturingJetStream()
        task = asyncio.create_task(_deliver(worker, message, js))
        async with asyncio.timeout(1.0):
            while not acquisition_started.is_set():
                await asyncio.sleep(0)
        worker.loop.stopping = True
        task.cancel()
        await asyncio.sleep(0)
        # Repeated shutdown/cancel signals while the retained POST is still in
        # flight must not cancel its cleanup waiter or leak the returned lease.
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        grant_lease.set()
        async with asyncio.timeout(1.0):
            while not release_started.is_set():
                await asyncio.sleep(0)
        # The compensating DELETE is also a to_thread call and needs the same
        # protection from repeated cancellation.
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        finish_release.set()
        await asyncio.wait_for(task, timeout=1.0)
        return worker, message, js

    worker, message, js = asyncio.run(scenario())

    assert compute_calls == 0
    assert _published_events(js) == []
    assert lease_requests == [("POST", None), ("DELETE", "late-token")]
    assert deleted == []
    assert message.acked == 0
    assert message.naked == 1
    assert message.nak_delays == [3.0]
    lock = try_acquire_run_lock(worker.settings, "run-late-lease")
    assert lock is not None
    lock.release()


def test_worker_naks_when_control_plane_run_lease_is_held(tmp_path: Path):
    calls = 0

    async def run_job_should_not_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    async def acquire_lease(_run_id, _settings):
        raise Conflict(409, "run already leased")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_should_not_start,
            run_lease_func=acquire_lease,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"lease"}'
        )
        await _deliver(worker, message, CapturingJetStream())
        return message

    message = asyncio.run(scenario())

    assert calls == 0
    assert message.acked == 0
    assert message.naked == 1
    assert message.nak_delays == [30.0]


def test_worker_naks_and_stops_compute_when_control_plane_run_lease_is_lost(tmp_path: Path):
    calls: list[str] = []
    compute_cancelled = asyncio.Event()

    async def long_running_run_job(*_args, **_kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            compute_cancelled.set()
            raise

    async def acquire_lease(run_id, settings):
        calls.append(f"acquire:{run_id}")
        return ControlPlaneRunLease(
            run_id=run_id,
            worker_id="worker-a",
            lease_token="lease-token-1",
        )

    def renew_lost_lease_sync(lease, settings):
        # Called from the keepalive thread; a 409 means the run was handed to
        # another worker and this worker must stop.
        calls.append(f"renew:{lease.lease_token}")
        raise Conflict(409, "lease moved to another worker")

    async def release_lease(lease, settings):
        calls.append(f"release:{lease.lease_token}")

    async def run_status(_run_id, _settings):
        return None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_wait_seconds=1.0,
            worker_ack_progress_interval_seconds=0.01,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=long_running_run_job,
            run_status_func=run_status,
            run_lease_func=acquire_lease,
            lease_renew_sync_func=renew_lost_lease_sync,
            release_run_lease_func=release_lease,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"lease"}'
        )
        js = CapturingJetStream()
        await asyncio.wait_for(_deliver(worker, message, js), timeout=2.0)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert compute_cancelled.is_set()
    assert calls == ["acquire:run-1", "renew:lease-token-1", "release:lease-token-1"]
    assert message.acked == 0
    assert message.naked == 1
    assert message.nak_delays == [1.0]
    # Lease lost -> NAK so another worker picks the run up; this worker must NOT
    # publish any terminal event. Best-effort progress heartbeats may have fired
    # before the loop-independent keepalive observed the 409, which is fine.
    terminal_kinds = {"run.completed", "run.failed", "run.canceled", "run.skipped"}
    assert terminal_kinds.isdisjoint(event["event_kind"] for event in events)


def test_worker_without_the_lease_says_nothing_about_a_canceled_run(tmp_path: Path):
    message = FakeNATSMessage(
        b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"lease"}'
    )

    async def run_job(*_args, **_kwargs):
        worker._canceled_run_reasons["run-1"] = "user stop"
        await asyncio.Event().wait()

    async def acquire_lease(run_id, settings):
        return ControlPlaneRunLease(run_id, settings.worker_id, "token-1")

    async def release_lease(_lease, _settings):
        pass

    def renew_lease(_lease, _settings):
        if worker._canceled_run_reasons:
            raise Conflict(409, "lease moved to another worker")

    worker = NATSDeepAgentsWorker(
        RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0.01,
        ),
        run_job_func=run_job,
        run_lease_func=acquire_lease,
        lease_renew_sync_func=renew_lease,
        release_run_lease_func=release_lease,
    )
    js = CapturingJetStream()

    asyncio.run(asyncio.wait_for(_deliver(worker, message, js), timeout=5))

    assert _published_events(js) == []
    assert message.answers == ["nak 1.0"]


def test_worker_keeps_computing_through_transient_lease_renewal_outage(tmp_path: Path):
    # A control-plane replica restart must not abort hours of compute: the
    # stored lease stays valid for its TTL, so failed renewals are retried
    # until the validity window closes instead of cancelling the job.
    renewal_attempts = 0
    renewals_seen = asyncio.Event()

    async def long_running_run_job(*_args, **_kwargs):
        await asyncio.wait_for(renewals_seen.wait(), timeout=2.0)
        return "completed despite renewal outage"

    async def acquire_lease(run_id, settings):
        return ControlPlaneRunLease(
            run_id=run_id,
            worker_id="worker-a",
            lease_token="lease-token-1",
        )

    def renew_unreachable_lease_sync(lease, settings):
        nonlocal renewal_attempts
        renewal_attempts += 1
        if renewal_attempts >= 3:
            renewals_seen.set()
        # Transient outage (control-plane replica restart): NOT a 409, so the
        # keepalive keeps the run alive on the still-valid lease and retries.
        raise Unavailable(None, "connection refused")

    async def release_lease(lease, settings):
        return None

    async def run_status(_run_id, _settings):
        return None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_wait_seconds=1.0,
            worker_ack_progress_interval_seconds=0.01,
            control_run_lease_ttl_seconds=600.0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=long_running_run_job,
            run_status_func=run_status,
            run_lease_func=acquire_lease,
            lease_renew_sync_func=renew_unreachable_lease_sync,
            release_run_lease_func=release_lease,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"lease"}'
        )
        js = CapturingJetStream()
        await asyncio.wait_for(_deliver(worker, message, js), timeout=3.0)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert renewal_attempts >= 3
    assert message.acked == 1
    assert message.naked == 0
    assert "run.completed" in [event["event_kind"] for event in events]


def test_worker_publishes_run_heartbeat_during_silent_long_running_compute():
    async def scenario():
        js = HeartbeatCapturingJetStream()

        async def long_running_run_job(*_args, **kwargs):
            kwargs["on_event_emission_ready"]()
            await asyncio.wait_for(js.heartbeat_seen.wait(), timeout=1.0)
            return "finished after heartbeat"

        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_wait_seconds=1.0,
            worker_ack_progress_interval_seconds=0.01,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=long_running_run_job)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"silent compute"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert message.naked == 0
    assert events[0]["event_kind"] == "run.heartbeat"
    assert events[0]["event_id"] == "evt_run-1_worker_heartbeat_000001"
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == "finished after heartbeat"
    sequences = [event["sequence"] for event in events]
    assert sequences == sorted(sequences)
    assert len(sequences) == len(set(sequences))


def test_resumed_worker_heartbeat_id_uses_the_seeded_sequence_floor():
    class ResumedWorker(NATSDeepAgentsWorker):
        async def _run_events_snapshot(self, run_id: str):
            assert run_id == "run-resumed"
            return 42, None

    async def scenario():
        js = HeartbeatCapturingJetStream()

        async def long_running_run_job(*_args, **kwargs):
            kwargs["on_event_emission_ready"]()
            await asyncio.wait_for(js.heartbeat_seen.wait(), timeout=1.0)
            return "finished after resumed heartbeat"

        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_wait_seconds=1.0,
            worker_ack_progress_interval_seconds=0.01,
        )
        worker = ResumedWorker(settings, run_job_func=long_running_run_job)
        message = FakeNATSMessage(
            b'{"run_id":"run-resumed","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js), _published_headers(js)

    message, events, headers = asyncio.run(scenario())

    assert message.acked == 1
    assert events[0]["event_kind"] == "run.heartbeat"
    assert events[0]["sequence"] == 43
    assert events[0]["event_id"] == "evt_run-resumed_worker_heartbeat_000043"
    assert headers[0]["Nats-Msg-Id"] == "event:evt_run-resumed_worker_heartbeat_000043"


def test_worker_posts_control_plane_heartbeats_around_compute(tmp_path: Path):
    path = "/v2/workers/heartbeat"

    async def run_job_returns(*_args, **_kwargs):
        [heartbeat] = control.sent("POST", path)
        assert heartbeat["status"] == "busy"
        return "ok"

    with ControlPlane() as control:
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url=control.url,
            workspace_root=str(tmp_path / "workspaces"),
            worker_id="worker-test-1",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=run_job_returns)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"heartbeat"}'
        )
        asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert message.acked == 1
    heartbeats = control.sent("POST", path)
    assert [(h["worker_id"], h["status"], h["current_run_id"]) for h in heartbeats] == [
        ("worker-test-1", "busy", "run-1"),
        ("worker-test-1", "idle", None),
    ]
    assert [h["metadata"] for h in heartbeats] == [
        {"active_tasks": 1, "max_concurrency": 64},
        {"active_tasks": 0, "max_concurrency": 64},
    ]


def test_worker_naks_job_when_fallback_failed_event_publish_fails():
    async def failing_run_job(*_args, **_kwargs):
        raise RuntimeError("agent failed")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=failing_run_job)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"fail"}'
        )
        await _deliver(worker, message, FailingJetStream())
        return message

    message = asyncio.run(scenario())

    assert message.acked == 0
    assert message.naked == 1


def test_worker_naks_job_when_event_publish_fails():
    async def run_job_that_publishes(*_args, **kwargs):
        await kwargs["publish_event"](
            {
                "event_id": "evt-run-1-started",
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.started",
                "payload": {},
            }
        )
        return "ok"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=run_job_that_publishes)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"publish"}'
        )
        await _deliver(worker, message, FailingJetStream())
        return message

    message = asyncio.run(scenario())

    assert message.acked == 0
    assert message.naked == 1


def test_worker_naks_duplicate_delivery_for_active_run_without_starting_second_compute():
    async def scenario():
        calls = 0
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def blocking_run_job(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                await release_first.wait()
            return "ok"

        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=30.0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=blocking_run_job)
        first_message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )
        duplicate_message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )
        first_task = asyncio.create_task(_deliver(worker, first_message, CapturingJetStream()))
        await asyncio.wait_for(first_started.wait(), timeout=1.0)

        await _deliver(worker, duplicate_message, CapturingJetStream())
        release_first.set()
        await asyncio.wait_for(first_task, timeout=1.0)

        return calls, first_message, duplicate_message

    calls, first_message, duplicate_message = asyncio.run(scenario())

    assert calls == 1
    assert first_message.acked == 1
    assert first_message.naked == 0
    assert duplicate_message.acked == 0
    assert duplicate_message.naked == 1
    assert duplicate_message.nak_delays == [30.0]


def test_worker_naks_cross_worker_duplicate_delivery_for_locked_run(tmp_path: Path):
    async def scenario():
        calls = 0
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def blocking_run_job(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                await release_first.wait()
            return "ok"

        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=30.0,
        )
        first_worker = NATSDeepAgentsWorker(settings, run_job_func=blocking_run_job)
        second_worker = NATSDeepAgentsWorker(settings, run_job_func=blocking_run_job)
        first_message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )
        duplicate_message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )

        first_task = asyncio.create_task(
            _deliver(first_worker, first_message, CapturingJetStream())
        )
        await asyncio.wait_for(first_started.wait(), timeout=1.0)

        await _deliver(second_worker, duplicate_message, CapturingJetStream())
        release_first.set()
        await asyncio.wait_for(first_task, timeout=1.0)

        return calls, first_message, duplicate_message

    calls, first_message, duplicate_message = asyncio.run(scenario())

    assert calls == 1
    assert first_message.acked == 1
    assert first_message.naked == 0
    assert duplicate_message.acked == 0
    assert duplicate_message.naked == 1
    assert duplicate_message.nak_delays == [30.0]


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


def _worker_with_a_long_run(tmp_path: Path) -> tuple[NATSDeepAgentsWorker, asyncio.Event]:
    started = asyncio.Event()

    async def run_job(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
    )
    return NATSDeepAgentsWorker(settings, run_job_func=run_job), started


def test_worker_shutdown_naks_active_job_without_marking_user_canceled(tmp_path: Path):
    message = FakeNATSMessage(
        b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
    )
    server = NATS(message)
    worker, started = _worker_with_a_long_run(tmp_path)

    _run_forever_with(worker, server, started.wait)

    # The delay outlasts the last request for a job of the worker that stops. Sent again
    # at once, the job would come back to that worker and be lost until its deadline.
    assert message.answers == ["nak 3.0"]
    assert server.published == []


@pytest.mark.parametrize("window", ["busy_heartbeat", "snapshot"])
def test_worker_shutdown_during_authority_startup_retains_checkpoint_and_redelivers(
    monkeypatch,
    tmp_path: Path,
    window,
):
    monkeypatch.setattr(
        NATSDeepAgentsWorker,
        "_acquire_run_lease_for_delivery",
        _REAL_ACQUIRE_RUN_LEASE_FOR_DELIVERY,
    )
    entered = asyncio.Event()
    released: list[str] = []
    deleted: list[str] = []
    compute_calls = 0

    async def acquire_lease(run_id, _settings):
        return ControlPlaneRunLease(run_id, "worker-a", "current-token")

    async def release_lease(lease, _settings):
        released.append(lease.lease_token)

    async def run_status(_run_id, _settings):
        return None

    class WindowWorker(NATSDeepAgentsWorker):
        async def _post_worker_heartbeat(
            self,
            status,
            *,
            current_run_id=None,
            metadata=None,
        ):
            if window == "busy_heartbeat" and status == "busy":
                entered.set()
                await asyncio.Event().wait()

        async def _run_events_snapshot(self, _run_id):
            if window == "snapshot":
                entered.set()
                await asyncio.Event().wait()
            return 0, None

        async def _delete_checkpointer_thread(self, run_id):
            deleted.append(run_id)

    async def run_job(*_args, **_kwargs):
        nonlocal compute_calls
        compute_calls += 1
        return "unsafe"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            control_base_url="http://control.test",
            worker_id="worker-a",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = WindowWorker(
            settings,
            run_job_func=run_job,
            run_status_func=run_status,
            run_lease_func=acquire_lease,
            release_run_lease_func=release_lease,
        )
        message = FakeNATSMessage(
            b'{"run_id":"run-startup-cancel","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
        )
        js = CapturingJetStream()
        task = asyncio.create_task(_deliver(worker, message, js))
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        worker.loop.stopping = True
        task.cancel()
        await asyncio.wait_for(task, timeout=1.0)
        return worker, message, js

    worker, message, js = asyncio.run(scenario())

    assert compute_calls == 0
    assert _published_events(js) == []
    assert message.acked == 0
    assert message.naked == 1
    assert message.nak_delays == [3.0]
    assert deleted == []
    assert released == ["current-token"]
    assert worker._active_tasks == {}
    lock = try_acquire_run_lock(worker.settings, "run-startup-cancel")
    assert lock is not None
    lock.release()


def test_worker_saves_the_checkpoint_before_it_releases_the_lease(tmp_path: Path):
    steps: list[str] = []

    class Checkpointer:
        async def flush(self, _run_id):
            steps.append("checkpoint saved")
            return True

    class Delivery(FakeNATSMessage):
        def _answer(self, answer):
            steps.append(answer)

    async def run_job(*_args, **_kwargs):
        raise EventPublishError("NATS is away")

    async def acquire_lease(run_id, settings):
        return ControlPlaneRunLease(run_id, settings.worker_id, "token-1")

    async def release_lease(_lease, _settings):
        steps.append("lease released")

    async def scenario():
        worker = NATSDeepAgentsWorker(
            RuntimeSettings(
                openai_base_url="http://example.test/v1",
                openai_model="deepseek_v4",
                control_base_url="http://control.test",
                workspace_root=str(tmp_path / "workspaces"),
                worker_ack_progress_interval_seconds=30.0,
            ),
            run_job_func=run_job,
            run_lease_func=acquire_lease,
            release_run_lease_func=release_lease,
        )
        worker._checkpointer = Checkpointer()
        message = Delivery(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"resume"}'
        )
        await _deliver(worker, message, CapturingJetStream())

    asyncio.run(scenario())

    # The next worker starts from what this one has saved.
    assert steps == ["checkpoint saved", "lease released", "nak 30.0"]


@pytest.mark.parametrize(("who_cancels", "answer"), [("user", "ack"), ("shutdown", "nak 3.0")])
def test_worker_gives_back_the_lease_when_a_cancel_comes_during_the_clean_up(
    tmp_path: Path, who_cancels: str, answer: str
):
    cleaning_up = asyncio.Event()
    go_on = asyncio.Event()
    released: list[str] = []

    class SlowWorker(NATSDeepAgentsWorker):
        async def _post_worker_heartbeat(self, status, *, current_run_id=None):
            if status == "idle":
                cleaning_up.set()
                await go_on.wait()

    async def run_job(*_args, **_kwargs):
        return "done"

    async def acquire_lease(run_id, settings):
        return ControlPlaneRunLease(run_id, settings.worker_id, "token-1")

    async def release_lease(lease, _settings):
        released.append(lease.lease_token)

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        workspace_root=str(tmp_path / "workspaces"),
    )
    message = FakeNATSMessage(
        b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"done"}'
    )

    async def scenario():
        worker = SlowWorker(
            settings,
            run_job_func=run_job,
            run_lease_func=acquire_lease,
            release_run_lease_func=release_lease,
        )
        js = CapturingJetStream()
        delivery = asyncio.create_task(_deliver(worker, message, js))
        await asyncio.wait_for(cleaning_up.wait(), timeout=5)
        if who_cancels == "user":
            await worker._handle_cancel_payload({"run_id": "run-1"})
        else:
            worker.loop.stopping = True
            delivery.cancel()
        await asyncio.sleep(0.01)
        go_on.set()
        await asyncio.wait_for(delivery, timeout=5)
        return _published_events(js)

    events = asyncio.run(scenario())

    assert released == ["token-1"]
    assert [event["event_kind"] for event in events] == ["run.completed"]
    assert message.answers == [answer]
    lock = try_acquire_run_lock(settings, "run-1")
    assert lock is not None
    lock.release()


def test_worker_cancels_the_run_that_a_cancel_message_names(tmp_path: Path):
    message = FakeNATSMessage(
        b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
    )
    server = NATS(message)
    worker, started = _worker_with_a_long_run(tmp_path)

    async def scenario() -> None:
        await started.wait()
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
    started = asyncio.Event()

    async def blocking_run_job(*_args, **kwargs):
        await kwargs["publish_event"](
            {
                "event_id": "evt-run-1-started",
                "sequence": 3,
                "run_id": "run-1",
                "thread_id": "thread-1",
                "event_kind": "run.started",
                "payload": {},
            }
        )
        started.set()
        await asyncio.Event().wait()

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=blocking_run_job)
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"wait"}'
        )
        js = CapturingJetStream()
        task = asyncio.create_task(_deliver(worker, message, js))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await worker._handle_cancel_payload({"run_id": "run-1", "reason": "user stop"})
        await asyncio.wait_for(task, timeout=1.0)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert message.acked == 1
    assert events[-1]["event_kind"] == "run.canceled"
    assert events[-1]["event_id"] == "evt_run-1_canceled"
    assert events[-1]["sequence"] == 4
    assert events[-1]["payload"]["reason"] == "user stop"


def test_worker_does_not_start_previously_canceled_run():
    calls = 0

    async def run_job_should_not_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(settings, run_job_func=run_job_should_not_start)
        js = CapturingJetStream()
        await worker._handle_cancel_payload({"run_id": "run-1", "reason": "pre-canceled"})
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"skip"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert calls == 0
    assert message.acked == 1
    assert events[-1]["event_kind"] == "run.canceled"
    assert events[-1]["event_id"] == "evt_run-1_canceled"


def test_worker_acks_terminal_control_plane_run_without_starting_compute():
    calls = 0
    deleted: list[str] = []

    async def run_job_should_not_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    async def terminal_status(_run_id, _settings):
        return "canceled"

    class CleanupWorker(NATSDeepAgentsWorker):
        async def _delete_checkpointer_thread(self, run_id):
            deleted.append(run_id)

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=0,
        )
        worker = CleanupWorker(
            settings,
            run_job_func=run_job_should_not_start,
            run_status_func=terminal_status,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"skip"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert calls == 0
    assert message.acked == 1
    assert message.naked == 0
    assert deleted == ["run-1"]
    assert len(events) == 1
    _assert_worker_skipped_event(
        events[0],
        run_id="run-1",
        thread_id="thread-1",
        control_status="canceled",
        stage="initial_status_check",
    )


def test_fresh_worker_initializes_checkpoint_store_after_terminal_ack_for_cleanup():
    calls: list[tuple[str, str]] = []

    async def terminal_status(_run_id, _settings):
        return "succeeded"

    async def run_job_should_not_start(*_args, **_kwargs):
        raise AssertionError("terminal redelivery must not restart compute")

    class CleanupCheckpointer:
        async def delete_thread(self, run_id: str) -> None:
            assert message.acked == 1, "checkpoint deletion must remain ACK-after-confirmation"
            calls.append(("delete", run_id))

    checkpointer = CleanupCheckpointer()

    class FreshWorker(NATSDeepAgentsWorker):
        async def _ensure_checkpointer(self):
            assert self._checkpointer is None
            calls.append(("initialize", "run-terminal-fresh"))
            self._checkpointer = checkpointer
            return checkpointer

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        worker_ack_progress_interval_seconds=0,
    )
    worker = FreshWorker(
        settings,
        run_job_func=run_job_should_not_start,
        run_status_func=terminal_status,
    )
    message = FakeNATSMessage(
        b'{"run_id":"run-terminal-fresh","thread_id":"thread-1",'
        b'"user_id":"user-1","goal":"do not replay"}'
    )

    asyncio.run(_deliver(worker, message, CapturingJetStream()))

    assert message.acked == 1
    assert message.naked == 0
    assert calls == [
        ("initialize", "run-terminal-fresh"),
        ("delete", "run-terminal-fresh"),
    ]


def test_the_lock_of_a_run_is_not_in_the_folder_that_its_code_can_write(tmp_path: Path):
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path),
    )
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


def test_worker_rechecks_control_plane_status_after_acquiring_run_lock(tmp_path: Path):
    calls = 0
    statuses = iter([None, "canceled"])

    async def run_job_should_not_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    async def status_changes_after_first_check(_run_id, _settings):
        return next(statuses)

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_should_not_start,
            run_status_func=status_changes_after_first_check,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"skip"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert calls == 0
    assert message.acked == 1
    assert message.naked == 0
    assert len(events) == 1
    _assert_worker_skipped_event(
        events[0],
        run_id="run-1",
        thread_id="thread-1",
        control_status="canceled",
        stage="pre_compute_recheck",
    )


def test_worker_starts_compute_when_initial_control_status_lookup_fails(tmp_path: Path):
    calls = 0

    async def run_job_should_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return "ok"

    async def status_lookup_fails(_run_id, _settings):
        raise RuntimeError("control plane temporarily unavailable")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_should_start,
            run_status_func=status_lookup_fails,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"keep going"}'
        )
        await _deliver(worker, message, js)
        return message

    message = asyncio.run(scenario())

    assert calls == 1
    assert message.acked == 1
    assert message.naked == 0


def test_worker_starts_compute_when_rechecked_control_status_lookup_fails(tmp_path: Path):
    calls = 0
    status_calls = 0

    async def run_job_should_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return "ok"

    async def status_lookup_fails_on_recheck(_run_id, _settings):
        nonlocal status_calls
        status_calls += 1
        if status_calls == 1:
            return None
        raise RuntimeError("control plane temporarily unavailable")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_should_start,
            run_status_func=status_lookup_fails_on_recheck,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"keep going"}'
        )
        await _deliver(worker, message, js)
        return message

    message = asyncio.run(scenario())

    assert calls == 1
    assert status_calls == 2
    assert message.acked == 1
    assert message.naked == 0


def test_worker_status_monitor_cancels_active_run_when_control_plane_becomes_terminal(
    tmp_path: Path,
):
    started = asyncio.Event()
    status_calls = 0

    async def blocking_run_job(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    async def status_becomes_canceled(_run_id, _settings):
        nonlocal status_calls
        status_calls += 1
        if started.is_set() and status_calls >= 3:
            return "canceled"
        return None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
            control_status_poll_interval_seconds=0.01,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=blocking_run_job,
            run_status_func=status_becomes_canceled,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert started.is_set()
    assert message.acked == 1
    assert message.naked == 0
    assert events[-1]["event_kind"] == "run.canceled"
    assert events[-1]["event_id"] == "evt_run-1_canceled"


@pytest.mark.parametrize("terminal_status", ["failed", "succeeded", "not_found"])
def test_worker_status_monitor_stops_without_publishing_cancel_for_non_cancel_terminal_status(
    tmp_path: Path,
    terminal_status: str,
):
    started = asyncio.Event()
    status_calls = 0

    async def blocking_run_job(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    async def status_becomes_terminal(_run_id, _settings):
        nonlocal status_calls
        status_calls += 1
        if started.is_set() and status_calls >= 3:
            return terminal_status
        return None

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            worker_ack_progress_interval_seconds=0,
            control_status_poll_interval_seconds=0.01,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=blocking_run_job,
            run_status_func=status_becomes_terminal,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-1","thread_id":"thread-1","user_id":"user-1","goal":"long"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert started.is_set()
    assert message.acked == 1
    assert message.naked == 0
    assert len(events) == 1
    _assert_worker_skipped_event(
        events[0],
        run_id="run-1",
        thread_id="thread-1",
        control_status=terminal_status,
        stage="status_monitor",
    )


def test_worker_acks_missing_control_plane_run_without_starting_compute():
    calls = 0

    async def run_job_should_not_start(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    async def missing_status(_run_id, _settings):
        return "not_found"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            worker_ack_progress_interval_seconds=0,
        )
        worker = NATSDeepAgentsWorker(
            settings,
            run_job_func=run_job_should_not_start,
            run_status_func=missing_status,
        )
        js = CapturingJetStream()
        message = FakeNATSMessage(
            b'{"run_id":"run-missing","thread_id":"thread-1","user_id":"user-1","goal":"stale"}'
        )
        await _deliver(worker, message, js)
        return message, _published_events(js)

    message, events = asyncio.run(scenario())

    assert calls == 0
    assert message.acked == 1
    assert message.naked == 0
    assert len(events) == 1
    _assert_worker_skipped_event(
        events[0],
        run_id="run-missing",
        thread_id="thread-1",
        control_status="not_found",
        stage="initial_status_check",
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"not-json",
        b'{"thread_id":"thread-1","user_id":"user-1","goal":"no run"}',
    ],
)
def test_worker_drops_a_job_that_no_try_can_run(payload: bytes):
    message = FakeNATSMessage(payload)
    worker = NATSDeepAgentsWorker(
        RuntimeSettings(openai_base_url="http://example.test/v1", openai_model="deepseek_v4")
    )

    asyncio.run(_deliver(worker, message, FailingJetStream()))

    assert message.answers == ["term"]
