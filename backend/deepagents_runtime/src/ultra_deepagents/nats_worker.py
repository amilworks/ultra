from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import functools
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any, TypeVar

from nats.aio.client import Client
from nats.js.api import AckPolicy, ConsumerConfig

from ultra_deepagents.code_execution.cleanup import (
    kill_sandbox_containers_for_run,
    reap_orphaned_sandbox_containers,
)
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context_tools import clear_steer_file_authorizations
from ultra_deepagents.control_plane import Conflict, ControlPlaneError, Unavailable, is_temporary
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.run_control import (
    CONTROL_PLANE_RUN_NOT_FOUND_STATUS,
    ControlPlaneRunLease,
    acquire_control_plane_run_lease,
    fetch_control_plane_run_events_snapshot,
    fetch_control_plane_run_status,
    fetch_control_plane_user_profile,
    job_user_id,
    release_control_plane_run_lease,
    renew_control_plane_run_lease,
)
from ultra_deepagents.runner import CheckpointReconciliationPendingError, RunEventSequencer, run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.worker.heartbeat import Heartbeat
from ultra_deepagents.worker.lease import LeaseKeepalive, renewal_interval
from ultra_deepagents.worker.loop import Ack, Delivery, Drop, Outcome, Retry, WorkerLoop, finish
from ultra_deepagents.worker.process import run_worker

logger = logging.getLogger(__name__)

T = TypeVar("T")

TERMINAL_CONTROL_PLANE_RUN_STATUSES = {"succeeded", "failed", "canceled"}
SKIP_CONTROL_PLANE_RUN_STATUSES = {
    *TERMINAL_CONTROL_PLANE_RUN_STATUSES,
    CONTROL_PLANE_RUN_NOT_FOUND_STATUS,
}
CONTROL_PLANE_STATUSES_WITH_AUTHORITATIVE_TERMINAL_EVENT = {
    "succeeded",
    "failed",
    CONTROL_PLANE_RUN_NOT_FOUND_STATUS,
}
WORKER_TERMINAL_EVENT_KINDS = {"run.completed", "run.failed", "run.canceled"}


class EventPublishError(RuntimeError):
    pass


class RunAuthorityUnavailableError(RuntimeError):
    """Durable run authority could not be established safely."""


WorkerHeartbeatFunc = Callable[..., Awaitable[None]]


class RunLock:
    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def release(self) -> None:
        with contextlib.suppress(Exception):
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        with contextlib.suppress(Exception):
            self._handle.close()


# How long a job waits for the control plane before it goes back to the queue.
_AUTHORITY_WAIT_SECONDS = 300.0


def _authority_retry_delay(attempt: int) -> float:
    """5, 10, 20 and then always 30 seconds, more or less, so that workers do not ask in step."""
    return min(5.0 * 2.0 ** (attempt - 1), 30.0) * random.uniform(0.8, 1.2)


async def _until_answered(run_id: str, what: str, ask: Callable[[], Awaitable[T]]) -> T:
    """Ask the control plane for something that a run may not start without.

    Trouble that can pass is waited out here. A job that goes back to the queue instead uses up one
    of its deliveries.
    """
    started = time.monotonic()
    attempt = 0
    while True:
        try:
            return await ask()
        except Conflict:
            raise
        except Exception as error:
            attempt += 1
            # A new run can be unknown to the control plane for a moment.
            can_pass = isinstance(error, ControlPlaneError) and (
                is_temporary(error) or error.status == 404
            )
            if not can_pass or time.monotonic() - started >= _AUTHORITY_WAIT_SECONDS:
                raise RunAuthorityUnavailableError(
                    f"no {what} from the control plane after {attempt} attempts"
                ) from error
            if attempt == 1:
                logger.warning(
                    "A run waits for the control plane.",
                    extra={"run_id": run_id, "waits_for": what, "error": str(error)},
                )
        await asyncio.sleep(_authority_retry_delay(attempt))


def _checked_lease(
    lease: ControlPlaneRunLease | None, run_id: str, worker_id: str
) -> ControlPlaneRunLease:
    if lease is None:
        raise Unavailable(None, "No lease was given")
    if (
        (lease.run_id, lease.worker_id) != (run_id, worker_id)
        or not isinstance(lease.lease_token, str)
        or not lease.lease_token.strip()
    ):
        raise RunAuthorityUnavailableError("the lease is not one for this worker and this run")
    return lease


def build_job_consumer_config(settings: RuntimeSettings) -> ConsumerConfig:
    return ConsumerConfig(
        durable_name=settings.nats_worker_durable,
        filter_subject=settings.nats_jobs_subject,
        ack_policy=AckPolicy.EXPLICIT,
        ack_wait=settings.worker_ack_wait_seconds,
        max_deliver=settings.worker_max_deliver,
        max_ack_pending=settings.worker_max_concurrency,
    )


def job_ack_extension_interval(settings: RuntimeSettings) -> float:
    ack_wait_seconds = max(0.1, float(settings.worker_ack_wait_seconds))
    safe_ceiling = max(0.1, ack_wait_seconds / 2.0)
    configured_interval = float(settings.worker_ack_progress_interval_seconds)
    if configured_interval <= 0:
        return safe_ceiling
    return min(configured_interval, safe_ceiling)


def active_duplicate_redelivery_delay(settings: RuntimeSettings) -> float:
    interval = job_ack_extension_interval(settings)
    if interval > 0:
        return interval
    return 1.0


def try_acquire_run_lock(settings: RuntimeSettings, run_id: str) -> RunLock | None:
    workspace_dir = Path(settings.workspace_root).expanduser() / run_id
    workspace_dir.mkdir(parents=True, exist_ok=True)
    handle = (workspace_dir / "run.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return None
        raise
    return RunLock(handle)


async def post_control_plane_worker_heartbeat(
    settings: RuntimeSettings,
    *,
    status: str,
    current_run_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    heartbeat = Heartbeat(
        settings,
        worker_id=settings.worker_id,
        worker_kind=settings.worker_kind,
        metadata=lambda: metadata or {},
    )
    await asyncio.to_thread(heartbeat.send, status, current_run_id)


async def fetch_job_messages(
    subscription: Any,
    *,
    batch: int = 1,
    timeout: float = 1.0,
) -> list[Any]:
    try:
        return await subscription.fetch(batch=batch, timeout=timeout)
    except asyncio.TimeoutError:
        # An idle consumer is the normal case. nats-py raises this class or its own subclass of it.
        return []


class NATSDeepAgentsWorker:
    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        *,
        run_job_func: Callable[..., Awaitable[str]] = run_job,
        run_status_func: Callable[[str, RuntimeSettings], Awaitable[str | None]] = (
            fetch_control_plane_run_status
        ),
        run_lease_func: Callable[
            [str, RuntimeSettings], Coroutine[Any, Any, ControlPlaneRunLease | None]
        ] = acquire_control_plane_run_lease,
        lease_renew_sync_func: Callable[
            [ControlPlaneRunLease, RuntimeSettings], object
        ] = renew_control_plane_run_lease,
        release_run_lease_func: Callable[
            [ControlPlaneRunLease, RuntimeSettings], Awaitable[None]
        ] = release_control_plane_run_lease,
        user_profile_func: Callable[
            [str, RuntimeSettings], Awaitable[dict[str, Any] | None]
        ] = fetch_control_plane_user_profile,
    ) -> None:
        self.settings = settings or RuntimeSettings.from_env()
        if self.settings.control_run_lease_required and not self.settings.control_base_url:
            raise ValueError("control_run_lease_required needs a configured control_base_url")
        self._run_job = run_job_func
        self._run_status = run_status_func
        self._run_lease = run_lease_func
        self._lease_renew_sync = lease_renew_sync_func
        self._release_run_lease = release_run_lease_func
        self._user_profile = user_profile_func
        self._heartbeat = Heartbeat(
            self.settings,
            worker_id=self.settings.worker_id,
            worker_kind=self.settings.worker_kind,
            metadata=lambda: {
                "active_tasks": len(self._active_tasks),
                "max_concurrency": max(1, self.settings.worker_max_concurrency),
            },
        )
        self.loop = WorkerLoop(
            self.settings.nats_url,
            self.settings.nats_stream,
            build_job_consumer_config(self.settings),
            self._handle,
            concurrency=max(1, self.settings.worker_max_concurrency),
            extend_every=job_ack_extension_interval(self.settings),
            on_connect=self._listen_for_cancels,
            on_idle=self._heartbeat.idle,
        )
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._canceled_run_reasons: dict[str, str] = {}
        self._checkpointer: Any | None = None
        self._checkpointer_init_lock = asyncio.Lock()
        # Serialize sandbox-container sweeps so the startup sweep and the first periodic
        # tick (or overlapping ticks) never issue redundant docker calls on the same IDs.
        self._sandbox_reaper_lock = asyncio.Lock()

    async def run_forever(self) -> None:
        """Take jobs until cancelled. Beside that, remove what crashed workers have left."""
        await self._reap_sandbox_containers_once()
        chores = []
        if self.settings.sandbox_reaper_interval_seconds > 0:
            chores.append(asyncio.create_task(self._sandbox_reaper_loop()))
        if self.settings.checkpointer_enabled and self.settings.checkpoint_retention_seconds > 0:
            chores.append(asyncio.create_task(self._checkpoint_gc_loop()))
        try:
            await self.loop.run()
        finally:
            for chore in chores:
                chore.cancel()
            await asyncio.gather(*chores, return_exceptions=True)

    async def _listen_for_cancels(self, nc: Client) -> None:
        await nc.subscribe(self.settings.nats_cancel_subject, cb=self._handle_cancel_message)

    async def _sandbox_reaper_loop(self) -> None:
        """Periodically reap orphaned/leftover sandbox containers until cancelled."""
        interval = self.settings.sandbox_reaper_interval_seconds
        while True:
            await asyncio.sleep(interval)
            await self._reap_sandbox_containers_once()

    async def _reap_sandbox_containers_once(self) -> None:
        """Run one best-effort sandbox-container sweep off the event loop.

        Never raises: a docker/daemon problem only logs. Serialized by a lock so the
        startup sweep and periodic ticks never duplicate work on the same container IDs.
        """
        try:
            async with self._sandbox_reaper_lock:
                reaped = await asyncio.to_thread(
                    reap_orphaned_sandbox_containers,
                    default_cap_seconds=self.settings.sandbox_timeout_seconds,
                    grace_seconds=self.settings.sandbox_reaper_grace_seconds,
                    max_per_sweep=self.settings.sandbox_reaper_max_per_sweep,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Sandbox container reap failed; continuing.", exc_info=True)
            return
        if reaped:
            logger.info(
                "Reaped orphaned sandbox containers.",
                extra={"reaped": len(reaped)},
            )

    async def _checkpoint_gc_loop(self) -> None:
        """Reap old terminal rows when immediate checkpoint cleanup failed."""

        interval = max(0.01, float(self.settings.checkpoint_gc_interval_seconds))
        while True:
            await self._reap_abandoned_checkpoints_once()
            await asyncio.sleep(interval)

    async def _reap_abandoned_checkpoints_once(self) -> None:
        retention = self.settings.checkpoint_retention_seconds
        if not self.settings.checkpointer_enabled or retention <= 0:
            return
        try:
            checkpointer = await self._ensure_checkpointer()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Durable checkpoint initialization failed.", exc_info=True)
            return
        if checkpointer is None:
            return
        try:
            reaped = await checkpointer.gc(retention)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Durable checkpoint GC failed.", exc_info=True)
            return
        if reaped:
            logger.info(
                "Reaped abandoned durable checkpoint rows.",
                extra={"reaped": reaped},
            )

    async def _handle(self, delivery: Delivery) -> Outcome:
        try:
            job = RunJobEnvelope.from_dict(delivery.payload)
        except Exception as error:
            return Drop(f"not a chat job: {error!r}")
        if not job.run_id:
            return Drop("the job names no run")
        job_user_id.set(job.user_id.strip())
        try_again = Retry(active_duplicate_redelivery_delay(self.settings))
        settled = Ack(after=functools.partial(self._settle_checkpoint, job.run_id))

        # One sequencer for the whole run. Streamed events (via run_job) and
        # worker lifecycle events (heartbeats, terminal events, skips) all
        # allocate their source_sequence from this single counter, so two
        # different events can never claim the same (run_id, source_sequence)
        # and the per-run sequence stays gapless. Created below before any
        # event is emitted.
        run_sequencer: RunEventSequencer | None = None
        terminal_event_published = False
        publish_lock = asyncio.Lock()

        async def publish_event(event: dict[str, Any]) -> None:
            nonlocal terminal_event_published
            async with publish_lock:
                await self._publish_event(event)
                # Keep the shared sequencer at or above every published
                # sequence so a subsequent worker-side lifecycle event never
                # reuses a number an already-published event took. Normal
                # streamed events come from sequencer.stamp(), so this is a
                # no-op for them; it only matters if some path publishes an
                # explicit sequence. Both reads/writes are await-free, so
                # this is atomic against concurrent next_sequence() calls.
                if run_sequencer is not None:
                    event_sequence = _event_sequence(event)
                    if event_sequence is not None and event_sequence > run_sequencer.sequence:
                        run_sequencer.sequence = event_sequence
                event_kind = str(event.get("event_kind") or event.get("event_type") or "").strip()
                if event_kind in WORKER_TERMINAL_EVENT_KINDS:
                    terminal_event_published = True

        heartbeat_index = 0
        control_lease: ControlPlaneRunLease | None = None

        async def publish_worker_heartbeat() -> None:
            nonlocal heartbeat_index
            async with publish_lock:
                if terminal_event_published:
                    return
                heartbeat_index += 1
                sequence = run_sequencer.next_sequence()
                await self._publish_event(
                    {
                        "event_id": (f"evt_{job.run_id}_worker_heartbeat_{sequence:06d}"),
                        "sequence": sequence,
                        "run_id": job.run_id,
                        "thread_id": job.thread_id,
                        "event_kind": "run.heartbeat",
                        "event_type": "run",
                        "node_name": "worker",
                        "agent_role": "worker",
                        "level": "debug",
                        "message": "Worker heartbeat.",
                        "payload": {
                            "status": "alive",
                            "heartbeat_index": heartbeat_index,
                        },
                    },
                )
            await self._post_worker_heartbeat("busy", current_run_id=job.run_id)

        current_task = asyncio.current_task()
        run_lock: RunLock | None = None
        # Seed with a fresh floor (0); re-seeded to the resume floor below
        # before compute starts. Skip/cancel paths only ever emit a single
        # terminal event, and a terminal run drops late events, so their
        # low sequence never matters.
        run_sequencer = RunEventSequencer(job.run_id)
        control_status = await self._safe_run_status(job.run_id)
        if control_status in SKIP_CONTROL_PLANE_RUN_STATUSES:
            logger.info(
                "Skipping Deep Agents job because control plane run is not runnable.",
                extra={"run_id": job.run_id, "status": control_status},
            )
            try:
                await self._publish_skipped_event(
                    job,
                    control_status=control_status,
                    stage="initial_status_check",
                    sequence=run_sequencer.next_sequence(),
                )
            except EventPublishError:
                logger.exception("Deep Agents skip event publish failed; redelivering job.")
                return try_again
            # A prior delivery may have reached a terminal event and crashed
            # before its own cleanup: this one removes its checkpoint.
            return settled
        existing_task = self._active_tasks.get(job.run_id)
        if existing_task is not None:
            if existing_task.done():
                self._active_tasks.pop(job.run_id, None)
            else:
                logger.warning(
                    "Received duplicate delivery for active Deep Agents run; redelivering later.",
                    extra={"run_id": job.run_id},
                )
                return try_again
        run_lock = try_acquire_run_lock(self.settings, job.run_id)
        if run_lock is None:
            logger.warning(
                "Received cross-worker duplicate delivery for locked Deep Agents run; redelivering later.",
                extra={"run_id": job.run_id},
            )
            return try_again
        if current_task is not None:
            self._active_tasks[job.run_id] = current_task
        # Retain the checkpoint and delivery by default. Only a durable
        # terminal/skip outcome below may opt into ACK + checkpoint delete.
        outcome: Outcome = try_again
        status_monitor_task: asyncio.Task | None = None
        heartbeat_task: asyncio.Task | None = None
        lease_keepalive: LeaseKeepalive | None = None
        control_terminal_status: str | None = None
        control_lease_lost = False

        def mark_control_terminal_status(status: str) -> None:
            nonlocal control_terminal_status
            control_terminal_status = status

        def start_run_heartbeat_after_event_emission_ready() -> None:
            """Start source-sequenced liveness only after runner authority.

            The callback is idempotent because custom runners and future
            prelude paths may conservatively signal readiness more than
            once. Ignoring the callback disables heartbeats fail-closed;
            there is deliberately no timer-based eager fallback.
            """

            nonlocal heartbeat_task
            if heartbeat_task is not None:
                return
            heartbeat_task = _start_run_heartbeat_task(
                publish_worker_heartbeat,
                interval_seconds=job_ack_extension_interval(self.settings),
            )

        def _abort_run_on_lease_lost() -> None:
            nonlocal control_lease_lost
            control_lease_lost = True
            if current_task is not None and not current_task.done():
                current_task.cancel()

        async def settle_cancelled_delivery() -> Outcome:
            logger.warning(
                "Deep Agents run task cancelled; classifying for terminal handling.",
                extra={
                    "run_id": job.run_id,
                    "control_lease_lost": control_lease_lost,
                    "shutting_down": self.loop.stopping,
                    "control_terminal_status": control_terminal_status,
                    "explicitly_canceled": job.run_id in self._canceled_run_reasons,
                    "terminal_event_published": terminal_event_published,
                },
            )
            if control_lease_lost:
                return try_again
            if self.loop.stopping and job.run_id not in self._canceled_run_reasons:
                raise asyncio.CancelledError
            if control_terminal_status in CONTROL_PLANE_STATUSES_WITH_AUTHORITATIVE_TERMINAL_EVENT:
                await self._publish_skipped_event(
                    job,
                    control_status=control_terminal_status,
                    stage="status_monitor",
                    sequence=run_sequencer.next_sequence(),
                )
                return settled
            if control_terminal_status == "canceled":
                await self._publish_canceled_event(
                    job,
                    reason=self._canceled_run_reasons.get(
                        job.run_id,
                        "canceled by control plane",
                    ),
                    sequence=run_sequencer.next_sequence(),
                )
                return settled
            if job.run_id in self._canceled_run_reasons:
                await self._publish_canceled_event(
                    job,
                    reason=self._canceled_run_reasons[job.run_id],
                    sequence=run_sequencer.next_sequence(),
                )
                return settled
            # An unclassified external cancellation carries no durable
            # terminal authority. Never invent a low-sequence canceled or
            # failed event; retain the checkpoint and redeliver instead.
            return try_again

        try:
            # Once the lease is acquired, start every liveness guard before
            # reading the authoritative resume floor. Snapshot failures can
            # then retry within this same JetStream delivery without
            # expiring the lease or consuming MaxDeliver. Confirmed lease
            # loss and terminal status still cancel this task through the
            # existing delayed-NAK/terminal cleanup paths.
            status_monitor_task = _start_control_status_monitor_task(
                job.run_id,
                self.settings,
                self._run_status,
                current_task,
                on_terminal_status=mark_control_terminal_status,
            )
            control_lease = await self._acquire_run_lease_for_delivery(job.run_id)
            if control_lease is not None:
                lease_keepalive = LeaseKeepalive(
                    job.run_id,
                    functools.partial(self._lease_renew_sync, control_lease, self.settings),
                    every=renewal_interval(
                        self.settings.control_run_lease_ttl_seconds,
                        job_ack_extension_interval(self.settings),
                    ),
                    on_lost=_abort_run_on_lease_lost,
                    each_time=functools.partial(self._heartbeat.send, "busy", job.run_id),
                )
            await self._post_worker_heartbeat("busy", current_run_id=job.run_id)
            try:
                control_status = await self._safe_run_status(job.run_id)
                if control_status in SKIP_CONTROL_PLANE_RUN_STATUSES:
                    logger.info(
                        "Skipping Deep Agents job because control plane run became non-runnable before compute.",
                        extra={"run_id": job.run_id, "status": control_status},
                    )
                    await self._publish_skipped_event(
                        job,
                        control_status=control_status,
                        stage="pre_compute_recheck",
                        sequence=run_sequencer.next_sequence(),
                    )
                    outcome = settled
                    return outcome
                if job.run_id in self._canceled_run_reasons:
                    await self._publish_canceled_event(
                        job,
                        reason=self._canceled_run_reasons[job.run_id],
                        sequence=run_sequencer.next_sequence(),
                    )
                    outcome = settled
                    return outcome
                resume_kwargs: dict[str, Any] = {}
                checkpointer = await self._ensure_checkpointer()
                if checkpointer is not None:
                    resume_kwargs["checkpointer"] = checkpointer
                # One pass over the run's persisted events yields both the
                # resume sequence floor and any prior token usage, instead
                # of paging the full event history twice. Seed the shared
                # sequencer above the run's already-persisted events BEFORE
                # handing control to the runner. The runner starts the
                # heartbeat only after durable state is classified absent
                # or pending, so a completed checkpoint can never reuse a
                # terminal event's not-yet-ingested source sequence.
                resume_floor, prior_usage = await self._run_events_snapshot(job.run_id)
                if resume_floor > run_sequencer.sequence:
                    run_sequencer.sequence = resume_floor
                if prior_usage:
                    resume_kwargs["prior_usage"] = prior_usage
                user_profile = await self._load_user_profile(job.run_id)
                if user_profile:
                    resume_kwargs["user_profile"] = user_profile
                if control_lease is not None:
                    resume_kwargs["run_lease_worker_id"] = control_lease.worker_id
                    resume_kwargs["run_lease_token"] = control_lease.lease_token
                try:
                    response_text = await self._run_job(
                        job,
                        self.settings,
                        publish_event=publish_event,
                        sequencer=run_sequencer,
                        on_event_emission_ready=(start_run_heartbeat_after_event_emission_ready),
                        **resume_kwargs,
                    )
                finally:
                    await _stop_run_heartbeat_task(heartbeat_task)
                    heartbeat_task = None
                    # Steer-attached upload authority is per-attempt: a
                    # fresh attempt re-learns it from the control plane.
                    clear_steer_file_authorizations(job.run_id)
                if not terminal_event_published:
                    await self._publish_completed_event(
                        job,
                        response_text=response_text,
                        sequence=run_sequencer.next_sequence(),
                    )
                outcome = settled
            except asyncio.CancelledError:
                outcome = await settle_cancelled_delivery()
            except CheckpointReconciliationPendingError:
                raise
            except EventPublishError:
                raise
            except RunAuthorityUnavailableError:
                raise
            except Exception as exc:
                notes_content_boundary = note_access_from_selection_context(
                    job.selection_context
                ).enabled
                if notes_content_boundary:
                    logger.error(
                        "Notes-enabled Deep Agents job failed; private details redacted.",
                        extra={
                            "run_id": job.run_id,
                            "error_type": exc.__class__.__name__,
                        },
                    )
                else:
                    logger.exception(
                        "Deep Agents job failed; terminal event should already be published."
                    )
                if not terminal_event_published:
                    await self._publish_failed_event(
                        job,
                        exc,
                        sequence=run_sequencer.next_sequence(),
                    )
                outcome = settled
        except asyncio.CancelledError:
            outcome = await settle_cancelled_delivery()
        except Conflict:
            logger.warning(
                "Received duplicate delivery for control-plane leased Deep Agents run; redelivering later.",
                extra={"run_id": job.run_id},
            )
        except RunAuthorityUnavailableError:
            logger.error(
                "Durable run authority unavailable; redelivering job without compute.",
                extra={"run_id": job.run_id},
                exc_info=True,
            )
        except CheckpointReconciliationPendingError:
            # The graph is already complete but its original terminal
            # event has not yet become control-plane authority. Retain the
            # completed checkpoint and give ingest/recovery time to
            # converge; never replay the graph or invent a new terminal.
            logger.info(
                "Completed checkpoint is awaiting terminal reconciliation; redelivering later.",
                extra={"run_id": job.run_id},
            )
        except EventPublishError:
            logger.exception("Deep Agents event publish failed; redelivering job.")
        finally:
            await _stop_run_heartbeat_task(heartbeat_task)
            await _stop_control_status_monitor_task(status_monitor_task)
            if lease_keepalive is not None:
                await lease_keepalive.stop()
            if isinstance(outcome, Retry):
                # The next delivery must find what this one has saved.
                await self._release_checkpointer_thread(job.run_id)
            if self._active_tasks.get(job.run_id) is current_task:
                self._active_tasks.pop(job.run_id, None)
            # Kill any sandbox container still running for this run on this host.
            # The task cancel above cannot stop a `docker run` blocked in a worker
            # thread, so a cancelled/redelivered run's sandbox would otherwise grind
            # to the 6h cap AND duplicate the whole computation on the redelivery
            # target. No-op on a clean completion (the container already exited via
            # --rm). Best-effort + off the event loop; a docker hiccup only logs.
            with contextlib.suppress(Exception):
                killed = await asyncio.to_thread(kill_sandbox_containers_for_run, job.run_id)
                if killed:
                    logger.info(
                        "Killed %d orphaned sandbox container(s) for ended run.",
                        len(killed),
                        extra={"run_id": job.run_id},
                    )
            await self._post_worker_heartbeat("idle")
            if control_lease is not None:
                await self._give_back_lease(control_lease)
            if run_lock is not None:
                run_lock.release()
            # This worker is done with the run either way (terminal ack or
            # NAK back to the queue), so drop its cancel bookkeeping. A
            # redelivery that lost the in-memory fast path still skips via
            # the authoritative control-plane status check above.
            self._canceled_run_reasons.pop(job.run_id, None)
        return outcome

    async def _settle_checkpoint(self, run_id: str, acknowledged: bool) -> None:
        """A run that may be delivered again still needs its checkpoint."""
        if acknowledged:
            await self._delete_checkpointer_thread(run_id)
        else:
            await self._release_checkpointer_thread(run_id)

    async def _ensure_checkpointer(self) -> Any | None:
        """Lazily build the durable run checkpointer. Returns None when
        checkpointing is disabled or no control-plane database is configured,
        which preserves the prior restart-from-scratch behavior."""
        if not self.settings.checkpointer_enabled:
            return None
        if self._checkpointer is not None:
            return self._checkpointer
        async with self._checkpointer_init_lock:
            if self._checkpointer is not None:
                return self._checkpointer
            from ultra_deepagents.checkpointing import (
                DurableCheckpointer,
                build_checkpoint_state_store,
            )

            try:
                store = build_checkpoint_state_store(self.settings.control_database_url)
            except Exception:
                logger.warning(
                    "Could not build durable checkpoint store; runs will not resume.",
                    exc_info=True,
                )
                return None
            if store is None:
                return None
            self._checkpointer = DurableCheckpointer(store)
            logger.info("Durable run checkpointing enabled.")
        return self._checkpointer

    async def _delete_checkpointer_thread(self, run_id: str) -> None:
        """Drop a terminal run's in-memory slice AND its durable row.

        A run whose terminal delivery was acknowledged (succeeded/failed/canceled) will never be
        redelivered or resumed, so its durable checkpoint row must be deleted to
        keep the shared control-plane Postgres from accumulating completed-run
        state forever. Best-effort: a cleanup failure never blocks the ack."""
        checkpointer = self._checkpointer
        if checkpointer is None:
            # Initial-status terminal redelivery can arrive on a brand-new
            # worker before compute ever initialized the checkpointer. The ACK
            # is already confirmed at every caller; initialize the durable
            # store now so the prior delivery's private row is still removed.
            checkpointer = await self._ensure_checkpointer()
        if checkpointer is None:
            return
        try:
            delete_thread = getattr(checkpointer, "delete_thread", None)
            if delete_thread is not None:
                await delete_thread(run_id)
                return
            clear_thread = getattr(checkpointer, "clear_thread", None)
            if clear_thread is not None:
                clear_thread(run_id)
        except Exception:
            logger.warning(
                "Checkpoint cleanup failed; continuing after terminal run.",
                extra={"run_id": run_id},
                exc_info=True,
            )

    async def _release_checkpointer_thread(self, run_id: str) -> None:
        """Flush a resumable delivery, then drop its private in-memory slice.

        The durable row remains available to the next delivery. Clearing the
        worker-local mirror keeps abandoned run context from living for the
        lifetime of a long-running process.
        """

        checkpointer = self._checkpointer
        if checkpointer is None:
            return
        try:
            flush = getattr(checkpointer, "flush", None)
            if flush is None:
                logger.warning(
                    "Checkpoint release cannot confirm durable persistence; retaining worker-local state.",
                    extra={"run_id": run_id},
                )
                return
            persisted = await flush(run_id)
            if persisted is not True:
                logger.warning(
                    "Checkpoint flush was not confirmed; retaining worker-local state.",
                    extra={"run_id": run_id},
                )
                return
            clear_thread = getattr(checkpointer, "clear_thread", None)
            if clear_thread is not None:
                clear_thread(run_id)
        except Exception:
            logger.warning(
                "Checkpoint release failed; retaining worker-local resume state.",
                extra={"run_id": run_id},
                exc_info=True,
            )

    async def _run_events_snapshot(self, run_id: str) -> tuple[int, dict[str, Any] | None]:
        return await _until_answered(
            run_id,
            "stored events",
            lambda: fetch_control_plane_run_events_snapshot(run_id, self.settings),
        )

    async def _acquire_run_lease_for_delivery(self, run_id: str) -> ControlPlaneRunLease | None:
        """The right to work on the run. None without a control plane, which could take it away."""
        if not self.settings.control_base_url:
            return None
        return await _until_answered(run_id, "lease", lambda: self._request_run_lease(run_id))

    async def _request_run_lease(self, run_id: str) -> ControlPlaneRunLease:
        request = asyncio.create_task(self._run_lease(run_id, self.settings))
        try:
            lease = await asyncio.shield(request)
        except asyncio.CancelledError:
            # The request goes on in its thread. A lease that it still brings would keep every other
            # worker from the run until it runs out.
            await finish(self._give_back_late_lease(request))
            raise
        return _checked_lease(lease, run_id, self.settings.worker_id)

    async def _give_back_late_lease(
        self, request: asyncio.Task[ControlPlaneRunLease | None]
    ) -> None:
        with contextlib.suppress(Exception):
            lease = await request
            if lease is not None:
                await self._give_back_lease(lease)

    async def _give_back_lease(self, lease: ControlPlaneRunLease) -> None:
        try:
            await self._release_run_lease(lease, self.settings)
        except Exception as error:
            logger.warning(
                "The lease of a run was not released. It will run out.",
                extra={"run_id": lease.run_id, "error": str(error)},
            )

    async def _load_user_profile(self, run_id: str) -> dict[str, Any] | None:
        """Best-effort fetch of the run owner's profile for memory seeding."""
        try:
            return await self._user_profile(run_id, self.settings)
        except Exception:
            logger.warning(
                "Could not load user profile for memory seeding; continuing.",
                extra={"run_id": run_id},
                exc_info=True,
            )
            return None

    async def _post_worker_heartbeat(
        self, status: str, *, current_run_id: str | None = None
    ) -> None:
        await asyncio.to_thread(self._heartbeat.send, status, current_run_id)

    async def _safe_run_status(self, run_id: str) -> str | None:
        try:
            return await self._run_status(run_id, self.settings)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Control-plane run status lookup failed; proceeding with Deep Agents job.",
                extra={"run_id": run_id},
                exc_info=True,
            )
            return None

    async def _handle_cancel_message(self, message: Any) -> None:
        try:
            payload = json.loads(message.data.decode("utf-8"))
        except Exception:
            logger.exception("Discarding malformed Deep Agents cancel payload.")
            return
        await self._handle_cancel_payload(payload)

    async def _handle_cancel_payload(self, payload: dict[str, Any]) -> None:
        run_id = str(payload.get("run_id") or "").strip()
        if not run_id:
            return
        reason = str(payload.get("reason") or "canceled").strip() or "canceled"
        self._canceled_run_reasons[run_id] = reason
        # Cancels fan out to every worker, so bound the map: entries for runs
        # this worker processes are popped when the job finishes, but runs
        # handled elsewhere would otherwise accumulate forever. Evicting an old
        # entry only shifts a redelivered canceled run from the in-memory fast
        # path to the authoritative control-plane status check. (Single event
        # loop; dicts preserve insertion order.)
        while len(self._canceled_run_reasons) > 1024:
            self._canceled_run_reasons.pop(next(iter(self._canceled_run_reasons)))
        task = self._active_tasks.get(run_id)
        if task is not None:
            task.cancel()

    async def _publish_event(self, event: dict[str, Any]) -> None:
        storage_safe_event = _storage_safe_event_value(event)
        if not isinstance(storage_safe_event, dict):
            raise EventPublishError("run event must be a mapping")
        headers = {}
        message_id = _event_message_id(storage_safe_event)
        if message_id:
            headers["Nats-Msg-Id"] = message_id
        try:
            await self.loop.js.publish(
                _event_publish_subject(self.settings, storage_safe_event),
                json.dumps(storage_safe_event, default=str).encode("utf-8"),
                headers=headers or None,
            )
        except Exception as exc:
            raise EventPublishError(str(exc)) from exc

    async def _publish_canceled_event(
        self,
        job: RunJobEnvelope,
        *,
        reason: str,
        sequence: int,
    ) -> None:
        await self._publish_event(
            {
                "event_id": f"evt_{job.run_id}_canceled",
                "sequence": sequence,
                "run_id": job.run_id,
                "thread_id": job.thread_id,
                "event_kind": "run.canceled",
                "event_type": "run",
                "node_name": "coordinator",
                "agent_role": "coordinator",
                "level": "info",
                "message": "Run canceled.",
                "payload": {"reason": reason},
            },
        )

    async def _publish_failed_event(
        self,
        job: RunJobEnvelope,
        exc: Exception,
        *,
        sequence: int,
    ) -> None:
        notes_content_boundary = note_access_from_selection_context(job.selection_context).enabled
        error_message = (
            "Notes-enabled run failed."
            if notes_content_boundary
            else str(exc) or exc.__class__.__name__
        )
        payload: dict[str, Any] = {
            "error": error_message,
            "error_type": exc.__class__.__name__,
            "stage": "worker",
        }
        if notes_content_boundary:
            payload["redacted"] = True
        await self._publish_event(
            {
                "event_id": f"evt_{job.run_id}_worker_failed",
                "sequence": sequence,
                "run_id": job.run_id,
                "thread_id": job.thread_id,
                "event_kind": "run.failed",
                "event_type": "run",
                "node_name": "coordinator",
                "agent_role": "coordinator",
                "level": "error",
                "message": "Run failed.",
                "payload": payload,
            },
        )

    async def _publish_skipped_event(
        self,
        job: RunJobEnvelope,
        *,
        control_status: str,
        stage: str,
        sequence: int,
    ) -> None:
        await self._publish_event(
            {
                "event_id": f"evt_{job.run_id}_worker_skipped",
                "sequence": sequence,
                "run_id": job.run_id,
                "thread_id": job.thread_id,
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
                    "worker_id": self.settings.worker_id,
                },
            },
        )

    async def _publish_completed_event(
        self,
        job: RunJobEnvelope,
        *,
        response_text: Any,
        sequence: int,
    ) -> None:
        await self._publish_event(
            {
                "event_id": f"evt_{job.run_id}_worker_completed",
                "sequence": sequence,
                "run_id": job.run_id,
                "thread_id": job.thread_id,
                "event_kind": "run.completed",
                "event_type": "run",
                "node_name": "coordinator",
                "agent_role": "coordinator",
                "level": "info",
                "message": "Run completed.",
                "payload": {"response_text": str(response_text or "")},
            },
        )


def _event_sequence(event: dict[str, Any]) -> int | None:
    try:
        sequence = int(event.get("sequence"))
    except (TypeError, ValueError):
        return None
    if sequence < 0:
        return None
    return sequence


def _event_partition_count(settings: RuntimeSettings) -> int:
    return min(256, max(1, int(settings.nats_event_partitions or 1)))


def _fnv1a_32(value: str) -> int:
    hash_value = 2166136261
    for byte in value.encode("utf-8"):
        hash_value ^= byte
        hash_value = (hash_value * 16777619) & 0xFFFFFFFF
    return hash_value


def _event_publish_subject(settings: RuntimeSettings, event: dict[str, Any]) -> str:
    events_subject = str(settings.nats_events_subject or "ultra.runs.events").strip()
    if not events_subject:
        events_subject = "ultra.runs.events"
    run_id = str(event.get("run_id") or "")
    partition = _fnv1a_32(run_id) % _event_partition_count(settings)
    return f"{events_subject}.p.{partition}"


def _event_message_id(event: dict[str, Any]) -> str:
    event_id = str(event.get("event_id") or "").strip()
    if event_id:
        return f"event:{event_id}"
    run_id = str(event.get("run_id") or "").strip()
    sequence = _event_sequence(event)
    if run_id and sequence is not None:
        return f"event:{run_id}:{sequence}"
    return ""


def _storage_safe_event_value(value: Any) -> Any:
    """Replace NULs that PostgreSQL text/JSONB cannot represent.

    Shell tools legitimately emit NUL-delimited output (for example grep -Z
    and find -print0). JSON can carry those characters as ``\\u0000``, but
    PostgreSQL rejects them after JSON decoding. Keep a visible two-character
    marker so the trace remains useful without allowing one progress line to
    poison a strict ordered event partition.
    """

    if isinstance(value, str):
        return value.replace("\x00", r"\0")
    if isinstance(value, dict):
        return {
            _storage_safe_event_value(key): _storage_safe_event_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_storage_safe_event_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_storage_safe_event_value(item) for item in value)
    return value


def _start_run_heartbeat_task(
    publish_heartbeat: Callable[[], Awaitable[None]],
    *,
    interval_seconds: float,
) -> asyncio.Task | None:
    if interval_seconds <= 0:
        return None
    return asyncio.create_task(
        _run_heartbeat_loop(publish_heartbeat, interval_seconds=interval_seconds)
    )


async def _run_heartbeat_loop(
    publish_heartbeat: Callable[[], Awaitable[None]],
    *,
    interval_seconds: float,
) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await publish_heartbeat()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Deep Agents run heartbeat publish failed; keeping active job running.",
                exc_info=True,
            )


async def _stop_run_heartbeat_task(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _start_control_status_monitor_task(
    run_id: str,
    settings: RuntimeSettings,
    run_status_func: Callable[[str, RuntimeSettings], Awaitable[str | None]],
    worker_task: asyncio.Task | None,
    *,
    on_terminal_status: Callable[[str], None] | None = None,
) -> asyncio.Task | None:
    interval_seconds = settings.control_status_poll_interval_seconds
    if worker_task is None or interval_seconds <= 0:
        return None
    return asyncio.create_task(
        _control_status_monitor_loop(
            run_id,
            settings,
            run_status_func,
            worker_task,
            interval_seconds=interval_seconds,
            on_terminal_status=on_terminal_status,
        )
    )


async def _control_status_monitor_loop(
    run_id: str,
    settings: RuntimeSettings,
    run_status_func: Callable[[str, RuntimeSettings], Awaitable[str | None]],
    worker_task: asyncio.Task,
    *,
    interval_seconds: float,
    on_terminal_status: Callable[[str], None] | None = None,
) -> None:
    while not worker_task.done():
        await asyncio.sleep(interval_seconds)
        if worker_task.done():
            return
        try:
            status = await run_status_func(run_id, settings)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Control-plane run status monitor failed; keeping active job running.",
                extra={"run_id": run_id},
                exc_info=True,
            )
            continue
        if status in SKIP_CONTROL_PLANE_RUN_STATUSES:
            logger.info(
                "Canceling active Deep Agents job because control plane run is no longer runnable.",
                extra={"run_id": run_id, "status": status},
            )
            if on_terminal_status is not None:
                on_terminal_status(status)
            worker_task.cancel()
            return


async def _stop_control_status_monitor_task(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def amain() -> None:
    await NATSDeepAgentsWorker().run_forever()


def main() -> None:
    run_worker(amain)


if __name__ == "__main__":
    main()
