from __future__ import annotations

import asyncio
import contextlib
import contextvars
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

import nats
import nats.errors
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
from ultra_deepagents.worker.loop import hang_up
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


# Server-side max-wait on each pull request the serve loop issues.
_JOB_FETCH_MAX_WAIT_SECONDS = 2.0
# A shutdown NAK must schedule redelivery BEYOND the dying worker's last
# outstanding pull request (issued at most _JOB_FETCH_MAX_WAIT_SECONDS before
# the loop stopped). An immediate NAK loses that race: JetStream redelivers the
# message straight into the shutting-down worker's own pull buffer, the buffered
# delivery dies with the connection, and the run stays checked out to the dead
# delivery until AckWait expires (5 minutes at production settings) — measured
# in tests/longhorizon/test_tier2_chaos_nats.py.
_SHUTDOWN_NAK_DELAY_SECONDS = _JOB_FETCH_MAX_WAIT_SECONDS + 1.0
# How long a job waits for the control plane before it goes back to the queue.
_AUTHORITY_WAIT_SECONDS = 300.0


def _authority_retry_delay(attempt: int) -> float:
    """5, 10, 20 and then always 30 seconds, more or less, so that workers do not ask in step."""
    return min(5.0 * 2.0 ** (attempt - 1), 30.0) * random.uniform(0.8, 1.2)


async def _finish_task_despite_cancellation(task: asyncio.Task[Any]) -> Any:
    """Wait for compensating authority work despite repeated cancellation.

    ``Task.cancel()`` can be called more than once during worker shutdown. Each
    call may interrupt the next await even after the first cancellation was
    caught, while a shielded ``asyncio.to_thread`` HTTP call keeps running.
    Drain every such cancellation until the retained task has settled, then
    return (or raise) its real result so callers can release a late lease.
    """

    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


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
        # An idle pull consumer with nothing to deliver is the normal case, never a
        # connection failure — swallow it so the supervisor never sees it.
        #
        # This MUST be asyncio.TimeoutError, not nats.errors.TimeoutError. nats-py
        # raises both flavours from fetch(): nats.errors.TimeoutError (a subclass of
        # asyncio.TimeoutError) and, from JetStream's own _fetch_n, a BARE
        # asyncio.TimeoutError. Catching only the nats flavour missed the bare one —
        # and because asyncio.TimeoutError IS builtin TimeoutError on Python 3.11+,
        # an OSError subclass, it then matched the OSError arm of
        # _RECOVERABLE_NATS_ERRORS below and was misreported as a lost connection,
        # reconnecting the pump on every idle cycle. asyncio.TimeoutError covers both.
        #
        # Genuine transport failures are unaffected: a closed/drained/serverless link
        # raises ConnectionClosedError / DrainTimeoutError / NoServersError, which are
        # nats.errors.Error but NOT TimeoutError, so they still reach the supervisor.
        return []


# Connection-level NATS failures (dropped/drained link, no servers, stale connection)
# that must reconnect the worker's message pump rather than crash the process and orphan
# the in-flight run. nats.errors.Error is the base of all of them (DrainTimeoutError,
# ConnectionClosedError, ...); the normal idle-fetch TimeoutError is already swallowed in
# fetch_job_messages, so it never reaches the supervisor.
#
# CAUTION when adding to this tuple: OSError is broader than it looks. On Python 3.11+
# asyncio.TimeoutError IS builtin TimeoutError, which subclasses OSError — so any bare
# asyncio timeout that escapes a call site lands here and is misreported as a lost
# connection. Keep timeouts swallowed at their call site (see fetch_job_messages).
_RECOVERABLE_NATS_ERRORS = (nats.errors.Error, OSError)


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
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._canceled_run_reasons: dict[str, str] = {}
        self._shutting_down = False
        self._checkpointer: Any | None = None
        self._checkpointer_init_lock = asyncio.Lock()
        # Serialize sandbox-container sweeps so the startup sweep and the first periodic
        # tick (or overlapping ticks) never issue redundant docker calls on the same IDs.
        self._sandbox_reaper_lock = asyncio.Lock()

    async def run_forever(self) -> None:
        """Supervise the NATS message pump: serve one connection until a recoverable
        connection-level failure (dropped/drained link, common when heavy load starves
        the event loop and NATS heartbeats are missed), then reconnect with backoff
        instead of crashing the process — a crash orphans the in-flight run. A clean
        shutdown returns; non-NATS errors still propagate."""
        backoff = 1.0
        # A connection that stayed up at least this long before failing was healthy;
        # the failure is an isolated blip (e.g. a momentary heartbeat miss under load),
        # not a flapping reconnect loop. Reset the backoff so it reconnects promptly
        # instead of carrying forward an escalated delay. Without this, backoff climbs
        # monotonically to the cap over a worker's lifetime, so every later reconnect —
        # even after hours of health — eats the full 30s, needlessly stalling a run.
        stable_connection_seconds = 60.0
        while True:
            connection_started_at = time.monotonic()
            try:
                await self._serve_one_connection()
                return
            except _RECOVERABLE_NATS_ERRORS as exc:
                if time.monotonic() - connection_started_at >= stable_connection_seconds:
                    backoff = 1.0
                logger.warning(
                    "NATS connection lost (%s); reconnecting in %.1fs",
                    type(exc).__name__,
                    backoff,
                    exc_info=exc,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    async def _serve_one_connection(self) -> None:
        self._shutting_down = False
        nc = await nats.connect(self.settings.nats_url)
        js = nc.jetstream()
        cancel_subscription = None
        reaper_task: asyncio.Task | None = None
        checkpoint_gc_task: asyncio.Task | None = None
        try:
            await self._ensure_stream(js)
            # Clear any orphaned/leftover sandbox containers from a previous (possibly
            # crashed) worker before taking new jobs, then keep a lightweight periodic
            # sweep running. Both are best-effort and never block the message pump.
            await self._reap_sandbox_containers_once()
            if self.settings.sandbox_reaper_interval_seconds > 0:
                reaper_task = asyncio.create_task(self._sandbox_reaper_loop())
            if (
                self.settings.checkpointer_enabled
                and self.settings.checkpoint_retention_seconds > 0
            ):
                checkpoint_gc_task = asyncio.create_task(self._checkpoint_gc_loop())

            async def handle_cancel_message(message: Any) -> None:
                await self._handle_cancel_message(message)

            cancel_subscription = await nc.subscribe(
                self.settings.nats_cancel_subject,
                cb=handle_cancel_message,
            )
            subscription = await self._subscribe(js)
            active_message_tasks: set[asyncio.Task] = set()
            max_concurrency = max(1, self.settings.worker_max_concurrency)
            while True:
                active_message_tasks = _harvest_finished_message_tasks(active_message_tasks)
                available_slots = max_concurrency - len(active_message_tasks)
                if available_slots <= 0:
                    active_message_tasks = await _wait_for_message_task_capacity(
                        active_message_tasks,
                        timeout=0.2,
                    )
                    continue

                messages = await fetch_job_messages(
                    subscription,
                    batch=available_slots,
                    timeout=_JOB_FETCH_MAX_WAIT_SECONDS,
                )
                if not messages:
                    if active_message_tasks:
                        active_message_tasks = await _wait_for_message_task_capacity(
                            active_message_tasks,
                            timeout=0.2,
                        )
                    else:
                        await self._heartbeat.idle()
                        await asyncio.sleep(0.2)
                    continue
                for message in messages:
                    active_message_tasks.add(
                        asyncio.create_task(self._process_message(message, js))
                    )
        finally:
            self._shutting_down = True
            if reaper_task is not None:
                reaper_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await reaper_task
            if checkpoint_gc_task is not None:
                checkpoint_gc_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await checkpoint_gc_task
            if "active_message_tasks" in locals():
                await _cancel_message_tasks(active_message_tasks)
            if cancel_subscription is not None:
                with contextlib.suppress(Exception):
                    await cancel_subscription.unsubscribe()
            await hang_up(nc)

    async def _sandbox_reaper_loop(self) -> None:
        """Periodically reap orphaned/leftover sandbox containers until cancelled."""
        interval = self.settings.sandbox_reaper_interval_seconds
        while True:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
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
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise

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

    async def _ensure_stream(self, js: Any) -> None:
        subjects = [
            self.settings.nats_jobs_subject,
            self.settings.nats_events_subject,
            _partitioned_events_wildcard(self.settings.nats_events_subject),
            self.settings.nats_cancel_subject,
        ]
        try:
            await js.add_stream(name=self.settings.nats_stream, subjects=subjects)
        except Exception as exc:
            if "stream name already in use" not in str(exc).lower():
                raise

    async def _subscribe(self, js: Any) -> Any:
        config = build_job_consumer_config(self.settings)
        await _reconcile_consumer(js, self.settings, config=config)
        return await js.pull_subscribe(
            self.settings.nats_jobs_subject,
            durable=self.settings.nats_worker_durable,
            stream=self.settings.nats_stream,
            config=config,
        )

    async def _process_message(self, message: Any, js: Any) -> None:
        progress_task = _start_ack_progress_task(
            message,
            interval_seconds=job_ack_extension_interval(self.settings),
        )
        user_context_token: contextvars.Token[str] | None = None
        try:
            try:
                payload = json.loads(message.data.decode("utf-8"))
                job = RunJobEnvelope.from_dict(payload)
            except Exception:
                logger.exception("Discarding malformed Deep Agents job payload.")
                await _ack_message(message)
                return
            user_context_token = job_user_id.set(job.user_id.strip())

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
                    await self._publish_event(js, event)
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
                    event_kind = str(
                        event.get("event_kind") or event.get("event_type") or ""
                    ).strip()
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
                        js,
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
                        js,
                        job,
                        control_status=control_status,
                        stage="initial_status_check",
                        sequence=run_sequencer.next_sequence(),
                    )
                except EventPublishError:
                    # Transient NAK = delayed NAK, always (an immediate nak
                    # burns MaxDeliver in seconds during a NATS blip).
                    logger.exception("Deep Agents skip event publish failed; redelivering job.")
                    await _nak_message(
                        message,
                        delay_seconds=active_duplicate_redelivery_delay(self.settings),
                    )
                    return
                acknowledged = await _ack_message(message)
                if acknowledged:
                    # A prior delivery may have reached a terminal event and
                    # crashed before local cleanup. Once this redelivery is
                    # durably acknowledged, remove any private checkpoint it
                    # left behind; otherwise retain it for another delivery.
                    await self._delete_checkpointer_thread(job.run_id)
                else:
                    await self._release_checkpointer_thread(job.run_id)
                return
            existing_task = self._active_tasks.get(job.run_id)
            if existing_task is not None:
                if existing_task.done():
                    self._active_tasks.pop(job.run_id, None)
                else:
                    logger.warning(
                        "Received duplicate delivery for active Deep Agents run; redelivering later.",
                        extra={"run_id": job.run_id},
                    )
                    await _nak_message(
                        message,
                        delay_seconds=active_duplicate_redelivery_delay(self.settings),
                    )
                    return
            run_lock = try_acquire_run_lock(self.settings, job.run_id)
            if run_lock is None:
                logger.warning(
                    "Received cross-worker duplicate delivery for locked Deep Agents run; redelivering later.",
                    extra={"run_id": job.run_id},
                )
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
                )
                return
            if current_task is not None:
                self._active_tasks[job.run_id] = current_task
            # Retain the checkpoint and delivery by default. Only a durable
            # terminal/skip outcome below may opt into ACK + checkpoint delete.
            should_ack = False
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

            async def settle_cancelled_delivery() -> None:
                nonlocal should_ack
                logger.warning(
                    "Deep Agents run task cancelled; classifying for terminal handling.",
                    extra={
                        "run_id": job.run_id,
                        "control_lease_lost": control_lease_lost,
                        "shutting_down": self._shutting_down,
                        "control_terminal_status": control_terminal_status,
                        "explicitly_canceled": job.run_id in self._canceled_run_reasons,
                        "terminal_event_published": terminal_event_published,
                    },
                )
                if control_lease_lost:
                    await _nak_message(
                        message,
                        delay_seconds=active_duplicate_redelivery_delay(self.settings),
                    )
                    return
                if self._shutting_down and job.run_id not in self._canceled_run_reasons:
                    await _nak_message(
                        message,
                        delay_seconds=_SHUTDOWN_NAK_DELAY_SECONDS,
                    )
                    return
                if (
                    control_terminal_status
                    in CONTROL_PLANE_STATUSES_WITH_AUTHORITATIVE_TERMINAL_EVENT
                ):
                    await self._publish_skipped_event(
                        js,
                        job,
                        control_status=control_terminal_status,
                        stage="status_monitor",
                        sequence=run_sequencer.next_sequence(),
                    )
                    should_ack = True
                    return
                if control_terminal_status == "canceled":
                    await self._publish_canceled_event(
                        js,
                        job,
                        reason=self._canceled_run_reasons.get(
                            job.run_id,
                            "canceled by control plane",
                        ),
                        sequence=run_sequencer.next_sequence(),
                    )
                    should_ack = True
                    return
                if job.run_id in self._canceled_run_reasons:
                    await self._publish_canceled_event(
                        js,
                        job,
                        reason=self._canceled_run_reasons[job.run_id],
                        sequence=run_sequencer.next_sequence(),
                    )
                    should_ack = True
                    return
                # An unclassified external cancellation carries no durable
                # terminal authority. Never invent a low-sequence canceled or
                # failed event; retain the checkpoint and redeliver instead.
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
                )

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
                            js,
                            job,
                            control_status=control_status,
                            stage="pre_compute_recheck",
                            sequence=run_sequencer.next_sequence(),
                        )
                        should_ack = True
                        return
                    if job.run_id in self._canceled_run_reasons:
                        await self._publish_canceled_event(
                            js,
                            job,
                            reason=self._canceled_run_reasons[job.run_id],
                            sequence=run_sequencer.next_sequence(),
                        )
                        should_ack = True
                        return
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
                            on_event_emission_ready=(
                                start_run_heartbeat_after_event_emission_ready
                            ),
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
                            js,
                            job,
                            response_text=response_text,
                            sequence=run_sequencer.next_sequence(),
                        )
                    should_ack = True
                except asyncio.CancelledError:
                    await settle_cancelled_delivery()
                    return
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
                            js,
                            job,
                            exc,
                            sequence=run_sequencer.next_sequence(),
                        )
                    should_ack = True
            except asyncio.CancelledError:
                await settle_cancelled_delivery()
            except Conflict:
                logger.warning(
                    "Received duplicate delivery for control-plane leased Deep Agents run; redelivering later.",
                    extra={"run_id": job.run_id},
                )
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
                )
            except RunAuthorityUnavailableError:
                logger.error(
                    "Durable run authority unavailable; redelivering job without compute.",
                    extra={"run_id": job.run_id},
                    exc_info=True,
                )
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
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
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
                )
            except EventPublishError:
                logger.exception("Deep Agents event publish failed; redelivering job.")
                await _nak_message(
                    message,
                    delay_seconds=active_duplicate_redelivery_delay(self.settings),
                )
            finally:
                await _stop_run_heartbeat_task(heartbeat_task)
                await _stop_control_status_monitor_task(status_monitor_task)
                if lease_keepalive is not None:
                    await lease_keepalive.stop()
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
                if should_ack:
                    # A terminal event does not make this delivery disappear
                    # from JetStream. Confirm the ACK before destroying the
                    # only resumable checkpoint; if confirmation fails, flush
                    # and retain state for the inevitable redelivery.
                    acknowledged = await _ack_message(message)
                    if acknowledged:
                        await self._delete_checkpointer_thread(job.run_id)
                    else:
                        await self._release_checkpointer_thread(job.run_id)
                else:
                    await self._release_checkpointer_thread(job.run_id)
                # This worker is done with the run either way (terminal ack or
                # NAK back to the queue), so drop its cancel bookkeeping. A
                # redelivery that lost the in-memory fast path still skips via
                # the authoritative control-plane status check above.
                self._canceled_run_reasons.pop(job.run_id, None)
        finally:
            if user_context_token is not None:
                job_user_id.reset(user_context_token)
            await _stop_ack_progress_task(progress_task)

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
            await _finish_task_despite_cancellation(
                asyncio.create_task(self._give_back_late_lease(request))
            )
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

    async def _publish_event(self, js: Any, event: dict[str, Any]) -> None:
        storage_safe_event = _storage_safe_event_value(event)
        if not isinstance(storage_safe_event, dict):
            raise EventPublishError("run event must be a mapping")
        headers = {}
        message_id = _event_message_id(storage_safe_event)
        if message_id:
            headers["Nats-Msg-Id"] = message_id
        try:
            await js.publish(
                _event_publish_subject(self.settings, storage_safe_event),
                json.dumps(storage_safe_event, default=str).encode("utf-8"),
                headers=headers or None,
            )
        except Exception as exc:
            raise EventPublishError(str(exc)) from exc

    async def _publish_canceled_event(
        self,
        js: Any,
        job: RunJobEnvelope,
        *,
        reason: str,
        sequence: int,
    ) -> None:
        await self._publish_event(
            js,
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
        js: Any,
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
            js,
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
        js: Any,
        job: RunJobEnvelope,
        *,
        control_status: str,
        stage: str,
        sequence: int,
    ) -> None:
        await self._publish_event(
            js,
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
        js: Any,
        job: RunJobEnvelope,
        *,
        response_text: Any,
        sequence: int,
    ) -> None:
        await self._publish_event(
            js,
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


def _partitioned_events_wildcard(events_subject: str) -> str:
    return f"{str(events_subject or 'ultra.runs.events').strip() or 'ultra.runs.events'}.p.*"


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


async def _reconcile_consumer(
    js: Any, settings: RuntimeSettings, *, config: ConsumerConfig
) -> None:
    from nats.js.errors import NotFoundError

    try:
        existing = await js.consumer_info(settings.nats_stream, settings.nats_worker_durable)
    except NotFoundError:
        await js.add_consumer(settings.nats_stream, config=config)
        return
    if _consumer_config_matches(getattr(existing, "config", None), config):
        return
    try:
        await js.add_consumer(settings.nats_stream, config=config)
    except Exception as exc:
        if not _consumer_update_rejected(exc):
            raise
        await js.delete_consumer(settings.nats_stream, settings.nats_worker_durable)
        await js.add_consumer(settings.nats_stream, config=config)


def _consumer_config_matches(existing_config: Any, desired_config: ConsumerConfig) -> bool:
    if existing_config is None:
        return False
    return (
        getattr(existing_config, "filter_subject", None) == desired_config.filter_subject
        and _ack_policy_equal(
            getattr(existing_config, "ack_policy", None), desired_config.ack_policy
        )
        and _float_equal(getattr(existing_config, "ack_wait", None), desired_config.ack_wait)
        and getattr(existing_config, "max_deliver", None) == desired_config.max_deliver
        and getattr(existing_config, "max_ack_pending", None) == desired_config.max_ack_pending
    )


def _ack_policy_equal(left: Any, right: Any) -> bool:
    return getattr(left, "value", left) == getattr(right, "value", right)


def _float_equal(left: Any, right: Any) -> bool:
    try:
        return abs(float(left) - float(right)) < 0.001
    except (TypeError, ValueError):
        return left == right


def _consumer_update_rejected(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "configuration" in text
        or "already exists" in text
        or "consumer name already in use" in text
    )


def _harvest_finished_message_tasks(tasks: set[asyncio.Task]) -> set[asyncio.Task]:
    pending: set[asyncio.Task] = set()
    for task in tasks:
        if task.done():
            _log_message_task_result(task)
        else:
            pending.add(task)
    return pending


async def _wait_for_message_task_capacity(
    tasks: set[asyncio.Task],
    *,
    timeout: float,
) -> set[asyncio.Task]:
    if not tasks:
        return tasks
    done, pending = await asyncio.wait(
        tasks,
        timeout=timeout,
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in done:
        _log_message_task_result(task)
    return set(pending)


async def _cancel_message_tasks(tasks: set[asyncio.Task]) -> None:
    if not tasks:
        return
    for task in tasks:
        task.cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, asyncio.CancelledError):
            continue
        if isinstance(result, BaseException):
            logger.error(
                "Deep Agents worker message task failed during shutdown.",
                exc_info=(type(result), result, result.__traceback__),
            )


def _log_message_task_result(task: asyncio.Task) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        return
    except BaseException as exc:
        logger.error(
            "Deep Agents worker message task failed.",
            exc_info=(type(exc), exc, exc.__traceback__),
        )


def _start_ack_progress_task(
    message: Any | None, *, interval_seconds: float
) -> asyncio.Task | None:
    if message is None or interval_seconds <= 0 or not hasattr(message, "in_progress"):
        return None
    return asyncio.create_task(_ack_progress_loop(message, interval_seconds=interval_seconds))


async def _ack_progress_loop(message: Any, *, interval_seconds: float) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await message.in_progress()
        except Exception:
            # Best-effort JetStream ack extension. The lease keepalive thread is
            # the authoritative liveness signal, so a failure here is not fatal —
            # but log it (don't silently swallow) so a persistently failing
            # in_progress is diagnosable after a redelivery incident.
            logger.debug("JetStream ack in_progress failed; continuing.", exc_info=True)


async def _stop_ack_progress_task(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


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


async def _ack_message(message: Any) -> bool:
    """Acknowledge a JetStream delivery and report observable success.

    Prefer ``ack_sync`` when the client exposes it so checkpoint deletion is
    ordered after the server confirms the ACK. Test doubles and older clients
    fall back to ``ack``. Failures stay content-free and return ``False`` so the
    caller retains resumable state instead of silently discarding it.
    """

    acknowledge = getattr(message, "ack_sync", None)
    if acknowledge is None:
        acknowledge = getattr(message, "ack", None)
    if acknowledge is None:
        return False
    try:
        await acknowledge()
    except Exception:
        logger.warning("JetStream acknowledgement failed; retaining resumable delivery state.")
        return False
    return True


async def _nak_message(message: Any, *, delay_seconds: float | None = None) -> None:
    if not hasattr(message, "nak"):
        return
    with contextlib.suppress(Exception):
        if delay_seconds is None:
            await message.nak()
        else:
            try:
                await message.nak(delay=delay_seconds)
            except TypeError:
                await message.nak()


async def amain() -> None:
    await NATSDeepAgentsWorker().run_forever()


def main() -> None:
    run_worker(amain)


if __name__ == "__main__":
    main()
