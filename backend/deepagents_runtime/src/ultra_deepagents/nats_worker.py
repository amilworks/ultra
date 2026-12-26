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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

from nats.aio.client import Client
from nats.js.api import AckPolicy, ConsumerConfig

from ultra_deepagents.code_execution.cleanup import (
    kill_sandbox_containers_for_run,
    reap_orphaned_sandbox_containers,
    remove_run_folders,
)
from ultra_deepagents.context_tools import clear_steer_file_authorizations
from ultra_deepagents.control_plane import Conflict, ControlPlaneError, Unavailable, is_temporary
from ultra_deepagents.papers.cleanup import remove_papers_of_deleted_uploads
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run.request import reads_notes
from ultra_deepagents.run_contract import FINISHED_STATUSES, RunStatus
from ultra_deepagents.run_control import (
    CONTROL_PLANE_RUN_NOT_FOUND_STATUS,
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
from ultra_deepagents.run_events import EventPublishError, RunEvents, event_message
from ultra_deepagents.run_folders import private_run_folder
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.worker.heartbeat import Heartbeat
from ultra_deepagents.worker.lease import LeaseKeepalive, renewal_interval
from ultra_deepagents.worker.loop import Ack, Delivery, Drop, Outcome, Retry, WorkerLoop, finish
from ultra_deepagents.worker.process import run_worker

logger = logging.getLogger(__name__)

T = TypeVar("T")

_PAPER_SWEEP_SECONDS = 3600.0

# The run is over, and its job needs no work.
_OVER = FINISHED_STATUSES | {CONTROL_PLANE_RUN_NOT_FOUND_STATUS}


class RunAuthorityUnavailableError(RuntimeError):
    """Durable run authority could not be established safely."""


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


def try_acquire_run_lock(settings: RuntimeSettings, run_id: str) -> RunLock | None:
    workspace_dir = Path(settings.workspace_root).expanduser() / run_id
    handle = (private_run_folder(workspace_dir) / "run.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return None
        raise
    return RunLock(handle)


@dataclass
class _Attempt:
    """A run in hand, and what this worker holds for it."""

    job: RunJobEnvelope
    events: RunEvents
    work: asyncio.Task[Outcome] = field(init=False)
    status_watch: asyncio.Task[None] | None = None
    heartbeat: asyncio.Task[None] | None = None
    lease: ControlPlaneRunLease | None = None
    keepalive: LeaseKeepalive | None = None
    # The status with which the run has ended elsewhere.
    ended_as: str = ""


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
        self._active_tasks: dict[str, asyncio.Task[Outcome]] = {}
        self._canceled_run_reasons: dict[str, str] = {}
        self._checkpointer: Any | None = None
        self._checkpointer_init_lock = asyncio.Lock()

    async def run_forever(self) -> None:
        """Take jobs until cancelled. Beside that, remove what crashed workers have left, and the
        papers of deleted uploads."""
        await self._reap_sandbox_containers_once()
        chores = [asyncio.create_task(self._paper_sweep_loop())]
        if self.settings.sandbox_reaper_interval_seconds > 0:
            chores.append(asyncio.create_task(self._sandbox_reaper_loop()))
        if self.settings.checkpointer_enabled and self.settings.checkpoint_retention_seconds > 0:
            chores.append(asyncio.create_task(self._checkpoint_gc_loop()))
        try:
            await self.loop.run()
        finally:
            for chore in chores:
                await _stop(chore)

    async def _listen_for_cancels(self, nc: Client) -> None:
        await nc.subscribe(self.settings.nats_cancel_subject, cb=self._handle_cancel_message)

    async def _sandbox_reaper_loop(self) -> None:
        """Periodically reap orphaned/leftover sandbox containers until cancelled."""
        interval = self.settings.sandbox_reaper_interval_seconds
        while True:
            await asyncio.sleep(interval)
            await self._reap_sandbox_containers_once()

    async def _reap_sandbox_containers_once(self) -> None:
        """Remove sandbox containers that a crash has left. A problem with Docker only logs."""
        try:
            reaped = await asyncio.to_thread(
                reap_orphaned_sandbox_containers,
                default_cap_seconds=self.settings.sandbox_timeout_seconds,
                grace_seconds=self.settings.sandbox_reaper_grace_seconds,
                max_per_sweep=self.settings.sandbox_reaper_max_per_sweep,
            )
        except Exception:
            logger.warning("Sandbox container reap failed; continuing.", exc_info=True)
            return
        if reaped:
            logger.info(
                "Reaped orphaned sandbox containers.",
                extra={"reaped": len(reaped)},
            )

    async def _paper_sweep_loop(self) -> None:
        """Let papers leave the library with their upload, at the start and once an hour."""
        while True:
            try:
                removed = await asyncio.to_thread(
                    remove_papers_of_deleted_uploads,
                    self.settings.paper_library,
                    self.settings.rarespot_upload_roots,
                )
                if removed:
                    logger.info(
                        "Papers left the library with their uploads.", extra={"papers": removed}
                    )
            except Exception:
                logger.warning("The paper library could not be swept.", exc_info=True)
            await asyncio.sleep(_PAPER_SWEEP_SECONDS)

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
        except Exception:
            logger.warning("Durable checkpoint initialization failed.", exc_info=True)
            return
        if checkpointer is None:
            return
        try:
            reaped = await checkpointer.gc(retention)
        except Exception:
            logger.warning("Durable checkpoint GC failed.", exc_info=True)
            return
        if reaped:
            logger.info(
                "Reaped abandoned durable checkpoint rows.",
                extra={"reaped": reaped},
            )

    async def _handle(self, delivery: Delivery) -> Outcome:
        """Do the run of a job. What cannot be done now comes back later."""
        try:
            job = RunJobEnvelope.from_dict(delivery.payload)
        except Exception as error:
            return Drop(f"not a chat job: {error!r}")
        if not job.run_id:
            return Drop("the job names no run")
        job_user_id.set(job.user_id.strip())
        about = {"run_id": job.run_id}
        try:
            return await self._do_run(job)
        except Conflict:
            logger.warning(
                "Another worker has the lease of a run. Its job comes back.", extra=about
            )
        except RunAuthorityUnavailableError:
            logger.error(
                "The control plane did not let a run start. Its job comes back.",
                extra=about,
                exc_info=True,
            )
        except CheckpointReconciliationPendingError:
            # The agent is done, and its last event is on the way to the control plane. The next
            # delivery finds the run ended. Until then the checkpoint must not start it again.
            logger.info(
                "A run waits for its last event to be stored. Its job comes back.", extra=about
            )
        except EventPublishError:
            logger.exception(
                "An event of a run did not reach NATS. Its job comes back.", extra=about
            )
        return self._try_again()

    async def _do_run(self, job: RunJobEnvelope) -> Outcome:
        run_id = job.run_id
        events = RunEvents(job, self._publish_event, worker_id=self.settings.worker_id)
        status = await self._safe_run_status(run_id)
        if status in _OVER:
            return await self._skip(events, run_id, status, "initial_status_check")
        lock = self._lock_run(run_id)
        if lock is None:
            return self._try_again()

        attempt = _Attempt(job, events)
        # A task of its own, so that a cancel that comes too late does not hit the clean-up.
        attempt.work = self._active_tasks[run_id] = asyncio.create_task(self._work(attempt))
        outcome: Outcome | None = None
        try:
            outcome = await attempt.work
        except asyncio.CancelledError:
            outcome = await self._settle_canceled(attempt)
        finally:
            await finish(self._clean_up(attempt, lock, settled=isinstance(outcome, Ack)))
        return outcome

    def _lock_run(self, run_id: str) -> RunLock | None:
        """None while this worker, or another one with the same workspace, has the run in hand."""
        lock = None
        if run_id not in self._active_tasks:
            lock = try_acquire_run_lock(self.settings, run_id)
        if lock is None:
            logger.warning(
                "A job came for a run that is in hand. It comes back.", extra={"run_id": run_id}
            )
        return lock

    async def _work(self, attempt: _Attempt) -> Outcome:
        """Take the lease, look at the status again, and let the agent run."""
        run_id = attempt.job.run_id
        if self.settings.control_status_poll_interval_seconds > 0:
            attempt.status_watch = asyncio.create_task(self._watch_status(attempt))
        attempt.lease = await self._acquire_run_lease_for_delivery(run_id)
        if attempt.lease is not None:
            attempt.keepalive = self._keep_lease(attempt, attempt.lease)
        await self._post_worker_heartbeat("busy", current_run_id=run_id)
        try:
            status = await self._safe_run_status(run_id)
            if status in _OVER:
                return await self._skip(attempt.events, run_id, status, "pre_compute_recheck")
            reason = self._canceled_run_reasons.get(run_id)
            if reason is not None:
                await attempt.events.canceled(reason)
                return self._settled(run_id)
            answer = await self._run_agent(attempt)
            if not attempt.events.ended:
                await attempt.events.completed(answer)
        except (
            CheckpointReconciliationPendingError,
            EventPublishError,
            RunAuthorityUnavailableError,
        ):
            raise
        except Exception as error:
            about = {"run_id": run_id, "error_type": type(error).__name__}
            if reads_notes(attempt.job):
                logger.error("A run with access to notes has failed.", extra=about)
            else:
                logger.exception("A run has failed.", extra=about)
            if not attempt.events.ended:
                await attempt.events.failed(error)
        return self._settled(run_id)

    async def _run_agent(self, attempt: _Attempt) -> str:
        job, events, lease = attempt.job, attempt.events, attempt.lease
        if job.messages_omitted:
            job = await self._with_messages(job, lease)
        options: dict[str, Any] = {}
        checkpointer = await self._ensure_checkpointer()
        if checkpointer is not None:
            options["checkpointer"] = checkpointer
        # New events are counted on from those that the control plane has stored.
        last_sequence, usage = await self._run_events_snapshot(job.run_id)
        events.sequencer.sequence = max(events.sequencer.sequence, last_sequence)
        if usage:
            options["prior_usage"] = usage
        profile = await self._load_user_profile(job.run_id)
        if profile:
            options["user_profile"] = profile
        if lease is not None:
            options["run_lease_worker_id"] = lease.worker_id
            options["run_lease_token"] = lease.lease_token

        def start_heartbeat() -> None:
            if attempt.heartbeat is None:
                attempt.heartbeat = asyncio.create_task(self._show_progress(attempt))

        try:
            return await self._run_job(
                job,
                self.settings,
                publish_event=events.publish,
                sequencer=events.sequencer,
                # The run says when. The last event of a finished run can still be on its way
                # to the control plane, and a heartbeat must not take its number.
                on_event_emission_ready=start_heartbeat,
                **options,
            )
        finally:
            # The next attempt learns again which files the user has added to the run.
            clear_steer_file_authorizations(job.run_id)
            await _stop(attempt.heartbeat)

    async def _settle_canceled(self, attempt: _Attempt) -> Outcome:
        """Find out who canceled the work, and what that means for the job."""
        run_id = attempt.job.run_id
        lease_lost = attempt.keepalive is not None and attempt.keepalive.lost
        reason = self._canceled_run_reasons.get(run_id)
        logger.warning(
            "The work on a run was canceled.",
            extra={
                "run_id": run_id,
                "lease_lost": lease_lost,
                "status": attempt.ended_as,
                "canceled_by_user": reason is not None,
                "worker_stops": self.loop.stopping,
            },
        )
        if lease_lost:
            # Another worker may have the run now, and only that one says how it ends.
            return self._try_again()
        if self.loop.stopping and reason is None:
            raise asyncio.CancelledError
        if attempt.ended_as and attempt.ended_as != RunStatus.CANCELED:
            return await self._skip(attempt.events, run_id, attempt.ended_as, "status_monitor")
        if not attempt.ended_as and reason is None:
            # Nobody has ended the run.
            return self._try_again()
        await attempt.events.canceled(reason or "canceled by control plane")
        return self._settled(run_id)

    async def _clean_up(self, attempt: _Attempt, lock: RunLock, *, settled: bool) -> None:
        run_id = attempt.job.run_id
        await _stop(attempt.status_watch)
        if attempt.keepalive is not None:
            await attempt.keepalive.stop()
        if not settled:
            # The next delivery must find what this one has saved.
            await self._release_checkpointer_thread(run_id)
        self._active_tasks.pop(run_id, None)
        await self._remove_containers(run_id)
        await self._post_worker_heartbeat("idle")
        if attempt.lease is not None:
            await self._give_back_lease(attempt.lease)
        lock.release()
        # Another delivery learns from the control plane that the run was canceled.
        self._canceled_run_reasons.pop(run_id, None)

    async def _skip(self, events: RunEvents, run_id: str, status: str, stage: str) -> Outcome:
        logger.info(
            "A run is over. Its job is not done.",
            extra={"run_id": run_id, "status": status, "stage": stage},
        )
        await events.skipped(control_status=status, stage=stage)
        return self._settled(run_id)

    def _settled(self, run_id: str) -> Ack:
        return Ack(after=functools.partial(self._settle_checkpoint, run_id))

    def _try_again(self) -> Retry:
        return Retry(job_ack_extension_interval(self.settings))

    def _keep_lease(self, attempt: _Attempt, lease: ControlPlaneRunLease) -> LeaseKeepalive:
        longest = job_ack_extension_interval(self.settings)
        return LeaseKeepalive(
            lease.run_id,
            functools.partial(self._lease_renew_sync, lease, self.settings),
            every=renewal_interval(self.settings.control_run_lease_ttl_seconds, longest),
            on_lost=attempt.work.cancel,
            each_time=functools.partial(self._heartbeat.send, "busy", lease.run_id),
        )

    async def _watch_status(self, attempt: _Attempt) -> None:
        """Cancel the work when the run ends without this worker."""
        run_id = attempt.job.run_id
        while True:
            await asyncio.sleep(self.settings.control_status_poll_interval_seconds)
            status = await self._safe_run_status(run_id)
            if status in _OVER:
                attempt.ended_as = status
                attempt.work.cancel()
                return

    async def _show_progress(self, attempt: _Attempt) -> None:
        while True:
            await asyncio.sleep(job_ack_extension_interval(self.settings))
            try:
                await attempt.events.heartbeat()
            except EventPublishError as error:
                logger.warning(
                    "A heartbeat of a run did not reach NATS. The run goes on.",
                    extra={"run_id": attempt.job.run_id, "error": str(error)},
                )

    async def _remove_containers(self, run_id: str) -> None:
        """Remove what a canceled command has left. Usually there is nothing."""
        with contextlib.suppress(Exception):
            removed = await asyncio.to_thread(kill_sandbox_containers_for_run, run_id)
            if removed:
                logger.info(
                    "Sandbox containers of an ended run were removed.",
                    extra={"run_id": run_id, "containers": len(removed)},
                )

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

    async def _with_messages(
        self, job: RunJobEnvelope, lease: ControlPlaneRunLease | None
    ) -> RunJobEnvelope:
        """The job with the chat that was too long for the queue. No agent may start without it."""
        if lease is None:
            raise RunAuthorityUnavailableError("no control plane to ask for the messages of a run")
        messages = await _until_answered(
            job.run_id,
            "messages",
            lambda: fetch_control_plane_run_messages(lease, self.settings),
        )
        return replace(job, messages=messages, messages_omitted=False)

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
            if isinstance(error, ControlPlaneError) and error.status == 404 and error.body:
                await self._remove_files(lease.run_id)
                return
            logger.warning(
                "The lease of a run was not released. It will run out.",
                extra={"run_id": lease.run_id, "error": str(error)},
            )

    async def _remove_files(self, run_id: str) -> None:
        """Its chat was deleted while this worker had the run. The control plane has removed the
        files that were there, so what the worker has written since is left for it to remove."""
        failed = await asyncio.to_thread(
            remove_run_folders, run_id, self.settings.workspace_root, self.settings.artifact_root
        )
        logger.info(
            "The files of a deleted run were removed.",
            extra={"run_id": run_id, "failed": [str(error) for error in failed]},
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

    async def _safe_run_status(self, run_id: str) -> str:
        """The status that the control plane has for the run, or "" when it does not say."""
        try:
            return await self._run_status(run_id, self.settings) or ""
        except Exception:
            logger.warning(
                "The status of a run is unknown. Its job goes on.",
                extra={"run_id": run_id},
                exc_info=True,
            )
            return ""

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
        subject, data, headers = event_message(event, self.settings)
        try:
            await self.loop.js.publish(subject, data, headers=headers)
        except Exception as error:
            raise EventPublishError(str(error)) from error


async def _stop(task: asyncio.Task[Any] | None) -> None:
    if task is not None:
        task.cancel()
        await asyncio.wait([task])


async def amain() -> None:
    await NATSDeepAgentsWorker().run_forever()


def main() -> None:
    run_worker(amain)


if __name__ == "__main__":
    main()
