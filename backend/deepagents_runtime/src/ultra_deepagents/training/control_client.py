"""What the training worker tells the control plane about the job in its hands.

Synchronous, because the lease is renewed and progress is reported from threads.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

from ultra_deepagents.control_plane import (
    Conflict,
    ControlPlane,
    ControlPlaneError,
    Identity,
    is_temporary,
    with_retries,
)
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.training.envelope import TrainingJobEnvelope
from ultra_deepagents.worker.lease import ACQUIRE_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

# A gold set can have thousands of items, and the receipt of a review job 16 frames of suggestions.
# The control plane stores all of it before it answers.
_RESULT_TIMEOUT_SECONDS = 30.0
# Two minutes of patience: a restart of the control plane must not cost hours of training.
_RESULT_ATTEMPTS = 12
_RESULT_PAUSE_SECONDS = 2.0


class TrainingControlClient:
    """The control plane, as the worker of one job sees it.

    Renewals and progress have the short timeout of the settings, because the next one follows soon.
    Results are sent until they arrive.
    """

    def __init__(
        self,
        settings: RuntimeSettings,
        job: TrainingJobEnvelope,
        *,
        worker_id: str,
        lease_ttl_seconds: float,
    ) -> None:
        self._control = ControlPlane(
            settings.control_base_url,
            settings.control_worker_token,
            Identity(user_id=job.owner_user_id, org_id=job.owner_org_id, role="researcher"),
        )
        self._job = job
        self._worker_id = worker_id
        self._lease_ttl_seconds = lease_ttl_seconds
        self._lease_token = ""
        self._timeout = settings.control_status_timeout_seconds

    def acquire_lease(self) -> None:
        """Raises ``Conflict`` when the job is over, or while another worker has it."""
        lease = self._send(
            "POST",
            self._job_path("lease"),
            {"worker_id": self._worker_id, "ttl_seconds": self._lease_ttl_seconds},
            timeout=ACQUIRE_TIMEOUT_SECONDS,
        )
        self._lease_token = lease["lease_token"]

    def renew_lease(self) -> None:
        """Raises ``Conflict`` when the job is over, or another worker has it."""
        self._send(
            "PATCH",
            self._job_path("lease"),
            {"lease_token": self._lease_token, "ttl_seconds": self._lease_ttl_seconds},
        )

    def release_lease(self) -> None:
        try:
            self._send("DELETE", self._job_path("lease"), {"lease_token": self._lease_token})
        except ControlPlaneError as error:
            logger.warning(
                "The lease of a training job was not released. It will run out.",
                extra={"job_id": self._job.job_id, "error": str(error)},
            )

    def append_event(
        self, event_type: str, message: str, metadata: dict[str, Any] | None = None
    ) -> None:
        """Best effort: a job never fails because of a report about it."""
        try:
            self._send(
                "POST",
                self._job_path("events"),
                {"event_type": event_type, "message": message, "metadata": metadata or {}},
            )
        except ControlPlaneError as error:
            logger.warning(
                "An event of a training job was not stored.",
                extra={"job_id": self._job.job_id, "event_type": event_type, "error": str(error)},
            )

    def finish_job(
        self, status: str, *, error: str = "", output_summary: dict[str, Any] | None = None
    ) -> None:
        """Store how the job ended. Raises ``Conflict`` when it is over, or another worker has it."""
        self._send_result(
            "PATCH",
            self._job_path("status"),
            {"status": status, "error": error, "output_summary": output_summary or {}},
        )

    def upsert_model_status(self, payload: dict[str, Any]) -> None:
        self._send_result("POST", self._job_path("status-result"), payload)

    def insert_benchmark_run(self, payload: dict[str, Any]) -> None:
        self._send_result("POST", self._job_path("benchmark-result"), payload)

    def finalize_gold_set(self, payload: dict[str, Any]) -> None:
        self._send_result("POST", self._job_path("gold-result"), payload)

    def register_model_version(self, payload: dict[str, Any]) -> None:
        # Named after the job, so that a job that runs again does not leave a second candidate.
        version_id = f"version_{self._job.job_id.rpartition('_')[2]}"
        try:
            self._send_result(
                "POST",
                f"/v2/training/models/{quote(self._job.model_key, safe='')}/versions",
                {"version_id": version_id, **payload},
            )
        except Conflict as conflict:
            if conflict.reason != "already exists":
                raise

    def _job_path(self, name: str) -> str:
        return f"/v2/training/jobs/{quote(self._job.job_id, safe='')}/{name}"

    def _send_result(self, method: str, path: str, body: dict[str, Any]) -> None:
        with_retries(
            lambda: self._send(method, path, body, timeout=_RESULT_TIMEOUT_SECONDS),
            attempts=_RESULT_ATTEMPTS,
            pause=_RESULT_PAUSE_SECONDS,
            retry_if=is_temporary,
        )

    def _send(
        self, method: str, path: str, body: dict[str, Any], *, timeout: float | None = None
    ) -> Any:
        headers = {"X-Ultra-Training-Lease": self._lease_token} if self._lease_token else None
        return self._control.request(
            method, path, body, timeout=timeout or self._timeout, headers=headers
        )
