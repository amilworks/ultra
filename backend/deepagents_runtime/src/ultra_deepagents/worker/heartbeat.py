"""Tells the control plane that a worker is alive, and what it has in hand."""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import socket
import time
from collections.abc import Callable
from typing import Any

from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError, Identity
from ultra_deepagents.settings import RuntimeSettings

logger = logging.getLogger(__name__)


class Heartbeat:
    """Each one is sent once and may fail, because the next one follows soon."""

    def __init__(
        self,
        settings: RuntimeSettings,
        *,
        worker_id: str,
        worker_kind: str,
        metadata: Callable[[], dict[str, Any]],
    ) -> None:
        self._settings = settings
        self._control = ControlPlane(
            settings.control_base_url, settings.control_worker_token, Identity()
        )
        self._next_idle = 0.0
        self._metadata = metadata
        self._worker = {
            "worker_id": worker_id,
            "worker_kind": worker_kind,
            "hostname": socket.gethostname(),
            "version": _package_version(),
        }

    def send(self, status: str, job_id: str | None = None) -> None:
        if not self._settings.control_base_url:
            return
        body = {
            **self._worker,
            "status": status,
            "current_run_id": job_id,
            "metadata": self._metadata(),
        }
        try:
            self._control.request(
                "POST",
                "/v2/workers/heartbeat",
                body,
                timeout=self._settings.control_status_timeout_seconds,
            )
        except ControlPlaneError as error:
            logger.warning(
                "The control plane did not get a heartbeat of this worker.",
                extra={"status": status, "error": str(error)},
            )

    async def idle(self) -> None:
        """For a loop without jobs, which calls this often. Most calls send nothing."""
        interval = self._settings.worker_heartbeat_interval_seconds
        now = time.monotonic()
        if interval > 0 and now >= self._next_idle:
            self._next_idle = now + interval
            await asyncio.to_thread(self.send, "idle")


def _package_version() -> str:
    try:
        return importlib.metadata.version("ultra-deepagents")
    except importlib.metadata.PackageNotFoundError:
        return "dev"
