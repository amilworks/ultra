"""What a sandbox command prints while it runs, as events of its run."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any

from ultra_deepagents.code_execution.progress import ExecuteProgressEvent
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.run.events import (
    PublishEvent,
    RunEventSequencer,
    normalize_tool_call_progress,
)
from ultra_deepagents.run.payloads import shortened

logger = logging.getLogger(__name__)


class CommandProgress:
    """Publishes sandbox stdout/stderr progress from execute worker threads.

    Docker execution runs below LangGraph's tool stream, usually inside
    ``asyncio.to_thread``. The backend can see partial stdout before the tool
    completes, but durable run events must still be stamped and published on the
    event loop that owns the run sequencer.
    """

    def __init__(
        self, *, context: Any, sequencer: RunEventSequencer, publish_event: PublishEvent
    ) -> None:
        self._context = context
        self._sequencer = sequencer
        self._publish_event = publish_event
        self._loop = asyncio.get_running_loop()
        self._redact_content = note_access_from_selection_context(
            getattr(context, "selection_context", None)
        ).enabled
        self._closed = False
        self._active_execute_payload: dict[str, Any] | None = None

    def emit_sync(self, progress: ExecuteProgressEvent) -> None:
        if self._closed:
            return
        future = asyncio.run_coroutine_threadsafe(self._publish(progress), self._loop)
        try:
            future.result(timeout=2)
        except Exception:
            logger.warning(
                "Execute progress publish failed; continuing run without progress event.",
                extra={"run_id": getattr(self._context, "run_id", "")},
                exc_info=True,
            )

    async def aclose(self) -> None:
        self._closed = True

    def bind_tool_event(self, tool_event: dict[str, Any]) -> None:
        payload = tool_event.get("payload")
        if not isinstance(payload, dict):
            return
        tool_name = str(payload.get("tool_name") or "").strip()
        if tool_name != "execute":
            return
        status = str(payload.get("status") or "").strip().lower()
        if status == "started":
            self._active_execute_payload = {
                "tool_call_id": payload.get("tool_call_id"),
                "task_id": tool_event.get("task_id"),
                "scope_id": tool_event.get("scope_id"),
                "agent_role": tool_event.get("agent_role"),
            }
        elif status in {"completed", "failed", "error"}:
            self._active_execute_payload = None

    async def _publish(self, progress: ExecuteProgressEvent) -> None:
        active_payload = self._active_execute_payload
        if not active_payload:
            return
        payload = (
            {
                "redacted": True,
                "progress_kind": "output",
                "progress_index": int(progress.progress_index),
            }
            if self._redact_content
            else _progress_payload(progress)
        )
        if active_payload.get("tool_call_id"):
            payload["tool_call_id"] = active_payload["tool_call_id"]
        event = normalize_tool_call_progress(self._context, payload)
        if active_payload.get("task_id"):
            event["task_id"] = active_payload["task_id"]
        if active_payload.get("scope_id"):
            event["scope_id"] = active_payload["scope_id"]
        if active_payload.get("agent_role"):
            event["agent_role"] = active_payload["agent_role"]
        stamped = self._sequencer.stamp(event)
        allocated_sequence = stamped.get("sequence")
        try:
            await self._publish_event(stamped)
        except Exception:
            if (
                isinstance(allocated_sequence, int)
                and self._sequencer.sequence == allocated_sequence
            ):
                self._sequencer.sequence = allocated_sequence - 1
            raise


def _progress_payload(progress: ExecuteProgressEvent) -> dict[str, Any]:
    command_hash = hashlib.sha256(progress.command.encode("utf-8")).hexdigest()
    return {
        "command_preview": shortened(progress.command),
        "command_hash": f"sha256:{command_hash}",
        "progress_kind": "output",
        "stream": progress.stream,
        "text": progress.text,
        "elapsed_seconds": round(float(progress.elapsed_seconds), 3),
        "output_size_chars": int(progress.output_size_chars),
        "progress_index": int(progress.progress_index),
        "suppressed_line_count": int(progress.suppressed_line_count),
    }
