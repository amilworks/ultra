"""What a sandbox command prints while it runs, as events of its run."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Self

from ultra_deepagents.code_execution.progress import (
    ExecuteProgressEvent,
    reset_execute_progress_sink,
    set_execute_progress_sink,
)
from ultra_deepagents.run import events
from ultra_deepagents.run.events import RunEmitter
from ultra_deepagents.run.payloads import shortened

logger = logging.getLogger(__name__)


class CommandProgress:
    """Publishes what the sandbox prints, from the start to the end of the ``with`` block.

    Docker execution runs below LangGraph's tool stream, usually inside
    ``asyncio.to_thread``. The backend can see partial stdout before the tool
    completes, but durable run events must still be stamped and published on the
    event loop that owns the run sequencer.
    """

    def __init__(self, emit: RunEmitter, *, redacted: bool = False) -> None:
        self._emit = emit
        self._loop = asyncio.get_running_loop()
        self._redacted = redacted
        self._closed = False
        # The start of the command that runs now: the sandbox does not know its call.
        self._started: dict[str, Any] | None = None

    def __enter__(self) -> Self:
        self._token = set_execute_progress_sink(self._emit_sync)
        return self

    def __exit__(self, *_error: object) -> None:
        reset_execute_progress_sink(self._token)
        self._closed = True

    def _emit_sync(self, progress: ExecuteProgressEvent) -> None:
        if self._closed:
            return
        future = asyncio.run_coroutine_threadsafe(self._publish(progress), self._loop)
        try:
            future.result(timeout=2)
        except Exception:
            logger.warning("Execute progress publish is late; the command goes on.", exc_info=True)

    def bind_tool_event(self, tool_event: dict[str, Any]) -> None:
        payload = tool_event["payload"]
        if payload["tool_name"] == "execute":
            self._started = tool_event if payload["status"] == "started" else None

    async def _publish(self, progress: ExecuteProgressEvent) -> None:
        if self._started is None:
            return
        payload = (
            {"redacted": True, "progress_kind": "output", "progress_index": progress.progress_index}
            if self._redacted
            else _progress_payload(progress)
        )
        payload["tool_call_id"] = self._started["payload"]["tool_call_id"]
        event = events.command_progress(payload)
        await self._emit.offer({**event, "agent_role": self._started["agent_role"]})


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
