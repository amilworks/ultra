"""The events of a run on their way from the chat worker to the control plane."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.run.events import RunEventSequencer
from ultra_deepagents.run_contract import ENDING_EVENTS, EventKind
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


class EventPublishError(RuntimeError):
    """An event did not reach NATS."""


class RunEvents:
    """The events of one run, those of the agent and those of the worker, with one count for both."""

    def __init__(
        self,
        job: RunJobEnvelope,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        *,
        worker_id: str,
    ) -> None:
        self.sequencer = RunEventSequencer(job.run_id)
        # The run has got its last event.
        self.ended = False
        self._job = job
        self._send = send
        self._worker_id = worker_id
        self._one_at_a_time = asyncio.Lock()
        self._heartbeats = 0

    async def publish(self, event: dict[str, Any]) -> None:
        """Send an event that has its number and its ID."""
        async with self._one_at_a_time:
            await self._send(event)
            # An event can bring its own number. No other event may get it again.
            self.sequencer.sequence = max(self.sequencer.sequence, _sequence(event) or 0)
            self.ended = self.ended or event.get("event_kind") in ENDING_EVENTS

    async def heartbeat(self) -> None:
        """Show that the run goes on, also while the agent is silent."""
        async with self._one_at_a_time:
            if self.ended:
                return
            self._heartbeats += 1
            sequence = self.sequencer.next_sequence()
            await self._send(
                self._event(
                    EventKind.RUN_HEARTBEAT,
                    f"worker_heartbeat_{sequence:06d}",
                    "Worker heartbeat.",
                    {"status": "alive", "heartbeat_index": self._heartbeats},
                    sequence=sequence,
                    level="debug",
                    by="worker",
                )
            )

    async def skipped(self, *, control_status: str, stage: str) -> None:
        """The run was over before this worker could do it, or meanwhile."""
        await self.publish(
            self._event(
                EventKind.RUN_WORKER_SKIPPED,
                "worker_skipped",
                "Worker skipped job because the control plane run is not runnable.",
                {
                    "ack_action": "ack",
                    "control_status": control_status,
                    "reason": "control_plane_not_runnable",
                    "stage": stage,
                    "worker_id": self._worker_id,
                },
                level="warning",
                by="worker",
            )
        )

    async def canceled(self, reason: str) -> None:
        await self.publish(
            self._event(EventKind.RUN_CANCELED, "canceled", "Run canceled.", {"reason": reason})
        )

    async def completed(self, answer: str) -> None:
        await self.publish(
            self._event(
                EventKind.RUN_COMPLETED,
                "worker_completed",
                "Run completed.",
                {"response_text": answer},
            )
        )

    async def failed(self, error: Exception) -> None:
        kind = type(error).__name__
        payload: dict[str, Any] = {
            "error": str(error) or kind,
            "error_type": kind,
            "stage": "worker",
        }
        if reads_notes(self._job):
            payload |= {"error": "Notes-enabled run failed.", "redacted": True}
        await self.publish(
            self._event(
                EventKind.RUN_FAILED, "worker_failed", "Run failed.", payload, level="error"
            )
        )

    def _event(
        self,
        kind: EventKind,
        name: str,
        message: str,
        payload: dict[str, Any],
        *,
        sequence: int | None = None,
        level: str = "info",
        by: str = "coordinator",
    ) -> dict[str, Any]:
        return {
            # The same in every delivery of the job, so that a repeated event is stored once.
            "event_id": f"evt_{self._job.run_id}_{name}",
            "sequence": sequence or self.sequencer.next_sequence(),
            "run_id": self._job.run_id,
            "thread_id": self._job.thread_id,
            "event_kind": kind,
            "event_type": "run",
            "node_name": by,
            "agent_role": by,
            "level": level,
            "message": message,
            "payload": payload,
        }


def reads_notes(job: RunJobEnvelope) -> bool:
    """Then the text of an error can hold private text, and stays on neither side."""
    return note_access_from_selection_context(job.selection_context).enabled


def event_message(
    event: dict[str, Any], settings: RuntimeSettings
) -> tuple[str, bytes, dict[str, str] | None]:
    """The subject, the data and the headers of an event for JetStream."""
    event = _without_nul(event)
    message_id = _message_id(event)
    return (
        _subject(str(event.get("run_id") or ""), settings),
        json.dumps(event, default=str).encode("utf-8"),
        {"Nats-Msg-Id": message_id} if message_id else None,
    )


def _subject(run_id: str, settings: RuntimeSettings) -> str:
    """All events of a run go through one partition, which keeps their order."""
    partitions = min(256, max(1, settings.nats_event_partitions))
    return f"{settings.nats_events_subject}.p.{_fnv1a_32(run_id) % partitions}"


def _fnv1a_32(value: str) -> int:
    hash_value = 2166136261
    for byte in value.encode("utf-8"):
        hash_value ^= byte
        hash_value = (hash_value * 16777619) & 0xFFFFFFFF
    return hash_value


def _message_id(event: dict[str, Any]) -> str:
    event_id = str(event.get("event_id") or "").strip()
    if event_id:
        return f"event:{event_id}"
    run_id = str(event.get("run_id") or "").strip()
    sequence = _sequence(event)
    if run_id and sequence is not None:
        return f"event:{run_id}:{sequence}"
    return ""


def _sequence(event: dict[str, Any]) -> int | None:
    sequence = event.get("sequence")
    return sequence if isinstance(sequence, int) and sequence >= 0 else None


def _without_nul(value: Any) -> Any:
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
        return {_without_nul(key): _without_nul(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_nul(item) for item in value]
    return value
