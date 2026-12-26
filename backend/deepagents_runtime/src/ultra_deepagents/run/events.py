"""The events of a run: the number that each one gets, how it goes out, and what each kind says."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.run_contract import EventKind

PublishEvent = Callable[[dict[str, Any]], Awaitable[None]]
logger = logging.getLogger(__name__)


class RunEventSequencer:
    """Single per-run monotonic source_sequence allocator.

    Every event a run emits — streamed model output AND worker-side lifecycle
    events (heartbeats, completed/failed/canceled/skipped) — must draw its
    sequence from ONE of these so the control plane's per-run source_sequence
    stays gapless and collision-free. Two separate counters would eventually
    assign the same number to two different events, which the control plane's
    UNIQUE(run_id, source_sequence) index rejects (and, under the strict
    partition consumer, wedges ingest). ``next_sequence`` is safe to call from
    concurrent coroutines because it never awaits: asyncio runs it to
    completion atomically on the single event-loop thread.
    """

    def __init__(self, run_id: str, *, start: int = 0) -> None:
        self.run_id = run_id
        # On resume the worker seeds ``start`` above the run's already-persisted
        # events so resumed event ids never collide with (and get deduped
        # against) the original partial run's events.
        self.sequence = max(0, int(start))

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def stamp(self, event: dict[str, Any]) -> dict[str, Any]:
        sequence = self.next_sequence()
        event_id = f"evt_{self.run_id}_{sequence:06d}"
        return {"sequence": sequence, "event_id": event_id, **event}

    def give_back(self, sequence: int) -> None:
        """Let the next event have the number of an event that did not go out.

        A number that no event has would hold up the strict per-run ingest gate. But when
        another event has been numbered since, the number is genuinely spent, and the control
        plane's bounded-retry backstop absorbs the gap.
        """
        if self.sequence == sequence:
            self.sequence = sequence - 1


class RunEmitter:
    """Sends what happens in a run, each event with the run, the time, a number and an ID."""

    def __init__(
        self, context: AgentRunContext, sequencer: RunEventSequencer, publish: PublishEvent
    ) -> None:
        self._run = {"run_id": context.run_id, "thread_id": context.thread_id}
        self._sequencer = sequencer
        self._publish = publish

    async def send(self, event: dict[str, Any]) -> None:
        """Send an event that the run cannot do without: a failure ends the run."""
        await self._publish(self._stamped(event))

    async def offer(self, event: dict[str, Any]) -> None:
        """Send an event that the run can do without: a failure is logged."""
        stamped = self._stamped(event)
        try:
            await self._publish(stamped)
        except Exception:
            self._sequencer.give_back(stamped["sequence"])
            logger.warning(
                "Trace event publish failed; continuing run without it.",
                extra={"run_id": stamped["run_id"], "event_kind": stamped["event_kind"]},
                exc_info=True,
            )

    def _stamped(self, event: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        return self._sequencer.stamp({**self._run, "ts": now, **event})


def run_started(context: AgentRunContext) -> dict[str, Any]:
    return _event(
        EventKind.RUN_STARTED,
        {"workspace_root": context.workspace_root, "artifact_root": context.artifact_root},
        event_type="run",
        message="Deep Agents run started.",
    )


def run_resumed() -> dict[str, Any]:
    return _event(
        EventKind.RUN_RESUMED,
        {"resumed_from_checkpoint": True},
        event_type="run",
        message="Resuming run from durable checkpoint.",
    )


def run_completed(
    response_text: str,
    *,
    conversation_title: str = "",
    title_generation: dict[str, Any] | None = None,
    usage: TokenUsage | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"response_text": response_text}
    if conversation_title.strip():
        payload["conversation_title"] = conversation_title.strip()
    if title_generation:
        payload["title_generation"] = title_generation
    if usage:
        payload["usage"] = usage.payload()
    return _event(EventKind.RUN_COMPLETED, payload, event_type="run", message=response_text)


def run_failed(error: BaseException, *, redacted: bool = False) -> dict[str, Any]:
    message = "Notes-enabled run failed." if redacted else str(error)
    payload: dict[str, Any] = {"error": message, "error_type": type(error).__name__}
    if redacted:
        payload["redacted"] = True
    return _event(EventKind.RUN_FAILED, payload, event_type="run", level="error", message=message)


def token_usage(usage: TokenUsage, *, usage_event_id: str, provider: str = "") -> dict[str, Any]:
    payload = {"usage_event_id": usage_event_id, **usage.payload()}
    if provider:
        payload["provider"] = provider
    return _event(EventKind.RUN_TOKEN_USAGE, payload, event_type="run", level="debug")


def message_delta(text: str) -> dict[str, Any]:
    return _event(
        EventKind.MESSAGE_DELTA,
        {"text": text, "source": "coordinator"},
        event_type="message",
        message=text,
    )


def subagent_message_delta(
    name: str,
    text: str,
    *,
    task_id: str | None = None,
    payload: dict[str, Any] | None = None,
    redacted: bool = False,
) -> dict[str, Any]:
    said: dict[str, Any] = {"redacted": True}
    if not redacted:
        said = {"text": text, **_json_safe(payload)}
    return _event(
        EventKind.SUBAGENT_MESSAGE_DELTA,
        {"source": name, **said},
        event_type="subagent_message",
        node_name=name,
        agent_role=name,
        message=None if redacted else text,
    ) | {"task_id": task_id}


def tool_call(tool_name: str, status: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _event(
        EventKind(f"tool_call.{status}"),
        # The payload can hold arguments of the tool that have the same names.
        {**_json_safe(payload), "tool_name": tool_name, "status": status},
        event_type="tool_call",
        node_name=f"tool:{tool_name}",
        agent_role="tool",
        level="error" if status == "failed" else "info",
        message=f"{tool_name} {status}",
    )


def command_progress(payload: dict[str, Any]) -> dict[str, Any]:
    return _event(
        EventKind.TOOL_CALL_PROGRESS,
        {"tool_name": "execute", "status": "progress", **payload},
        event_type="tool_call",
        node_name="tool:execute",
        agent_role="tool",
        level="debug",
        message=payload.get("text", ""),
    )


def artifact_created(
    *, artifact_id: str, path: str, title: str, payload: dict[str, Any]
) -> dict[str, Any]:
    return _event(
        EventKind.ARTIFACT_CREATED,
        {"artifact_id": artifact_id, "path": path, "title": title, **_json_safe(payload)},
        event_type="artifact",
        node_name="artifact",
        agent_role=None,
        message=title or path,
    )


def reasoning_delta(
    text: str, *, status: str, redacted: bool = False, reasoning_chars: int = 0
) -> dict[str, Any]:
    """Coalesced model-thinking text, streamed so the UI can show progress
    during the otherwise-silent reasoning phase. Never part of the answer."""
    thought: dict[str, Any] = {"text": text}
    if redacted:
        thought = {"redacted": True, "reasoning_chars": reasoning_chars}
    return _event(
        EventKind.TRACE_REASONING_DELTA,
        {"source": "coordinator", "status": status, **thought},
        event_type="trace",
        node_name="reasoning",
        agent_role="reasoning",
        level="debug",
        message=None if redacted else text,
    )


def notice(source: str, text: str, *, level: str, **details: Any) -> dict[str, Any]:
    """What the runner tells the model between two turns, for the trace."""
    return _event(
        EventKind.TRACE_MESSAGE_DELTA,
        {"text": text, **details},
        event_type="trace",
        node_name=source,
        agent_role=source,
        level=level,
        message=text,
    )


def history_quarantined(message_count: int) -> dict[str, Any]:
    return _event(
        EventKind.TRACE_HISTORY_QUARANTINED,
        {"reason": "model_protocol", "message_count": message_count},
        event_type="trace",
        node_name="model_input",
        level="warning",
    )


def model_prompt(payload: dict[str, Any]) -> dict[str, Any]:
    return _event(
        EventKind.TRACE_MODEL_PROMPT, payload, event_type="trace", node_name="model_input"
    )


def model_stalled(payload: dict[str, Any]) -> dict[str, Any]:
    return _event(
        EventKind.TRACE_MODEL_STALLED,
        payload,
        event_type="trace",
        node_name="model",
        level="warning",
    )


def model_terminal(payload: dict[str, Any]) -> dict[str, Any]:
    return _event(
        EventKind.TRACE_MODEL_TERMINAL,
        payload,
        event_type="trace",
        node_name="model",
        level="warning",
    )


def _event(
    kind: EventKind,
    payload: dict[str, Any],
    *,
    event_type: str,
    node_name: str = "coordinator",
    agent_role: str | None = "coordinator",
    level: str = "info",
    message: str | None = "",
) -> dict[str, Any]:
    return {
        "event_kind": kind,
        "event_type": event_type,
        "node_name": node_name,
        "agent_role": agent_role,
        "level": level,
        "message": message,
        "payload": payload,
    }


def _json_safe(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    safe: dict[str, Any] = json.loads(json.dumps(payload, default=str))
    return safe
