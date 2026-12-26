"""The durable events for the tool calls and the subagents in the agent's stream."""

from __future__ import annotations

import re
from typing import Any

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.notes.tools import NOTE_TOOL_NAMES
from ultra_deepagents.run.events import normalize_subagent_message_delta, normalize_tool_call
from ultra_deepagents.run.messages import text_of
from ultra_deepagents.run.notes_events import notes_payload, redacted_notes_payload
from ultra_deepagents.run.payloads import (
    compact_mapping,
    compact_value,
    shortened,
    without_empty,
)
from ultra_deepagents.run.stream_events import (
    is_context_summary,
    namespace_of,
    new_text,
    subagent_of,
)

_STATUS_BY_EVENT = {
    "tool-started": "started",
    "tool-finished": "completed",
    "tool-error": "failed",
}
_FAILED_DELEGATION_RE = re.compile(
    r"\b(?:cannot|can't|unable to|failed to)\s+(?:invoke|launch|run|call)\s+subagent\b"
    r"|\bsubagent\b[^.\n]{0,120}\b(?:does not exist|not registered|unknown|invalid)\b"
    r"|\b(?:unknown|invalid)\s+subagent(?:\s+type)?\b"
    r"|\bonly allowed types\b|\bonly available (?:types|subagents)\b",
    re.IGNORECASE,
)


def tool_event_of(
    context: AgentRunContext,
    event: dict[str, Any],
    tool_names_by_call_id: dict[str, str],
) -> dict[str, Any] | None:
    if event["method"] != "tools":
        return None
    data = event["params"]["data"]
    status = _STATUS_BY_EVENT.get(data["event"])
    if status is None:
        return None
    tool_call_id = data["tool_call_id"]
    if status == "started":
        # Only the start of a call names its tool.
        tool_names_by_call_id[tool_call_id] = data["tool_name"]
    tool_name = tool_names_by_call_id.get(tool_call_id)
    if not tool_name:
        return None
    tool_input = data.get("input")
    output = data.get("output")
    if tool_name in NOTE_TOOL_NAMES:
        return _tool_call_event(
            context,
            tool_name=tool_name,
            status=status,
            payload=notes_payload(
                tool_name,
                status,
                tool_call_id=tool_call_id,
                tool_input=tool_input,
                tool_output=output,
            ),
        )
    payload: dict[str, Any] = {"tool_call_id": tool_call_id}
    if tool_input is not None:
        payload.update(compact_mapping(tool_input))
        payload["input"] = compact_value(tool_input)
    if output is not None:
        payload["output_preview"] = shortened(output)
        payload["output_size_chars"] = len(str(output))
        if tool_name == "execute":
            payload["exit_code"] = _exit_code_of(output)
    if status == "failed":
        payload["error"] = shortened(data["message"])
    return _tool_call_event(
        context,
        tool_name=tool_name,
        status=status,
        payload=without_empty(payload),
    )


def _tool_call_event(
    context: AgentRunContext,
    *,
    tool_name: str,
    status: str,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized_payload = dict(payload or {})
    if tool_name in NOTE_TOOL_NAMES:
        normalized_payload = redacted_notes_payload(
            tool_name,
            status,
            normalized_payload,
        )
    elif note_access_from_selection_context(context.selection_context).enabled:
        # A model can copy untrusted Note text into the arguments or result of
        # any other tool. Keep only lifecycle identity even if a future change
        # accidentally expands the deliberately narrow Notes agent surface.
        tool_call_id = str(normalized_payload.get("tool_call_id") or "").strip()
        normalized_payload = {"redacted": True}
        if tool_call_id:
            normalized_payload["tool_call_id"] = tool_call_id[:256]
    return normalize_tool_call(
        context,
        tool_name=tool_name,
        status=status,
        payload=normalized_payload,
    )


def _exit_code_of(value: Any) -> int | None:
    """Recover Deep Agents' terminal exit marker without parsing command stdout loosely."""

    direct = (
        value.get("exit_code") if isinstance(value, dict) else getattr(value, "exit_code", None)
    )
    if isinstance(direct, int) and not isinstance(direct, bool):
        return direct
    text = text_of(value) or (value if isinstance(value, str) else "")
    if not text:
        return None
    match = re.search(
        r"\[Command (?:succeeded|failed) with exit code (-?\d+)\]"
        r"(?:\n\[Output was truncated due to size limits\])?\s*\Z",
        text,
    )
    return int(match.group(1)) if match else None


def with_runtime_image(
    tool_event: dict[str, Any],
    image_digest: str,
) -> dict[str, Any]:
    """Bind execute lifecycle evidence to the immutable launched image ID."""

    payload = tool_event.get("payload")
    if not isinstance(payload, dict) or payload.get("tool_name") != "execute":
        return tool_event
    normalized = str(image_digest or "").strip().lower()
    if re.fullmatch(r"sha256:[0-9a-f]{64}", normalized) is None:
        return tool_event
    annotated = dict(tool_event)
    annotated["payload"] = {**payload, "runtime_image_digest": normalized}
    return annotated


def with_tool_scope(
    tool_event: dict[str, Any],
    stream_event: dict[str, Any],
    subagent_names: dict[str, str],
) -> dict[str, Any]:
    subagent_name = subagent_of(stream_event, subagent_names)
    if not subagent_name:
        return tool_event
    payload = dict(tool_event.get("payload") or {})
    payload.setdefault("namespace", namespace_of(stream_event))
    payload.setdefault("subagent_name", subagent_name)
    scoped = dict(tool_event)
    scoped["payload"] = payload
    scoped["agent_role"] = subagent_name
    tool_name = str(payload.get("tool_name") or "").strip()
    if tool_name:
        scoped["node_name"] = f"{subagent_name}:tool:{tool_name}"
    return scoped


def with_usage_scope(
    usage_event: dict[str, Any],
    stream_event: dict[str, Any],
    subagent_names: dict[str, str],
) -> dict[str, Any]:
    subagent_name = subagent_of(stream_event, subagent_names)
    if not subagent_name:
        return usage_event
    payload = dict(usage_event.get("payload") or {})
    payload.setdefault("namespace", namespace_of(stream_event))
    payload.setdefault("subagent_name", subagent_name)
    scoped = dict(usage_event)
    scoped["payload"] = payload
    scoped["agent_role"] = subagent_name
    scoped["node_name"] = f"{subagent_name}:model"
    return scoped


def with_failed_delegation(tool_event: dict[str, Any]) -> dict[str, Any]:
    payload = tool_event["payload"]
    if payload["tool_name"] != "task" or payload["status"] != "completed":
        return tool_event
    reply = " ".join(payload.get("output_preview", "").split())
    if not _FAILED_DELEGATION_RE.search(reply):
        return tool_event
    return {
        **tool_event,
        "payload": {
            **payload,
            "delegation_failure": True,
            "delegation_failure_reason": reply[:500],
        },
    }


def subagent_text_event(
    context: AgentRunContext,
    event: dict[str, Any],
    subagent_names: dict[str, str],
) -> dict[str, Any] | None:
    subagent_name = subagent_of(event, subagent_names)
    if not subagent_name:
        return None
    text = new_text(event)
    if not text or is_context_summary(event):
        return None
    _, metadata = event["params"]["data"]
    return normalize_subagent_message_delta(
        context,
        name=subagent_name,
        text=text,
        task_id=metadata.get("run_id"),
        payload={"namespace": namespace_of(event)},
        redacted=note_access_from_selection_context(context.selection_context).enabled,
    )


def tool_name_of(tool_event: dict[str, Any]) -> str:
    payload = tool_event.get("payload")
    if isinstance(payload, dict):
        return str(payload.get("tool_name") or "")
    return ""


def track_active_call(
    active_tool_calls: dict[str, int],
    tool_event: dict[str, Any],
) -> None:
    payload = tool_event.get("payload")
    if not isinstance(payload, dict):
        return
    tool_name = str(payload.get("tool_name") or "").strip()
    call_id = str(payload.get("tool_call_id") or "").strip()
    key = call_id or (f"anonymous:{tool_name}" if tool_name else "")
    if not key:
        return
    status = str(payload.get("status") or "").strip().lower()
    if status == "started":
        active_tool_calls[key] = active_tool_calls.get(key, 0) + 1
        return
    if status not in {"completed", "failed", "error", "canceled"}:
        return
    remaining = active_tool_calls.get(key, 0) - 1
    if remaining > 0:
        active_tool_calls[key] = remaining
    else:
        active_tool_calls.pop(key, None)


def any_active(active_tool_calls: dict[str, int]) -> bool:
    return any(count > 0 for count in active_tool_calls.values())


def track_delegation(evidence: dict[str, int], tool_event: dict[str, Any]) -> None:
    payload = tool_event.get("payload")
    if not isinstance(payload, dict):
        return
    if str(payload.get("tool_name") or "").strip() != "task":
        return
    status = str(payload.get("status") or "").strip().lower()
    task_failed_semantically = payload.get("delegation_failure") is True
    if status == "started":
        evidence["task_started"] = evidence.get("task_started", 0) + 1
    elif status == "completed" and not task_failed_semantically:
        evidence["task_completed"] = evidence.get("task_completed", 0) + 1
    elif status in {"failed", "error"} or task_failed_semantically:
        evidence["task_failed"] = evidence.get("task_failed", 0) + 1
