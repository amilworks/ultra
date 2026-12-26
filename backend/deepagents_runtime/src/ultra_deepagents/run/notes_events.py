"""What an event may say about a Notes tool: ids, counts and states, never a text of the user."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from ultra_deepagents.notes.access import safe_identifier, valid_revision
from ultra_deepagents.run.messages import text_of


def notes_payload(
    tool_name: str,
    status: str,
    *,
    tool_call_id: str = "",
    tool_input: Any = None,
    tool_output: Any = None,
) -> dict[str, Any]:
    """Project a Notes lifecycle event without retaining private note text.

    This runs before generic payload compaction. Queries, titles, excerpts,
    bodies, proposal Markdown, cursors, and read tokens therefore never enter a
    durable event even transiently through ``input`` or ``output_preview``.
    """

    payload: dict[str, Any] = {}
    normalized_call_id = str(tool_call_id or "").strip()
    if normalized_call_id:
        payload["tool_call_id"] = normalized_call_id[:256]

    source: Mapping[str, Any] | None = None
    if status == "started" and isinstance(tool_input, Mapping):
        source = tool_input
    elif status == "completed":
        if isinstance(tool_output, Mapping):
            source = tool_output
        else:
            output_text = text_of(tool_output)
            source = _json_object_from_text(output_text) if output_text else None

    if source is not None:
        payload.update(_safe_metadata(tool_name, status, source))
    elif status in {"failed", "error"}:
        payload["error"] = "notes_tool_failed"
    return payload


def redacted_notes_payload(
    tool_name: str,
    status: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Defense-in-depth for every current and future Notes event protocol."""

    safe: dict[str, Any] = {}
    tool_call_id = str(payload.get("tool_call_id") or "").strip()
    if tool_call_id:
        safe["tool_call_id"] = tool_call_id[:256]
    safe.update(_safe_metadata(tool_name, status, payload))
    if status in {"failed", "error"} and "error" not in safe:
        safe["error"] = "notes_tool_failed"
    return safe


def _safe_metadata(
    tool_name: str,
    status: str,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    if isinstance(source.get("ok"), bool):
        safe["ok"] = source["ok"]
    error = _safe_code(source.get("error"))
    if error:
        safe["error"] = error

    if tool_name == "search_notes":
        if status == "completed":
            result_count = source.get("result_count")
            if not isinstance(result_count, int) or isinstance(result_count, bool):
                notes = source.get("notes")
                result_count = len(notes) if isinstance(notes, list) else None
            if _is_count(result_count, up_to=20):
                safe["result_count"] = result_count
            if isinstance(source.get("has_more"), bool):
                safe["has_more"] = source["has_more"]
        return safe

    note_id = safe_identifier(source.get("note_id"))
    if note_id:
        safe["note_id"] = note_id

    if tool_name == "read_note":
        if status == "completed":
            revision = valid_revision(source.get("revision"))
            if revision is not None:
                safe["revision"] = revision
            if _is_count(source.get("returned_bytes"), up_to=64_000):
                safe["returned_bytes"] = source["returned_bytes"]
            if isinstance(source.get("has_more"), bool):
                safe["has_more"] = source["has_more"]
        return safe

    if tool_name == "propose_note_append":
        revision = valid_revision(source.get("expected_revision"))
        if revision is not None:
            safe["expected_revision"] = revision
        if status == "completed":
            proposal_id = safe_identifier(source.get("proposal_id"))
            if proposal_id:
                safe["proposal_id"] = proposal_id
            expires_at = _safe_timestamp(source.get("expires_at"))
            if expires_at:
                safe["expires_at"] = expires_at
            proposal_status = _safe_code(source.get("proposal_status", source.get("status")))
            if proposal_status:
                safe["proposal_status"] = proposal_status
        return safe
    return safe


def _safe_timestamp(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip()
    if len(normalized) > 80:
        return ""
    return normalized if re.fullmatch(r"[0-9T:.+Z-]+", normalized) else ""


def _safe_code(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip().lower()
    if len(normalized) > 64:
        return ""
    return normalized if re.fullmatch(r"[a-z][a-z0-9_]*", normalized) else ""


def _is_count(value: Any, *, up_to: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= up_to


def _json_object_from_text(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first >= 0 and last > first:
        candidates.append(stripped[first : last + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
