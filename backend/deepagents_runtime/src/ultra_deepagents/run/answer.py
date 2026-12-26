"""The answer of a run: which text it is, and the links to the files that it names."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ultra_deepagents.run.messages import (
    is_assistant_message,
    is_tool_message,
    is_user_message,
    message_text,
)

# Tools whose calls are pure bookkeeping and never invalidate answer text the
# model has already written. A trailing call to one of these (e.g. marking the
# todo list complete after writing the report) must not reset the post-tool
# stream buffer nor split the final answer in the state-based extraction —
# both resets were how a full report got truncated to its short coda (the
# truncated-response incident; re-fixed here after the original fix was
# stranded on an unmerged lineage).
BOOKKEEPING_TOOLS = frozenset({"write_todos"})
_CODE_SPAN_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def answer_of_state(state: dict[str, Any] | None) -> str:
    """Text of the turn's closing assistant segment(s), not just the last one.

    A finished turn can be shaped ``[report AIMessage(tool_calls=[write_todos]),
    ToolMessage(write_todos), coda AIMessage]``: the model writes its report,
    marks its todos complete, then signs off. Taking only the last AIMessage
    persists the coda and silently drops the report (the truncated-response
    incident). Walk back from the end collecting every trailing assistant
    segment, treating bookkeeping-only tool results as transparent, and stop at
    the first substantive boundary so mid-turn narration stays out.
    """
    if not isinstance(state, dict):
        return ""
    messages = state.get("messages")
    if not isinstance(messages, list | tuple):
        return ""
    last_user_index = _last_user_message_index(messages)
    candidate_messages = messages[last_user_index + 1 :] if last_user_index >= 0 else messages
    segments: list[str] = []
    for message in reversed(candidate_messages):
        if is_assistant_message(message):
            text = message_text(message)
            if text.strip():
                segments.append(text)
            continue
        if is_tool_message(message) and _tool_message_name(message) in BOOKKEEPING_TOOLS:
            continue
        if segments:
            break
    return "\n\n".join(reversed(segments))


def _last_user_message_index(messages: list[Any] | tuple[Any, ...]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if is_user_message(messages[index]):
            return index
    return -1


def _tool_message_name(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("name") or "")
    return str(getattr(message, "name", "") or "")


def choose_answer(
    *,
    final_text: str,
    streamed_text: str,
    text_after_tools: str,
    artifact_events: list[dict[str, Any]],
) -> str:
    final = final_text.strip()
    post_tool = text_after_tools.strip()
    if final:
        # Safety net for turn shapes the trailing-segment collector doesn't
        # recognize: when the final-state text is just a short tail of what
        # streamed after the last substantive tool call, the fuller streamed
        # text is the real answer (a trailing bookkeeping-style call split the
        # turn). Never fall back to streamed_text here — it spans the
        # whole run and would persist mid-run narration as the answer.
        if (
            post_tool
            and len(final) * 2 <= len(post_tool)
            and _whitespace_collapsed(post_tool).endswith(_whitespace_collapsed(final))
        ):
            return text_after_tools
        return final_text
    if post_tool:
        return text_after_tools
    artifact_fallback = _answer_from_artifacts(artifact_events)
    if artifact_fallback.strip():
        return artifact_fallback
    return streamed_text


def _whitespace_collapsed(text: str) -> str:
    return " ".join(text.split())


def _answer_from_artifacts(artifact_events: list[dict[str, Any]]) -> str:
    if not artifact_events:
        return ""
    lines = ["Saved durable outputs:"]
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        title = str(payload.get("title") or event.get("message") or "Output").strip()
        kind = str(payload.get("kind") or "artifact").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        label = f"{kind.title()}: {title}" if title else kind.title()
        lines.append(f"- {label}{f' (`{path}`)' if path else ''}")
    return "\n".join(lines)


def stitch_answers(parts: list[str], final_text: str) -> str:
    """Publish the FULL answer after continuation attempts.

    A continuation — steer barrier or completion guard — typically replies
    with an incremental addendum; the durable response must keep every
    earlier answer part it does not already contain (a model that re-emitted
    the whole thing wins).
    """
    if not parts:
        return final_text
    stitched: list[str] = []
    for part in parts:
        text = part.strip()
        if text and text not in final_text:
            stitched.append(text)
    stitched.append(final_text)
    return "\n\n".join(piece for piece in stitched if piece)


def link_artifact_paths(
    response_text: str,
    artifact_events: list[dict[str, Any]],
) -> str:
    """Turn referenced collected-file paths into durable download links.

    The model writes its answer before the output collector assigns artifact
    IDs, so it can only cite workspace paths. At terminal assembly the IDs are
    known and deterministic; linking exact inline-code path references here
    gives the user real downloads without asking the model to guess URLs.
    """

    aliases: dict[str, str | None] = {}

    def register(alias: str, artifact_id: str) -> None:
        normalized = alias.strip()
        if not normalized:
            return
        if normalized not in aliases:
            aliases[normalized] = artifact_id
        elif aliases[normalized] != artifact_id:
            aliases[normalized] = None

    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        artifact_id = str(payload.get("artifact_id") or "").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        if not artifact_id or not path:
            continue
        path = path.removeprefix("./")
        register(path, artifact_id)
        register(f"/{path}", artifact_id)
        if path.startswith("outputs/"):
            relative_output = path.removeprefix("outputs/")
            register(relative_output, artifact_id)
            register(f"/outputs/{relative_output}", artifact_id)
            register(f"/workspace/outputs/{relative_output}", artifact_id)
        else:
            register(f"outputs/{path}", artifact_id)
            register(f"/outputs/{path}", artifact_id)
            register(f"/workspace/outputs/{path}", artifact_id)
        register(Path(path).name, artifact_id)

    def replace(match: re.Match[str]) -> str:
        # Preserve an explicit link the model already supplied.
        if (
            match.start() > 0
            and response_text[match.start() - 1] == "["
            and response_text[match.end() :].startswith("](")
        ):
            return match.group(0)
        label = match.group(1)
        artifact_id = aliases.get(label.strip())
        if not artifact_id:
            return match.group(0)
        return f"[`{label}`](/v2/artifacts/{artifact_id}/download)"

    return _CODE_SPAN_RE.sub(replace, response_text)
