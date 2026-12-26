"""The answer of a run: which text it is, and the links to the files that it names."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ultra_deepagents.run.turn import TurnResult

_CODE_SPAN_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def choose_answer(turn: TurnResult, artifact_events: list[dict[str, Any]]) -> str:
    """The text of a turn that answers the user."""
    final = turn.final_text.strip()
    post_tool = turn.text_after_tools.strip()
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
            return turn.text_after_tools
        return turn.final_text
    if post_tool:
        return turn.text_after_tools
    artifact_fallback = _answer_from_artifacts(artifact_events)
    if artifact_fallback.strip():
        return artifact_fallback
    return turn.streamed_text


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
