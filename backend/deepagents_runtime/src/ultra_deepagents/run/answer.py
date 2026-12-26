"""The answer of a run: which text it is, and the links to the files that it names."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ultra_deepagents.run.turn import TurnResult

_CODE_SPAN_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def choose_answer(turn: TurnResult, outputs: list[dict[str, Any]]) -> str:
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
    return _list_of_outputs(outputs) if outputs else turn.streamed_text


def _whitespace_collapsed(text: str) -> str:
    return " ".join(text.split())


def _list_of_outputs(outputs: list[dict[str, Any]]) -> str:
    files = [output["payload"] for output in outputs]
    lines = [f"- {file['kind'].title()}: {file['title']} (`{file['path']}`)" for file in files]
    return "\n".join(["Saved durable outputs:", *lines])


def stitch_answers(earlier: list[str], last: str) -> str:
    """The answers of all turns. A turn that only adds something does not replace the others."""
    missing_in_last = [text.strip() for text in earlier if text.strip() not in last]
    return "\n\n".join(text for text in [*missing_in_last, last] if text)


def link_artifact_paths(response_text: str, outputs: list[dict[str, Any]]) -> str:
    """Turn the files that the answer names in code spans into links for the download.

    The model writes its answer before its files get their IDs, so it can only name paths.
    """
    ids_by_name: dict[str, set[str]] = {}
    for output in outputs:
        path = output["payload"]["path"]
        bare = path.removeprefix("outputs/")
        for name in (
            path,
            f"/{path}",
            bare,
            f"outputs/{bare}",
            f"/outputs/{bare}",
            f"/workspace/outputs/{bare}",
            Path(path).name,
        ):
            ids_by_name.setdefault(name.strip(), set()).add(output["payload"]["artifact_id"])

    def link(span: re.Match[str]) -> str:
        ids = ids_by_name.get(span[1].strip(), set())
        has_link = response_text.endswith("[", 0, span.start()) and response_text.startswith(
            "](", span.end()
        )
        if has_link or len(ids) != 1:  # a name that two files have could lead to the wrong one
            return span[0]
        return f"[{span[0]}](/v2/artifacts/{min(ids)}/download)"

    return _CODE_SPAN_RE.sub(link, response_text)
