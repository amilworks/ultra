"""What the turns of a trace must show. Each check yields the problems that it finds."""

from __future__ import annotations

import re
from collections.abc import Iterator

from ultra_deepagents.run_contract import RunStatus

from live_trace.client import Record

_LOOKING_TOOLS = {
    "artifact_manifest",
    "stage_artifact_for_analysis",
    "read_file",
    "grep",
    "glob",
    "ls",
}
_FILE_TOOLS = {*_LOOKING_TOOLS, "stage_uploaded_files_for_analysis", "write_file", "edit_file"}

# The answers about an analysis have most of these in them.
_ANALYSIS = (
    r"\bmetric|auc|accuracy|precision|recall|f1|loss\b",
    r"\bplot|figure|curve|matrix|visuali[sz]",
    r"\btable|csv|json|artifact|saved|download",
    r"\breproduc|seed|environment|rerun",
    r"\blimitation|caveat|uncertainty",
    r"\brecommend|next experiment|next step",
    r"\bcompare|comparison|tradeoff|versus|vs\.",
)
# The answers about a small plot have all of these in them.
_PLOT = (
    r"\b\d+\b|\\\(.*?\\\)|\b[xy]\s*[=^]"
    r"|\bdifference|range|endpoint|monotonic|quadratic|cubic|polynomial|growth",
    r"\bplot|figure|curve|visuali[sz]|chart|image",
    r"\bartifact|saved|download|code|source|script|outputs?/",
    r"\bdemonstrates?|shows?|observations?|comparison|changed|faster"
    r"|slower|versus|tradeoff|limitation|caveat|reproduc|rerun",
)


def turn_problems(
    turns: list[Record], *, min_artifacts: int, min_response_chars: int
) -> Iterator[str]:
    """Whether every run succeeded, and gave as much as was asked for."""
    for number, turn in enumerate(turns, start=1):
        name = f"turn {number} ({turn['run_id']})"
        if turn["status"] != RunStatus.SUCCEEDED:
            yield f"{name}: the run ended with the status {turn['status']}"
        if (length := len(turn["response_text"])) < min_response_chars:
            yield f"{name}: the answer has only {length} of {min_response_chars} characters"
        if (count := len(turn["artifacts"])) < min_artifacts:
            yield f"{name}: the run saved only {count} of {min_artifacts} files"
        for artifact_id in turn.get("broken_downloads", ()):
            yield f"{name}: {artifact_id} cannot be downloaded"


def autonomy_problems(turns: list[Record]) -> Iterator[str]:
    """Whether the agent did an analysis on its own, and went on with its own files."""
    used = {name for turn in turns for name in turn["tool_names"]}
    if "execute" not in used:
        yield "the agent ran no code"
    if used.isdisjoint(_FILE_TOOLS):
        yield "the agent worked with no file"
    if any(_LOOKING_TOOLS.isdisjoint(turn["tool_names"]) for turn in turns[1:]):
        yield "a later turn did not look at the files of the earlier ones"
    kinds = {artifact["kind"] for turn in turns for artifact in turn["artifacts"]}
    if not kinds > {"code"}:
        yield "the agent did not save both its code and a result"
    answers = "\n".join(turn["response_text"] for turn in turns).lower()
    if sum(bool(re.search(sign, answers)) for sign in _ANALYSIS) < 5 and not all(
        re.search(sign, answers) for sign in _PLOT
    ):
        yield "the answers do not explain an analysis"
    yield from _silence_problems(turns)


def delegation_problems(turns: list[Record]) -> Iterator[str]:
    """Whether a helper did a part of the work, and the events show it as the helper's."""
    helpers = [helper for turn in turns for helper in turn["helpers"].values()]
    for what, sign in (
        ("wrote a text", "text_count"),
        ("used a tool", "tool_names"),
        ("asked its model", "model_call_count"),
    ):
        if not any(helper[sign] for helper in helpers):
            yield f"no event shows that a helper {what}"
    for turn in turns:
        for path in turn["host_paths"]:
            yield f"the agent was told a path of the server: {path}"
    yield from _silence_problems(turns)


def thread_problems(turns: list[Record], thread: Record) -> Iterator[str]:
    """Whether the stored chat is one question and one answer for each turn."""
    expected = [(role, turn["run_id"]) for turn in turns for role in ("user", "assistant")]
    stored = [(message["role"], message["run_id"]) for message in thread["messages"]]
    if stored != expected:
        yield f"the stored chat has the messages {stored}, not {expected}"
    if not all(message["characters"] for message in thread["messages"]):
        yield "a message of the stored chat is empty"
    if thread["latest_run_id"] != turns[-1]["run_id"]:
        yield f"the latest run of the stored chat is {thread['latest_run_id']}"


def _silence_problems(turns: list[Record]) -> Iterator[str]:
    if any(turn["idle_recovery_count"] for turn in turns):
        yield "the model went silent, and the worker had to ask again"
