"""What a run did, as its record, its events and its files tell it."""

from __future__ import annotations

import re
from collections import Counter

from ultra_deepagents.run_contract import EventKind

from live_trace.client import Record

_SKILL = re.compile(r"/skills/([\w.-]+)/SKILL\.md")
_DOWNLOAD_LINK = re.compile(r"/v2/artifacts/([\w-]+)/download")
# These tools bring files into the sandbox. Their answers may say where a file is in there, but not
# where it is on the server.
_STAGING_TOOLS = ("artifact_manifest", "stage_")
_HOST_PATH = re.compile(
    r'(?:"(?:source_path|storage_uri)": ?"|file://'
    r'|(?<![\w./-])/(?:Users|home|private|srv|tmp|var|Volumes)/)[^\s"]*'
)


def summarize_run(run: Record, events: list[Record], artifacts: list[Record]) -> Record:
    calls = [
        event["payload"] for event in events if event["event_kind"] == EventKind.TOOL_CALL_STARTED
    ]
    return {
        "run_id": run["run_id"],
        "goal": run["goal"],
        "status": run["status"],
        "response_text": run.get("response_text", ""),
        # The calls of the helpers too.
        "tool_names": [call["tool_name"] for call in calls],
        "skills_read": sorted(
            {name for call in calls for name in _SKILL.findall(str(call.get("file_path")))}
        ),
        "helpers": _helpers(events),
        "host_paths": _host_paths(events),
        "idle_recovery_count": sum(map(is_idle_recovery, events)),
        "event_counts": dict(sorted(Counter(event["event_kind"] for event in events).items())),
        "artifacts": [
            {
                name: artifact.get(name)
                for name in ("artifact_id", "kind", "path", "mime_type", "size_bytes")
            }
            for artifact in artifacts
        ],
    }


def is_idle_recovery(event: Record) -> bool:
    """The model went silent, and the worker asked it to go on."""
    return bool(
        event["event_kind"] == EventKind.TRACE_MESSAGE_DELTA
        and event["payload"].get("reason") == "model_stream_idle"
    )


def linked_artifact_ids(answer: str) -> list[str]:
    """The files that an answer links to. The label of a link can hold a shortened address."""
    return list(dict.fromkeys(_DOWNLOAD_LINK.findall(answer)))


def _helpers(events: list[Record]) -> dict[str, Record]:
    """What each helper did. Only what a helper does has a namespace."""
    helpers: dict[str, Record] = {}
    for event in events:
        if not event["payload"].get("namespace"):
            continue
        helper = helpers.setdefault(
            event["agent_role"], {"tool_names": [], "text_count": 0, "model_call_count": 0}
        )
        match event["event_kind"]:
            case EventKind.TOOL_CALL_STARTED:
                helper["tool_names"].append(event["payload"]["tool_name"])
            case EventKind.SUBAGENT_MESSAGE_DELTA:
                helper["text_count"] += 1
            case EventKind.RUN_TOKEN_USAGE:
                helper["model_call_count"] += 1
    return helpers


def _host_paths(events: list[Record]) -> list[str]:
    answers = [
        event["payload"] for event in events if event["event_kind"] == EventKind.TOOL_CALL_COMPLETED
    ]
    return [
        f"{answer['tool_name']}: {path}"
        for answer in answers
        if answer["tool_name"].startswith(_STAGING_TOOLS)
        for path in _HOST_PATH.findall(answer.get("output_preview", ""))
    ]
