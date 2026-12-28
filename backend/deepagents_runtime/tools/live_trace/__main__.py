"""The command line of the live trace."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path

from ultra_deepagents.control_plane import ControlPlaneError

from live_trace.checks import (
    autonomy_problems,
    delegation_problems,
    thread_problems,
    turn_problems,
)
from live_trace.client import Record, UltraClient
from live_trace.conversation import Conversation


def main(argv: list[str] | None = None) -> int:
    """Print the trace as JSON. Returns 2 when it has issues, and 1 when there is no trace."""
    options = parser().parse_args(argv)
    conversation = Conversation(
        client=UltraClient(options.base_url, timeout=options.http_timeout, sign_in=_sign_in()),
        timeout_seconds=options.timeout,
        poll_seconds=options.poll_interval,
        check_downloads=options.require_downloads,
    )
    try:
        trace = conversation.hold(
            [options.prompt, *options.followup],
            title=options.title,
            files=options.upload_file,
            workflow_hint_id=options.workflow_hint_id,
        )
    except (ControlPlaneError, OSError) as error:
        print(json.dumps({"error": str(error), "error_type": type(error).__name__}, indent=2))
        return 1
    trace["issues"] = list(_issues(trace, options))
    print(json.dumps(trace, indent=2, ensure_ascii=False))
    return 2 if trace["issues"] else 0


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m live_trace",
        description=(
            "Asks a running Ultra, and prints what its agent did. A stack that asks for a "
            "sign-in takes it from ULTRA_LIVE_TRACE_COOKIE or ULTRA_LIVE_TRACE_AUTHORIZATION, "
            "which hold the header of that name."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--base-url", default="http://127.0.0.1:8000", help="address of the control plane")
    add("--title", default="Deep Agents live trace", help="title of the chat")
    add("--prompt", required=True, help="the first question")
    add("--followup", action="append", default=[], help="the next question; can be repeated")
    add("--upload-file", action="append", default=[], type=Path, help="a file for every question")
    add("--workflow-hint-id", default="", help="such as pro_mode, for Intelligence Pro")
    add("--timeout", type=float, default=300.0, help="seconds that one run may take")
    add("--poll-interval", type=float, default=1.0, help="seconds between two looks at a run")
    add("--http-timeout", type=float, default=10.0, help="seconds that one request may take")
    add("--min-response-chars", type=int, default=0, help="characters that every answer needs")
    add("--min-artifacts", type=int, default=0, help="files that every run must save")
    add("--require-downloads", action="store_true", help="every file can be downloaded")
    add(
        "--require-tool-autonomy-quality",
        action="store_true",
        help="the agent ran code, saved it with a result, and explained it",
    )
    add(
        "--require-delegation-quality",
        action="store_true",
        help="a helper did a part of the work",
    )
    add(
        "--require-thread-quality",
        action="store_true",
        help="the stored chat has one question and one answer for each turn",
    )
    return parser


def _issues(trace: Record, options: argparse.Namespace) -> Iterator[str]:
    turns = trace["turns"]
    yield from turn_problems(
        turns,
        min_artifacts=options.min_artifacts,
        min_response_chars=options.min_response_chars,
    )
    if options.require_tool_autonomy_quality:
        yield from autonomy_problems(turns)
    if options.require_delegation_quality:
        yield from delegation_problems(turns)
    if options.require_thread_quality:
        yield from thread_problems(turns, trace["thread"])


def _sign_in() -> dict[str, str]:
    headers = {
        "Cookie": os.environ.get("ULTRA_LIVE_TRACE_COOKIE", "").strip(),
        "Authorization": os.environ.get("ULTRA_LIVE_TRACE_AUTHORIZATION", "").strip(),
    }
    return {name: value for name, value in headers.items() if value}


if __name__ == "__main__":
    raise SystemExit(main())
