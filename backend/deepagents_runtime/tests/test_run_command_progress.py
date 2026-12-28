"""What a sandbox command prints reaches the run while the command still works."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fake_agent import BARE_RUN, Published
from ultra_deepagents.code_execution.progress import (
    ExecuteProgressEvent,
    current_execute_progress_sink,
)
from ultra_deepagents.run.command_progress import CommandProgress
from ultra_deepagents.run.events import RunEmitter, RunEventSequencer, tool_call


def _published(
    line: ExecuteProgressEvent, *, agent_role: str = "coordinator", redacted: bool = False
) -> list[dict[str, Any]]:
    """The events for a line that the thread of a running command hands over."""
    published = Published()

    async def scenario() -> None:
        emit = RunEmitter(BARE_RUN, RunEventSequencer("run"), published)
        with CommandProgress(emit, redacted=redacted) as progress:
            started = tool_call("execute", "started", {"tool_call_id": "call-1"})
            progress.bind_tool_event({**started, "agent_role": agent_role})
            await asyncio.to_thread(current_execute_progress_sink(), line)
        assert current_execute_progress_sink() is None

    asyncio.run(scenario())
    return published


def test_a_line_of_output_becomes_an_event_of_its_command():
    line = ExecuteProgressEvent(
        command="python run_full_experiment.py",
        stream="stdout",
        text="[17/192] condition ok",
        elapsed_seconds=42.5,
        output_size_chars=2048,
        progress_index=3,
        suppressed_line_count=2,
    )

    [event] = _published(line, agent_role="code-runner")

    assert event["event_kind"] == "tool_call.progress"
    assert event["sequence"] == 1
    assert event["agent_role"] == "code-runner"
    payload = event["payload"]
    assert payload["tool_name"] == "execute"
    assert payload["status"] == "progress"
    assert payload["tool_call_id"] == "call-1"
    assert payload["text"] == "[17/192] condition ok"
    assert payload["stream"] == "stdout"
    assert payload["command_preview"] == "python run_full_experiment.py"
    assert payload["progress_index"] == 3
    assert payload["suppressed_line_count"] == 2


def test_the_output_of_a_run_that_reads_notes_is_left_out():
    sentinel = "NOTE_SENTINEL_IN_SUBPROCESS_OUTPUT"
    line = ExecuteProgressEvent(
        command=f"printf {sentinel}",
        stream="stdout",
        text=sentinel,
        elapsed_seconds=1,
        output_size_chars=len(sentinel),
        progress_index=1,
    )

    [event] = _published(line, redacted=True)

    assert event["message"] == ""
    assert event["payload"] == {
        "tool_name": "execute",
        "status": "progress",
        "redacted": True,
        "progress_kind": "output",
        "progress_index": 1,
        "tool_call_id": "call-1",
    }
    assert sentinel not in json.dumps(event)
