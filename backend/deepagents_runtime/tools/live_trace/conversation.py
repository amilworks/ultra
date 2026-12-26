"""Asks the prompts of a trace one after the other, and follows each run to its end."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ultra_deepagents.run_contract import FINISHED_STATUSES, EventKind

from live_trace.client import Record, UltraClient
from live_trace.summary import is_idle_recovery, linked_artifact_ids, summarize_run

# What a person waits for, and the event that brings it.
_FIRST_EVENTS: dict[str, Callable[[Record], bool]] = {
    "first_event_ms": lambda event: True,
    "first_backend_event_ms": lambda event: event["event_kind"] != "run.accepted",
    "first_delta_ms": lambda event: event["event_kind"] == EventKind.MESSAGE_DELTA,
    "first_tool_ms": lambda event: event["event_kind"].startswith("tool_call."),
    "first_artifact_ms": lambda event: event["event_kind"] == EventKind.ARTIFACT_CREATED,
    "first_recovery_ms": is_idle_recovery,
}


@dataclass(frozen=True)
class Conversation:
    client: UltraClient
    # How long one run may take, and the pause between two looks at it.
    timeout_seconds: float
    poll_seconds: float
    check_downloads: bool

    def hold(
        self,
        prompts: Sequence[str],
        *,
        title: str,
        files: Sequence[Path] = (),
        workflow_hint_id: str = "",
    ) -> Record:
        """What each run did, and what the control plane has stored of the chat."""
        file_ids = self.client.upload(files) if files else []
        thread_id = self.client.create_thread(title)
        messages: list[Record] = []
        turns: list[Record] = []
        for prompt in prompts:
            messages.append({"role": "user", "content": prompt})
            request: Record = {"goal": prompt, "messages": messages, "file_ids": file_ids}
            if workflow_hint_id:
                request["workflow_hint"] = {"id": workflow_hint_id, "source": "live_trace"}
            turn = self._take_turn(thread_id, request)
            messages.append({"role": "assistant", "content": turn["response_text"]})
            turns.append(turn)
        return {"uploaded_file_ids": file_ids, "turns": turns, "thread": self._stored(thread_id)}

    def _take_turn(self, thread_id: str, request: Record) -> Record:
        asked = time.monotonic()
        run_id = self.client.start_run(thread_id, request)
        accepted_ms = _milliseconds_since(asked)
        run, events, timings = self._follow(run_id)
        artifacts = self.client.artifacts(run_id)
        turn = {**summarize_run(run, events, artifacts), "accepted_ms": accepted_ms, **timings}
        if self.check_downloads:
            own = [artifact["artifact_id"] for artifact in artifacts]
            linked = linked_artifact_ids(turn["response_text"])
            turn["broken_downloads"] = [
                artifact_id
                for artifact_id in dict.fromkeys([*own, *linked])
                if not self.client.can_download(artifact_id)
            ]
        return turn

    def _follow(self, run_id: str) -> tuple[Record, list[Record], Record]:
        """The run when it is over, its events, and how long the first of each kind took."""
        started = time.monotonic()
        events: list[Record] = []
        timings: Record = dict.fromkeys(_FIRST_EVENTS)
        while True:
            # The run comes first: all events of a run that is over are stored.
            run = self.client.run(run_id)
            new = self.client.events(run_id, after=events[-1]["sequence"] if events else 0)
            events += new
            now = _milliseconds_since(started)
            for name, is_first in _FIRST_EVENTS.items():
                if timings[name] is None and any(map(is_first, new)):
                    timings[name] = now
            if run["status"] in FINISHED_STATUSES:
                return run, events, {**timings, "terminal_ms": now}
            if now > self.timeout_seconds * 1000:
                raise TimeoutError(f"run {run_id} did not end within {self.timeout_seconds:g} s")
            time.sleep(self.poll_seconds)

    def _stored(self, thread_id: str) -> Record:
        thread = self.client.thread(thread_id)
        return {
            "thread_id": thread_id,
            "title": thread.get("title"),
            "latest_run_id": thread.get("latest_run_id"),
            "messages": [
                {
                    "role": message["role"],
                    "run_id": message.get("run_id"),
                    "characters": len(message["content"]),
                }
                for message in self.client.messages(thread_id)
            ],
        }


def _milliseconds_since(moment: float) -> float:
    return round((time.monotonic() - moment) * 1000, 1)
