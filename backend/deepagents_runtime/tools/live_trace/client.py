"""What a trace asks of the control plane. The browser sends the same requests."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError, Identity

Record = dict[str, Any]


class UltraClient:
    def __init__(self, base_url: str, *, timeout: float, sign_in: Mapping[str, str]) -> None:
        """``sign_in`` holds the headers of a session, for a stack that asks for one."""
        self._control = ControlPlane(base_url, "", Identity())
        self._options: dict[str, Any] = {"timeout": timeout, "headers": sign_in}

    def upload(self, paths: Sequence[Path]) -> list[str]:
        """The ids of the uploaded files."""
        # The control plane finds the type of a file by its name.
        files = [
            ("files", (path.name, BytesIO(path.read_bytes()), "application/octet-stream"))
            for path in paths
        ]
        answer = self._ask("POST", "/v2/uploads", files=files)
        return [file["file_id"] for file in answer["uploaded"]]

    def create_thread(self, title: str) -> str:
        thread_id: str = self._ask("POST", "/v2/threads", {"title": title})["thread_id"]
        return thread_id

    def thread(self, thread_id: str) -> Record:
        return self._ask("GET", f"/v2/threads/{thread_id}")

    def messages(self, thread_id: str) -> list[Record]:
        messages: list[Record] = self._ask("GET", f"/v2/threads/{thread_id}/messages")["messages"]
        return messages

    def start_run(self, thread_id: str, request: Record) -> str:
        run_id: str = self._ask("POST", f"/v2/threads/{thread_id}/runs", request)["run_id"]
        return run_id

    def run(self, run_id: str) -> Record:
        return self._ask("GET", f"/v2/runs/{run_id}")

    def events(self, run_id: str, *, after: int) -> list[Record]:
        """All events of the run with a higher number, in their order."""
        path = f"/v2/runs/{run_id}/events?limit=1000&after_sequence="
        events: list[Record] = []
        # The control plane may give fewer than it is asked for, so only an empty page is the end.
        while page := self._ask("GET", f"{path}{after}")["events"]:
            events += page
            after = page[-1]["sequence"]
        return events

    def artifacts(self, run_id: str) -> list[Record]:
        artifacts: list[Record] = self._ask("GET", f"/v2/runs/{run_id}/artifacts")["artifacts"]
        return artifacts

    def can_download(self, artifact_id: str) -> bool:
        """Whether the file is there and not empty."""
        path = f"/v2/artifacts/{artifact_id}/download"
        try:
            content, _ = self._control.download(path, max_bytes=sys.maxsize, **self._options)
        except ControlPlaneError:
            return False
        return bool(content)

    def _ask(self, method: str, path: str, body: Any = None, *, files: Any = None) -> Record:
        answer: Record = self._control.request(method, path, body, files=files, **self._options)
        return answer
