"""What is added to the system message of each model call. The todo list is added in ``todo_reminders``."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from langchain.agents.middleware import ModelRequest

from ultra_deepagents.deepagents_compat import SystemPromptAddition
from ultra_deepagents.progress_guard import read_attempt_ledger_digest


class UltraRunContextPromptMiddleware(SystemPromptAddition):
    """The brief about the run, with the time that the run has taken so far."""

    def __init__(self, brief: Callable[..., str]) -> None:
        """``brief`` writes the text, given ``elapsed_seconds``."""
        super().__init__()
        self._brief = brief
        # The agent is built for one run, when that run starts.
        self._started = time.monotonic()

    def text(self, request: ModelRequest) -> str:
        return self._brief(elapsed_seconds=time.monotonic() - self._started)


class UltraAttemptLedgerMiddleware(SystemPromptAddition):
    """The sandbox commands of this run that failed, or that gave the same output again.

    The runner keeps them in a file (``progress_guard``). The model gets them with every call, so that
    it does not try them once more after the summary of a long history has left them out. They are a
    reminder and block nothing: a command may work once the workspace has changed.

    The coordinator and the coding helpers share one instance, because the file belongs to the run.
    """

    def __init__(self, ledger_path: Path) -> None:
        super().__init__()
        self._ledger_path = ledger_path
        self._digest = ""
        self._digest_mtime_ns = -1

    def text(self, request: ModelRequest) -> str:
        try:
            mtime_ns = self._ledger_path.stat().st_mtime_ns
        except OSError:  # nothing has failed so far
            return ""
        if mtime_ns != self._digest_mtime_ns:
            self._digest = read_attempt_ledger_digest(self._ledger_path)
            self._digest_mtime_ns = mtime_ns
        return self._digest
