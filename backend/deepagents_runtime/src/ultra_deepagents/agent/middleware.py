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

    The run keeps them in a file (``progress_guard``). The model gets them with every call, so that
    it does not try them once more after the summary of a long history has left them out. They are a
    reminder and block nothing: a command may work once the workspace has changed.

    The coordinator and the coding helpers share one instance, because the file belongs to the run.
    """

    def __init__(self, ledger_path: Path) -> None:
        super().__init__()
        self._ledger_path = ledger_path
        self._digest = ""
        self._digest_version = (0, 0)

    def text(self, request: ModelRequest) -> str:
        try:
            ledger = self._ledger_path.stat()
        except OSError:  # nothing has failed so far
            return ""
        # The size as well: two entries that follow each other at once can have the same time.
        version = (ledger.st_mtime_ns, ledger.st_size)
        if version != self._digest_version:
            self._digest = read_attempt_ledger_digest(self._ledger_path)
            self._digest_version = version
        return self._digest
