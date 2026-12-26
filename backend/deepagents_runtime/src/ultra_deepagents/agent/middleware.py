"""What is added to the system message of each model call."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from deepagents.middleware._utils import append_to_system_message
from langchain.agents.middleware import ModelRequest
from langchain.agents.middleware.types import AgentMiddleware, ModelResponse

from ultra_deepagents.agent.run_context import (
    build_notes_run_context_brief,
    build_runtime_prompt_suffix,
)
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.progress_guard import read_attempt_ledger_digest


class UltraRunContextPromptMiddleware(AgentMiddleware[Any, Any, Any]):
    """Append the per-run context brief to the assembled system message.

    This must append rather than re-render the whole prompt: user middleware
    runs inside the deepagents base stack, so a wholesale replacement (the
    previous ``@dynamic_prompt`` approach) silently erased sections appended
    by earlier middleware — the skills listing and the task-tool guidance.
    The static portion of the prompt is supplied once at ``create_deep_agent``
    time; only the run-context brief is request-dependent.

    Also appends elapsed wall-clock (the agent is built per run, so instance
    creation approximates run start; the value is set once in ``__init__`` and
    only read afterwards, keeping the instance concurrency-safe) and, for
    Intelligence Pro runs on computational-study goals, the results contract.
    """

    def __init__(self, surface: RunSurface) -> None:
        super().__init__()
        self._surface = surface
        self._started_monotonic = time.monotonic()

    def _brief(self, request: ModelRequest) -> str:
        runtime_context = getattr(request.runtime, "context", None)
        context = runtime_context if isinstance(runtime_context, AgentRunContext) else None
        if context is None:
            return ""
        return build_runtime_prompt_suffix(
            context,
            self._surface,
            elapsed_seconds=time.monotonic() - self._started_monotonic,
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        brief = self._brief(request)
        if not brief:
            return handler(request)
        return handler(
            request.override(system_message=append_to_system_message(request.system_message, brief))
        )

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        brief = self._brief(request)
        if not brief:
            return await handler(request)
        return await handler(
            request.override(system_message=append_to_system_message(request.system_message, brief))
        )


class UltraNotesRunContextPromptMiddleware(UltraRunContextPromptMiddleware):
    """Append only context that the Notes-only tool surface can actually use."""

    def _brief(self, request: ModelRequest) -> str:
        runtime_context = getattr(request.runtime, "context", None)
        context = runtime_context if isinstance(runtime_context, AgentRunContext) else None
        if context is None:
            return ""
        sections = [build_notes_run_context_brief(context, self._surface)]
        elapsed_seconds = time.monotonic() - self._started_monotonic
        if elapsed_seconds >= 0:
            minutes, seconds = divmod(int(elapsed_seconds), 60)
            sections.append(f"Elapsed wall-clock for this run so far: {minutes}m{seconds:02d}s.")
        return "\n\n".join(section for section in sections if section)


class UltraAttemptLedgerMiddleware(AgentMiddleware[Any, Any, Any]):
    """Append the durable attempt-ledger digest to the system message per model call.

    The runner appends a JSONL entry whenever a sandbox execute FAILS or repeats
    with unchanged output (progress_guard). This middleware re-derives a compact
    digest from that file on every model call, so the memory of what already
    failed survives SummarizationMiddleware compaction BY CONSTRUCTION: compaction
    rewrites ``messages`` but never the per-request system prompt. Injecting into
    ``messages`` instead would be self-defeating — the next compaction would erase
    it, restarting the re-discovery → re-run loop this exists to break.

    Advisory only, never a gate: a command that failed earlier may legitimately
    succeed after the workspace changes, so nothing is blocked — the model is
    reminded, not restricted. Healthy runs write no entries and pay nothing.
    Shared across the coordinator and the coding subagents (one instance): the
    ledger is per-run state, and the mtime-cached read is concurrency-safe.
    """

    def __init__(self, ledger_path: Path) -> None:
        super().__init__()
        self._ledger_path = ledger_path
        self._cached_digest = ""
        self._cached_mtime_ns = -1

    def _digest(self) -> str:
        try:
            mtime_ns = self._ledger_path.stat().st_mtime_ns
        except OSError:
            return ""
        if mtime_ns != self._cached_mtime_ns:
            self._cached_digest = read_attempt_ledger_digest(self._ledger_path)
            self._cached_mtime_ns = mtime_ns
        return self._cached_digest

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        digest = self._digest()
        if not digest:
            return handler(request)
        return handler(
            request.override(
                system_message=append_to_system_message(request.system_message, digest)
            )
        )

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        digest = self._digest()
        if not digest:
            return await handler(request)
        return await handler(
            request.override(
                system_message=append_to_system_message(request.system_message, digest)
            )
        )
