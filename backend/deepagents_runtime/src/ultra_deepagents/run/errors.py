"""What can end a turn, or a run, before its time."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ultra_deepagents.progress_guard import ProgressStallVerdict

if TYPE_CHECKING:
    from ultra_deepagents.runner import AgentAttemptResult


class CheckpointReconciliationPendingError(RuntimeError):
    """A restored run must wait for terminal/checkpoint authority to converge."""


class AgentEmptyResponseError(RuntimeError):
    """A visible run exhausted bounded recovery without producing an answer."""

    def __init__(self) -> None:
        super().__init__(
            "Deep Agents completed without a user-visible response after bounded recovery."
        )


class AgentStreamIdleTimeoutError(TimeoutError):
    def __init__(self, timeout_seconds: float, *, idle_scope: str = "stream") -> None:
        super().__init__(
            f"Deep Agents stream produced no events for {timeout_seconds:g}s "
            "while waiting for the model."
        )
        self.timeout_seconds = timeout_seconds
        self.idle_scope = idle_scope
        self.partial_result: AgentAttemptResult | None = None
        self.reasoning_chars = 0
        self.active_tool_call = False


class ModelStreamDisconnectedError(AgentStreamIdleTimeoutError):
    """The provider connection dropped mid-stream (httpx ReadError et al.).

    Subclasses the idle-timeout error so the identical bounded recovery lane
    applies (budget ``model_stream_idle_max_recoveries``): a disconnect is the
    loud variant of a dead-open stream, and failing the whole run for one
    transient TCP reset wastes every completed tool result. Observed live
    2026-08-16: one mid-generation ``httpx.ReadError`` -> ``APIConnectionError``
    failed an otherwise healthy run while a concurrent run on the same
    endpoint finished normally.
    """

    def __init__(self) -> None:
        super().__init__(0.0, idle_scope="model_disconnect")


class ModelProtocolLeakError(RuntimeError):
    """Provider control syntax escaped its parser as assistant-visible text."""

    def __init__(self, *, protocol: str, signal: str) -> None:
        super().__init__(
            "Deep Agents model output contained malformed internal tool protocol text."
        )
        self.protocol = protocol
        self.signal = signal
        self.partial_result: AgentAttemptResult | None = None
        self.reasoning_chars = 0
        self.active_tool_call = False


class AgentProgressStalledError(RuntimeError):
    """Within-turn livelock: consecutive sandbox executes repeated already-seen
    commands with unchanged output (see progress_guard). Carries the partial
    attempt result so the recovery arm keeps everything produced so far — the
    guard ends the TURN, never the run."""

    def __init__(self, verdict: ProgressStallVerdict) -> None:
        super().__init__(
            f"Deep Agents turn stalled: {verdict.stall_count} consecutive sandbox "
            "executions repeated earlier commands with unchanged output."
        )
        self.verdict = verdict
        self.partial_result: AgentAttemptResult | None = None
        self.reasoning_chars = 0
        self.active_tool_call = False
