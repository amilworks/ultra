"""What a run does after a turn: it takes another one, it fails, or it finishes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any

from ultra_deepagents.progress_guard import ProgressStallVerdict
from ultra_deepagents.reasoning_stream import ReasoningDegenerationError
from ultra_deepagents.run import events
from ultra_deepagents.run.answer import choose_answer
from ultra_deepagents.run.errors import (
    AgentProgressStalledError,
    AgentStreamIdleTimeoutError,
    ModelProtocolLeakError,
    ModelStreamDisconnectedError,
    ModelTurnError,
)
from ultra_deepagents.run.late_steers import LateSteer
from ultra_deepagents.run.prompts import (
    completion_prompt,
    degeneration_prompt,
    disconnect_prompt,
    idle_prompt,
    protocol_leak_prompt,
    stall_exhausted_notice,
    stall_prompt,
)
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.settings import RuntimeSettings

# What is missing, and which files there are (path and kind).
Shortfall = tuple[frozenset[str], frozenset[tuple[str, str]]]


class Reason(Enum):
    """Why a run takes another turn. Each reason has a limit of its own."""

    MODEL_STREAM = auto()
    MODEL_PROTOCOL = auto()
    STALL = auto()
    MISSING = auto()
    STEERING = auto()


def _limits(settings: RuntimeSettings) -> dict[Reason, int]:
    return {
        Reason.MODEL_STREAM: settings.model_stream_idle_max_recoveries,
        Reason.MODEL_PROTOCOL: settings.model_protocol_max_recoveries,
        Reason.STALL: settings.progress_stall_max_recoveries,
        Reason.MISSING: settings.completion_max_continuations,
        # A message that the control plane keeps handing out must not keep the run alive.
        Reason.STEERING: 3,
    }


@dataclass(frozen=True)
class Continue:
    """Take another turn."""

    reason: Reason
    # What the agent said in the last turn, and what it is told now.
    said: str
    messages: list[dict[str, Any]]
    # The events that tell about it.
    notices: list[dict[str, Any]]
    # What the agent said is a part of the answer.
    is_answer: bool = False
    # From now on the model answers without thinking first.
    thinking_off: bool = False
    asked_for: Shortfall | None = None


@dataclass(frozen=True)
class Fail:
    error: ModelTurnError
    notices: list[dict[str, Any]]


@dataclass(frozen=True)
class Finish:
    notices: list[dict[str, Any]]


@dataclass
class RunState:
    """What changes from turn to turn."""

    # The conversation that the next turn answers.
    messages: list[dict[str, Any]]
    # An earlier worker has begun the run: the first turn goes on from its checkpoint instead.
    from_checkpoint: bool = False
    usage: TokenUsage = field(default_factory=TokenUsage)
    # The files that the run has made, as events, and what is missing after the last turn.
    outputs: list[dict[str, Any]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    late_steers: list[LateSteer] = field(default_factory=list)
    earlier_answers: list[str] = field(default_factory=list)
    # How often the run has gone on for each reason, and for what it has asked the agent last.
    used: Counter[Reason] = field(default_factory=Counter)
    asked_for: Shortfall | None = None
    thinking_off: bool = False

    def go_on(self, step: Continue) -> None:
        self.used[step.reason] += 1
        if step.said.strip():
            self.messages.append({"role": "assistant", "content": step.said})
            if step.is_answer:
                self.earlier_answers.append(step.said)
        self.messages += step.messages
        self.from_checkpoint = False
        self.late_steers = []
        self.asked_for = step.asked_for or self.asked_for
        self.thinking_off = self.thinking_off or step.thinking_off


def next_step(
    state: RunState, turn: TurnResult, settings: RuntimeSettings
) -> Continue | Fail | Finish:
    """Decide what the run does after this turn. This changes nothing and sends nothing.

    A run fails when its model fails once too often. In every other case it finishes with what it
    has when it may not go on.
    """
    if isinstance(turn.error, ModelTurnError):
        return _after_model_error(state, turn, turn.error, settings)
    notices: list[dict[str, Any]] = []
    if isinstance(turn.error, AgentProgressStalledError):
        step = _after_stall(state, turn, turn.error.verdict, settings)
        if isinstance(step, Continue):
            return step
        notices = step.notices
    another = _hand_over_steers(state, turn, settings) or _ask_for_missing(state, turn, settings)
    if another is None:
        return Finish(notices)
    return replace(another, notices=notices + another.notices)


def gives_up(state: RunState, turn: TurnResult, settings: RuntimeSettings) -> bool:
    """The model has failed once too often, and the run with it."""
    error = turn.error
    return isinstance(error, ModelTurnError) and not _may_go_on(state, _reason_of(error), settings)


def _may_go_on(state: RunState, reason: Reason, settings: RuntimeSettings) -> bool:
    return state.used[reason] < _limits(settings)[reason]


def _reason_of(error: ModelTurnError) -> Reason:
    leaked = isinstance(error, ModelProtocolLeakError)
    return Reason.MODEL_PROTOCOL if leaked else Reason.MODEL_STREAM


def _after_model_error(
    state: RunState, turn: TurnResult, error: ModelTurnError, settings: RuntimeSettings
) -> Continue | Fail:
    reason = _reason_of(error)
    recovery_index = state.used[reason] + 1
    failed = gives_up(state, turn, settings)
    stalled = events.model_stalled(
        {
            "idle_scope": error.scope,
            "output_classification": _what_came(turn),
            "reasoning_observed": turn.reasoning_chars > 0,
            "reasoning_char_count": turn.reasoning_chars,
            "visible_response_observed": bool(turn.written_text.strip()),
            "active_tool_call": turn.tool_was_running,
            "recovery_index": recovery_index,
            "recoveries_exhausted": failed,
            **error.details,
        }
    )
    if failed:
        return Fail(error, [stalled])
    leaked = isinstance(error, ModelProtocolLeakError)
    # In both cases the thinking went wrong, and the next try mostly fails in the same way.
    thinking_off = state.thinking_off or (
        settings.degeneration_thinking_fallback
        and (leaked or isinstance(error, ReasoningDegenerationError))
    )
    source, name, prompt = _recovery_from(error, state.outputs)
    details: dict[str, Any] = {
        "reason": name,
        "recovery_index": recovery_index,
        "thinking_fallback_armed": thinking_off,
    }
    if isinstance(error, AgentStreamIdleTimeoutError):
        details["timeout_seconds"] = error.timeout_seconds
    return Continue(
        reason,
        said="" if leaked else choose_answer(turn, state.outputs),
        messages=[_from_user(prompt)],
        notices=[stalled, events.notice(source, prompt, level="warning", **details)],
        is_answer=turn.has_answer,
        thinking_off=thinking_off,
    )


def _what_came(turn: TurnResult) -> str:
    if isinstance(turn.error, ModelProtocolLeakError):
        return "invalid_protocol"
    if turn.written_text.strip():
        return "partial_response"
    if turn.tool_was_running:
        return "tool_wait"
    return "reasoning_only" if turn.reasoning_chars else "empty"


def _recovery_from(error: ModelTurnError, outputs: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Who tells the agent to go on, for which reason, and in which words."""
    match error:
        case ModelProtocolLeakError():
            return "model_protocol_recovery", "model_protocol_leak", protocol_leak_prompt(outputs)
        case ReasoningDegenerationError():
            return "reasoning_degeneration", "reasoning_degeneration", degeneration_prompt(outputs)
        case ModelStreamDisconnectedError():
            return "model_stream_recovery", "model_stream_disconnect", disconnect_prompt(outputs)
        case _:
            prompt = idle_prompt(error.details["timeout_seconds"], outputs)
            return "model_stream_recovery", "model_stream_idle", prompt


def _after_stall(
    state: RunState, turn: TurnResult, verdict: ProgressStallVerdict, settings: RuntimeSettings
) -> Continue | Finish:
    may_go_on = _may_go_on(state, Reason.STALL, settings)
    prompt = stall_prompt(verdict, state.outputs) if may_go_on else stall_exhausted_notice(verdict)
    notice = events.notice(
        "progress_stall_recovery",
        prompt,
        level="warning",
        reason="progress_stall",
        recovery_index=state.used[Reason.STALL] + 1,
        recoveries_exhausted=not may_go_on,
        stall_count=verdict.stall_count,
        scope=verdict.scope,
        repeated_commands=[
            {"command": command, "repeats": repeats}
            for command, repeats in verdict.repeated_commands
        ],
    )
    if not may_go_on:
        return Finish([notice])
    said = choose_answer(turn, state.outputs)
    return Continue(Reason.STALL, said, [_from_user(prompt)], [notice])


def _hand_over_steers(
    state: RunState, turn: TurnResult, settings: RuntimeSettings
) -> Continue | None:
    if not state.late_steers or not _may_go_on(state, Reason.STEERING, settings):
        return None
    texts = [steer.text.strip()[:120] for steer in state.late_steers if steer.text.strip()]
    notice = events.notice(
        "steering_barrier",
        "Applying steering update(s) received at completion: " + " | ".join(texts),
        level="info",
        steer_ids=[steer.steer_id for steer in state.late_steers],
        barrier_round=state.used[Reason.STEERING] + 1,
    )
    return Continue(
        Reason.STEERING,
        said=choose_answer(turn, state.outputs),
        messages=[steer.message for steer in state.late_steers],
        notices=[notice],
        is_answer=True,
    )


def _ask_for_missing(
    state: RunState, turn: TurnResult, settings: RuntimeSettings
) -> Continue | None:
    files = [output["payload"] for output in state.outputs]
    shortfall = (
        frozenset(state.missing),
        frozenset((file["path"], file["kind"]) for file in files),
    )
    # The agent was asked for exactly this and has made no other file since: it cannot do more.
    in_vain = shortfall == state.asked_for
    if not state.missing or in_vain or not _may_go_on(state, Reason.MISSING, settings):
        return None
    prompt = completion_prompt(state.missing, state.outputs)
    notice = events.notice(
        "completion_guard",
        prompt,
        level="info",
        missing_artifact_kinds=state.missing,
        continuation_index=state.used[Reason.MISSING] + 1,
    )
    return Continue(
        Reason.MISSING,
        said=choose_answer(turn, state.outputs),
        messages=[_from_user(prompt)],
        notices=[notice],
        is_answer=turn.has_answer,
        asked_for=shortfall,
    )


def _from_user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}
