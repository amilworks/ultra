"""What a run does after each kind of turn, up to the last try that it has."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

import pytest
from ultra_deepagents.progress_guard import ProgressStallVerdict
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
    ReasoningDegenerationVerdict,
)
from ultra_deepagents.run.errors import (
    AgentProgressStalledError,
    AgentStreamIdleTimeoutError,
    ModelProtocolLeakError,
    ModelStreamDisconnectedError,
)
from ultra_deepagents.run.late_steers import LateSteer
from ultra_deepagents.run.recovery import (
    Continue,
    Fail,
    Finish,
    Reason,
    RunState,
    gives_up,
    next_step,
)
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.settings import RuntimeSettings

MODEL_STREAM, MODEL_PROTOCOL, STALL, MISSING, STEERING = Reason


def _settings(**values: Any) -> RuntimeSettings:
    return RuntimeSettings(
        openai_base_url="http://model.test/v1",
        openai_model="deepseek_v4",
        # Each limit is another number, so that a test notices when two are mixed up.
        model_protocol_max_recoveries=1,
        model_stream_idle_max_recoveries=2,
        # A run takes late steers three times.
        progress_stall_max_recoveries=4,
        completion_max_continuations=5,
        **values,
    )


def _turn(error: Any = None, text: str = "The answer.") -> TurnResult:
    return TurnResult(final_text=text, error=error)


ANSWERED = _turn()
SILENT = _turn(AgentStreamIdleTimeoutError(600.0))
CUT_OFF = _turn(ModelStreamDisconnectedError())
LEAKED = _turn(ModelProtocolLeakError(protocol="deepseek_dsml", signal="open_tag"))
BABBLING = _turn(
    ReasoningDegenerationError(
        ReasoningDegenerationVerdict(
            signal="repeated_trigrams",
            window_chars=4096,
            dashlike_count=0,
            dashlike_ratio=0.0,
            replacement_char_count=0,
            max_repeated_trigram=90,
            token_diversity=0.01,
        ),
        observed_chars=9000,
    )
)
IN_CIRCLES = _turn(
    AgentProgressStalledError(
        ProgressStallVerdict(scope="", stall_count=12, repeated_commands=(("ls", 7),))
    )
)

STEER = LateSteer("steer-1", "Label the axes.", {"role": "user", "content": "…", "id": "msg-1"})
PLOT = {"payload": {"path": "outputs/plot.png", "kind": "figure", "title": "Plot"}}
DATA = {"payload": {"path": "outputs/data.csv", "kind": "table", "title": "Data"}}


def _asked_for(missing: str, *outputs: dict[str, Any]) -> Any:
    files = [output["payload"] for output in outputs]
    return frozenset([missing]), frozenset((file["path"], file["kind"]) for file in files)


def _all_but(free: Reason) -> dict[Reason, int]:
    return {reason: 9 for reason in Reason if reason is not free}


# What there is besides the turn.
LATE = {"late_steers": [STEER]}
CODE = {"missing": ["code"], "outputs": [PLOT]}
IN_VAIN = CODE | {"asked_for": _asked_for("code", PLOT)}
NEW_FILE = CODE | {"asked_for": _asked_for("code")}
NEW_WISH = CODE | {"asked_for": _asked_for("response", PLOT)}

# What the notices are about.
SILENCE = ["model", "model_stream_recovery"]
BABBLE = ["model", "reasoning_degeneration"]
LEAK = ["model", "model_protocol_recovery"]
CIRCLES = ["progress_stall_recovery"]
GUARD = ["completion_guard"]
BARRIER = ["steering_barrier"]

# The turn, how often the run has gone on before, what else there is; what it does, its notices.
TABLE = [
    ("all is there", ANSWERED, {}, {}, Finish, []),
    # The model fails.
    ("silent, first", SILENT, {}, {}, MODEL_STREAM, SILENCE),
    ("silent, last", SILENT, {MODEL_STREAM: 1}, {}, MODEL_STREAM, SILENCE),
    ("silent, none left", SILENT, {MODEL_STREAM: 2}, {}, Fail, ["model"]),
    ("cut off, last", CUT_OFF, {MODEL_STREAM: 1}, {}, MODEL_STREAM, SILENCE),
    ("cut off, none left", CUT_OFF, {MODEL_STREAM: 2}, {}, Fail, ["model"]),
    ("babbling, last", BABBLING, {MODEL_STREAM: 1}, {}, MODEL_STREAM, BABBLE),
    ("babbling, none left", BABBLING, {MODEL_STREAM: 2}, {}, Fail, ["model"]),
    ("leaked, last", LEAKED, {}, {}, MODEL_PROTOCOL, LEAK),
    ("leaked, none left", LEAKED, {MODEL_PROTOCOL: 1}, {}, Fail, ["model"]),
    ("silent, none left, no code", SILENT, {MODEL_STREAM: 2}, CODE, Fail, ["model"]),
    # The agent goes in circles, which alone never fails a run.
    ("circles, first", IN_CIRCLES, {}, CODE, STALL, CIRCLES),
    ("circles, last", IN_CIRCLES, {STALL: 3}, CODE, STALL, CIRCLES),
    ("circles, none left", IN_CIRCLES, {STALL: 4}, {}, Finish, CIRCLES),
    ("circles, none left, no code", IN_CIRCLES, {STALL: 4}, CODE, MISSING, CIRCLES + GUARD),
    ("circles, none left, steer", IN_CIRCLES, {STALL: 4}, LATE, STEERING, CIRCLES + BARRIER),
    # Something is missing.
    ("no code, first", ANSWERED, {}, CODE, MISSING, GUARD),
    ("no code, last", ANSWERED, {MISSING: 4}, CODE, MISSING, GUARD),
    ("no code, none left", ANSWERED, {MISSING: 5}, CODE, Finish, []),
    ("no code, asked in vain", ANSWERED, {MISSING: 1}, IN_VAIN, Finish, []),
    ("no code, but a new file", ANSWERED, {MISSING: 1}, NEW_FILE, MISSING, GUARD),
    ("no code, but an answer now", ANSWERED, {MISSING: 1}, NEW_WISH, MISSING, GUARD),
    # The user sent something at the last moment.
    ("steer, first", ANSWERED, {}, LATE, STEERING, BARRIER),
    ("steer, last", ANSWERED, {STEERING: 2}, LATE, STEERING, BARRIER),
    ("steer, none left", ANSWERED, {STEERING: 3}, LATE, Finish, []),
    ("steer, asked in vain", ANSWERED, {MISSING: 1}, IN_VAIN | LATE, STEERING, BARRIER),
    ("steer, no code", ANSWERED, {}, CODE | LATE, STEERING, BARRIER),
    # Every reason has its own limit.
    ("silent, others used up", SILENT, _all_but(MODEL_STREAM), {}, MODEL_STREAM, SILENCE),
    ("leaked, others used up", LEAKED, _all_but(MODEL_PROTOCOL), {}, MODEL_PROTOCOL, LEAK),
    ("circles, others used up", IN_CIRCLES, _all_but(STALL), {}, STALL, CIRCLES),
    ("no code, others used up", ANSWERED, _all_but(MISSING), CODE, MISSING, GUARD),
    ("steer, others used up", ANSWERED, _all_but(STEERING), LATE, STEERING, BARRIER),
]


@pytest.mark.parametrize(
    ("turn", "used", "what_else", "outcome", "notices"),
    [pytest.param(*row, id=name) for name, *row in TABLE],
)
def test_the_next_step(turn, used, what_else, outcome, notices):
    state = RunState([{"role": "user", "content": "Plot it."}], used=Counter(used), **what_else)
    before = deepcopy(state)

    step = next_step(state, turn, _settings())

    assert (step.reason if isinstance(step, Continue) else type(step)) is outcome
    assert [notice["node_name"] for notice in step.notices] == notices
    assert gives_up(state, turn, _settings()) == isinstance(step, Fail)
    if isinstance(step, Fail):
        assert step.error is turn.error
    assert state == before, "deciding changes nothing"


@pytest.mark.parametrize(
    ("turn", "used", "last"),
    [(SILENT, MODEL_STREAM, 2), (LEAKED, MODEL_PROTOCOL, 1), (IN_CIRCLES, STALL, 4)],
)
def test_the_notices_count_the_tries_and_say_when_there_is_none_left(turn, used, last):
    for count in range(last + 1):
        state = RunState([], used=Counter({used: count}))
        [notice, *_] = next_step(state, turn, _settings()).notices
        assert notice["payload"]["recovery_index"] == count + 1
        assert notice["payload"]["recoveries_exhausted"] == (count == last)


@pytest.mark.parametrize(
    ("turn", "what_came"),
    [
        (LEAKED, "invalid_protocol"),
        (SILENT, "partial_response"),
        (TurnResult(error=SILENT.error, tool_was_running=True, reasoning_chars=5), "tool_wait"),
        (TurnResult(error=SILENT.error, reasoning_chars=5), "reasoning_only"),
        (TurnResult(error=SILENT.error), "empty"),
    ],
)
def test_the_trace_says_what_came_before_the_model_failed(turn, what_came):
    [stalled, _] = next_step(RunState([]), turn, _settings()).notices

    assert stalled["event_kind"] == "trace.model.stalled"
    assert stalled["payload"]["output_classification"] == what_came


@pytest.mark.parametrize(
    ("turn", "allowed", "before", "after"),
    [
        (BABBLING, True, False, True),
        (LEAKED, True, False, True),
        (BABBLING, False, False, False),  # the operator does not want it
        (SILENT, True, False, False),
        (SILENT, True, True, True),  # it stays off
    ],
)
def test_the_model_stops_thinking_when_that_went_wrong(turn, allowed, before, after):
    settings = _settings(degeneration_thinking_fallback=allowed)
    step = next_step(RunState([], thinking_off=before), turn, settings)

    assert step.thinking_off is after
    assert step.notices[-1]["payload"]["thinking_fallback_armed"] is after


@pytest.mark.parametrize(
    ("turn", "what_else", "said", "is_answer"),
    [
        (SILENT, {}, "The answer.", True),
        (TurnResult(streamed_text="Let me see.", error=SILENT.error), {}, "Let me see.", False),
        (LEAKED, {}, "", True),  # what leaked must not get into the conversation
        (IN_CIRCLES, {}, "The answer.", False),
        (ANSWERED, CODE, "The answer.", True),
        (TurnResult(streamed_text="Let me see."), {"missing": ["response"]}, "Let me see.", False),
        (ANSWERED, LATE, "The answer.", True),
    ],
)
def test_what_the_agent_said_goes_on_in_the_conversation(turn, what_else, said, is_answer):
    step = next_step(RunState([], **what_else), turn, _settings())

    assert (step.said, step.is_answer) == (said, is_answer)


def test_a_late_steer_is_given_as_the_user_sent_it():
    longer = LateSteer("steer-2", f"  {'x' * 200} ", {"role": "user", "content": "xx…"})
    empty = LateSteer("steer-3", " ", {"role": "user", "content": "(a file)"})
    state = RunState([], late_steers=[STEER, longer, empty], used=Counter({STEERING: 1}))

    step = next_step(state, ANSWERED, _settings())

    assert step.messages == [STEER.message, longer.message, empty.message]
    [notice] = step.notices
    assert notice["message"] == (
        f"Applying steering update(s) received at completion: Label the axes. | {'x' * 120}"
    )
    assert notice["payload"]["steer_ids"] == ["steer-1", "steer-2", "steer-3"]
    assert notice["payload"]["barrier_round"] == 2


def test_the_run_goes_on_with_the_conversation():
    told = {"role": "user", "content": "Go on."}
    state = RunState(
        [{"role": "user", "content": "Plot it."}], from_checkpoint=True, late_steers=[STEER]
    )

    def step(reason: Reason, said: str, **values: Any) -> Continue:
        return Continue(reason, said, [told], [], **values)

    state.go_on(step(MISSING, "A plot.", is_answer=True, asked_for=_asked_for("code")))
    state.go_on(step(MODEL_STREAM, "Hm.", thinking_off=True))
    state.go_on(step(MODEL_STREAM, " ", is_answer=True))

    assert state == RunState(
        [
            {"role": "user", "content": "Plot it."},
            {"role": "assistant", "content": "A plot."},
            told,
            {"role": "assistant", "content": "Hm."},
            told,
            told,
        ],
        earlier_answers=["A plot."],
        used=Counter({MISSING: 1, MODEL_STREAM: 2}),
        asked_for=_asked_for("code"),
        thinking_off=True,
    )
