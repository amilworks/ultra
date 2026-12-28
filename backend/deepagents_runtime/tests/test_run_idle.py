"""A turn does not wait for ever for a model or a tool that has gone silent."""

from __future__ import annotations

import asyncio

import pytest
from fake_agent import (
    AgentCall,
    FakeAgent,
    Published,
    Turn,
    run_of,
    text_delta,
    tool_finished,
    tool_started,
)
from ultra_deepagents.run import turn as turn_module
from ultra_deepagents.run.errors import AgentStreamIdleTimeoutError
from ultra_deepagents.run.turn import TurnResult, take_turn
from virtual_time import run_in_virtual_time

STREAM_LIMIT = 3600.0
OUTPUT_LIMIT = 120.0


def _play(
    turn: Turn, *, stream_limit: float = STREAM_LIMIT, output_limit: float = OUTPUT_LIMIT
) -> tuple[TurnResult, float]:
    """What is left of the turn, and the second at which it ended."""
    run = run_of(
        FakeAgent(turn),
        Published(),
        model_stream_idle_timeout_seconds=stream_limit,
        model_output_idle_timeout_seconds=output_limit,
    )

    async def scenario() -> tuple[TurnResult, float]:
        result = await take_turn(run, [{"role": "user", "content": "Compute the answer."}])
        return result, asyncio.get_running_loop().time()

    return run_in_virtual_time(scenario())


async def _silence() -> None:
    await asyncio.sleep(30 * 24 * 3600)


async def _says_nothing(_call: AgentCall):
    await _silence()
    yield  # pragma: no cover


async def _stops_in_a_thought(call: AgentCall):
    await asyncio.sleep(300)
    await call.reason("The first term ", finished=False)
    await asyncio.sleep(100)
    await call.reason("is small, ", finished=False)
    await _silence()
    yield  # pragma: no cover


async def _stops_in_its_answer(_call: AgentCall):
    await asyncio.sleep(300)
    yield text_delta("The computed answer ")
    await _silence()


async def _says_nothing_after_a_long_tool(_call: AgentCall):
    yield tool_started("execute", "call-1", {"command": "python calculation.py"})
    await asyncio.sleep(1000)
    yield tool_finished("call-1", "42")
    await _silence()


async def _stops_after_a_subagent(_call: AgentCall):
    yield text_delta("It is 42 nm long.", namespace=["tools:1"])
    await _silence()


@pytest.mark.parametrize(
    ("turn", "scope", "limit", "ends_at"),
    [
        # A model that has not begun can wait for a place in the queue of its provider.
        (_says_nothing, "stream", STREAM_LIMIT, 3600),
        (_stops_in_a_thought, "model_output", OUTPUT_LIMIT, 400 + 120),
        (_stops_in_its_answer, "model_output", OUTPUT_LIMIT, 300 + 120),
        (_says_nothing_after_a_long_tool, "model_output", OUTPUT_LIMIT, 1000 + 120),
        (_stops_after_a_subagent, "model_output", OUTPUT_LIMIT, 120),
    ],
)
def test_a_silent_model_ends_the_turn(turn: Turn, scope: str, limit: float, ends_at: float):
    result, ended_at = _play(turn)

    assert isinstance(result.error, AgentStreamIdleTimeoutError)
    assert result.error.scope == scope
    assert result.error.details == {"timeout_seconds": limit}
    assert ended_at == pytest.approx(ends_at)


def test_a_tool_that_never_ends_ends_the_turn_and_its_sandbox(monkeypatch):
    """The next turn works in the same workspace, so a sandbox command must not go on."""
    killed: list[str] = []
    monkeypatch.setattr(turn_module, "kill_sandbox_containers_for_run", killed.append)

    async def hanging_tool(_call: AgentCall):
        yield tool_started("execute", "call-1", {"command": "python calculation.py"})
        await _silence()

    result, ended_at = _play(hanging_tool)

    assert isinstance(result.error, AgentStreamIdleTimeoutError)
    assert result.error.scope == "stream"
    assert result.tool_was_running
    assert ended_at == pytest.approx(STREAM_LIMIT)
    assert killed == ["run"]


async def _long_tools(call: AgentCall):
    await call.reason("I should run the calculation twice.", finished=False)
    yield tool_started("execute", "call-1", {"command": "python calculation.py"})
    yield tool_started("execute", "call-2", {"command": "python calculation.py"})
    await asyncio.sleep(1000)
    yield tool_finished("call-1", "42")
    await asyncio.sleep(2000)
    yield tool_finished("call-2", "42")
    yield text_delta("42")


async def _long_thought(call: AgentCall):
    for _ in range(50):
        await call.reason("One more term. ", finished=False)
        await asyncio.sleep(100)
    yield text_delta("42")


async def _long_summary_of_the_context(_call: AgentCall):
    yield tool_started("execute", "call-1", {"command": "python calculation.py"})
    yield tool_finished("call-1", "42")
    for _ in range(50):
        yield text_delta("What happened so far. ", lc_source="summarization")
        await asyncio.sleep(100)
    yield text_delta("42")


@pytest.mark.parametrize("turn", [_long_tools, _long_thought, _long_summary_of_the_context])
def test_a_turn_with_signs_of_life_goes_on(turn: Turn):
    result, _ = _play(turn)

    assert result.error is None
    assert result.streamed_text == "42"


def test_without_limits_a_turn_waits():
    async def late(_call: AgentCall):
        yield text_delta("The answer is ")
        await asyncio.sleep(1_000_000)
        yield text_delta("42")

    result, ended_at = _play(late, stream_limit=0, output_limit=0)

    assert result.streamed_text == "The answer is 42"
    assert ended_at == pytest.approx(1_000_000)
