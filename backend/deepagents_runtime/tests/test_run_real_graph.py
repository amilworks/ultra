"""Turns of a real compiled graph.

The other tests of a run script the stream; these fail when LangGraph changes it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from fake_agent import Published, ScriptedModel, run_of
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from PIL import Image
from tool_harness import fake_vision_endpoint
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.map_task import build_map_task_tool
from ultra_deepagents.run import turn as turn_module
from ultra_deepagents.run.errors import AgentProgressStalledError
from ultra_deepagents.run.events import PublishEvent
from ultra_deepagents.run.turn import TurnResult, take_turn
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.vision.tools import build_vision_tools

REQUEST = [{"role": "user", "content": "Measure the samples."}]


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _calls(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[_call(name, call_id, **args)])


@tool
def measure(length: int) -> str:
    """Measure a sample."""
    return f"{length} nm"


@pytest.fixture
def killed_sandboxes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The runs whose sandbox containers were removed."""
    run_ids: list[str] = []
    monkeypatch.setattr(turn_module, "kill_sandbox_containers_for_run", run_ids.append)
    return run_ids


def test_events_of_a_compiled_agent_become_run_events(killed_sandboxes):
    agent = create_agent(
        ScriptedModel(
            answers=[
                _calls("measure", "call-1", length=42),
                _calls("measure", "call-2", length="unknown"),
                AIMessage(
                    "The sample is 42 nm long.",
                    usage_metadata={"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
                ),
            ]
        ),
        tools=[measure],
        name="ultra-research-agent",
    )
    events = Published()

    result = asyncio.run(take_turn(run_of(agent, events), REQUEST))

    assert result.final_text == "The sample is 42 nm long."
    assert result.streamed_text == "The sample is 42 nm long."
    assert (result.usage.input_tokens, result.usage.output_tokens) == (30, 12)
    assert events.kinds == [
        "tool_call.started",
        "tool_call.completed",
        "tool_call.started",
        "tool_call.failed",
        "message.delta",
        "run.token_usage",
    ]
    assert [event["payload"]["tool_call_id"] for event in events[:4]] == [
        "call-1",
        "call-1",
        "call-2",
        "call-2",
    ]
    completed, failed = events[1]["payload"], events[3]["payload"]
    assert completed["output_preview"] == "42 nm"
    assert "valid integer" in failed["error"]
    assert killed_sandboxes == []


def test_events_of_subagents_carry_the_name_of_the_subagent(tmp_path):
    analyst = {
        "name": "analyst",
        "description": "Measures samples.",
        "system_prompt": "Measure what you are asked to.",
        "tools": [measure],
        "model": ScriptedModel(
            answers=[
                _calls("measure", "call-3", length=42),
                AIMessage("It is 42 nm long."),
                AIMessage("The first is short."),
                AIMessage("The second is long."),
            ]
        ),
    }
    coordinator = ScriptedModel(
        answers=[
            _calls("task", "call-1", subagent_type="typist", description="There is no typist."),
            _calls("task", "call-2", subagent_type="analyst", description="Measure the sample."),
            _calls(
                "map_task",
                "call-4",
                subagent_type="analyst",
                items=["the first", "the second"],
                max_concurrency=1,
            ),
            AIMessage("Done."),
        ]
    )
    agent = create_deep_agent(
        coordinator,
        tools=[build_map_task_tool([analyst], model=coordinator, workspace_dir=tmp_path)],
        subagents=[analyst],
        context_schema=AgentRunContext,
        name="ultra-research-agent",
    )
    events = Published()

    asyncio.run(take_turn(run_of(agent, events), REQUEST))

    assert [
        (event["event_kind"], event["agent_role"])
        for event in events
        if event["payload"].get("namespace")
    ] == [
        ("tool_call.started", "analyst"),
        ("tool_call.completed", "analyst"),
        ("subagent.message.delta", "analyst"),
        ("subagent.message.delta", "analyst"),
        ("subagent.message.delta", "analyst"),
    ]


def _taking(first: int, *answers: AIMessage) -> list[AIMessage]:
    """The answers of a model that takes ``first`` tokens for the first, one more for the next..."""
    return [
        answer.model_copy(
            update={
                "usage_metadata": {"input_tokens": n, "output_tokens": 1, "total_tokens": n + 1}
            }
        )
        for n, answer in enumerate(answers, first)
    ]


@pytest.mark.parametrize("options", [{}, {"stream": False}], ids=["streamed", "whole"])
def test_a_run_counts_every_model_call_that_it_causes(tmp_path: Path, options: dict[str, Any]):
    """Also the calls that a tool makes, but what the model says there is for the tool alone."""
    expert = ScriptedModel(answers=_taking(100, *[AIMessage("EXPERT OPINION")] * 3))

    @tool
    def ask_expert(sample: str) -> str:
        """Ask somebody who knows the samples."""
        opinion = expert.invoke(sample, **options)
        return f"{len(opinion.text.split())} words about {sample}"

    analyst = {
        "name": "analyst",
        "description": "Measures samples.",
        "system_prompt": "Measure what you are asked to.",
        "tools": [ask_expert],
        "model": ScriptedModel(
            answers=_taking(
                200,
                _calls("ask_expert", "call-4", sample="C"),
                AIMessage("C is long."),
                AIMessage("D is short."),
                AIMessage("E is short."),
            )
        ),
    }
    two_questions = [
        _call("ask_expert", "call-1", sample="A"),
        _call("ask_expert", "call-2", sample="B"),
    ]
    coordinator = ScriptedModel(
        answers=_taking(
            300,
            AIMessage("", tool_calls=two_questions),
            _calls("task", "call-3", subagent_type="analyst", description="Measure C."),
            _calls("map_task", "call-5", subagent_type="analyst", items=["D", "E"]),
            AIMessage("All are measured."),
        )
    )
    agent = create_deep_agent(
        coordinator,
        tools=[
            ask_expert,
            build_map_task_tool([analyst], model=coordinator, workspace_dir=tmp_path),
        ],
        subagents=[analyst],
        context_schema=AgentRunContext,
        name="ultra-research-agent",
    )
    events = Published()

    result = asyncio.run(take_turn(run_of(agent, events), REQUEST))

    counted = [event for event in events if event["event_kind"] == "run.token_usage"]
    took = [(event["payload"]["input_tokens"], event["agent_role"]) for event in counted]
    assert sorted(took) == [
        (100, "coordinator"),
        (101, "coordinator"),
        (102, "analyst"),
        *((tokens, "analyst") for tokens in range(200, 204)),
        *((tokens, "coordinator") for tokens in range(300, 304)),
    ]
    assert len({event["payload"]["usage_event_id"] for event in counted}) == len(counted)
    assert result.usage.input_tokens == sum(tokens for tokens, _ in took)
    assert result.streamed_text == result.final_text == "All are measured."
    assert "EXPERT" not in json.dumps(events)


def test_a_run_counts_what_the_vision_model_took(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    answer = {
        "model": "Qwen3.6-27B",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "It shows cells.", "reasoning": "Hm."},
            }
        ],
        "usage": {"prompt_tokens": 900, "completion_tokens": 7, "total_tokens": 907},
    }
    requests = fake_vision_endpoint(monkeypatch, answer)
    pictures = ["/workspace/a.png", "/workspace/b.png", "/workspace/c.png"]
    for picture in pictures:
        Image.new("RGB", (8, 8)).save(tmp_path / Path(picture).name)
    settings = RuntimeSettings(
        qwen_vlm_base_url="http://vlm.test/v1", qwen_vlm_max_images_per_call=1
    )
    agent = create_agent(
        ScriptedModel(
            answers=[
                _calls("screen_images", "call-1", question="Cells?", image_paths=pictures),
                _calls("inspect_images", "call-2", question="How many?", image_paths=pictures[:1]),
                AIMessage("All three show cells."),
            ]
        ),
        tools=build_vision_tools(settings, workspace_dir=tmp_path),
        name="ultra-research-agent",
    )
    events = Published()

    result = asyncio.run(take_turn(run_of(agent, events), REQUEST))

    usages = [event["payload"] for event in events if event["event_kind"] == "run.token_usage"]
    assert [(usage["model"], usage["total_tokens"]) for usage in usages] == [
        ("Qwen3.6-27B", 907)
    ] * 4
    assert len({usage["usage_event_id"] for usage in usages}) == 4
    assert result.usage.total_tokens == 4 * 907
    assert result.streamed_text == "All three show cells."
    # The client waits for whole answers, also when the run listens.
    assert [json.loads(request.content)["stream"] for request in requests] == [False] * 4


class _LongWatch:
    """A turn of three parallel calls: a tool that takes a step every millisecond
    until somebody stops it, and two equal commands that end while it works."""

    def __init__(self) -> None:
        self.steps = 0
        watching = asyncio.Event()

        @tool
        async def execute(command: str) -> str:
            """Run a command."""
            await watching.wait()
            return "exit code 0"

        @tool
        async def watch_reaction() -> str:
            """Watch a reaction until it ends."""
            watching.set()
            for _ in range(2_000):
                self.steps += 1
                await asyncio.sleep(0.001)
            return "The reaction ended."

        calls = [
            _call("execute", "call-1", command="python fit.py"),
            _call("execute", "call-2", command="python fit.py"),
            _call("watch_reaction", "call-3"),
        ]
        self._agent = create_agent(
            ScriptedModel(answers=[AIMessage("", tool_calls=calls), AIMessage("Done.")]),
            tools=[execute, watch_reaction],
            name="ultra-research-agent",
        )

    async def turn(self, publish: PublishEvent, *, stall_threshold: int = 0) -> TurnResult:
        run = run_of(self._agent, publish, progress_stall_threshold=stall_threshold)
        return await take_turn(run, REQUEST)

    async def assert_stopped(self) -> None:
        steps = self.steps
        assert steps > 0
        await asyncio.sleep(0.05)
        assert self.steps == steps


def test_stall_guard_stops_the_other_tools_of_the_turn(killed_sandboxes):
    watch = _LongWatch()

    async def scenario() -> None:
        result = await watch.turn(Published(), stall_threshold=1)
        assert isinstance(result.error, AgentProgressStalledError)
        await watch.assert_stopped()

    asyncio.run(scenario())
    assert killed_sandboxes == ["run"]


def test_failed_turn_stops_its_tools():
    watch = _LongWatch()

    async def publish(event: dict[str, Any]) -> None:
        if event["event_kind"] == "tool_call.completed":
            raise ConnectionError("event stream offline")

    async def scenario() -> None:
        with pytest.raises(ConnectionError):
            await watch.turn(publish)
        await watch.assert_stopped()

    asyncio.run(scenario())


def test_canceled_turn_stops_its_tools():
    watch = _LongWatch()

    async def scenario() -> None:
        publishing = asyncio.Event()

        async def publish(event: dict[str, Any]) -> None:
            if event["event_kind"] == "tool_call.completed":
                publishing.set()
                await asyncio.Event().wait()

        turn = asyncio.create_task(watch.turn(publish))
        await publishing.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await watch.assert_stopped()

    asyncio.run(scenario())
