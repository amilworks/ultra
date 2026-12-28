"""The runner on a real compiled graph.

The other runner tests script the stream; these fail when LangGraph changes it.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fake_agent import ScriptedModel
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.runner import RunEventSequencer, _stream_agent_attempt


def _context() -> AgentRunContext:
    return AgentRunContext(
        assistant_id="assistant-1",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-1",
        run_id="run-1",
        goal="Measure the sample.",
    )


def _calls(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


@tool
def measure(length: int) -> str:
    """Measure a sample."""
    return f"{length} nm"


def test_events_of_a_compiled_agent_become_run_events():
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
    events: list[dict[str, Any]] = []

    async def publish(event: dict[str, Any]) -> None:
        events.append(event)

    result = asyncio.run(
        _stream_agent_attempt(
            agent,
            messages=[{"role": "user", "content": "Measure the sample."}],
            context=_context(),
            sequencer=RunEventSequencer("run-1"),
            publish_event=publish,
        )
    )

    assert result.final_response_text == "The sample is 42 nm long."
    assert result.streamed_response_text == "The sample is 42 nm long."
    assert result.usage == {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}
    assert [event["event_kind"] for event in events] == [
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
