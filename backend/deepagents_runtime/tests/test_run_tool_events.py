"""The events of a run for the tool calls in the agent's stream."""

from __future__ import annotations

from fake_agent import tool_started
from ultra_deepagents.run.tool_events import tool_event_of, with_subagent


def test_the_arguments_of_a_tool_do_not_replace_what_its_event_says() -> None:
    arguments = {
        "status": "FINISHED",
        "tool_name": "another",
        "tool_call_id": "another",
        "namespace": "another",
        "limit": 5,
    }
    stream_event = tool_started("bisque_module_runs", "call-1", arguments, namespace=["tools:1"])

    event = tool_event_of(stream_event, {})
    assert event is not None
    event = with_subagent(event, stream_event, {}, node_name=event["node_name"])

    assert event["payload"] == {
        "tool_name": "bisque_module_runs",
        "status": "started",
        "tool_call_id": "call-1",
        "namespace": ["tools:1"],
        "subagent_name": "tools:1",
        "limit": 5,
        "input": arguments,
    }
