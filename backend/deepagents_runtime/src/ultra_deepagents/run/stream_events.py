"""What one event of the agent's stream says: who it comes from, and what the model wrote or used."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from ultra_deepagents.run.messages import is_assistant_message, text_of


def namespace_of(event: dict[str, Any]) -> list[str]:
    """The path to the subagent an event comes from; empty for the coordinator."""
    namespace: list[str] = event["params"]["namespace"]
    return namespace


def note_subagent_name(lifecycle: dict[str, Any], subagent_names: dict[str, str]) -> None:
    """Keep the name with which LangGraph announces a subagent, by the call that started it."""
    if lifecycle["event"] == "started" and lifecycle.get("graph_name"):
        subagent_names.setdefault(lifecycle["namespace"][0], lifecycle["graph_name"])


def subagent_of(event: dict[str, Any], subagent_names: dict[str, str]) -> str:
    """The subagent an event comes from; empty for the coordinator."""
    namespace = namespace_of(event)
    # The first part is the tool call. Below it, map_task numbers its subagents, which are
    # all of one kind.
    return subagent_names.get(namespace[0], namespace[0]) if namespace else ""


def new_text(event: dict[str, Any]) -> str:
    if event["method"] != "messages":
        return ""
    chunk, _metadata = event["params"]["data"]
    if isinstance(chunk, dict):
        return text_of(chunk["delta"]) if chunk["event"] == "content-block-delta" else ""
    # A message that a node added without streaming it arrives whole.
    return text_of(chunk) if isinstance(chunk, AIMessage) else ""


def is_context_summary(event: dict[str, Any]) -> bool:
    """True for the model call that shortens a long context: its text is for the model alone."""
    _, metadata = event["params"]["data"]
    return bool(metadata.get("lc_source") == "summarization")


def state_of(event: dict[str, Any]) -> dict[str, Any] | None:
    return event["params"]["data"] if event["method"] == "values" else None


def finished_model_call(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(finish, metadata)`` of the event that ends a model call, else None.

    ``finish`` carries the call's token usage and its finish reason, ``metadata``
    is LangGraph's (``ls_model_name``, ``langgraph_checkpoint_ns``, ...).
    """
    if event["method"] != "messages":
        return None
    chunk, metadata = event["params"]["data"]
    if isinstance(chunk, dict) and chunk["event"] == "message-finish":
        return chunk, metadata
    return None


def finish_reason_of(metadata: dict[str, Any]) -> str:
    return first_text(
        metadata.get("finish_reason"),
        metadata.get("stop_reason"),
    )


def finish_reason_of_state(state: dict[str, Any]) -> str:
    messages = state.get("messages")
    if not isinstance(messages, list | tuple):
        return ""
    for message in reversed(messages):
        if not is_assistant_message(message):
            continue
        response_metadata = (
            message.get("response_metadata")
            if isinstance(message, dict)
            else getattr(message, "response_metadata", None)
        )
        if isinstance(response_metadata, dict):
            return finish_reason_of(response_metadata)
        return ""
    return ""


def first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""
