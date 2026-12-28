"""What one event of the agent's stream says: who it comes from, and what the model wrote or used."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage

from ultra_deepagents.run.messages import message_text, role_of, text_of

# A call of one of these does not end an answer. A model marks its todos as done after it has
# written its report, and what it writes after that is only a short closing remark.
BOOKKEEPING_TOOLS = frozenset({"write_todos"})


def namespace_of(event: dict[str, Any]) -> list[str]:
    """The path to the subagent an event comes from; empty for the coordinator."""
    namespace: list[str] = event["params"]["namespace"]
    return namespace


def made_by_a_tool(metadata: Mapping[str, Any]) -> bool:
    """Whether a tool made this model call, by what LangGraph tells about its step."""
    return metadata.get("langgraph_node") == "tools"


def is_coordinator_call(metadata: Mapping[str, Any] | None) -> bool:
    """Whether the coordinator itself made this model call.

    The step of a subagent is part of a step of the coordinator, and has the names of both, with
    ``|`` between them.
    """
    metadata = metadata or {}
    nested = "|" in metadata.get("langgraph_checkpoint_ns", "")
    return not nested and not made_by_a_tool(metadata)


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
    chunk, _metadata = event["params"]["data"]
    if isinstance(chunk, dict):
        return text_of(chunk["delta"]) if chunk["event"] == "content-block-delta" else ""
    # A message that a node added without streaming it arrives whole.
    return text_of(chunk) if isinstance(chunk, AIMessage) else ""


def is_context_summary(event: dict[str, Any]) -> bool:
    """True for the model call that shortens a long context."""
    _, metadata = event["params"]["data"]
    return bool(metadata.get("lc_source") == "summarization")


def is_internal(event: dict[str, Any]) -> bool:
    """True for a model call whose text only the model or a tool reads, and not the user."""
    _, metadata = event["params"]["data"]
    return is_context_summary(event) or made_by_a_tool(metadata)


def finished_model_call(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(finish, metadata)`` of the event that ends a model call, else None.

    ``finish`` carries the call's token usage and its finish reason, ``metadata``
    is LangGraph's (``ls_model_name``, ``langgraph_checkpoint_ns``, ...).
    """
    chunk, metadata = event["params"]["data"]
    if isinstance(chunk, dict):
        return (chunk, metadata) if chunk["event"] == "message-finish" else None
    # A tool that does not stream the answer to its question gets it whole.
    if isinstance(chunk, AIMessage) and made_by_a_tool(metadata):
        return {"usage": chunk.usage_metadata}, metadata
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
        if role_of(message) != "assistant":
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


def closing_text_of(state: dict[str, Any] | None) -> str:
    """What the coordinator wrote after its last real tool call.

    That can be more than its last message: a report, then the todos marked as done, then a
    closing remark.
    """
    if not isinstance(state, dict):
        return ""
    messages = state.get("messages")
    if not isinstance(messages, list | tuple):
        return ""
    last_user_index = _last_user_message_index(messages)
    candidate_messages = messages[last_user_index + 1 :] if last_user_index >= 0 else messages
    segments: list[str] = []
    for message in reversed(candidate_messages):
        role = role_of(message)
        if role == "assistant":
            text = message_text(message)
            if text.strip():
                segments.append(text)
            continue
        if role == "tool" and _tool_message_name(message) in BOOKKEEPING_TOOLS:
            continue
        if segments:
            break
    return "\n\n".join(reversed(segments))


def _last_user_message_index(messages: list[Any] | tuple[Any, ...]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if role_of(messages[index]) == "user":
            return index
    return -1


def _tool_message_name(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("name") or "")
    return str(getattr(message, "name", "") or "")


def first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""
