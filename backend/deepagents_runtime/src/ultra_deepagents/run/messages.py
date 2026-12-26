"""The role and the text of a message, both as LangChain has it and as a job has it."""

from __future__ import annotations

from typing import Any


def is_user_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role in {"user", "human"}
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role in {"user", "human"}:
        return True
    return message.__class__.__name__ == "HumanMessage"


def is_assistant_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role in {"assistant", "ai"}
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role in {"assistant", "ai"}:
        return True
    return message.__class__.__name__ == "AIMessage"


def is_tool_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role == "tool"
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role == "tool":
        return True
    return message.__class__.__name__ == "ToolMessage"


def message_text(message: Any) -> str:
    if isinstance(message, dict):
        return text_of(message.get("content"))
    return text_of(getattr(message, "content", None))


def text_of(chunk: Any) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list | tuple):
        return "".join(_block_text(item) for item in content)
    if isinstance(content, dict):
        return _block_text(content)
    return ""


def _block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    if isinstance(block.get("text"), str):
        return block["text"]
    if isinstance(block.get("content"), str):
        return block["content"]
    return ""
