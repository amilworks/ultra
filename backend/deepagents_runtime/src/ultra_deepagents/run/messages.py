"""Who wrote a message, and its text, both as LangChain has it and as a job has it."""

from __future__ import annotations

from typing import Any

_LANGCHAIN_ROLES = {"human": "user", "ai": "assistant"}


def role_of(message: Any) -> str:
    """Who wrote it: ``user``, ``assistant``, ``tool`` or ``system``."""
    role = str(_value(message, "role") or _value(message, "type") or "").strip().lower()
    return _LANGCHAIN_ROLES.get(role, role)


def message_text(message: Any) -> str:
    return text_of(_value(message, "content"))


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
    if isinstance(block, dict):
        for text in (block.get("text"), block.get("content")):
            if isinstance(text, str):
                return text
    return ""


def _value(message: Any, name: str) -> Any:
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)
