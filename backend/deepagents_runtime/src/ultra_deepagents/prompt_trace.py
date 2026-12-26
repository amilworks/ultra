"""Tells the trace which prompt a run gave its model: hashes and names, never the text."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage

from ultra_deepagents.reasoning_stream import is_coordinator_model_call
from ultra_deepagents.run.events import RunEmitter, model_prompt


class PromptTrace(AsyncCallbackHandler):
    """Publishes one ``trace.model.prompt`` event per run, before the first model call goes out.

    ``sha256`` and ``characters`` cover the whole system prompt as the model gets it. The
    request, the time and what Deep Agents adds are part of it, so the hash belongs to one
    run. ``instructions_sha256`` covers only what is the same in every run with the same
    tools, helpers and version of Ultra: equal values mean equal instructions.
    """

    def __init__(self, emit: RunEmitter) -> None:
        super().__init__()
        self._emit = emit
        self._instructions = ""
        self._section_names: list[str] = []
        self._published = False

    def describe(self, instructions: str, section_names: Iterable[str]) -> None:
        """Take over what the agent was built with: the text and the names of its parts."""
        self._instructions = instructions
        self._section_names = list(section_names)

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if self._published or not is_coordinator_model_call(metadata):
            return
        prompt = "".join(message.text for message in messages[0] if message.type == "system")
        if not prompt:  # the summary of a long history, which comes before the first answer
            return
        self._published = True
        await self._emit.offer(
            model_prompt(
                {
                    "sha256": _sha256(prompt),
                    "characters": len(prompt),
                    "instructions_sha256": _sha256(self._instructions),
                    "sections": self._section_names,
                }
            )
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
