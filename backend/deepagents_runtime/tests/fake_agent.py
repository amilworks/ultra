"""Stand-ins for the agent graph and for its model.

``FakeAgent`` has the call shape of the compiled graph and plays one scripted
turn per call. The functions below build the events of LangGraph's v3 stream,
the only protocol the runner reads. ``ScriptedModel`` plays answers into a real
graph, for tests that need LangGraph itself.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

Event = dict[str, Any]


@dataclass(frozen=True)
class AgentCall:
    """What the runner handed to the graph for one turn."""

    payload: dict[str, Any] | None
    config: dict[str, Any]
    context: Any

    @property
    def prompt(self) -> str:
        """The newest message of the turn's input."""
        return self.payload["messages"][-1]["content"]

    async def reason(self, *pieces: str, finished: bool = True) -> None:
        """Show raw reasoning to the run's callbacks, the only place it appears."""
        run_id = uuid4()
        callbacks = self.config["callbacks"]
        for callback in callbacks:
            await callback.on_chat_model_start({}, [], run_id=run_id, metadata={})
        for piece in pieces:
            message = AIMessageChunk(content="", additional_kwargs={"reasoning_content": piece})
            for callback in callbacks:
                await callback.on_llm_new_token(
                    "", chunk=ChatGenerationChunk(message=message), run_id=run_id
                )
        if finished:
            for callback in callbacks:
                await callback.on_llm_end(None, run_id=run_id)


Turn = Iterable[Event] | Callable[[AgentCall], AsyncIterator[Event]]


class FakeStream:
    """LangGraph's ``AsyncGraphRunStream``: leaving it stops the graph."""

    def __init__(self, events: AsyncIterator[Event]) -> None:
        self._events = events
        self.aborted = False

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._events

    async def abort(self) -> None:
        self.aborted = True
        await self._events.aclose()

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.abort()


class FakeAgent:
    """Plays its turns in order: a list of events, or an async generator that is
    given the ``AgentCall``. ``pending`` is the work its checkpoint reports."""

    def __init__(self, *turns: Turn, pending: Sequence[str] = ()) -> None:
        self._turns = turns
        self._pending = tuple(pending)
        self.calls: list[AgentCall] = []

    async def astream_events(
        self,
        input: dict[str, Any] | None,
        config: dict[str, Any] | None = None,
        *,
        version: str,
        context: Any = None,
    ) -> FakeStream:
        assert version == "v3"
        call = AgentCall(payload=input, config=config or {}, context=context)
        self.calls.append(call)
        assert len(self.calls) <= len(self._turns), "the runner asked for an unscripted turn"
        turn = self._turns[len(self.calls) - 1]
        return FakeStream(turn(call) if callable(turn) else _play(turn))

    async def aget_state(self, _config: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(next=self._pending)


async def _play(events: Iterable[Event]) -> AsyncIterator[Event]:
    for event in events:
        yield event


def _event(method: str, data: Any, namespace: Sequence[str]) -> Event:
    return {
        "type": "event",
        "method": method,
        "params": {"namespace": list(namespace), "data": data},
    }


def text_delta(text: str, *, namespace: Sequence[str] = ()) -> Event:
    chunk = {
        "event": "content-block-delta",
        "index": 0,
        "delta": {"type": "text-delta", "text": text},
    }
    return _event("messages", (chunk, {"langgraph_node": "model"}), namespace)


def model_finished(
    *,
    usage: tuple[int, int] | None = None,
    step: str = "model:1",
    model: str = "deepseek_v4",
    provider: str = "openai",
    finish_reason: str = "stop",
    namespace: Sequence[str] = (),
) -> Event:
    """The end of one model call. ``usage`` is (input tokens, output tokens) and
    ``step`` the checkpoint namespace, which is unique per model call."""
    chunk: Event = {"event": "message-finish", "metadata": {"finish_reason": finish_reason}}
    if usage is not None:
        chunk["usage"] = {
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": sum(usage),
        }
    metadata = {
        "langgraph_node": "model",
        "langgraph_checkpoint_ns": step,
        "ls_model_name": model,
        "ls_provider": provider,
    }
    return _event("messages", (chunk, metadata), namespace)


def tool_started(
    name: str, call_id: str, tool_input: dict[str, Any], *, namespace: Sequence[str] = ()
) -> Event:
    data = {
        "event": "tool-started",
        "tool_call_id": call_id,
        "tool_name": name,
        "input": tool_input,
    }
    return _event("tools", data, namespace)


def tool_finished(call_id: str, output: Any, *, namespace: Sequence[str] = ()) -> Event:
    data = {"event": "tool-finished", "tool_call_id": call_id, "output": output}
    return _event("tools", data, namespace)


def tool_failed(call_id: str, message: str, *, namespace: Sequence[str] = ()) -> Event:
    data = {"event": "tool-error", "tool_call_id": call_id, "message": message}
    return _event("tools", data, namespace)


def graph_state(*messages: BaseMessage) -> Event:
    """The state after a step; the runner takes the final answer from the last one."""
    return _event("values", {"messages": list(messages)}, ())


def answer(text: str) -> Event:
    return graph_state(HumanMessage("(the request)"), AIMessage(text))


class ScriptedModel(BaseChatModel):
    """Gives its answers in order, each as one streamed chunk."""

    answers: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_kwargs: Any) -> ScriptedModel:
        return self

    def _generate(self, messages: Any, *_args: Any, **_kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.answers.pop(0))])

    def _stream(self, messages: Any, *_args: Any, **_kwargs: Any) -> Any:
        message = self.answers.pop(0)
        calls = [
            {**call, "args": json.dumps(call["args"]), "index": index, "type": "tool_call_chunk"}
            for index, call in enumerate(message.tool_calls)
        ]
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=message.content,
                tool_call_chunks=calls,
                usage_metadata=message.usage_metadata,
                response_metadata={"finish_reason": "stop"},
            )
        )
