"""Stand-ins for the agent graph, its model and its checkpointer.

``FakeAgent`` has the call shape of the compiled graph and plays one scripted
turn per call; ``run_of`` makes a run with it, and ``run_job_with`` does a whole
one, whose title ``TitleModel`` writes. ``Checkpointer`` is for a run that may
have begun before. The functions below build the events of LangGraph's v3
stream, the only protocol that a run reads.
``ScriptedModel`` plays answers into a real graph, for tests that need LangGraph
itself.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from deepagents.backends import StateBackend
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.progress_guard import AttemptLedger, ProgressStallDetector
from ultra_deepagents.run.events import PublishEvent, RunEmitter, RunEventSequencer
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run.setup import Run
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

Event = dict[str, Any]

# Nobody is signed in and nothing is asked: a run that gets only what every run gets.
BARE_RUN = AgentRunContext(
    assistant_id="ultra-research-agent",
    org_id="org",
    user_id="",
    project_id="project",
    thread_id="thread",
    run_id="run",
)


def agent_arguments(
    settings: RuntimeSettings, context: AgentRunContext = BARE_RUN
) -> dict[str, Any]:
    """What ``build_research_agent`` hands to Deep Agents for a run, without building the graph."""
    arguments: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "ultra_deepagents.agent.build.create_deep_agent",
            lambda **kwargs: arguments.update(kwargs),
        )
        build_research_agent(settings, model=object(), backend=StateBackend(), context=context)
    return arguments


@dataclass(frozen=True)
class AgentCall:
    """What a run handed to the graph for one turn."""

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
            await callback.on_chat_model_start({}, [[]], run_id=run_id, metadata={})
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

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._events

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self._events.aclose()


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
        assert len(self.calls) <= len(self._turns), "the run asked for an unscripted turn"
        turn = self._turns[len(self.calls) - 1]
        return FakeStream(turn(call) if callable(turn) else _play(turn))

    async def aget_state(self, _config: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(next=self._pending)


class Published(list[Event]):
    """Takes the events that a run publishes."""

    async def __call__(self, event: Event) -> None:
        self.append(event)

    @property
    def kinds(self) -> list[str]:
        return [event["event_kind"] for event in self]

    def of(self, kind: str) -> list[Event]:
        return [event for event in self if event["event_kind"] == kind]


def run_of(
    agent: Any,
    publish: PublishEvent,
    *,
    context: AgentRunContext = BARE_RUN,
    reads_notes: bool = False,
    agent_configuration: dict[str, Any] | None = None,
    **values: Any,
) -> Run:
    """A run that is ready for its first turn, with these values in its settings."""
    settings = RuntimeSettings(**values)
    return Run(
        job=RunJobEnvelope(
            run_id=context.run_id,
            thread_id=context.thread_id,
            user_id=context.user_id,
            goal=context.goal,
        ),
        settings=settings,
        context=context,
        emit=RunEmitter(context, RunEventSequencer(context.run_id), publish),
        agent=agent,
        config={"callbacks": []},
        reads_notes=reads_notes,
        steering=None,
        stall_detector=ProgressStallDetector(settings.progress_stall_threshold),
        ledger=AttemptLedger(Path("/no such folder/attempt_ledger.jsonl")),
        image_digest="",
        agent_configuration=agent_configuration or {},
    )


def run_job_with(
    agent: Any,
    publish: PublishEvent,
    goal: str,
    *,
    job: dict[str, Any] | None = None,
    settings: RuntimeSettings | None = None,
    **given: Any,
) -> str:
    """Do a whole run and return its answer. ``agent`` can also be the function that builds it.

    ``job`` is what the job says beside its goal. ``given`` goes to ``run_job`` as it is.
    """
    fields = {
        "run_id": "run-1",
        "thread_id": "thread-1",
        "user_id": "researcher-1",
        "goal": goal,
        "messages": [{"role": "user", "content": goal}],
        **(job or {}),
    }
    work = run_job(
        RunJobEnvelope(**fields),
        settings or RuntimeSettings(),
        publish_event=publish,
        agent_factory=agent if callable(agent) else lambda *_args, **_kwargs: agent,
        **{"title_model_factory": lambda _settings: TitleModel(), **given},
    )
    # A run that never ends must fail its test.
    return asyncio.run(asyncio.wait_for(work, timeout=10))


class Checkpointer:
    """Plays the store of the checkpoints, and keeps what it was asked in ``calls``.

    ``found`` says whether an earlier attempt has left a checkpoint, or why nobody can tell. With
    ``saves=False`` no checkpoint reaches the database.
    """

    def __init__(self, *, found: bool | Exception = False, saves: bool = True) -> None:
        # Each request with the run that it was about.
        self.calls: list[tuple[str, Any]] = []
        self._found = found
        self._saves = saves

    async def hydrate(self, run_id: str) -> bool:
        self.calls.append(("hydrate", run_id))
        if isinstance(self._found, Exception):
            raise self._found
        return self._found

    async def flush(self, run_id: str) -> bool:
        self.calls.append(("flush", run_id))
        return self._saves

    def clear_thread(self, run_id: str) -> None:
        self.calls.append(("clear", run_id))

    async def adelete_thread(self, run_id: str) -> None:
        self.calls.append(("delete", run_id))

    async def gc(self, retention_seconds: int) -> int:
        self.calls.append(("gc", retention_seconds))
        return 1


async def _play(events: Iterable[Event]) -> AsyncIterator[Event]:
    for event in events:
        yield event


def _event(method: str, data: Any, namespace: Sequence[str]) -> Event:
    return {
        "type": "event",
        "method": method,
        "params": {"namespace": list(namespace), "data": data},
    }


def text_delta(text: str, *, namespace: Sequence[str] = (), **metadata: Any) -> Event:
    chunk = {
        "event": "content-block-delta",
        "index": 0,
        "delta": {"type": "text-delta", "text": text},
    }
    return _event("messages", (chunk, {"langgraph_node": "model", **metadata}), namespace)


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


def subagent_started(name: str, namespace: Sequence[str]) -> Event:
    """LangGraph announces a subagent before it does anything."""
    data = {"event": "started", "namespace": list(namespace), "graph_name": name}
    return _event("lifecycle", data, namespace[:-1])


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
    """The state after a step; a run takes its answer from the last one."""
    return _event("values", {"messages": list(messages)}, ())


def answer(text: str) -> Event:
    return graph_state(HumanMessage("(the request)"), AIMessage(text))


class TitleModel:
    """A chat model as the title uses it: gives its titles in order, and keeps what it was asked.

    When it has none, the run takes its keywords.
    """

    def __init__(self, *titles: str | Exception, usage: dict[str, int] | None = None) -> None:
        self.asked: list[str] = []
        self._titles = list(titles)
        self._usage = usage

    def bind(self, **_settings: Any) -> TitleModel:
        return self

    async def ainvoke(self, messages: list[dict[str, str]]) -> AIMessage:
        self.asked.append("\n".join(message["content"] for message in messages))
        if not self._titles:
            return AIMessage("")
        title = self._titles.pop(0)
        if isinstance(title, Exception):
            raise title
        return AIMessage(json.dumps({"title": title}), usage_metadata=self._usage)


class ScriptedModel(BaseChatModel):
    """Gives its answers in order, each as one streamed chunk, and keeps what it was asked."""

    answers: list[AIMessage]
    tools: list[Any] = []
    # Each call as (messages, tools).
    calls: list[tuple[list[BaseMessage], list[Any]]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        # Deep Agents chooses Ultra's harness profile by the provider.
        return {"ls_provider": "openai", "ls_model_name": "scripted", "ls_model_type": "chat"}

    def bind_tools(self, tools: Any, **_kwargs: Any) -> ScriptedModel:
        # The answers and the calls stay shared with the model that is bound.
        return self.model_copy(update={"tools": list(tools)})

    def _next_answer(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append((messages, self.tools))
        return self.answers.pop(0)

    def _generate(self, messages: Any, *_args: Any, **_kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_answer(messages))])

    def _stream(self, messages: Any, *_args: Any, **_kwargs: Any) -> Any:
        message = self._next_answer(messages)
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
