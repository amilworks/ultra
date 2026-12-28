"""One turn: the agent works until it has nothing more to do, or until something stops it."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError

from ultra_deepagents.code_execution.cleanup import kill_sandbox_containers_for_run
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
    ReasoningEventStreamer,
    ReasoningQualityGuard,
)
from ultra_deepagents.run import events
from ultra_deepagents.run.command_progress import CommandProgress
from ultra_deepagents.run.errors import (
    AgentProgressStalledError,
    ModelProtocolLeakError,
    ModelStreamDisconnectedError,
    TurnError,
)
from ultra_deepagents.run.idle import IdleWatch
from ultra_deepagents.run.input_trace import InputTrace
from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard
from ultra_deepagents.run.setup import Run
from ultra_deepagents.run.stream_events import (
    BOOKKEEPING_TOOLS,
    closing_text_of,
    finish_reason_of,
    finish_reason_of_state,
    finished_model_call,
    is_internal,
    namespace_of,
    new_text,
    note_subagent_name,
)
from ultra_deepagents.run.tool_events import subagent_text_event, tool_event_of, with_subagent
from ultra_deepagents.run.usage import TokenUsage, usage_event_id


@dataclass(frozen=True)
class TurnResult:
    """What one turn of the agent left behind."""

    # The closing text in the last state of the graph.
    final_text: str = ""
    # All that the coordinator wrote, also between its tool calls, and what came after the last.
    streamed_text: str = ""
    text_after_tools: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    # The agent called for subagents, and none of them did its work.
    delegation_failed: bool = False
    # Why the turn ended early.
    error: TurnError | None = None
    reasoning_chars: int = 0
    tool_was_running: bool = False

    @property
    def has_answer(self) -> bool:
        """The turn ended with text for the user, not only with remarks between tool calls."""
        return bool(self.final_text.strip() or self.text_after_tools.strip())

    @property
    def written_text(self) -> str:
        """All that the model wrote for the user in this turn."""
        texts = (self.final_text, self.text_after_tools, self.streamed_text)
        return "\n".join(text for text in texts if text)


async def take_turn(run: Run, messages: list[dict[str, Any]] | None) -> TurnResult:
    """Let the agent answer the messages; without any, it goes on from its checkpoint.

    What it does goes out as events. An error that another turn can make good is part of the
    result, every other one is raised.
    """
    turn = _Turn(run)
    with turn.command_progress:
        try:
            error = await turn.play(messages)
        finally:
            # The pending reasoning text goes out before any later event of the run.
            await turn.reasoning.aclose()
            turn.input_trace.close()
    result = turn.result(error)
    if error is None and not result.written_text.strip():
        await run.emit.send(events.model_terminal(turn.why_no_text()))
    return result


class _Turn:
    """Takes the events of the agent's stream, with one method for each kind."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.usage = TokenUsage()
        self.delegations: Counter[str] = Counter()
        self.written: list[str] = []
        self.written_after_tools: list[str] = []
        self.used_tools = False
        self.state: dict[str, Any] | None = None
        self.finish_reason = ""
        self.tool_names: dict[str, str] = {}
        self.subagent_names: dict[str, str] = {}
        self.protocol_guard = ProtocolLeakGuard()
        self.command_progress = CommandProgress(run.emit, redacted=run.reads_notes)
        self.reasoning = ReasoningEventStreamer(run.emit, redacted=run.reads_notes)
        self.watch = IdleWatch(
            self.reasoning,
            stream_limit=run.settings.model_stream_idle_timeout_seconds,
            output_limit=run.settings.model_output_idle_timeout_seconds,
        )
        self.input_trace = InputTrace(
            run.agent_configuration,
            enabled=run.settings.trace_lens_inputs_enabled and not run.reads_notes,
        )

    async def play(self, messages: list[dict[str, Any]] | None) -> TurnError | None:
        """Take the events up to the end of the stream, or to the error that ends the turn."""
        try:
            await self._take_events(messages)
            return None
        except APIConnectionError as exc:
            # A dropped connection takes the recovery of one that went silent.
            error: TurnError = ModelStreamDisconnectedError()
            error.__cause__ = exc
        except TurnError as exc:
            error = exc
        if self.watch.tools_running:
            # A sandbox command blocks a thread, which the end of the graph does not stop.
            await asyncio.to_thread(kill_sandbox_containers_for_run, self.run.context.run_id)
        return error

    async def _take_events(self, messages: list[dict[str, Any]] | None) -> None:
        # Thinking deltas never reach the graph event stream (the content-block translation
        # drops them), so a callback taps the raw model chunks. The guard comes before it: the
        # chunk that crosses its threshold is never published as trustworthy reasoning.
        callbacks = [ReasoningQualityGuard(), self.reasoning, *self.input_trace.callbacks]
        config = {**self.run.config, "callbacks": [*self.run.config["callbacks"], *callbacks]}
        stream = await self.run.agent.astream_events(
            None if messages is None else {"messages": messages},
            config=config,
            context=self.run.context,
            version="v3",
        )
        async with stream:  # leaving it stops the graph with its subagents and tools
            async for event in self.watch.events_of(stream):
                match event["method"]:
                    case "lifecycle":
                        note_subagent_name(event["params"]["data"], self.subagent_names)
                    case "messages":
                        await self._take_message(event)
                    case "tools":
                        await self._take_tool(event)
                    case "values":
                        self._take_state(event)
        await self._write(self.protocol_guard.finish())
        self.protocol_guard.validate(closing_text_of(self.state))

    async def _take_message(self, event: dict[str, Any]) -> None:
        finished = finished_model_call(event)
        if finished is not None:
            await self._take_finished_call(event, *finished)
            return
        subagent_event = subagent_text_event(
            event, self.subagent_names, redacted=self.run.reads_notes
        )
        if subagent_event is not None:
            self.watch.expect_output()
            await self.run.emit.send(subagent_event)
        elif not namespace_of(event) and (text := new_text(event)):
            self.watch.expect_output()
            if not is_internal(event):
                await self._write(self.protocol_guard.feed(text))

    async def _write(self, text: str) -> None:
        if not text or not (self.written or text.strip()):  # an answer starts with a word
            return
        self.written.append(text)
        self.written_after_tools.append(text)
        await self.run.emit.send(events.message_delta(text))

    async def _take_finished_call(
        self, event: dict[str, Any], finish: dict[str, Any], metadata: dict[str, Any]
    ) -> None:
        """Every model call, also one of a subagent or a tool, reports what it took."""
        self.finish_reason = finish_reason_of(finish.get("metadata") or {}) or self.finish_reason
        settings = self.run.settings
        model = str(metadata.get("ls_model_name") or "")
        usage = TokenUsage.read(finish.get("usage"), model=model)
        if not usage:
            return
        provider = str(metadata.get("ls_provider") or "")
        if settings.model_provider_id and model in ("", settings.openai_model):
            # LangChain's ls_provider identifies its generic transport (or is absent for
            # v3/vLLM). The worker-owned provider identity is the release evidence for the
            # instantiated primary endpoint.
            provider = settings.model_provider_id
        call_id = usage_event_id(self.run.context.run_id, event)
        usage_event = with_subagent(
            events.token_usage(usage, usage_event_id=call_id, provider=provider),
            event,
            self.subagent_names,
            node_name="model",
        )
        self.input_trace.describe(usage_event, metadata, call_id)
        await self.run.emit.send(usage_event)
        self.usage += usage
        if not namespace_of(event):
            self.watch.expect_output()

    async def _take_tool(self, event: dict[str, Any]) -> None:
        tool_event = tool_event_of(
            event,
            self.tool_names,
            image_digest=self.run.image_digest,
            redacted=self.run.reads_notes,
        )
        if tool_event is None:
            return
        tool_event = with_subagent(
            tool_event, event, self.subagent_names, node_name=tool_event["node_name"]
        )
        call = tool_event["payload"]
        if call["status"] == "started":
            self.watch.tool_started()
        else:
            self.watch.tool_ended()
        if call["tool_name"] == "task":
            self.delegations["failed" if call.get("delegation_failure") else call["status"]] += 1
        await self.run.emit.send(tool_event)
        self.command_progress.bind_tool_event(tool_event)
        self.used_tools = True
        # A bookkeeping call (marking todos done after writing the report) must not wipe
        # answer text the model already streamed.
        if call["tool_name"] not in BOOKKEEPING_TOOLS:
            self.written_after_tools = []
        self._look_for_circles(tool_event)

    def _look_for_circles(self, tool_event: dict[str, Any]) -> None:
        seen = self.run.stall_detector.observe(tool_event)
        if seen is None:
            return
        if seen.stagnant_repeat or seen.error_preview:
            self.run.ledger.record(
                scope=seen.scope,
                command_preview=seen.command_preview,
                kind="stagnant_repeat" if seen.stagnant_repeat else "error",
                detail=seen.error_preview,
            )
        if seen.verdict is not None:
            raise AgentProgressStalledError(seen.verdict)

    def _take_state(self, event: dict[str, Any]) -> None:
        if namespace_of(event):
            return
        self.state = event["params"]["data"]
        self.finish_reason = finish_reason_of_state(self.state) or self.finish_reason
        self.watch.expect_output()

    def result(self, error: TurnError | None) -> TurnResult:
        # Leaked protocol text can be the closing text of the state: leave it out.
        leaked = isinstance(error, ModelProtocolLeakError)
        reasoning_chars = self.reasoning.observed_chars
        if isinstance(error, ReasoningDegenerationError):
            # The guard stops a thought before its last piece is counted here.
            reasoning_chars = max(reasoning_chars, error.observed_chars)
        return TurnResult(
            final_text="" if leaked else closing_text_of(self.state),
            streamed_text="".join(self.written),
            text_after_tools="".join(self.written_after_tools),
            usage=self.usage,
            delegation_failed=bool(
                self.delegations["failed"] and not self.delegations["completed"]
            ),
            error=error,
            reasoning_chars=reasoning_chars,
            tool_was_running=self.watch.tools_running > 0,
        )

    def why_no_text(self) -> dict[str, Any]:
        """What the trace says about a turn that ended without a word."""
        chars = self.reasoning.observed_chars
        kind = "tool_only" if self.used_tools else "reasoning_only" if chars else "empty"
        why: dict[str, Any] = {
            "output_classification": kind,
            "reasoning_observed": chars > 0,
            "reasoning_char_count": chars,
            "visible_response_observed": False,
            "tool_event_observed": self.used_tools,
        }
        return why | {"finish_reason": self.finish_reason} if self.finish_reason else why
