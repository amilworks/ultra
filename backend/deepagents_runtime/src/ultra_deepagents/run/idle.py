"""Notices when the agent's stream, or the model behind it, goes silent."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from ultra_deepagents.reasoning_stream import ReasoningEventStreamer
from ultra_deepagents.run.errors import AgentStreamIdleTimeoutError

_NEVER = -math.inf


class IdleWatch:
    """Reads the events of a stream, but does not wait for ever.

    ``stream_limit`` ends a turn in which nothing at all happens. A tool may be silent for as
    long as that. ``output_limit`` is much shorter: it holds while the model owes its next
    output, from its first sign of life on, but not while a tool runs. It finds a provider that
    keeps its connection open and sends nothing more.

    Thoughts of the model are signs of life too. They are no events of the stream, so the watch
    asks ``reasoning`` when the last one came. A limit of 0 is none.
    """

    def __init__(
        self, reasoning: ReasoningEventStreamer, *, stream_limit: float, output_limit: float
    ) -> None:
        self._reasoning = reasoning
        self._stream_limit = stream_limit
        self._output_limit = output_limit
        self._event_at = _NEVER
        self._output_due_since = _NEVER
        self.tools_running = 0

    async def events_of(
        self, stream: AsyncIterable[dict[str, Any]]
    ) -> AsyncIterator[dict[str, Any]]:
        events = aiter(stream)
        self._event_at = _now()
        while True:
            pending = asyncio.ensure_future(anext(events))
            try:
                await self._wait_for(pending)
                event = pending.result()
            except StopAsyncIteration:
                return
            self._event_at = _now()
            yield event

    def expect_output(self) -> None:
        """The model owes its next output, counted from the event that has just come."""
        self._output_due_since = self._event_at

    def tool_started(self) -> None:
        self.tools_running += 1

    def tool_ended(self) -> None:
        self.tools_running = max(0, self.tools_running - 1)
        self.expect_output()

    async def _wait_for(self, pending: asyncio.Future[dict[str, Any]]) -> None:
        try:
            while not pending.done():
                await asyncio.wait({pending}, timeout=self._seconds_left())
                if not pending.done():
                    self._check()
        finally:
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                    await pending

    def _seconds_left(self) -> float | None:
        deadline = min(self._stream_deadline(), self._output_deadline())
        if self._output_limit > 0:
            # A thought can start the short limit during the wait. Looking once in every such
            # period finds its end in time.
            deadline = min(deadline, _now() + self._output_limit)
        return None if deadline == math.inf else max(0.0, deadline - _now())

    def _check(self) -> None:
        if _now() >= self._output_deadline():
            raise AgentStreamIdleTimeoutError(self._output_limit, scope="model_output")
        if _now() >= self._stream_deadline():
            raise AgentStreamIdleTimeoutError(self._stream_limit)

    def _stream_deadline(self) -> float:
        if self._stream_limit <= 0:
            return math.inf
        return max(self._event_at, self._reasoning.last_thought_at) + self._stream_limit

    def _output_deadline(self) -> float:
        last_sign = max(self._output_due_since, self._reasoning.last_thought_at)
        if self._output_limit <= 0 or self.tools_running or last_sign == _NEVER:
            return math.inf
        return last_sign + self._output_limit


def _now() -> float:
    return asyncio.get_running_loop().time()
