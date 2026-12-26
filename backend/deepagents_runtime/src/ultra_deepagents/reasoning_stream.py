"""Streams model thinking as coalesced trace events.

Reasoning deltas do not survive the LangGraph v3 stream protocol: the
chat-completions content-block translator maps only ``content`` text and tool
calls, so thinking chunks (held in ``additional_kwargs`` by
``UltraChatOpenAI``) produce no stream events at all and the UI is silent for
the entire reasoning phase. LangChain callbacks see every raw chunk before
that translation, independent of stream protocol, so the worker taps
``on_llm_new_token`` instead.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from ultra_deepagents.run.errors import ModelTurnError
from ultra_deepagents.run.events import RunEmitter, reasoning_delta
from ultra_deepagents.run.messages import text_of
from ultra_deepagents.run.stream_events import is_coordinator_call

# Coalesce per-token thinking into at most a few trace events per second so
# the UI shows live progress without per-token event-ingest pressure.
REASONING_FLUSH_MAX_CHARS = 160
REASONING_FLUSH_MAX_SECONDS = 0.4

# A continuously streaming provider is alive from the transport watchdog's
# perspective even when generation has collapsed into a punctuation/token
# loop. One live DeepSeek incident exceeded 350 dash-like characters per 10K
# characters (and eventually emitted U+FFFD); another repeated a four-token
# phrase for 820K characters. In 2K-character tails the latter repeated one
# trigram 109 times at 1.9% token diversity, while 13 neighboring runs peaked
# at 5 repeats and remained above 36% diversity. These deliberately
# conservative bounds require a sustained local-window pathology, not an
# isolated stylistic em dash or ordinary scientific terminology.
REASONING_QUALITY_WINDOW_CHARS = 4096
REASONING_QUALITY_MIN_CHARS = 2048
REASONING_QUALITY_MIN_DASHLIKE = 64
REASONING_QUALITY_MIN_DASHLIKE_RATIO = 0.025
REASONING_QUALITY_SEVERE_MIN_CHARS = 512
REASONING_QUALITY_SEVERE_MIN_DASHLIKE = 32
REASONING_QUALITY_SEVERE_MIN_DASHLIKE_RATIO = 0.06
REASONING_QUALITY_MIN_REPLACEMENT_CHARS = 4
REASONING_QUALITY_REPETITION_WINDOW_CHARS = 2048
REASONING_QUALITY_MIN_REPEATED_TRIGRAM = 48
REASONING_QUALITY_MAX_TOKEN_DIVERSITY = 0.08

_DASHLIKE_RE = re.compile(r"[\u2011\u2013\u2014]")
_WORD_RE = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ReasoningDegenerationVerdict:
    signal: str
    window_chars: int
    dashlike_count: int
    dashlike_ratio: float
    replacement_char_count: int
    max_repeated_trigram: int
    token_diversity: float


class ReasoningDegenerationError(ModelTurnError, RuntimeError):
    """A model turn is producing sustained malformed/repetitive output.

    No raw model text is carried in the exception or its durable diagnostic event.
    """

    scope = "reasoning_quality"

    def __init__(self, verdict: ReasoningDegenerationVerdict, *, observed_chars: int) -> None:
        super().__init__("Deep Agents model output entered a malformed repetitive generation loop.")
        self.verdict = verdict
        self.observed_chars = observed_chars
        self.details = {
            "quality_signal": verdict.signal,
            "quality_window_char_count": verdict.window_chars,
            "quality_dashlike_count": verdict.dashlike_count,
            "quality_dashlike_ratio": round(verdict.dashlike_ratio, 6),
            "quality_replacement_char_count": verdict.replacement_char_count,
            "quality_max_repeated_trigram": verdict.max_repeated_trigram,
            "quality_token_diversity": round(verdict.token_diversity, 6),
        }


def _degeneration_of(thought: str) -> ReasoningDegenerationVerdict | None:
    """What is wrong with the end of a thought, if something is."""
    window = _measured(thought[-REASONING_QUALITY_WINDOW_CHARS:])
    if (
        window.window_chars >= 256
        and window.replacement_char_count >= REASONING_QUALITY_MIN_REPLACEMENT_CHARS
    ):
        return replace(window, signal="replacement_characters")
    half = _measured(thought[-REASONING_QUALITY_REPETITION_WINDOW_CHARS:])
    if (
        half.window_chars >= REASONING_QUALITY_REPETITION_WINDOW_CHARS
        and half.max_repeated_trigram >= REASONING_QUALITY_MIN_REPEATED_TRIGRAM
        and half.token_diversity <= REASONING_QUALITY_MAX_TOKEN_DIVERSITY
    ):
        return replace(half, signal="lexical_repetition")
    end = _measured(thought[-REASONING_QUALITY_SEVERE_MIN_CHARS:])
    if (
        end.window_chars >= REASONING_QUALITY_SEVERE_MIN_CHARS
        and end.dashlike_count >= REASONING_QUALITY_SEVERE_MIN_DASHLIKE
        and end.dashlike_ratio >= REASONING_QUALITY_SEVERE_MIN_DASHLIKE_RATIO
    ):
        return replace(end, signal="dashlike_density")
    if (
        window.window_chars >= REASONING_QUALITY_MIN_CHARS
        and window.dashlike_count >= REASONING_QUALITY_MIN_DASHLIKE
        and window.dashlike_ratio >= REASONING_QUALITY_MIN_DASHLIKE_RATIO
    ):
        return replace(window, signal="dashlike_density")
    return None


def _measured(text: str) -> ReasoningDegenerationVerdict:
    dashlike_count = len(_DASHLIKE_RE.findall(text))
    words = [word.lower() for word in _WORD_RE.findall(text)]
    trigrams = Counter(zip(words, words[1:], words[2:], strict=False))
    return ReasoningDegenerationVerdict(
        signal="",
        window_chars=len(text),
        dashlike_count=dashlike_count,
        dashlike_ratio=dashlike_count / len(text) if text else 0.0,
        replacement_char_count=text.count("\ufffd"),
        max_repeated_trigram=max(trigrams.values(), default=0),
        token_diversity=len(set(words)) / len(words) if words else 1.0,
    )


class ReasoningQualityGuard(AsyncCallbackHandler):
    """Fail a coordinator model call closed on sustained malformed generation."""

    raise_error = True

    def __init__(self) -> None:
        super().__init__()
        # The end of each thought that is still going on, and how long it is in all.
        self._windows: dict[UUID, str] = {}
        self._observed_chars: dict[UUID, int] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if is_coordinator_call(metadata):
            self._windows[run_id] = ""
            self._observed_chars[run_id] = 0

    async def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: Any = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        text = _thought_in(chunk) or text_of(token)
        if run_id not in self._windows or not text:
            return
        self._observed_chars[run_id] += len(text)
        self._windows[run_id] = (self._windows[run_id] + text)[-REASONING_QUALITY_WINDOW_CHARS:]
        verdict = _degeneration_of(self._windows[run_id])
        if verdict is not None:
            raise ReasoningDegenerationError(verdict, observed_chars=self._observed_chars[run_id])

    async def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._forget(run_id)

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._forget(run_id)

    def _forget(self, run_id: UUID) -> None:
        self._windows.pop(run_id, None)
        self._observed_chars.pop(run_id, None)


@dataclass
class _ReasoningRoundBuffer:
    parts: list[str] = field(default_factory=list)
    chars: int = 0
    deadline: float = 0.0
    round_open: bool = False


def _thought_in(chunk: Any) -> str:
    message = getattr(chunk, "message", None)
    return str(getattr(message, "additional_kwargs", {}).get("reasoning_content") or "")


class ReasoningEventStreamer(AsyncCallbackHandler):
    """Publishes coordinator thinking as ``trace.reasoning.delta`` events.

    Buffered text flushes with ``status="running"`` while the model thinks; a
    closing flush with ``status="completed"`` fires when visible content
    starts, the model call ends, or the attempt finishes, so the UI step can
    leave its spinner state. Publishing is best-effort: trace events must
    never fail or stall a run.
    """

    def __init__(self, emit: RunEmitter, *, redacted: bool = False) -> None:
        super().__init__()
        self._emit = emit
        self._redacted = redacted
        # Callback handlers are shared by every coordinator model call in an
        # attempt.  Keep buffers per callback run id so overlapping callbacks
        # can never splice two model streams into one displayed thought.
        self._buffers: dict[UUID, _ReasoningRoundBuffer] = {}
        # What this turn has thought so far, and when the last piece came.
        self.observed_chars = 0
        self.last_thought_at = -math.inf

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if is_coordinator_call(metadata):
            self._buffers[run_id] = _ReasoningRoundBuffer()

    async def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: Any = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        state = self._buffers.get(run_id)
        if state is None:
            return
        reasoning = _thought_in(chunk)
        if reasoning:
            now = asyncio.get_running_loop().time()
            self.last_thought_at = now
            if state.chars == 0:
                state.deadline = now + REASONING_FLUSH_MAX_SECONDS
            if not self._redacted:
                state.parts.append(reasoning)
            state.chars += len(reasoning)
            self.observed_chars += len(reasoning)
            state.round_open = True
            if state.chars >= REASONING_FLUSH_MAX_CHARS or now >= state.deadline:
                await self._flush(run_id)
            return
        if token and state.round_open:
            # First visible answer token of this round: close the thinking
            # step before the corresponding message delta reaches the stream.
            await self._flush(run_id, status="completed")

    async def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        await self._flush(run_id, status="completed")
        self._buffers.pop(run_id, None)

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        await self._flush(run_id, status="completed")
        self._buffers.pop(run_id, None)

    async def aclose(self) -> None:
        """Final closing flush after the agent stream ends."""
        for run_id in sorted(self._buffers, key=str):
            await self._flush(run_id, status="completed")
        self._buffers.clear()

    async def _flush(self, run_id: UUID, status: str = "running") -> None:
        state = self._buffers.get(run_id)
        if state is None:
            return
        closing = status != "running" and state.round_open
        if not state.parts and not (self._redacted and state.chars) and not closing:
            return
        text = "" if self._redacted else "".join(state.parts)
        reasoning_chars = state.chars
        state.parts = []
        state.chars = 0
        state.round_open = status == "running"
        await self._emit.offer(
            reasoning_delta(
                text,
                status=status,
                redacted=self._redacted,
                reasoning_chars=reasoning_chars,
            )
        )
