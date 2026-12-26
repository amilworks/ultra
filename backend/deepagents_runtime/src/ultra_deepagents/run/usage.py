"""How many tokens the model calls of a run took."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from ultra_deepagents.run.stream_events import is_context_summary, made_by_a_tool


@dataclass(frozen=True)
class TokenUsage:
    """What some model calls took together, and the first of their models that has a name."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model: str = ""

    @classmethod
    def read(cls, counts: Any, *, model: str = "") -> TokenUsage:
        """What a provider or an earlier attempt of the run reports. What is no count is 0."""
        if not isinstance(counts, dict):
            return cls(model=model)
        input_tokens = _count(counts.get("input_tokens"))
        output_tokens = _count(counts.get("output_tokens"))
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=_count(counts.get("total_tokens")) or input_tokens + output_tokens,
            model=model or str(counts.get("model") or "").strip(),
        )

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            model=self.model or other.model,
        )

    def __bool__(self) -> bool:
        return self.total_tokens > 0

    def payload(self) -> dict[str, Any]:
        """As an event carries it."""
        counts: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        return counts | {"model": self.model} if self.model else counts


def usage_event_id(run_id: str, event: dict[str, Any]) -> str:
    """Names a model call by the step of the graph that made it.

    The step is the same when a run is delivered again or goes on from its checkpoint, so the
    control plane and the browser count the call once. A step that has to shorten its context
    first makes two calls. A tool can make many, which have names of their own.
    """
    message, metadata = event["params"]["data"]
    step = metadata["langgraph_checkpoint_ns"]
    if is_context_summary(event):
        step = f"{step}:summary"
    elif made_by_a_tool(metadata):
        step = f"{step}:{metadata.get('run_id') or message.id}"
    return f"{run_id}:model:{_stable_id_component(step)}"


def _count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _stable_id_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]+", "-", value.strip()).strip("-")
    if cleaned and len(cleaned) <= 96:
        return cleaned
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()[:24]
