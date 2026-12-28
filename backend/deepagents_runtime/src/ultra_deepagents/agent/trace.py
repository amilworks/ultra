"""Tells the trace of a run what its agent was built with: names and numbers, never a text."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any

from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.trace_lens_inputs import build_agent_configuration


def trace_configuration(
    sink: Callable[[dict[str, Any]], None] | None,
    settings: RuntimeSettings,
    tools: Sequence[Any],
    *,
    subagents: Sequence[Mapping[str, Any]] = (),
    memory_paths: Sequence[str] = (),
    skills: Sequence[str] = (),
) -> None:
    if sink is None:
        return
    # A trace that fails must not cost the run. It is not logged either: the error may quote a tool.
    with suppress(Exception):
        sink(
            build_agent_configuration(
                model_id=settings.openai_model,
                provider_id=settings.model_provider_id,
                registered_tools=tools,
                subagents=subagents,
                declared_memory_count=sum(path.startswith("/memories/") for path in memory_paths),
                declared_policy_count=sum(path.startswith("/policies/") for path in memory_paths),
                declared_skill_count=len(skills),
            )
        )
