"""Which tools and helpers a run has."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ultra_deepagents.code_execution.git_staging import GitStagingConfig
from ultra_deepagents.config import RuntimeSettings


@dataclass(frozen=True, slots=True)
class RunSurface:
    """The names of the tools and helpers that a run has.

    They are read from what goes to the agent, and all that the model is told about tools and
    helpers follows from them. Deep Agents adds the file and sandbox tools itself.
    """

    tools: frozenset[str]
    # Each helper with the names of its own tools.
    subagents: Mapping[str, frozenset[str]]

    @classmethod
    def of(cls, tools: Iterable[Any], subagents: Iterable[Mapping[str, Any]] = ()) -> RunSurface:
        return cls(
            tools=_tool_names(tools),
            subagents={item["name"]: _tool_names(item["tools"]) for item in subagents},
        )


def _tool_names(tools: Iterable[Any]) -> frozenset[str]:
    return frozenset(name for tool in tools if (name := getattr(tool, "name", "")))


def git_staging_config(settings: RuntimeSettings) -> GitStagingConfig:
    return GitStagingConfig(
        enabled=settings.git_staging_enabled,
        allowed_hosts=tuple(settings.git_staging_allowed_hosts),
        max_bytes=settings.git_staging_max_bytes,
        timeout_seconds=settings.git_staging_timeout_seconds,
        depth=settings.git_staging_depth,
    )
