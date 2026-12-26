"""Which tools and helpers a run has, decided once. All that the model is told about them follows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.agent.routing import (
    has_user,
    has_vision_model,
    needs_bisque,
    needs_code,
    needs_git,
    needs_papers,
    needs_vision,
)
from ultra_deepagents.agent.subagents import (
    CODE_RUNNER,
    LITERATURE_REVIEWER,
    OCR_READER,
    QWEN_CODE_RUNNER,
    VISION_REASONER,
    SubagentSpec,
)
from ultra_deepagents.bisque.tools import build_bisque_tools
from ultra_deepagents.code_execution.git_staging import GitStagingConfig
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import build_context_tools, build_git_tools
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.resources.tools import build_resource_tools
from ultra_deepagents.settings import RuntimeSettings


def build_tools(context: AgentRunContext, settings: RuntimeSettings) -> dict[str, list[Any]]:
    """The tools that a run gets, by subject.

    Their order stays the same from run to run: a provider can only reuse the start of a request
    when it is the same as before, and the tools are a part of it.
    """
    upload_roots = settings.rarespot_upload_roots
    tools = {"context": build_context_tools(upload_roots=upload_roots)}
    if needs_papers(context):
        tools["papers"] = build_paper_tools(
            upload_roots=upload_roots, cache_root=Path(settings.memory_root) / "papers"
        )
    if needs_bisque(context):
        tools["bisque"] = build_bisque_tools(settings, context=context)
    if has_user(context):
        tools["past_research"] = build_episodic_tools(settings)
        tools["resources"] = build_resource_tools(settings, upload_roots=upload_roots)
    if needs_git(context, settings):
        tools["git"] = build_git_tools(git_staging_config(settings))
    return tools


def select_subagents(context: AgentRunContext, settings: RuntimeSettings) -> list[SubagentSpec]:
    """The helpers that a run gets."""
    vision_model = has_vision_model(settings)
    helpers: list[SubagentSpec] = []
    if needs_papers(context):
        helpers.append(LITERATURE_REVIEWER)
    if vision_model and needs_vision(context):
        helpers += [VISION_REASONER, OCR_READER]
    if needs_code(context):
        helpers.append(CODE_RUNNER)
        if vision_model:
            helpers.append(QWEN_CODE_RUNNER)
    return helpers


@dataclass(frozen=True, slots=True)
class RunSurface:
    """The names of the tools and helpers that a run has.

    They are read from what goes to the agent. Deep Agents adds the file and sandbox tools itself.
    """

    tools: frozenset[str]
    # Each helper with the names of its own tools.
    subagents: Mapping[str, frozenset[str]]
    # Whether the model of the run can look at an image itself.
    model_sees_images: bool = False

    @classmethod
    def of(
        cls,
        tools: Iterable[Any],
        subagents: Iterable[Mapping[str, Any]] = (),
        *,
        model_sees_images: bool = False,
    ) -> RunSurface:
        names = Counter(tool.name for tool in tools)
        if twice := sorted(name for name, count in names.items() if count > 1):
            raise ValueError(f"A run has more than one tool with the name: {', '.join(twice)}")
        return cls(
            tools=frozenset(names),
            subagents={
                item["name"]: frozenset(tool.name for tool in item["tools"]) for item in subagents
            },
            model_sees_images=model_sees_images,
        )


def git_staging_config(settings: RuntimeSettings) -> GitStagingConfig:
    return GitStagingConfig(
        enabled=settings.git_staging_enabled,
        allowed_hosts=tuple(settings.git_staging_allowed_hosts),
        max_bytes=settings.git_staging_max_bytes,
        timeout_seconds=settings.git_staging_timeout_seconds,
        depth=settings.git_staging_depth,
        max_concurrent_clones=settings.git_staging_max_concurrent_clones,
    )
