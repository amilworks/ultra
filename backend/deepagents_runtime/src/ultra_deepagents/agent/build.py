"""Puts the agent of one run together."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    SubAgent,
    create_deep_agent,
    register_harness_profile,
)
from langchain_core.language_models.chat_models import BaseChatModel

from ultra_deepagents.agent.backends import MEMORY_PATHS, RunFiles, open_run_files
from ultra_deepagents.agent.manifest import build_tool_capability_manifest_tool
from ultra_deepagents.agent.middleware import (
    UltraAttemptLedgerMiddleware,
    UltraRunContextPromptMiddleware,
)
from ultra_deepagents.agent.notes import build_notes_agent, needs_notes
from ultra_deepagents.agent.run_context import build_runtime_prompt_suffix, run_prompt_sections
from ultra_deepagents.agent.sections import RESEARCH_SECTIONS, compose
from ultra_deepagents.agent.subagents import VISION_REASONER, SubagentSpec, build_subagents
from ultra_deepagents.agent.surface import RunSurface, build_tools, select_subagents
from ultra_deepagents.agent.trace import trace_configuration
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.deepagents_compat import (
    DEEPAGENTS_WRITE_FILE_DESCRIPTION,
    build_deepagents_07_middleware,
)
from ultra_deepagents.map_task import build_map_task_tool
from ultra_deepagents.model import build_chat_model
from ultra_deepagents.multimodal import TextOnlyMultimodalMiddleware
from ultra_deepagents.progress_guard import attempt_ledger_path
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.steering import SteeringInboxMiddleware
from ultra_deepagents.subagent_resilience import SubagentFailureIsolationMiddleware
from ultra_deepagents.todo_reminders import UltraTodoReminderMiddleware
from ultra_deepagents.vision import build_vision_tools


@cache
def _register_harness_profile() -> None:
    """Turn off what Ultra does not want from Deep Agents: a helper for everything, and a tool that
    deletes files."""
    register_harness_profile(
        "openai",
        HarnessProfile(
            tool_description_overrides={"write_file": DEEPAGENTS_WRITE_FILE_DESCRIPTION},
            excluded_tools=frozenset({"delete"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )


def build_research_agent(
    settings: RuntimeSettings,
    *,
    context: AgentRunContext,
    model: BaseChatModel | None = None,
    backend: Any | None = None,
    workspace_dir: Path | None = None,
    artifact_dir: Path | None = None,
    checkpointer: Any | None = None,
    trace_surface_sink: Callable[[dict[str, Any]], None] | None = None,
    prompt_trace: PromptTrace | None = None,
    steering_inbox: Any | None = None,
) -> Any:
    """The agent for the request in ``context``.

    A run gives the folders of its files. A test can give a ``backend`` instead.
    """
    _register_harness_profile()
    model = model or build_chat_model(settings)
    if needs_notes(context):
        return build_notes_agent(
            settings,
            model=model,
            context=context,
            trace_surface_sink=trace_surface_sink,
            prompt_trace=prompt_trace,
        )

    files = open_run_files(
        settings, context, workspace_dir=workspace_dir, artifact_dir=artifact_dir, backend=backend
    )
    attempt_ledger = (
        UltraAttemptLedgerMiddleware(attempt_ledger_path(workspace_dir)) if workspace_dir else None
    )
    helpers = select_subagents(context, settings)
    tools, subagents = _build_tools_and_helpers(
        settings, context, helpers, files, model=model, attempt_ledger=attempt_ledger
    )
    surface = RunSurface.of(tools, subagents, model_sees_images=settings.model_supports_multimodal)
    instructions, section_names = compose(RESEARCH_SECTIONS, surface, settings)
    if prompt_trace is not None:
        prompt_trace.describe(
            instructions, [*section_names, *run_prompt_sections(context, surface)]
        )
    trace_configuration(
        trace_surface_sink,
        settings,
        tools,
        subagents=subagents,
        memory_paths=MEMORY_PATHS,
        skills=files.skills,
    )

    return create_deep_agent(
        name="ultra-research-agent",
        model=model,
        tools=tools,
        system_prompt=instructions,
        context_schema=AgentRunContext,
        subagents=subagents,
        skills=list(files.skills) or None,
        backend=files.backend,
        memory=MEMORY_PATHS,
        permissions=files.permissions,
        middleware=_build_middleware(
            settings,
            context,
            surface,
            helpers,
            files,
            steering_inbox=steering_inbox,
            attempt_ledger=attempt_ledger,
        ),
        checkpointer=checkpointer,
    )


def _build_tools_and_helpers(
    settings: RuntimeSettings,
    context: AgentRunContext,
    helpers: Sequence[SubagentSpec],
    files: RunFiles,
    *,
    model: BaseChatModel,
    attempt_ledger: UltraAttemptLedgerMiddleware | None,
) -> tuple[list[Any], list[SubAgent]]:
    """The tools of the coordinator, and the helpers with their own."""
    groups = build_tools(context, settings)
    vision_tools: list[Any] = []
    if VISION_REASONER in helpers:
        # The coordinator does not get these. It asks a helper to look at an image.
        vision_tools = build_vision_tools(
            settings,
            workspace_dir=files.workspace_dir,
            artifact_dir=files.artifact_dir,
            upload_roots=settings.rarespot_upload_roots,
            paper_context=context,
        )
    subagents = build_subagents(
        helpers,
        settings,
        tools={**groups, "vision": vision_tools},
        backend=files.backend,
        permissions=files.permissions,
        skills_sources=files.skills,
        attempt_ledger=attempt_ledger,
    )
    tools = [tool for group in groups.values() for tool in group]
    # These two know the helpers and the tools before them, so they come last.
    tools.append(build_map_task_tool(subagents, model=model, workspace_dir=files.workspace_dir))
    tools.append(build_tool_capability_manifest_tool(tools, subagents, settings))
    return tools, subagents


def _build_middleware(
    settings: RuntimeSettings,
    context: AgentRunContext,
    surface: RunSurface,
    helpers: Sequence[SubagentSpec],
    files: RunFiles,
    *,
    steering_inbox: Any | None,
    attempt_ledger: UltraAttemptLedgerMiddleware | None,
) -> list[Any]:
    """What runs around each step of the coordinator, outermost first."""
    middleware = [
        *build_deepagents_07_middleware(backend=files.backend, permissions=files.permissions),
        SubagentFailureIsolationMiddleware(
            timeout_seconds=settings.subagent_task_timeout_seconds,
            deadline_subagents=frozenset(helper.name for helper in helpers if helper.has_deadline),
        ),
        UltraRunContextPromptMiddleware(partial(build_runtime_prompt_suffix, context, surface)),
    ]
    if settings.todo_reminders_enabled:
        middleware.append(
            UltraTodoReminderMiddleware(
                stale_after_tool_results=settings.todo_stale_after_tool_results
            )
        )
    if steering_inbox is not None:
        # What the user writes during the run. It reaches the coordinator between two steps, and
        # never a helper in the middle of its work.
        middleware.append(
            SteeringInboxMiddleware(
                steering_inbox, context=context, upload_roots=settings.rarespot_upload_roots
            )
        )
    if not settings.model_supports_multimodal:
        middleware.append(TextOnlyMultimodalMiddleware())
    if attempt_ledger is not None:
        middleware.append(attempt_ledger)
    return middleware
