"""Puts the agent of one run together."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import StateBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from ultra_deepagents.agent.backends import (
    MEMORY_PATHS,
    SKILLS_SOURCES,
    build_agent_backend,
    resolve_memory_permissions,
    resolve_skills_root,
)
from ultra_deepagents.agent.manifest import (
    build_tool_capability_manifest_tool,
    sandbox_compute_resources,
)
from ultra_deepagents.agent.middleware import (
    UltraAttemptLedgerMiddleware,
    UltraRunContextPromptMiddleware,
)
from ultra_deepagents.agent.notes import build_notes_agent, goal_requests_notes_access
from ultra_deepagents.agent.routing import (
    has_user,
    needs_bisque,
    needs_git,
    needs_papers,
    select_subagents,
)
from ultra_deepagents.agent.run_context import run_prompt_sections
from ultra_deepagents.agent.sections import join_sections, system_prompt_sections
from ultra_deepagents.agent.subagents import VISION_REASONER, build_subagents
from ultra_deepagents.agent.surface import RunSurface, git_staging_config
from ultra_deepagents.bisque.tools import build_bisque_tools
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import build_context_tools, build_git_tools
from ultra_deepagents.deepagents_compat import (
    DEEPAGENTS_WRITE_FILE_DESCRIPTION,
    build_deepagents_07_middleware,
)
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.harness_plugins import HarnessPlugin, HarnessPluginRegistry
from ultra_deepagents.map_task import GENERAL_PURPOSE_SUBAGENT, build_map_task_tool
from ultra_deepagents.model import build_chat_model
from ultra_deepagents.multimodal import TextOnlyMultimodalMiddleware
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.progress_guard import attempt_ledger_path
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.resources.tools import build_resource_tools
from ultra_deepagents.steering import SteeringInboxMiddleware
from ultra_deepagents.subagent_resilience import SubagentFailureIsolationMiddleware
from ultra_deepagents.todo_reminders import UltraTodoReminderMiddleware
from ultra_deepagents.trace_lens_inputs import build_agent_configuration
from ultra_deepagents.vision import build_vision_tools

_ULTRA_HARNESS_PROFILE_REGISTERED = False


def ensure_ultra_harness_profile() -> None:
    """Keep long code/tool work in the coordinator unless we opt into a narrow subagent."""
    global _ULTRA_HARNESS_PROFILE_REGISTERED
    if _ULTRA_HARNESS_PROFILE_REGISTERED:
        return
    register_harness_profile(
        "openai",
        HarnessProfile(
            tool_description_overrides={
                "write_file": DEEPAGENTS_WRITE_FILE_DESCRIPTION,
            },
            excluded_tools=frozenset({"delete"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    _ULTRA_HARNESS_PROFILE_REGISTERED = True


def build_research_agent(
    settings: RuntimeSettings,
    *,
    model: BaseChatModel | None = None,
    backend: Any | None = None,
    workspace_dir: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    tools: Sequence[BaseTool | Any] | None = None,
    context: AgentRunContext | None = None,
    checkpointer: Any | None = None,
    trace_surface_sink: Callable[[dict[str, Any]], None] | None = None,
    prompt_trace: PromptTrace | None = None,
    steering_inbox: Any | None = None,
) -> Any:
    ensure_ultra_harness_profile()
    resolved_model = model or build_chat_model(settings)
    if context is not None and (
        note_access_from_selection_context(context.selection_context).enabled
        or goal_requests_notes_access(context.goal)
    ):
        return build_notes_agent(
            settings,
            model=resolved_model,
            context=context,
            trace_surface_sink=trace_surface_sink,
            prompt_trace=prompt_trace,
        )
    resolved_backend = backend
    skills_sources: list[str] | None = None
    if resolved_backend is None and workspace_dir is not None:
        resolved_backend = build_agent_backend(
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            user_id=context.user_id if context is not None else None,
            thread_id=context.thread_id if context is not None else None,
            org_id=context.org_id if context is not None else None,
            run_id=context.run_id if context is not None else None,
        )
        # Skills ride the /skills/ route of the backend we just built; a
        # caller-supplied backend has no such route, so sources stay unset.
        if resolve_skills_root(settings) is not None:
            skills_sources = list(SKILLS_SOURCES)
    if resolved_backend is None:
        resolved_backend = StateBackend()
    resolved_permissions = resolve_memory_permissions(settings)

    context_tools = build_context_tools(upload_roots=settings.rarespot_upload_roots)
    paper_tools = (
        build_paper_tools(
            upload_roots=settings.rarespot_upload_roots,
            cache_root=Path(settings.memory_root) / "papers",
        )
        if needs_papers(context)
        else []
    )
    bisque_tools = build_bisque_tools(settings, context=context) if needs_bisque(context) else []
    episodic_tools = build_episodic_tools(settings) if has_user(context) else []
    resource_tools = (
        build_resource_tools(settings, upload_roots=settings.rarespot_upload_roots)
        if has_user(context)
        else []
    )
    git_tools = (
        build_git_tools(git_staging_config(settings)) if needs_git(context, settings) else []
    )
    plugin_registry = HarnessPluginRegistry(
        (
            HarnessPlugin(name="caller", order=0, tools=tuple(tools or ())),
            HarnessPlugin(name="context", order=10, tools=tuple(context_tools)),
            HarnessPlugin(name="papers", order=20, tools=tuple(paper_tools)),
            HarnessPlugin(name="bisque", order=30, tools=tuple(bisque_tools)),
            HarnessPlugin(name="episodic", order=40, tools=tuple(episodic_tools)),
            HarnessPlugin(name="resources", order=50, tools=tuple(resource_tools)),
            HarnessPlugin(name="git", order=60, tools=tuple(git_tools)),
        )
    )

    subagent_specs = select_subagents(context, settings)
    vision_tools = (
        build_vision_tools(
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            upload_roots=settings.rarespot_upload_roots,
            paper_context=context,
        )
        if VISION_REASONER in subagent_specs
        else []
    )
    # Durable attempt-ledger digest -> system prompt, on the coordinator AND every
    # coding delegate (in the 6.7M-token livelock, code-runner owned 69% of the
    # spend — the amnesia has to be fixed where the loop actually runs). One shared
    # instance: the ledger is per-run state and the read path is mtime-cached.
    ledger_middleware = (
        UltraAttemptLedgerMiddleware(attempt_ledger_path(Path(workspace_dir)))
        if workspace_dir is not None
        else None
    )
    subagents = build_subagents(
        subagent_specs,
        settings,
        tools={"papers": paper_tools, "vision": vision_tools, "context": context_tools},
        backend=resolved_backend,
        permissions=resolved_permissions,
        skills_sources=skills_sources or (),
        attempt_ledger=ledger_middleware,
    )
    plugin_registry.register(
        HarnessPlugin(
            name="map-task",
            order=70,
            tools=(
                build_map_task_tool(subagents, model=resolved_model, workspace_dir=workspace_dir),
            ),
        )
    )
    plugin_registry.register(
        HarnessPlugin(
            name="capability-manifest",
            order=90,
            tools=(
                build_tool_capability_manifest_tool(
                    plugin_registry.freeze(),
                    available_subagents=subagents,
                    map_task_targets=[
                        *(subagent["name"] for subagent in subagents),
                        GENERAL_PURPOSE_SUBAGENT,
                    ],
                    compute_resources=sandbox_compute_resources(settings),
                ),
            ),
        )
    )
    resolved_tools = list(plugin_registry.freeze())
    surface = RunSurface.of(resolved_tools, subagents)

    middleware: list[Any] = build_deepagents_07_middleware(
        backend=resolved_backend,
        permissions=resolved_permissions,
    )
    # OUTERMOST tool-call wrapper: contain a failing/slow `task` subagent to a degraded
    # ToolMessage so one bad subagent in a parallel fan-out cannot cancel its siblings and abort
    # the whole run (langgraph's gather has no return_exceptions; the default handler re-raises).
    middleware.append(
        SubagentFailureIsolationMiddleware(
            timeout_seconds=settings.subagent_task_timeout_seconds,
            deadline_subagents=frozenset(spec.name for spec in subagent_specs if spec.has_deadline),
        )
    )
    middleware.append(UltraRunContextPromptMiddleware(surface))
    if settings.todo_reminders_enabled:
        # State-echo + staleness nudge for write_todos (todo_reminders.py).
        # Coordinator only: subagent graphs own separate todos state, and the
        # live gap this closes (plan-once-then-forget) was measured on the
        # coordinator loop.
        middleware.append(
            UltraTodoReminderMiddleware(
                stale_after_tool_results=settings.todo_stale_after_tool_results
            )
        )
    if steering_inbox is not None:
        # Mid-run steering (Phase 1): a checkpointed before_model node that
        # folds user steers into COORDINATOR state between steps. Deliberately
        # absent from every subagent middleware stack — a steer lands between
        # coordinator steps, never inside a delegation. Context + upload roots
        # let the middleware stage steer-attached uploads at injection time.
        middleware.append(
            SteeringInboxMiddleware(
                steering_inbox,
                context=context,
                upload_roots=settings.rarespot_upload_roots,
            )
        )
    if not settings.model_supports_multimodal:
        middleware.append(TextOnlyMultimodalMiddleware())
    if ledger_middleware is not None:
        middleware.append(ledger_middleware)

    if trace_surface_sink is not None:
        # Local diagnostics must not affect agent construction. Do not log
        # values from this path: custom tool objects may expose content in
        # attribute access or exception representations.
        with suppress(Exception):
            trace_surface_sink(
                build_agent_configuration(
                    model_id=settings.openai_model,
                    provider_id=settings.model_provider_id,
                    registered_tools=resolved_tools,
                    subagents=subagents,
                    declared_memory_count=sum(
                        path.startswith("/memories/") for path in MEMORY_PATHS
                    ),
                    declared_policy_count=sum(
                        path.startswith("/policies/") for path in MEMORY_PATHS
                    ),
                    declared_skill_count=len(skills_sources or ()),
                )
            )

    sections = system_prompt_sections(settings, surface)
    instructions = join_sections(sections)
    if prompt_trace is not None:
        run_sections = run_prompt_sections(context, surface) if context is not None else {}
        prompt_trace.describe(instructions, [*sections, *run_sections])

    return create_deep_agent(
        name="ultra-research-agent",
        model=resolved_model,
        tools=resolved_tools,
        system_prompt=instructions,
        context_schema=AgentRunContext,
        subagents=subagents,
        skills=skills_sources,
        backend=resolved_backend,
        memory=MEMORY_PATHS,
        permissions=resolved_permissions,
        middleware=middleware,
        checkpointer=checkpointer,
    )
