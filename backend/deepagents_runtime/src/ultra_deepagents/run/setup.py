"""What a run works with, and how it gets it."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.agent.backends import resolve_user_memory_root
from ultra_deepagents.checkpointing import (
    CheckpointRunState,
    DurableCheckpointer,
    checkpoint_run_state,
    run_graph_config,
)
from ultra_deepagents.code_execution.cleanup import cleanup_expired_code_workspaces
from ultra_deepagents.code_execution.docker import resolve_docker_image_id
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.progress_guard import (
    AttemptLedger,
    ProgressStallDetector,
    attempt_ledger_path,
)
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.events import RunEmitter
from ultra_deepagents.run.papers import load_arxiv_papers, load_uploads
from ultra_deepagents.run.request import reads_notes
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.steering import SteeringInbox, build_steering_inbox

logger = logging.getLogger(__name__)

_PROFILE_HEADER = (
    "# User profile\n\n"
    "This researcher described themselves in their Ultra settings. Use it to "
    "personalize tone, depth, terminology, and examples. Do not repeat it back "
    "verbatim unless asked."
)
_PROFILE_FIELDS = {
    "display_name": "Name",
    "title": "Title / role",
    "institution": "Institution",
    "research_interests": "Research interests",
    "bio": "About",
}


@dataclass(frozen=True)
class Run:
    """What stays the same from the first turn of a run to its answer."""

    job: RunJobEnvelope
    settings: RuntimeSettings
    context: AgentRunContext
    emit: RunEmitter
    agent: Any
    # The configuration of the agent's graph.
    config: dict[str, Any]
    # The run reads Notes: no text of a tool, a subagent or a thought leaves it.
    reads_notes: bool
    steering: SteeringInbox | None
    # Both look at the whole run, so that a model that goes on in circles in the next turn is found.
    stall_detector: ProgressStallDetector
    ledger: AttemptLedger
    # The image in which the sandbox runs commands.
    image_digest: str
    # What the agent was built with, for the trace; empty when it does not ask for that.
    agent_configuration: dict[str, Any]

    @property
    def workspace_dir(self) -> Path:
        return Path(self.context.workspace_root)

    @property
    def artifact_dir(self) -> Path:
        return Path(self.context.artifact_root)


async def make_folders(job: RunJobEnvelope, settings: RuntimeSettings) -> tuple[Path, Path]:
    """The workspace of the run and the folder for its outputs. Those of expired runs go away."""
    workspaces = Path(settings.workspace_root).expanduser()
    artifacts = Path(settings.artifact_root).expanduser()
    try:
        await asyncio.to_thread(
            cleanup_expired_code_workspaces,
            root_dir=workspaces,
            other_roots=(artifacts, _paper_cache(settings)),
            retention_seconds=settings.workspace_retention_seconds,
        )
    except Exception:
        logger.warning(
            "Expired workspaces could not be removed.",
            extra={"run_id": job.run_id},
            exc_info=True,
        )
    folders = workspaces / job.run_id, artifacts / job.run_id
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def write_profile(
    settings: RuntimeSettings, context: AgentRunContext, profile: dict[str, Any] | None
) -> None:
    """Put what the users say about themselves in their settings into the memory of the agent.

    ``preferences.md`` beside it is the agent's own, and has what it learned about them.
    """
    said = {title: str((profile or {}).get(key) or "") for key, title in _PROFILE_FIELDS.items()}
    sections = [f"## {title}\n{text.strip()}" for title, text in said.items() if text.strip()]
    if not sections:
        return
    memory = resolve_user_memory_root(settings, context.user_id, thread_id=context.thread_id)
    try:
        memory.mkdir(parents=True, exist_ok=True)
        text = "\n\n".join([_PROFILE_HEADER, *sections]) + "\n"
        (memory / "user_profile.md").write_text(text, encoding="utf-8")
    except OSError:
        logger.warning(
            "The user's profile could not be written to memory.",
            extra={"run_id": context.run_id},
            exc_info=True,
        )


async def set_up(
    job: RunJobEnvelope,
    settings: RuntimeSettings,
    context: AgentRunContext,
    emit: RunEmitter,
    *,
    messages: list[dict[str, Any]],
    agent_factory: Callable[..., Any],
    checkpointer: DurableCheckpointer | None,
) -> Run:
    """Load what the user refers to, and build the agent."""
    private = reads_notes(job)
    # The sandbox starts the image by this ID, so the trace names what really ran.
    image_digest = await asyncio.to_thread(resolve_docker_image_id, settings.sandbox_image)
    steering = None
    if not private:  # An agent that reads Notes has no tool for papers and files.
        cache = _paper_cache(settings)
        context = await asyncio.to_thread(
            load_arxiv_papers, context, goal=job.goal, messages=messages, cache_root=cache
        )
        context = await asyncio.to_thread(
            load_uploads, context, upload_roots=settings.rarespot_upload_roots, cache_root=cache
        )
        steering = build_steering_inbox(settings, run_id=context.run_id)
    if steering is not None:
        # An earlier attempt may have been about to finish, and have taken no more messages.
        await steering.reopen_barrier()
    agent_configuration: dict[str, Any] = {}
    prompt_trace = PromptTrace(emit)
    agent = agent_factory(
        settings,
        workspace_dir=Path(context.workspace_root),
        artifact_dir=Path(context.artifact_root),
        context=context,
        checkpointer=checkpointer,
        trace_surface_sink=(
            agent_configuration.update if settings.trace_lens_inputs_enabled else None
        ),
        prompt_trace=prompt_trace,
        steering_inbox=steering,
    )
    config = run_graph_config(context.run_id, recursion_limit=settings.langgraph_recursion_limit)
    return Run(
        job=job,
        settings=settings,
        context=context,
        emit=emit,
        agent=agent,
        config=config | {"callbacks": [prompt_trace]},
        reads_notes=private,
        steering=steering,
        stall_detector=ProgressStallDetector(settings.progress_stall_threshold),
        ledger=AttemptLedger(attempt_ledger_path(Path(context.workspace_root))),
        image_digest=image_digest,
        agent_configuration=agent_configuration,
    )


async def has_begun(run: Run, checkpointer: DurableCheckpointer) -> bool:
    """Whether an earlier attempt has left a checkpoint from which the agent goes on.

    When it has even finished, its last event may still be on the way to the control plane. The
    job then has to come back later, and so it does when the checkpoint cannot be read: a run
    must not start again on a guess.
    """
    try:
        found = await checkpointer.hydrate(run.context.run_id)
        state = await checkpoint_run_state(run.agent, run.config, hydrated=found)
    except Exception as exc:
        raise CheckpointReconciliationPendingError("the checkpoint cannot be read") from exc
    if state is CheckpointRunState.COMPLETED:
        raise CheckpointReconciliationPendingError(
            "completed checkpoint is awaiting terminal reconciliation"
        )
    return state is CheckpointRunState.PENDING


def _paper_cache(settings: RuntimeSettings) -> Path:
    return Path(settings.memory_root).expanduser() / "papers"
