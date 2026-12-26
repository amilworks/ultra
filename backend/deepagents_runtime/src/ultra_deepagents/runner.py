from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.agent.backends import resolve_user_memory_root
from ultra_deepagents.checkpointing import (
    CheckpointRunState,
    CheckpointStateUnavailableError,
    checkpoint_run_state,
    run_graph_config,
)
from ultra_deepagents.code_execution.cleanup import (
    cleanup_expired_code_workspaces,
)
from ultra_deepagents.code_execution.docker import resolve_docker_image_id
from ultra_deepagents.model import (
    arm_thinking_fallback,
    build_chat_model,
    reset_thinking_fallback,
)
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.progress_guard import (
    AttemptLedger,
    ProgressStallDetector,
    attempt_ledger_path,
)
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.run import events
from ultra_deepagents.run.answer import (
    choose_answer,
    link_artifact_paths,
    stitch_answers,
)
from ultra_deepagents.run.completion import missing_kinds
from ultra_deepagents.run.errors import (
    AgentEmptyResponseError,
    CheckpointReconciliationPendingError,
)
from ultra_deepagents.run.events import PublishEvent, RunEmitter, RunEventSequencer
from ultra_deepagents.run.late_steers import take_late_steers
from ultra_deepagents.run.papers import load_arxiv_papers, load_uploads
from ultra_deepagents.run.recovery import Fail, Finish, RunState, gives_up, next_step
from ultra_deepagents.run.request import needs_answer, starting_messages
from ultra_deepagents.run.setup import Run
from ultra_deepagents.run.turn import TurnResult, take_turn
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.run_outputs import collect_output_artifacts
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.steering import build_steering_inbox
from ultra_deepagents.title_generation import (
    resolve_conversation_title_task,
    start_conversation_title_task,
)

logger = logging.getLogger(__name__)


async def run_job(
    job: RunJobEnvelope,
    settings: RuntimeSettings,
    *,
    publish_event: PublishEvent,
    agent_factory: Callable[..., Any] = build_research_agent,
    title_model_factory: Callable[[RuntimeSettings], Any] | None = None,
    checkpointer: Any | None = None,
    sequence_floor: int = 0,
    sequencer: RunEventSequencer | None = None,
    user_profile: dict[str, Any] | None = None,
    prior_usage: dict[str, Any] | None = None,
    run_lease_worker_id: str = "",
    run_lease_token: str = "",
    on_event_emission_ready: Callable[[], None] | None = None,
) -> str:
    workspace_root = Path(settings.workspace_root).expanduser()
    paper_cache = Path(settings.memory_root).expanduser() / "papers"
    effective_messages, quarantined_history_message_count = starting_messages(job)
    workspace_dir = workspace_root / job.run_id
    artifact_dir = Path(settings.artifact_root).expanduser() / job.run_id
    # Opportunistically reclaim expired scratch workspaces before creating this
    # run's. Best-effort: never fail a run because retention GC could not run.
    if settings.workspace_retention_seconds > 0:
        try:
            await asyncio.to_thread(
                cleanup_expired_code_workspaces,
                root_dir=workspace_root,
                other_roots=(artifact_dir.parent, paper_cache),
                retention_seconds=settings.workspace_retention_seconds,
            )
        except Exception:
            logger.warning(
                "Expired workspaces could not be removed.",
                extra={"run_id": job.run_id},
                exc_info=True,
            )
    workspace_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    context = job.to_context(
        artifact_root=str(artifact_dir),
        workspace_root=str(workspace_dir),
        run_lease_worker_id=run_lease_worker_id,
        run_lease_token=run_lease_token,
    )
    notes_content_boundary = note_access_from_selection_context(context.selection_context).enabled
    if notes_content_boundary:
        # A durable graph slice contains tool messages, including private Note
        # bodies and opaque read tokens. Notes runs intentionally restart from
        # the sealed job envelope after delivery failure instead of hydrating or
        # writing that state. The Notes-only agent factory independently enforces
        # the same boundary for callers that bypass this runner.
        checkpointer = None
    # Reuse the worker-owned sequencer when provided so worker lifecycle events
    # (heartbeats, terminal events) and streamed events share one counter; only
    # fall back to a local one when run_job is driven directly (e.g. tests).
    if sequencer is None:
        sequencer = RunEventSequencer(context.run_id, start=sequence_floor)
    emit = RunEmitter(context, sequencer, publish_event)
    # Mirror the user's self-described profile into app-owned durable memory.
    # Best-effort: never fail a run because profile seeding could not write.
    try:
        _seed_user_profile_memory(
            resolve_user_memory_root(settings, context.user_id, thread_id=context.thread_id),
            user_profile,
        )
    except OSError:
        logger.warning(
            "The user's profile could not be written to memory.",
            extra={"run_id": context.run_id},
            exc_info=True,
        )

    # A restored completed graph must be classified before publishing any new
    # source-sequenced event. During terminal ingest lag the control plane's
    # resume floor can still sit immediately below the original terminal
    # event; emitting run.started first would reuse that terminal sequence.
    title_task: asyncio.Task | None = None
    run_prelude_published = False
    event_emission_ready = False

    def signal_event_emission_ready() -> None:
        """Authorize worker lifecycle events exactly once for this attempt.

        A durable completed checkpoint may own the next source sequence while
        its terminal event is still awaiting control-plane ingest. Keep every
        source-sequenced producer, including the worker heartbeat, behind the
        same absent/pending classification boundary as the run prelude.
        """

        nonlocal event_emission_ready
        if event_emission_ready:
            return
        event_emission_ready = True
        if on_event_emission_ready is not None:
            on_event_emission_ready()

    async def publish_run_prelude() -> None:
        nonlocal run_prelude_published
        if run_prelude_published:
            return
        if quarantined_history_message_count > 0:
            await emit.send(events.history_quarantined(quarantined_history_message_count))
        await emit.send(events.run_started(context))
        run_prelude_published = True

    try:
        # Preserve the established failure lifecycle when checkpointing is not
        # configured: run.started still precedes setup/agent-construction
        # failures. Durable runs defer this prelude until checkpoint state is
        # known, because completed state may own the next sequence already.
        if checkpointer is None:
            signal_event_emission_ready()
            await publish_run_prelude()
        messages = list(effective_messages)
        # Resolve once per worker/image reference (the helper is process-cached).
        # Agent construction uses the same immutable ID for `docker run`; the
        # event annotation below therefore attests the image actually launched.
        sandbox_image_digest = await asyncio.to_thread(
            resolve_docker_image_id,
            settings.sandbox_image,
        )
        if not notes_content_boundary:  # no tool of a Notes run reads papers or files
            context = await asyncio.to_thread(
                load_arxiv_papers,
                context,
                goal=job.goal,
                messages=messages,
                cache_root=paper_cache,
            )
            context = await asyncio.to_thread(
                load_uploads,
                context,
                upload_roots=settings.rarespot_upload_roots,
                cache_root=paper_cache,
            )
        agent_configuration: dict[str, Any] = {}
        steering_inbox = (
            None
            if notes_content_boundary
            else build_steering_inbox(settings, run_id=context.run_id)
        )
        if steering_inbox is not None:
            # A fresh attempt accepts steers again: a JetStream redelivery
            # (no control-plane requeue) would otherwise inherit the crashed
            # attempt's closed finalization barrier for the whole retry.
            await steering_inbox.reopen_barrier()
        prompt_trace = PromptTrace(emit)
        agent = agent_factory(
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            context=context,
            checkpointer=checkpointer,
            trace_surface_sink=(
                agent_configuration.update if settings.trace_lens_inputs_enabled else None
            ),
            prompt_trace=prompt_trace,
            steering_inbox=steering_inbox,
        )
        run_config = run_graph_config(
            context.run_id, recursion_limit=settings.langgraph_recursion_limit
        )
        run_config["callbacks"] = [prompt_trace]
        resume_from_checkpoint = False
        if checkpointer is not None:
            # Load any durable checkpoint for this run into the (fresh) worker's
            # in-memory checkpointer before asking the graph whether work is
            # pending; otherwise a restarted worker always sees empty state and
            # restarts the run from scratch.
            hydrate = getattr(checkpointer, "hydrate", None)
            hydrated = False
            if hydrate is not None:
                try:
                    hydrated = bool(await hydrate(context.run_id))
                except CheckpointStateUnavailableError as exc:
                    raise CheckpointReconciliationPendingError(
                        "durable checkpoint hydration is unavailable"
                    ) from exc
                except Exception as exc:
                    raise CheckpointReconciliationPendingError(
                        "durable checkpoint hydration failed"
                    ) from exc
            try:
                checkpoint_state = await checkpoint_run_state(
                    agent,
                    run_config,
                    hydrated=hydrated,
                )
            except CheckpointStateUnavailableError as exc:
                raise CheckpointReconciliationPendingError(
                    "durable checkpoint state is unavailable"
                ) from exc
            if checkpoint_state is CheckpointRunState.COMPLETED:
                raise CheckpointReconciliationPendingError(
                    "completed checkpoint is awaiting terminal reconciliation"
                )
            resume_from_checkpoint = checkpoint_state is CheckpointRunState.PENDING

        # Only a proven-absent or pending checkpoint may reach event emission.
        # Keeping this block after classification prevents a completed graph's
        # terminal sequence from being reused while control-plane ingest lags.
        signal_event_emission_ready()
        await publish_run_prelude()

        # The sidebar title depends only on the request, so its model call runs
        # concurrently with the agent instead of extending the run; it is joined
        # right before run.completed is published.
        title_task = start_conversation_title_task(
            run_id=context.run_id,
            settings=settings,
            goal=job.goal,
            messages=list(effective_messages),
            model_factory=title_model_factory or build_chat_model,
        )

        if resume_from_checkpoint:
            await emit.send(events.run_resumed())
        # Escalation state is strictly run-scoped: a prior run's collapse must
        # never bleed thinking-off into a fresh run on a reused worker task.
        reset_thinking_fallback()
        run = Run(
            job=job,
            settings=settings,
            context=context,
            emit=emit,
            agent=agent,
            config=run_config,
            reads_notes=notes_content_boundary,
            steering=steering_inbox,
            stall_detector=ProgressStallDetector(settings.progress_stall_threshold),
            ledger=AttemptLedger(attempt_ledger_path(workspace_dir)),
            image_digest=sandbox_image_digest,
            agent_configuration=agent_configuration,
        )

        state = RunState(
            messages, from_checkpoint=resume_from_checkpoint, usage=TokenUsage.read(prior_usage)
        )
        last_turn = await _take_turns(run, state)
        response_text = choose_answer(last_turn, state.outputs)
        response_text = stitch_answers(state.earlier_answers, response_text)
        response_text = link_artifact_paths(response_text, state.outputs)
        for artifact_event in state.outputs:
            await emit.send(artifact_event)
        if needs_answer(job) and not response_text.strip():
            raise AgentEmptyResponseError()
    except CheckpointReconciliationPendingError:
        # The completed graph is authoritative even when its terminal event has
        # not reached the control plane yet. Do not publish a replacement
        # failure; the worker will retain the checkpoint and redeliver for
        # reconciliation.
        _cancel_title_task(title_task)
        raise
    except asyncio.CancelledError:
        _cancel_title_task(title_task)
        raise
    except Exception as exc:
        _cancel_title_task(title_task)
        await emit.send(events.run_failed(exc, redacted=notes_content_boundary))
        raise

    title_result = await resolve_conversation_title_task(
        title_task,
        run_id=context.run_id,
        settings=settings,
        goal=job.goal,
        messages=list(effective_messages),
        # A Note-derived answer belongs in the conversation body, not in a
        # second model request or a sidebar title that outlives the source
        # Note. Notes-enabled turns keep title generation request-only.
        response_text="" if notes_content_boundary else response_text,
        artifact_events=[] if notes_content_boundary else state.outputs,
        model_factory=title_model_factory or build_chat_model,
    )
    await emit.send(
        events.run_completed(
            response_text,
            conversation_title=title_result.title,
            title_generation=title_result.to_payload(),
            usage=state.usage,
        )
    )
    return response_text


async def _take_turns(run: Run, state: RunState) -> TurnResult:
    """Let the agent work until the run has all that was asked for, or may not go on."""
    while True:
        turn = await take_turn(run, None if state.from_checkpoint else state.messages)
        state.usage += turn.usage
        if not gives_up(state, turn, run.settings):
            await _look_at_outputs(run, state, turn)
        step = next_step(state, turn, run.settings)
        if isinstance(step, Finish):
            state.late_steers = await take_late_steers(run, state.messages)
            step = next_step(state, turn, run.settings)
        for notice in step.notices:
            await run.emit.send(notice)
        if isinstance(step, Fail):
            raise step.error
        if isinstance(step, Finish):
            if state.late_steers:
                logger.error(
                    "Steer barrier rounds exhausted; finishing with steers still pending.",
                    extra={"run_id": run.context.run_id, "count": len(state.late_steers)},
                )
            return turn
        if step.thinking_off:
            arm_thinking_fallback()
        state.go_on(step)


async def _look_at_outputs(run: Run, state: RunState, turn: TurnResult) -> None:
    state.outputs = await asyncio.to_thread(
        collect_output_artifacts,
        run.context,
        run.workspace_dir,
        run.artifact_dir,
        answer_text=turn.written_text,
    )
    state.missing = await asyncio.to_thread(missing_kinds, run, turn, state.outputs)


def _cancel_title_task(task: asyncio.Task | None) -> None:
    if task is not None and not task.done():
        task.cancel()


_PROFILE_MEMORY_FIELDS = (
    ("Name", "display_name"),
    ("Title / role", "title"),
    ("Institution", "institution"),
    ("Research interests", "research_interests"),
    ("About", "bio"),
)


def _seed_user_profile_memory(memory_root: Path, profile: dict[str, Any] | None) -> None:
    """Write the user's Settings profile into app-owned ``user_profile.md``.

    The agent-owned ``preferences.md`` file must not be overwritten here because
    Deep Agents can persist learned preferences there.
    """
    if not isinstance(profile, dict):
        return
    content = _format_profile_markdown(profile)
    if not content:
        return
    memory_root.mkdir(parents=True, exist_ok=True)
    (memory_root / "user_profile.md").write_text(content, encoding="utf-8")


def _format_profile_markdown(profile: dict[str, Any]) -> str:
    sections: list[str] = []
    for label, key in _PROFILE_MEMORY_FIELDS:
        value = str(profile.get(key) or "").strip()
        if not value:
            continue
        sections.append(f"## {label}\n{value}")
    if not sections:
        return ""
    header = (
        "# User profile\n\n"
        "This researcher described themselves in their Ultra settings. Use it to "
        "personalize tone, depth, terminology, and examples. Do not repeat it back "
        "verbatim unless asked."
    )
    return header + "\n\n" + "\n\n".join(sections) + "\n"
