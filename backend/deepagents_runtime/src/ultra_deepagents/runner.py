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
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.model import (
    arm_thinking_fallback,
    build_chat_model,
    reset_thinking_fallback,
    thinking_fallback_armed,
)
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.progress_guard import (
    AttemptLedger,
    ProgressStallDetector,
    attempt_ledger_path,
)
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
)
from ultra_deepagents.run import events
from ultra_deepagents.run.answer import (
    choose_answer,
    link_artifact_paths,
    stitch_answers,
)
from ultra_deepagents.run.completion import (
    artifact_signature_of,
    missing_answer,
    missing_artifacts,
    missing_delegation_evidence,
    missing_render_proof,
)
from ultra_deepagents.run.errors import (
    AgentEmptyResponseError,
    AgentProgressStalledError,
    AgentStreamIdleTimeoutError,
    CheckpointReconciliationPendingError,
    ModelProtocolLeakError,
    ModelStreamDisconnectedError,
    ModelTurnError,
)
from ultra_deepagents.run.events import PublishEvent, RunEmitter, RunEventSequencer
from ultra_deepagents.run.papers import load_arxiv_papers, load_uploads
from ultra_deepagents.run.prompts import (
    completion_prompt,
    degeneration_prompt,
    disconnect_prompt,
    idle_prompt,
    protocol_leak_prompt,
    stall_exhausted_notice,
    stall_prompt,
)
from ultra_deepagents.run.request import needs_answer, starting_messages
from ultra_deepagents.run.results_contract import missing_rigor_kinds
from ultra_deepagents.run.setup import Run
from ultra_deepagents.run.turn import TurnResult, take_turn
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.run_outputs import collect_output_artifacts
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.steering import (
    build_steering_inbox,
    steer_ids_in_messages,
    steer_injection_content,
    steer_message_id,
)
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
        artifact_events: list[dict[str, Any]] = []
        attempt_result = TurnResult()
        completion_continuations_used = 0
        model_stream_recoveries_used = 0
        model_protocol_recoveries_used = 0
        progress_stall_recoveries_used = 0
        # Escalation state is strictly run-scoped: a prior run's collapse must
        # never bleed thinking-off into a fresh run on a reused worker task.
        reset_thinking_fallback()
        steer_barrier_rounds_used = 0
        # Answers produced BEFORE a continuation attempt (steer barrier or
        # completion guard). The continuation's model reply is typically just
        # the delta ("I've added the labels" / "Added the requested figure");
        # the published answer must keep the full earlier response
        # (review-critical: terminal assembly otherwise REPLACED a complete
        # report with the delta of the last attempt).
        continuation_answer_parts: list[str] = []
        previous_missing_kinds: set[str] | None = None
        previous_artifact_signature: frozenset[tuple[str, str]] | None = None
        run_usage = TokenUsage.read(prior_usage)
        # Within-turn anti-livelock guard + durable attempt ledger (progress_guard).
        # Job-scoped on purpose: seen-command/output state carries across recovery
        # attempts, so a model that ignores the corrective prompt and resumes the
        # same churn re-trips the guard after one fresh window, bounded overall by
        # progress_stall_max_recoveries.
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

        while True:
            attempt_result = await take_turn(run, None if resume_from_checkpoint else messages)
            # Only the first attempt of a redelivered run resumes from the
            # checkpoint; continuation passes feed fresh messages.
            resume_from_checkpoint = False
            exc = attempt_result.error
            if isinstance(exc, ModelTurnError):
                run_usage += attempt_result.usage
                visible_response_observed = bool(attempt_result.written_text.strip())
                reasoning_degenerated = isinstance(exc, ReasoningDegenerationError)
                protocol_leaked = isinstance(exc, ModelProtocolLeakError)
                if protocol_leaked:
                    output_classification = "invalid_protocol"
                elif visible_response_observed:
                    output_classification = "partial_response"
                elif attempt_result.tool_was_running:
                    output_classification = "tool_wait"
                elif attempt_result.reasoning_chars > 0:
                    output_classification = "reasoning_only"
                else:
                    output_classification = "empty"
                recovery_index = (
                    model_protocol_recoveries_used + 1
                    if protocol_leaked
                    else model_stream_recoveries_used + 1
                )
                recoveries_exhausted = (
                    model_protocol_recoveries_used >= settings.model_protocol_max_recoveries
                    if protocol_leaked
                    else model_stream_recoveries_used >= settings.model_stream_idle_max_recoveries
                )
                stall_payload: dict[str, Any] = {
                    "idle_scope": exc.scope,
                    "output_classification": output_classification,
                    "reasoning_observed": attempt_result.reasoning_chars > 0,
                    "reasoning_char_count": attempt_result.reasoning_chars,
                    "visible_response_observed": visible_response_observed,
                    "active_tool_call": attempt_result.tool_was_running,
                    "recovery_index": recovery_index,
                    "recoveries_exhausted": recoveries_exhausted,
                    **exc.details,
                }
                await emit.send(events.model_stalled(stall_payload))
                if recoveries_exhausted:
                    raise exc
                if protocol_leaked:
                    model_protocol_recoveries_used += 1
                else:
                    model_stream_recoveries_used += 1
                artifact_events = await asyncio.to_thread(
                    collect_output_artifacts,
                    context,
                    workspace_dir,
                    artifact_dir,
                    answer_text=attempt_result.written_text,
                )
                current_response_text = choose_answer(attempt_result, artifact_events)
                if protocol_leaked:
                    recovery_prompt = protocol_leak_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_protocol_leak"
                    recovery_node_name = "model_protocol_recovery"
                    recovery_index = model_protocol_recoveries_used
                elif reasoning_degenerated:
                    recovery_prompt = degeneration_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "reasoning_degeneration"
                    recovery_node_name = "reasoning_degeneration"
                    recovery_index = model_stream_recoveries_used
                elif isinstance(exc, ModelStreamDisconnectedError):
                    recovery_prompt = disconnect_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_stream_disconnect"
                    recovery_node_name = "model_stream_recovery"
                    recovery_index = model_stream_recoveries_used
                else:
                    recovery_prompt = idle_prompt(
                        timeout_seconds=exc.details["timeout_seconds"],
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_stream_idle"
                    recovery_node_name = "model_stream_recovery"
                    recovery_index = model_stream_recoveries_used
                if (
                    (protocol_leaked or reasoning_degenerated)
                    and settings.degeneration_thinking_fallback
                    and not thinking_fallback_armed()
                ):
                    # Both signals are thinking-path collapses; retrying in
                    # thinking mode mostly re-rolls the same failure. Escalate
                    # the retry (and the rest of this run) to thinking-off.
                    arm_thinking_fallback()
                recovery_payload: dict[str, Any] = {
                    "reason": recovery_reason,
                    "recovery_index": recovery_index,
                    "thinking_fallback_armed": thinking_fallback_armed(),
                }
                if isinstance(exc, AgentStreamIdleTimeoutError):
                    recovery_payload["timeout_seconds"] = exc.timeout_seconds
                await emit.send(
                    events.notice(
                        recovery_node_name, recovery_prompt, level="warning", **recovery_payload
                    )
                )
                if current_response_text.strip() and not protocol_leaked:
                    messages.append({"role": "assistant", "content": current_response_text})
                    if attempt_result.has_answer:
                        continuation_answer_parts.append(current_response_text)
                messages.append({"role": "user", "content": recovery_prompt})
                continue
            if isinstance(exc, AgentProgressStalledError):
                # Within-turn livelock (progress_guard): the model kept re-running
                # already-seen commands whose output never changed. End the TURN with
                # everything produced so far and either re-prompt (capped) or fall
                # through to finalize honestly with the partial results — never fail
                # the run for stalling.
                artifact_events = await asyncio.to_thread(
                    collect_output_artifacts,
                    context,
                    workspace_dir,
                    artifact_dir,
                    answer_text=attempt_result.written_text,
                )
                exhausted = progress_stall_recoveries_used >= settings.progress_stall_max_recoveries
                stall_notice = (
                    stall_exhausted_notice(exc.verdict)
                    if exhausted
                    else stall_prompt(
                        verdict=exc.verdict,
                        artifact_events=artifact_events,
                    )
                )
                await emit.send(
                    events.notice(
                        "progress_stall_recovery",
                        stall_notice,
                        level="warning",
                        reason="progress_stall",
                        recovery_index=progress_stall_recoveries_used + 1,
                        recoveries_exhausted=exhausted,
                        stall_count=exc.verdict.stall_count,
                        scope=exc.verdict.scope,
                        repeated_commands=[
                            {"command": command, "repeats": repeats}
                            for command, repeats in exc.verdict.repeated_commands
                        ],
                    )
                )
                if exhausted:
                    # Fall through: the code below folds this attempt's usage once,
                    # collects artifacts, and runs the (bounded) completion guard so
                    # the run still delivers what exists.
                    pass
                else:
                    progress_stall_recoveries_used += 1
                    # This attempt never reaches the fold below - account for it here.
                    run_usage += attempt_result.usage
                    current_response_text = choose_answer(attempt_result, artifact_events)
                    if current_response_text.strip():
                        messages.append({"role": "assistant", "content": current_response_text})
                    messages.append({"role": "user", "content": stall_notice})
                    continue

            # Fold this attempt's token usage into the run-level total so the
            # terminal event reports the full spend across continuations.
            run_usage += attempt_result.usage

            artifact_events = await asyncio.to_thread(
                collect_output_artifacts,
                context,
                workspace_dir,
                artifact_dir,
                answer_text=attempt_result.written_text,
            )
            missing_kinds = [
                *missing_artifacts(job, artifact_events),
                *missing_answer(job, attempt_result),
                *await asyncio.to_thread(
                    missing_render_proof,
                    settings,
                    artifact_events,
                    workspace_dir=workspace_dir,
                    artifact_dir=artifact_dir,
                ),
                *missing_delegation_evidence(attempt_result),
                *missing_rigor_kinds(
                    context,
                    job,
                    attempt_result,
                    artifact_events=artifact_events,
                ),
            ]
            if (
                not missing_kinds
                or completion_continuations_used >= settings.completion_max_continuations
            ):
                # Finalization steer barrier: atomically stop accepting steers
                # and apply any that arrived too late for the in-loop
                # middleware. An accepted steer either reaches the model here
                # or was already injected — it can never silently miss the run.
                if await _steer_barrier_continuation(
                    steering_inbox,
                    settings=settings,
                    messages=messages,
                    attempt_result=attempt_result,
                    artifact_events=artifact_events,
                    context=context,
                    sequencer=sequencer,
                    publish_event=publish_event,
                    rounds_used=steer_barrier_rounds_used,
                    prior_answer_parts=continuation_answer_parts,
                ):
                    steer_barrier_rounds_used += 1
                    continue
                break

            # No-progress guard: if this continuation could not change the set of
            # missing deliverables AND produced no new/changed artifact, re-prompting
            # again cannot help — the model has already done what it can (e.g. it saved
            # the plots but the presence check does not recognize the format). Stop
            # rather than burn continuations re-sending an ever-growing context to
            # re-issue an unsatisfiable demand (the PDF-figure completion-loop bug).
            artifact_signature = artifact_signature_of(artifact_events)
            if (
                previous_missing_kinds is not None
                and set(missing_kinds) == previous_missing_kinds
                and artifact_signature == previous_artifact_signature
            ):
                if await _steer_barrier_continuation(
                    steering_inbox,
                    settings=settings,
                    messages=messages,
                    attempt_result=attempt_result,
                    artifact_events=artifact_events,
                    context=context,
                    sequencer=sequencer,
                    publish_event=publish_event,
                    rounds_used=steer_barrier_rounds_used,
                    prior_answer_parts=continuation_answer_parts,
                ):
                    steer_barrier_rounds_used += 1
                    continue
                break
            previous_missing_kinds = set(missing_kinds)
            previous_artifact_signature = artifact_signature

            current_response_text = choose_answer(attempt_result, artifact_events)
            continuation_prompt = completion_prompt(
                missing_kinds=missing_kinds,
                artifact_events=artifact_events,
            )
            await emit.send(
                events.notice(
                    "completion_guard",
                    continuation_prompt,
                    level="info",
                    missing_artifact_kinds=missing_kinds,
                    continuation_index=completion_continuations_used + 1,
                )
            )
            if current_response_text.strip():
                messages.append({"role": "assistant", "content": current_response_text})
                # The continuation attempt usually answers with just the delta
                # for the missing deliverable; terminal assembly must keep this
                # attempt's full answer, not only the last attempt's. Only a
                # substantive answer qualifies — when the attempt produced no
                # final/post-tool text, current_response_text is the artifact
                # fallback or raw streamed narration, and the guard is asking
                # for the real response precisely because this one is missing.
                if attempt_result.has_answer:
                    continuation_answer_parts.append(current_response_text)
            messages.append({"role": "user", "content": continuation_prompt})
            completion_continuations_used += 1

        response_text = choose_answer(attempt_result, artifact_events)
        response_text = stitch_answers(continuation_answer_parts, response_text)
        response_text = link_artifact_paths(response_text, artifact_events)
        for artifact_event in artifact_events:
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
        artifact_events=[] if notes_content_boundary else artifact_events,
        model_factory=title_model_factory or build_chat_model,
    )
    await emit.send(
        events.run_completed(
            response_text,
            conversation_title=title_result.title,
            title_generation=title_result.to_payload(),
            usage=run_usage,
        )
    )
    return response_text


def _cancel_title_task(task: asyncio.Task | None) -> None:
    if task is not None and not task.done():
        task.cancel()


_STEER_BARRIER_MAX_ROUNDS = 3


async def _steer_barrier_continuation(
    steering_inbox: Any | None,
    *,
    settings: RuntimeSettings,
    messages: list[dict[str, Any]],
    attempt_result: TurnResult,
    artifact_events: list[dict[str, Any]],
    context: AgentRunContext,
    sequencer: RunEventSequencer,
    publish_event: PublishEvent,
    rounds_used: int,
    prior_answer_parts: list[str] | None = None,
) -> bool:
    """Close the steer barrier; feed still-unseen steers into one more pass.

    True means steers were appended to ``messages`` and the caller should
    ``continue`` the attempt loop so the model responds to them before the
    terminal event. The appended dicts carry the steer's message_id as the
    message id, so ``add_messages`` collapses them with any copy the in-loop
    middleware already injected. Bounded by ``_STEER_BARRIER_MAX_ROUNDS`` —
    an ack that can never land must not keep a run alive forever (leftovers
    surface loudly via the control plane's terminal steer.missed sweep).
    """
    if steering_inbox is None:
        return False
    if rounds_used >= _STEER_BARRIER_MAX_ROUNDS:
        logger.error(
            "Steer barrier rounds exhausted; finishing with steers still pending.",
            extra={"run_id": context.run_id},
        )
        return False
    pending = await steering_inbox.close_barrier()
    if not pending:
        return False
    present = steer_ids_in_messages(messages)
    fresh = [
        steer
        for steer in pending
        if steer_message_id(steer) and steer_message_id(steer) not in present
    ]
    if not fresh:
        # Already in the conversation (middleware injected them; only the ack
        # was lost). Re-ack rather than re-run: the model has seen them.
        for steer in pending:
            await steering_inbox.ack(str(steer.get("steer_id") or ""))
        return False
    notice_lines = [steer.get("content", "") for steer in fresh]
    notice = "Applying steering update(s) received at completion: " + " | ".join(
        line.strip()[:120] for line in notice_lines if str(line).strip()
    )
    await RunEmitter(context, sequencer, publish_event).send(
        events.notice(
            "steering_barrier",
            notice,
            level="info",
            steer_ids=[str(steer.get("steer_id") or "") for steer in fresh],
            barrier_round=rounds_used + 1,
        )
    )
    current_response_text = choose_answer(attempt_result, artifact_events)
    if current_response_text.strip():
        messages.append({"role": "assistant", "content": current_response_text})
        if prior_answer_parts is not None:
            # The published answer must keep this — the continuation's reply
            # is usually just the steer delta.
            prior_answer_parts.append(current_response_text)
    for steer in fresh:
        content = await asyncio.to_thread(
            steer_injection_content,
            steer,
            context=context,
            upload_roots=settings.rarespot_upload_roots,
        )
        messages.append(
            {
                "role": "user",
                "content": content,
                "id": steer_message_id(steer),
            }
        )
    return True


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
