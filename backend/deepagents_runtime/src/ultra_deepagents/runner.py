from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openai import APIConnectionError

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
    kill_sandbox_containers_for_run,
)
from ultra_deepagents.code_execution.docker import resolve_docker_image_id
from ultra_deepagents.code_execution.progress import (
    reset_execute_progress_sink,
    set_execute_progress_sink,
)
from ultra_deepagents.config import RuntimeSettings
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
    ReasoningEventStreamer,
    ReasoningQualityGuard,
)
from ultra_deepagents.run.answer import (
    BOOKKEEPING_TOOLS,
    answer_of_state,
    choose_answer,
    link_artifact_paths,
    stitch_answers,
)
from ultra_deepagents.run.command_progress import CommandProgress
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
)
from ultra_deepagents.run.events import (
    PublishEvent,
    RunEvent,
    RunEventSequencer,
    normalize_message_delta,
    normalize_run_completed,
    normalize_run_failed,
    normalize_token_usage,
)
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
from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard
from ultra_deepagents.run.request import needs_answer, starting_messages
from ultra_deepagents.run.results_contract import missing_rigor_kinds
from ultra_deepagents.run.stream_events import (
    finish_reason_of,
    finish_reason_of_state,
    finished_model_call,
    first_text,
    is_context_summary,
    namespace_of,
    new_text,
    note_subagent_name,
    state_of,
)
from ultra_deepagents.run.tool_events import (
    any_active,
    subagent_text_event,
    tool_event_of,
    tool_name_of,
    track_active_call,
    track_delegation,
    with_failed_delegation,
    with_runtime_image,
    with_tool_scope,
    with_usage_scope,
)
from ultra_deepagents.run.turn import TurnResult, empty_usage
from ultra_deepagents.run_contract import EventKind
from ultra_deepagents.run_outputs import collect_output_artifacts
from ultra_deepagents.schemas import RunJobEnvelope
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
from ultra_deepagents.trace_lens_inputs import (
    TraceLensInputCallback,
    attach_trace_lens_metadata,
)

logger = logging.getLogger(__name__)


async def _close_execute_progress_context(
    streamer: CommandProgress,
    token: Any,
) -> None:
    reset_execute_progress_sink(token)
    await streamer.aclose()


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
                other_roots=(artifact_dir.parent,),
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
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind=EventKind.TRACE_HISTORY_QUARANTINED,
                        event_type="trace",
                        node_name="model_input",
                        agent_role="coordinator",
                        level="warning",
                        message="",
                        payload={
                            "reason": "model_protocol",
                            "message_count": quarantined_history_message_count,
                        },
                    ).to_dict()
                )
            )

        await publish_event(
            sequencer.stamp(
                RunEvent(
                    run_id=context.run_id,
                    thread_id=context.thread_id,
                    event_kind=EventKind.RUN_STARTED,
                    event_type="run",
                    node_name="coordinator",
                    agent_role="coordinator",
                    level="info",
                    message="Deep Agents run started.",
                    payload={
                        "workspace_root": context.workspace_root,
                        "artifact_root": context.artifact_root,
                    },
                ).to_dict()
            )
        )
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
            paper_cache = Path(settings.memory_root).expanduser() / "papers"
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
        trace_surface: dict[str, Any] = {}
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
        prompt_trace = PromptTrace(
            context=context, sequencer=sequencer, publish_event=publish_event
        )
        agent = agent_factory(
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            context=context,
            checkpointer=checkpointer,
            trace_surface_sink=(
                trace_surface.update if settings.trace_lens_inputs_enabled else None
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
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind=EventKind.RUN_RESUMED,
                        event_type="run",
                        node_name="coordinator",
                        agent_role="coordinator",
                        level="info",
                        message="Resuming run from durable checkpoint.",
                        payload={"resumed_from_checkpoint": True},
                    ).to_dict()
                )
            )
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
        run_usage = _usage_from_prior_payload(prior_usage)
        run_usage_model = first_text(
            prior_usage.get("model") if isinstance(prior_usage, dict) else ""
        )
        # Within-turn anti-livelock guard + durable attempt ledger (progress_guard).
        # Job-scoped on purpose: seen-command/output state carries across recovery
        # attempts, so a model that ignores the corrective prompt and resumes the
        # same churn re-trips the guard after one fresh window, bounded overall by
        # progress_stall_max_recoveries.
        progress_detector = ProgressStallDetector(settings.progress_stall_threshold)
        attempt_ledger = AttemptLedger(attempt_ledger_path(workspace_dir))

        while True:
            try:
                attempt_result = await _stream_agent_attempt(
                    agent,
                    messages=messages,
                    context=context,
                    sequencer=sequencer,
                    publish_event=publish_event,
                    model_stream_idle_timeout_seconds=settings.model_stream_idle_timeout_seconds,
                    model_output_idle_timeout_seconds=settings.model_output_idle_timeout_seconds,
                    langgraph_recursion_limit=settings.langgraph_recursion_limit,
                    run_config=run_config,
                    resume_from_checkpoint=resume_from_checkpoint,
                    progress_detector=progress_detector,
                    attempt_ledger=attempt_ledger,
                    execute_runtime_image_digest=sandbox_image_digest,
                    primary_model_id=settings.openai_model,
                    primary_provider_id=settings.model_provider_id,
                    trace_lens_inputs_enabled=settings.trace_lens_inputs_enabled,
                    trace_surface=trace_surface,
                )
                # Only the first attempt of a redelivered run resumes from the
                # checkpoint; continuation passes feed fresh messages.
                resume_from_checkpoint = False
            except (
                AgentStreamIdleTimeoutError,
                ReasoningDegenerationError,
                ModelProtocolLeakError,
            ) as exc:
                attempt_result = exc.partial_result or TurnResult()
                # A canceled model turn has already consumed its checkpoint
                # resume opportunity.  The recovery prompt below must be sent
                # as fresh input; leaving this true would pass payload=None and
                # silently discard the corrective message on redelivered runs.
                resume_from_checkpoint = False
                run_usage["input_tokens"] += int(attempt_result.usage.get("input_tokens", 0))
                run_usage["output_tokens"] += int(attempt_result.usage.get("output_tokens", 0))
                run_usage["total_tokens"] += int(attempt_result.usage.get("total_tokens", 0))
                if attempt_result.model and not run_usage_model:
                    run_usage_model = attempt_result.model
                visible_response_observed = bool(
                    attempt_result.final_text.strip()
                    or attempt_result.streamed_text.strip()
                    or attempt_result.text_after_tools.strip()
                )
                reasoning_degenerated = isinstance(exc, ReasoningDegenerationError)
                protocol_leaked = isinstance(exc, ModelProtocolLeakError)
                if protocol_leaked:
                    output_classification = "invalid_protocol"
                elif visible_response_observed:
                    output_classification = "partial_response"
                elif exc.active_tool_call:
                    output_classification = "tool_wait"
                elif exc.reasoning_chars > 0:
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
                idle_scope = (
                    "model_protocol"
                    if protocol_leaked
                    else "reasoning_quality"
                    if reasoning_degenerated
                    else exc.idle_scope
                )
                stall_payload: dict[str, Any] = {
                    "idle_scope": idle_scope,
                    "output_classification": output_classification,
                    "reasoning_observed": exc.reasoning_chars > 0,
                    "reasoning_char_count": exc.reasoning_chars,
                    "visible_response_observed": visible_response_observed,
                    "active_tool_call": exc.active_tool_call,
                    "recovery_index": recovery_index,
                    "recoveries_exhausted": recoveries_exhausted,
                }
                if protocol_leaked:
                    stall_payload.update(
                        {
                            "quality_signal": exc.signal,
                            "protocol": exc.protocol,
                        }
                    )
                elif reasoning_degenerated:
                    verdict = exc.verdict
                    stall_payload.update(
                        {
                            "quality_signal": verdict.signal,
                            "quality_window_char_count": verdict.window_chars,
                            "quality_dashlike_count": verdict.dashlike_count,
                            "quality_dashlike_ratio": round(verdict.dashlike_ratio, 6),
                            "quality_replacement_char_count": verdict.replacement_char_count,
                            "quality_max_repeated_trigram": verdict.max_repeated_trigram,
                            "quality_token_diversity": round(verdict.token_diversity, 6),
                        }
                    )
                else:
                    stall_payload["timeout_seconds"] = exc.timeout_seconds
                await publish_event(
                    sequencer.stamp(
                        RunEvent(
                            run_id=context.run_id,
                            thread_id=context.thread_id,
                            event_kind=EventKind.TRACE_MODEL_STALLED,
                            event_type="trace",
                            node_name="model",
                            agent_role="coordinator",
                            level="warning",
                            message="",
                            payload=stall_payload,
                        ).to_dict()
                    )
                )
                if recoveries_exhausted:
                    raise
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
                current_response_text = choose_answer(
                    final_text=attempt_result.final_text,
                    streamed_text=attempt_result.streamed_text,
                    text_after_tools=attempt_result.text_after_tools,
                    artifact_events=artifact_events,
                )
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
                elif exc.idle_scope == "model_disconnect":
                    recovery_prompt = disconnect_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_stream_disconnect"
                    recovery_node_name = "model_stream_recovery"
                    recovery_index = model_stream_recoveries_used
                else:
                    recovery_prompt = idle_prompt(
                        timeout_seconds=exc.timeout_seconds,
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
                    "text": recovery_prompt,
                    "reason": recovery_reason,
                    "recovery_index": recovery_index,
                    "thinking_fallback_armed": thinking_fallback_armed(),
                }
                if isinstance(exc, AgentStreamIdleTimeoutError):
                    recovery_payload["timeout_seconds"] = exc.timeout_seconds
                await publish_event(
                    sequencer.stamp(
                        RunEvent(
                            run_id=context.run_id,
                            thread_id=context.thread_id,
                            event_kind=EventKind.TRACE_MESSAGE_DELTA,
                            event_type="trace",
                            node_name=recovery_node_name,
                            agent_role=recovery_node_name,
                            level="warning",
                            message=recovery_prompt,
                            payload=recovery_payload,
                        ).to_dict()
                    )
                )
                if current_response_text.strip() and not protocol_leaked:
                    messages.append({"role": "assistant", "content": current_response_text})
                    if attempt_result.final_text.strip() or attempt_result.text_after_tools.strip():
                        continuation_answer_parts.append(current_response_text)
                messages.append({"role": "user", "content": recovery_prompt})
                continue
            except AgentProgressStalledError as exc:
                # Within-turn livelock (progress_guard): the model kept re-running
                # already-seen commands whose output never changed. End the TURN with
                # everything produced so far and either re-prompt (capped) or fall
                # through to finalize honestly with the partial results — never fail
                # the run for stalling.
                attempt_result = exc.partial_result or TurnResult()
                resume_from_checkpoint = False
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
                await publish_event(
                    sequencer.stamp(
                        RunEvent(
                            run_id=context.run_id,
                            thread_id=context.thread_id,
                            event_kind=EventKind.TRACE_MESSAGE_DELTA,
                            event_type="trace",
                            node_name="progress_stall_recovery",
                            agent_role="progress_stall_recovery",
                            level="warning",
                            message=stall_notice,
                            payload={
                                "text": stall_notice,
                                "reason": "progress_stall",
                                "recovery_index": progress_stall_recoveries_used + 1,
                                "recoveries_exhausted": exhausted,
                                "stall_count": exc.verdict.stall_count,
                                "scope": exc.verdict.scope,
                                "repeated_commands": [
                                    {"command": command, "repeats": repeats}
                                    for command, repeats in exc.verdict.repeated_commands
                                ],
                            },
                        ).to_dict()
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
                    run_usage["input_tokens"] += int(attempt_result.usage.get("input_tokens", 0))
                    run_usage["output_tokens"] += int(attempt_result.usage.get("output_tokens", 0))
                    run_usage["total_tokens"] += int(attempt_result.usage.get("total_tokens", 0))
                    if attempt_result.model and not run_usage_model:
                        run_usage_model = attempt_result.model
                    current_response_text = choose_answer(
                        final_text=attempt_result.final_text,
                        streamed_text=attempt_result.streamed_text,
                        text_after_tools=(attempt_result.text_after_tools),
                        artifact_events=artifact_events,
                    )
                    if current_response_text.strip():
                        messages.append({"role": "assistant", "content": current_response_text})
                    messages.append({"role": "user", "content": stall_notice})
                    continue

            # Fold this attempt's token usage into the run-level total so the
            # terminal event reports the full spend across continuations.
            run_usage["input_tokens"] += int(attempt_result.usage.get("input_tokens", 0))
            run_usage["output_tokens"] += int(attempt_result.usage.get("output_tokens", 0))
            run_usage["total_tokens"] += int(attempt_result.usage.get("total_tokens", 0))
            if attempt_result.model and not run_usage_model:
                run_usage_model = attempt_result.model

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

            current_response_text = choose_answer(
                final_text=attempt_result.final_text,
                streamed_text=attempt_result.streamed_text,
                text_after_tools=attempt_result.text_after_tools,
                artifact_events=artifact_events,
            )
            continuation_prompt = completion_prompt(
                missing_kinds=missing_kinds,
                artifact_events=artifact_events,
            )
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind=EventKind.TRACE_MESSAGE_DELTA,
                        event_type="trace",
                        node_name="completion_guard",
                        agent_role="completion_guard",
                        level="info",
                        message=continuation_prompt,
                        payload={
                            "text": continuation_prompt,
                            "missing_artifact_kinds": missing_kinds,
                            "continuation_index": completion_continuations_used + 1,
                        },
                    ).to_dict()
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
                if attempt_result.final_text.strip() or attempt_result.text_after_tools.strip():
                    continuation_answer_parts.append(current_response_text)
            messages.append({"role": "user", "content": continuation_prompt})
            completion_continuations_used += 1

        response_text = choose_answer(
            final_text=attempt_result.final_text,
            streamed_text=attempt_result.streamed_text,
            text_after_tools=attempt_result.text_after_tools,
            artifact_events=artifact_events,
        )
        response_text = stitch_answers(continuation_answer_parts, response_text)
        response_text = link_artifact_paths(response_text, artifact_events)
        for artifact_event in artifact_events:
            await publish_event(sequencer.stamp(artifact_event))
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
        await publish_event(
            sequencer.stamp(
                normalize_run_failed(
                    context,
                    exc,
                    redact_details=notes_content_boundary,
                )
            )
        )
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
    await publish_event(
        sequencer.stamp(
            normalize_run_completed(
                context,
                response_text,
                conversation_title=title_result.title,
                title_generation=title_result.to_payload(),
                usage=_run_usage_payload(run_usage, run_usage_model),
            )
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
    await publish_event(
        sequencer.stamp(
            RunEvent(
                run_id=context.run_id,
                thread_id=context.thread_id,
                event_kind=EventKind.TRACE_MESSAGE_DELTA,
                event_type="trace",
                node_name="steering_barrier",
                agent_role="steering_barrier",
                level="info",
                message=notice,
                payload={
                    "text": notice,
                    "steer_ids": [str(steer.get("steer_id") or "") for steer in fresh],
                    "barrier_round": rounds_used + 1,
                },
            ).to_dict()
        )
    )
    current_response_text = choose_answer(
        final_text=attempt_result.final_text,
        streamed_text=attempt_result.streamed_text,
        text_after_tools=attempt_result.text_after_tools,
        artifact_events=artifact_events,
    )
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


async def _stream_agent_attempt(
    agent: Any,
    *,
    messages: list[dict[str, Any]],
    context: AgentRunContext,
    sequencer: RunEventSequencer,
    publish_event: PublishEvent,
    model_stream_idle_timeout_seconds: float = 0.0,
    model_output_idle_timeout_seconds: float = 0.0,
    langgraph_recursion_limit: int = 1000,
    run_config: dict[str, Any] | None = None,
    resume_from_checkpoint: bool = False,
    progress_detector: ProgressStallDetector | None = None,
    attempt_ledger: AttemptLedger | None = None,
    execute_runtime_image_digest: str = "",
    primary_model_id: str = "",
    primary_provider_id: str = "",
    trace_lens_inputs_enabled: bool = False,
    trace_surface: dict[str, Any] | None = None,
) -> TurnResult:
    response_parts: list[str] = []
    post_tool_response_parts: list[str] = []
    final_state: dict[str, Any] | None = None
    tool_names_by_call_id: dict[str, str] = {}
    config = run_config or {"recursion_limit": max(1, int(langgraph_recursion_limit))}
    notes_content_boundary = note_access_from_selection_context(context.selection_context).enabled
    # Thinking deltas never reach the graph event stream (the content-block
    # translation drops them), so a callback handler taps the raw model chunks
    # and publishes coalesced trace.reasoning.delta events.
    reasoning_streamer = ReasoningEventStreamer(
        context=context,
        sequencer=sequencer,
        publish_event=publish_event,
        redact_content=notes_content_boundary,
    )
    # Run before the best-effort trace streamer so the chunk that crosses a
    # conservative malformed-generation threshold is never published as
    # trustworthy reasoning.  ``raise_error=True`` on this callback aborts the
    # provider turn and enters the bounded recovery path below.
    reasoning_quality_guard = ReasoningQualityGuard()
    visible_protocol_guard = ProtocolLeakGuard()
    trace_input_callback: TraceLensInputCallback | None = None
    if trace_lens_inputs_enabled and not notes_content_boundary:
        try:
            trace_input_callback = TraceLensInputCallback()
        except Exception:
            # Best-effort local diagnostics must never affect the model stream.
            trace_input_callback = None
    trace_callbacks = [trace_input_callback] if trace_input_callback is not None else []
    config = {
        **config,
        "callbacks": [
            *(config.get("callbacks") or []),
            reasoning_quality_guard,
            reasoning_streamer,
            *trace_callbacks,
        ],
    }
    # Resuming a redelivered run: pass None so LangGraph continues from the last
    # checkpoint instead of appending the original messages again.
    if resume_from_checkpoint:
        payload = None
    else:
        payload = {"messages": messages}
    stream = await agent.astream_events(payload, config=config, context=context, version="v3")
    has_streamed_text = False
    saw_tool_event = False
    subagent_names: dict[str, str] = {}
    attempt_usage = empty_usage()
    attempt_model = ""
    attempt_finish_reason = ""
    delegation_evidence: dict[str, int] = {}
    trace_surface_attached = False
    stream_iter = stream.__aiter__()
    execute_progress_streamer = CommandProgress(
        context=context,
        sequencer=sequencer,
        publish_event=publish_event,
    )
    execute_progress_token = set_execute_progress_sink(execute_progress_streamer.emit_sync)
    loop = asyncio.get_running_loop()
    last_stream_activity_at = loop.time()
    model_output_boundary_at = last_stream_activity_at
    explicit_model_output_activity_at = 0.0
    active_tool_calls: dict[str, int] = {}

    def attempt_result(final_text: str) -> TurnResult:
        streamed_text = "".join(response_parts)
        return TurnResult(
            final_text=final_text,
            streamed_text=streamed_text,
            text_after_tools=(
                "".join(post_tool_response_parts) if saw_tool_event else streamed_text
            ),
            usage=attempt_usage,
            model=attempt_model,
            delegation=delegation_evidence,
        )

    async def prepare_recovery(
        error: AgentProgressStalledError
        | AgentStreamIdleTimeoutError
        | ModelProtocolLeakError
        | ReasoningDegenerationError,
    ) -> None:
        """Hand over what the turn produced, and the workspace, to the next turn."""
        # Leaked protocol text can be the final answer of the state: leave it out.
        leaked = isinstance(error, ModelProtocolLeakError)
        error.partial_result = attempt_result("" if leaked else answer_of_state(final_state))
        error.reasoning_chars = max(error.reasoning_chars, reasoning_streamer.observed_chars)
        error.active_tool_call = any_active(active_tool_calls)
        if error.active_tool_call:
            # A sandbox command blocks a thread, which the end of the graph does not stop.
            await asyncio.to_thread(kill_sandbox_containers_for_run, context.run_id)

    try:
        async with stream:  # leaving it stops the graph with its subagents and tools
            while True:
                try:
                    # Raw reasoning chunks reach only the callback above, not LangGraph's
                    # v3 event iterator. Await the next graph event and callback activity
                    # together so live reasoning resets liveness, while a provider socket
                    # that stays open after reasoning stops receives the shorter model-
                    # output gap bound. Active tools retain the hard all-stream ceiling.
                    event = await _next_agent_stream_event(
                        stream_iter,
                        reasoning_streamer=reasoning_streamer,
                        last_stream_activity_at=last_stream_activity_at,
                        model_output_boundary_at=model_output_boundary_at,
                        explicit_model_output_activity_at=explicit_model_output_activity_at,
                        active_tool_calls=active_tool_calls,
                        stream_idle_timeout_seconds=model_stream_idle_timeout_seconds,
                        model_output_idle_timeout_seconds=model_output_idle_timeout_seconds,
                    )
                except StopAsyncIteration:
                    break
                last_stream_activity_at = loop.time()
                if event["method"] == "lifecycle":
                    note_subagent_name(event["params"]["data"], subagent_names)
                    continue
                finished_call = finished_model_call(event)
                if finished_call is not None:
                    finish, metadata = finished_call
                    finish_reason = finish_reason_of(finish.get("metadata") or {})
                    if finish_reason:
                        attempt_finish_reason = finish_reason
                    # Every model call (coordinator + subagents) reports its own usage;
                    # sum them for the attempt-level total.
                    usage = _normalize_usage_counts(finish.get("usage"))
                    if usage is None:
                        continue
                    model_name = str(metadata.get("ls_model_name") or "")
                    provider_name = str(metadata.get("ls_provider") or "")
                    if primary_provider_id and (not model_name or model_name == primary_model_id):
                        # LangChain's ls_provider identifies its generic transport (or
                        # is absent for v3/vLLM). The worker-owned provider identity is
                        # the release evidence for the instantiated primary endpoint.
                        provider_name = primary_provider_id
                    usage_event_id = _usage_event_id(context, event)
                    usage_event = with_usage_scope(
                        normalize_token_usage(
                            context,
                            usage,
                            model=model_name,
                            provider=provider_name,
                            usage_event_id=usage_event_id,
                        ),
                        event,
                        subagent_names,
                    )
                    if trace_input_callback is not None:
                        logical_input = trace_input_callback.take_exact_match(
                            metadata,
                            logical_call_id=usage_event_id,
                        )
                        if logical_input is not None:
                            try:
                                attached = attach_trace_lens_metadata(
                                    usage_event,
                                    logical_model_input=logical_input,
                                    agent_configuration=(
                                        trace_surface
                                        if trace_surface and not trace_surface_attached
                                        else None
                                    ),
                                )
                            except Exception:
                                attached = False
                            trace_surface_attached = trace_surface_attached or (
                                attached and bool(trace_surface)
                            )
                    usage_event = sequencer.stamp(usage_event)
                    await publish_event(usage_event)
                    attempt_usage["input_tokens"] += usage["input_tokens"]
                    attempt_usage["output_tokens"] += usage["output_tokens"]
                    attempt_usage["total_tokens"] += usage["total_tokens"]
                    if not attempt_model:
                        attempt_model = model_name
                    if not namespace_of(event):
                        explicit_model_output_activity_at = last_stream_activity_at
                    continue
                tool_event = tool_event_of(context, event, tool_names_by_call_id)
                if tool_event is not None:
                    tool_event = with_runtime_image(
                        tool_event,
                        execute_runtime_image_digest,
                    )
                    tool_event = with_tool_scope(tool_event, event, subagent_names)
                    tool_event = with_failed_delegation(tool_event)
                    track_delegation(delegation_evidence, tool_event)
                    track_active_call(active_tool_calls, tool_event)
                    model_output_boundary_at = last_stream_activity_at
                    tool_payload = tool_event.get("payload")
                    tool_status = (
                        str(tool_payload.get("status") or "").strip().lower()
                        if isinstance(tool_payload, dict)
                        else ""
                    )
                    # A tool may legitimately run longer than the short model-output
                    # deadline. Once the final active tool terminates, however, the
                    # coordinator owes another model event; arm the short deadline at
                    # that boundary so a provider that goes dead-open immediately
                    # after tool completion cannot fall back to the one-hour ceiling.
                    explicit_model_output_activity_at = (
                        last_stream_activity_at
                        if tool_status in {"completed", "failed", "error", "canceled"}
                        and not any_active(active_tool_calls)
                        else 0.0
                    )
                    await publish_event(sequencer.stamp(tool_event))
                    execute_progress_streamer.bind_tool_event(tool_event)
                    saw_tool_event = True
                    # A bookkeeping call (marking todos done after writing the report)
                    # must not wipe answer text the model already streamed.
                    if tool_name_of(tool_event) not in BOOKKEEPING_TOOLS:
                        post_tool_response_parts = []
                    if progress_detector is not None:
                        observation = progress_detector.observe(tool_event)
                        if observation is not None:
                            if attempt_ledger is not None and (
                                observation.stagnant_repeat or observation.error_preview
                            ):
                                attempt_ledger.record(
                                    scope=observation.scope,
                                    command_preview=observation.command_preview,
                                    kind=(
                                        "stagnant_repeat"
                                        if observation.stagnant_repeat
                                        else "error"
                                    ),
                                    detail=observation.error_preview,
                                )
                            if observation.verdict is not None:
                                raise AgentProgressStalledError(observation.verdict)
                    continue
                subagent_event = subagent_text_event(context, event, subagent_names)
                if subagent_event is not None:
                    model_output_boundary_at = last_stream_activity_at
                    # A completed subagent message is also a coordinator handoff
                    # boundary. Active task tools still suppress the short deadline;
                    # otherwise the coordinator must resume within the bounded gap.
                    explicit_model_output_activity_at = last_stream_activity_at
                    await publish_event(sequencer.stamp(subagent_event))
                    continue
                if namespace_of(event):
                    continue
                values_state = state_of(event)
                if values_state is not None:
                    final_state = values_state
                    explicit_model_output_activity_at = last_stream_activity_at
                    finish_reason = finish_reason_of_state(values_state)
                    if finish_reason:
                        attempt_finish_reason = finish_reason
                    continue
                text = new_text(event)
                if not text:
                    continue
                explicit_model_output_activity_at = last_stream_activity_at
                if is_context_summary(event):
                    continue
                text = visible_protocol_guard.feed(text)
                if not text:
                    continue
                if not has_streamed_text and not text.strip():
                    continue
                if text.strip():
                    has_streamed_text = True
                response_parts.append(text)
                post_tool_response_parts.append(text)
                await publish_event(sequencer.stamp(normalize_message_delta(context, text)))

        trailing_text = visible_protocol_guard.finish()
        if trailing_text and (has_streamed_text or trailing_text.strip()):
            response_parts.append(trailing_text)
            post_tool_response_parts.append(trailing_text)
            await publish_event(sequencer.stamp(normalize_message_delta(context, trailing_text)))
        final_text = answer_of_state(final_state)
        visible_protocol_guard.validate(final_text)
    except APIConnectionError as exc:
        # A dropped connection takes the recovery of one that went silent.
        disconnected = ModelStreamDisconnectedError()
        await prepare_recovery(disconnected)
        raise disconnected from exc
    except (
        AgentProgressStalledError,
        AgentStreamIdleTimeoutError,
        ModelProtocolLeakError,
        ReasoningDegenerationError,
    ) as exc:
        await prepare_recovery(exc)
        raise
    finally:
        # The pending reasoning text goes out before any later event of the run.
        await reasoning_streamer.aclose()
        await _close_execute_progress_context(execute_progress_streamer, execute_progress_token)
        if trace_input_callback is not None:
            trace_input_callback.clear()

    result = attempt_result(final_text)
    if not result.final_text.strip() and not result.streamed_text.strip():
        await publish_event(
            sequencer.stamp(
                _empty_model_terminal_trace(
                    context,
                    finish_reason=attempt_finish_reason,
                    reasoning_chars=reasoning_streamer.observed_chars,
                    saw_tool_event=saw_tool_event,
                )
            )
        )
    return result


def _empty_model_terminal_trace(
    context: AgentRunContext,
    *,
    finish_reason: str,
    reasoning_chars: int,
    saw_tool_event: bool,
) -> dict[str, Any]:
    if saw_tool_event:
        output_classification = "tool_only"
    elif reasoning_chars > 0:
        output_classification = "reasoning_only"
    else:
        output_classification = "empty"
    payload: dict[str, Any] = {
        "output_classification": output_classification,
        "reasoning_observed": reasoning_chars > 0,
        "reasoning_char_count": max(0, int(reasoning_chars)),
        "visible_response_observed": False,
        "tool_event_observed": saw_tool_event,
    }
    if finish_reason:
        payload["finish_reason"] = finish_reason
    return RunEvent(
        run_id=context.run_id,
        thread_id=context.thread_id,
        event_kind=EventKind.TRACE_MODEL_TERMINAL,
        event_type="trace",
        node_name="model",
        agent_role="coordinator",
        level="warning",
        message="",
        payload=payload,
    ).to_dict()


def _model_output_idle_anchor(
    reasoning_streamer: ReasoningEventStreamer,
    *,
    model_output_boundary_at: float,
    explicit_model_output_activity_at: float,
) -> float:
    candidates = [explicit_model_output_activity_at]
    reasoning_activity_at = reasoning_streamer.last_observed_monotonic
    if reasoning_activity_at > model_output_boundary_at:
        candidates.append(reasoning_activity_at)
    return max(candidates)


async def _next_agent_stream_event(
    stream_iter: Any,
    *,
    reasoning_streamer: ReasoningEventStreamer,
    last_stream_activity_at: float,
    model_output_boundary_at: float,
    explicit_model_output_activity_at: float,
    active_tool_calls: dict[str, int],
    stream_idle_timeout_seconds: float,
    model_output_idle_timeout_seconds: float,
) -> Any:
    """Await one v3 event while treating raw reasoning as liveness.

    LangGraph does not yield reasoning deltas, so a plain ``wait_for`` around
    ``__anext__`` cannot distinguish an actively thinking model from a dead-
    open provider socket. The callback stream supplies a rate-limited activity
    signal and exact last-token timestamp. A short post-output deadline applies
    only outside active tools; the hard all-stream deadline remains the backstop
    for silent tools and providers that never emit any output.
    """

    loop = asyncio.get_running_loop()
    next_event_task = asyncio.create_task(stream_iter.__anext__())
    reasoning_version = reasoning_streamer.activity_version
    reasoning_activity_task: asyncio.Task[int] | None = None
    try:
        while True:
            now = loop.time()
            hard_activity_at = max(
                last_stream_activity_at,
                reasoning_streamer.last_observed_monotonic,
            )
            output_activity_at = _model_output_idle_anchor(
                reasoning_streamer,
                model_output_boundary_at=model_output_boundary_at,
                explicit_model_output_activity_at=explicit_model_output_activity_at,
            )
            deadlines: list[float] = []
            if stream_idle_timeout_seconds > 0:
                deadlines.append(hard_activity_at + stream_idle_timeout_seconds)
            output_guard_active = (
                model_output_idle_timeout_seconds > 0
                # A terminal tool/subagent boundary deliberately arms the
                # deadline at that exact timestamp; ordinary pre-output state
                # keeps the activity anchor at zero.
                and output_activity_at >= model_output_boundary_at
                and not any_active(active_tool_calls)
            )
            if output_guard_active:
                deadlines.append(output_activity_at + model_output_idle_timeout_seconds)

            if not deadlines and model_output_idle_timeout_seconds <= 0:
                return await next_event_task

            timeout = max(0.0, min(deadlines) - now) if deadlines else None
            reasoning_activity_task = asyncio.create_task(
                reasoning_streamer.wait_for_activity_after(reasoning_version)
            )
            done, _ = await asyncio.wait(
                {next_event_task, reasoning_activity_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if next_event_task in done:
                await _cancel_agent_stream_wait_task(reasoning_activity_task)
                reasoning_activity_task = None
                return next_event_task.result()
            if reasoning_activity_task in done:
                reasoning_version = reasoning_activity_task.result()
                reasoning_activity_task = None
                continue

            await _cancel_agent_stream_wait_task(reasoning_activity_task)
            reasoning_activity_task = None
            now = loop.time()
            output_activity_at = _model_output_idle_anchor(
                reasoning_streamer,
                model_output_boundary_at=model_output_boundary_at,
                explicit_model_output_activity_at=explicit_model_output_activity_at,
            )
            if (
                model_output_idle_timeout_seconds > 0
                and output_activity_at >= model_output_boundary_at
                and not any_active(active_tool_calls)
                and now - output_activity_at >= model_output_idle_timeout_seconds
            ):
                raise AgentStreamIdleTimeoutError(
                    model_output_idle_timeout_seconds,
                    idle_scope="model_output",
                )
            hard_activity_at = max(
                last_stream_activity_at,
                reasoning_streamer.last_observed_monotonic,
            )
            if (
                stream_idle_timeout_seconds > 0
                and now - hard_activity_at >= stream_idle_timeout_seconds
            ):
                raise AgentStreamIdleTimeoutError(stream_idle_timeout_seconds)
    finally:
        await _cancel_agent_stream_wait_task(reasoning_activity_task)
        await _cancel_agent_stream_wait_task(next_event_task)


async def _cancel_agent_stream_wait_task(task: asyncio.Task[Any] | None) -> None:
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, StopAsyncIteration):
        pass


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


def _normalize_usage_counts(meta: Any) -> dict[str, int] | None:
    """Coerce a ``{input,output,total}_tokens`` mapping to non-negative ints."""
    if not isinstance(meta, dict):
        return None
    input_tokens = _coerce_int(meta.get("input_tokens"))
    output_tokens = _coerce_int(meta.get("output_tokens"))
    total_tokens = _coerce_int(meta.get("total_tokens"))
    if total_tokens <= 0:
        total_tokens = input_tokens + output_tokens
    if input_tokens <= 0 and output_tokens <= 0 and total_tokens <= 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _usage_event_id(context: AgentRunContext, event: dict[str, Any]) -> str:
    # LangGraph's checkpoint namespace is unique per model step within a run, so
    # it is a stable dedup key across NATS redelivery and checkpoint resume (the
    # control plane and UI both dedup on usage_event_id). A step that has to
    # shorten its context first makes two calls.
    _, metadata = event["params"]["data"]
    step = metadata["langgraph_checkpoint_ns"]
    if is_context_summary(event):
        step = f"{step}:summary"
    return f"{context.run_id}:model:{_stable_id_component(step)}"


def _stable_id_component(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]+", "-", text).strip("-")
    if cleaned and len(cleaned) <= 96:
        return cleaned
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
    return digest


def _coerce_int(value: Any) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return 0
    return result if result > 0 else 0


def _usage_from_prior_payload(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return empty_usage()
    input_tokens = _coerce_int(value.get("input_tokens"))
    output_tokens = _coerce_int(value.get("output_tokens"))
    total_tokens = _coerce_int(value.get("total_tokens"))
    if total_tokens <= 0:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _run_usage_payload(run_usage: dict[str, int], model: str) -> dict[str, Any] | None:
    input_tokens = int(run_usage.get("input_tokens", 0))
    output_tokens = int(run_usage.get("output_tokens", 0))
    total_tokens = int(run_usage.get("total_tokens", 0))
    if total_tokens <= 0:
        total_tokens = input_tokens + output_tokens
    if total_tokens <= 0 and input_tokens <= 0 and output_tokens <= 0:
        return None
    payload: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    if model:
        payload["model"] = model
    return payload
