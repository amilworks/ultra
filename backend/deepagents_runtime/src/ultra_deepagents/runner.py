from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import mimetypes
import re
import shutil
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from openai import APIConnectionError
from PIL import Image, UnidentifiedImageError

from ultra_deepagents.agent import (
    attempt_ledger_path,
    build_research_agent,
    is_rigor_intelligence,
    looks_dynamical_system_rigor_goal,
    request_classification_text,
    resolve_user_memory_root,
)
from ultra_deepagents.checkpointing import (
    CheckpointRunState,
    CheckpointStateUnavailableError,
    checkpoint_run_state,
    run_graph_config,
)
from ultra_deepagents.code_execution.cleanup import cleanup_expired_code_workspaces
from ultra_deepagents.code_execution.docker import resolve_docker_image_id
from ultra_deepagents.code_execution.progress import (
    ExecuteProgressEvent,
    reset_execute_progress_sink,
    set_execute_progress_sink,
)
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import authorize_steer_files, stage_uploaded_files
from ultra_deepagents.evaluation_profiles import (
    EVALUATION_PROFILE_EVENT_KIND,
    EVALUATION_SURFACE_EVENT_KIND,
    EvaluationProfileError,
    build_evaluation_profile_attestation,
    build_evaluation_surface_attestation,
    evaluation_artifact_dir,
    evaluation_profile_policy,
    evaluation_workspace_dir,
    goal_only_messages,
    materialize_evaluation_profile_attestation,
    materialize_evaluation_surface_attestation,
)
from ultra_deepagents.events import (
    RunEvent,
    normalize_artifact_created,
    normalize_message_delta,
    normalize_run_completed,
    normalize_run_failed,
    normalize_subagent_message_delta,
    normalize_token_usage,
    normalize_tool_call,
    normalize_tool_call_progress,
)
from ultra_deepagents.model import (
    RESPONSE_PHASES,
    arm_thinking_fallback,
    assistant_answer_text,
    build_chat_model,
    content_block_text,
    reset_thinking_fallback,
    thinking_fallback_armed,
)
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.notes.tools import NOTE_TOOL_NAMES
from ultra_deepagents.papers.tools import (
    ingest_arxiv_pdf,
    ingest_pdf_file,
    normalize_arxiv_id,
    paper_id_from_pdf_path,
)
from ultra_deepagents.progress_guard import (
    AttemptLedger,
    ProgressStallDetector,
    ProgressStallVerdict,
)
from ultra_deepagents.reasoning_stream import (
    ReasoningDegenerationError,
    ReasoningEventStreamer,
    ReasoningQualityGuard,
)
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.steering import (
    STEER_CONTENT_PREFIX,
    build_steering_inbox,
    steer_agent_content,
    steer_file_ids,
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

PublishEvent = Callable[[dict[str, Any]], Awaitable[None]]
logger = logging.getLogger(__name__)

ASYNC_TASK_TOOL_NAMES = {
    "start_async_task",
    "check_async_task",
    "update_async_task",
    "cancel_async_task",
    "list_async_tasks",
}
ASYNC_FAILURE_STATUSES = {"error", "failed", "failure", "timeout", "interrupted"}


class RunEventSequencer:
    """Single per-run monotonic source_sequence allocator.

    Every event a run emits — streamed model output AND worker-side lifecycle
    events (heartbeats, completed/failed/canceled/skipped) — must draw its
    sequence from ONE of these so the control plane's per-run source_sequence
    stays gapless and collision-free. Two separate counters would eventually
    assign the same number to two different events, which the control plane's
    UNIQUE(run_id, source_sequence) index rejects (and, under the strict
    partition consumer, wedges ingest). ``next_sequence`` is safe to call from
    concurrent coroutines because it never awaits: asyncio runs it to
    completion atomically on the single event-loop thread.
    """

    def __init__(self, run_id: str, *, start: int = 0) -> None:
        self.run_id = run_id
        # On resume the worker seeds ``start`` above the run's already-persisted
        # events so resumed event ids never collide with (and get deduped
        # against) the original partial run's events.
        self.sequence = max(0, int(start))

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def stamp(self, event: dict[str, Any]) -> dict[str, Any]:
        seq = self.next_sequence()
        stamped = dict(event)
        stamped.setdefault("sequence", seq)
        stamped.setdefault("event_id", f"evt_{self.run_id}_{seq:06d}")
        return stamped


class ExecuteProgressEventStreamer:
    """Publishes sandbox stdout/stderr progress from execute worker threads.

    Docker execution runs below LangGraph's tool stream, usually inside
    ``asyncio.to_thread``. The backend can see partial stdout before the tool
    completes, but durable run events must still be stamped and published on the
    event loop that owns the run sequencer.
    """

    def __init__(
        self, *, context: Any, sequencer: RunEventSequencer, publish_event: PublishEvent
    ) -> None:
        self._context = context
        self._sequencer = sequencer
        self._publish_event = publish_event
        self._loop = asyncio.get_running_loop()
        self._redact_content = note_access_from_selection_context(
            getattr(context, "selection_context", None)
        ).enabled
        self._closed = False
        self._active_execute_payload: dict[str, Any] | None = None

    def emit_sync(self, progress: ExecuteProgressEvent) -> None:
        if self._closed:
            return
        future = asyncio.run_coroutine_threadsafe(self._publish(progress), self._loop)
        try:
            future.result(timeout=2)
        except Exception:
            logger.warning(
                "Execute progress publish failed; continuing run without progress event.",
                extra={"run_id": getattr(self._context, "run_id", "")},
                exc_info=True,
            )

    async def aclose(self) -> None:
        self._closed = True

    def bind_tool_event(self, tool_event: dict[str, Any]) -> None:
        payload = tool_event.get("payload")
        if not isinstance(payload, dict):
            return
        tool_name = str(payload.get("tool_name") or "").strip()
        if tool_name != "execute":
            return
        status = str(payload.get("status") or "").strip().lower()
        if status == "started":
            self._active_execute_payload = {
                "tool_call_id": payload.get("tool_call_id"),
                "task_id": tool_event.get("task_id"),
                "scope_id": tool_event.get("scope_id"),
                "agent_role": tool_event.get("agent_role"),
            }
        elif status in {"completed", "failed", "error"}:
            self._active_execute_payload = None

    async def _publish(self, progress: ExecuteProgressEvent) -> None:
        active_payload = self._active_execute_payload
        if not active_payload:
            return
        payload = (
            {
                "redacted": True,
                "progress_kind": "output",
                "progress_index": int(progress.progress_index),
            }
            if self._redact_content
            else _execute_progress_payload(progress)
        )
        if active_payload.get("tool_call_id"):
            payload["tool_call_id"] = active_payload["tool_call_id"]
        event = normalize_tool_call_progress(self._context, payload)
        if active_payload.get("task_id"):
            event["task_id"] = active_payload["task_id"]
        if active_payload.get("scope_id"):
            event["scope_id"] = active_payload["scope_id"]
        if active_payload.get("agent_role"):
            event["agent_role"] = active_payload["agent_role"]
        stamped = self._sequencer.stamp(event)
        allocated_sequence = stamped.get("sequence")
        try:
            await self._publish_event(stamped)
        except Exception:
            if (
                isinstance(allocated_sequence, int)
                and self._sequencer.sequence == allocated_sequence
            ):
                self._sequencer.sequence = allocated_sequence - 1
            raise


async def _close_execute_progress_context(
    streamer: ExecuteProgressEventStreamer,
    token: Any,
) -> None:
    reset_execute_progress_sink(token)
    await streamer.aclose()


def _execute_progress_payload(progress: ExecuteProgressEvent) -> dict[str, Any]:
    command_hash = hashlib.sha256(progress.command.encode("utf-8")).hexdigest()
    return {
        "command_preview": _payload_preview_text(progress.command),
        "command_hash": f"sha256:{command_hash}",
        "progress_kind": "output",
        "stream": progress.stream,
        "text": progress.text,
        "elapsed_seconds": round(float(progress.elapsed_seconds), 3),
        "output_size_chars": int(progress.output_size_chars),
        "progress_index": int(progress.progress_index),
        "suppressed_line_count": int(progress.suppressed_line_count),
    }


def _empty_token_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


@dataclass(frozen=True)
class AgentAttemptResult:
    final_response_text: str
    streamed_response_text: str
    post_tool_streamed_response_text: str
    usage: dict[str, int] = field(default_factory=_empty_token_usage)
    model: str = ""
    delegation: dict[str, int] = field(default_factory=dict)
    has_response_phase: bool = False

    def response_text(self, artifact_events: list[dict[str, Any]]) -> str:
        # The raw stream includes commentary. A phased transcript identifies
        # which text the provider delivered as the answer. Stall recovery and
        # continuations replay this text as the attempt's answer and stitch it
        # into the persisted one, so commentary never stands in for it here;
        # only terminal assembly falls back to commentary, as a last resort.
        if self.has_response_phase:
            if self.final_response_text.strip():
                return self.final_response_text
            return _fallback_response_from_artifacts(artifact_events)
        return _choose_response_text(
            final_response_text=self.final_response_text,
            streamed_response_text=self.streamed_response_text,
            post_tool_streamed_response_text=self.post_tool_streamed_response_text,
            artifact_events=artifact_events,
        )


class CheckpointReconciliationPendingError(RuntimeError):
    """A restored run must wait for terminal/checkpoint authority to converge."""


class AgentStreamIdleTimeoutError(TimeoutError):
    def __init__(self, timeout_seconds: float, *, idle_scope: str = "stream") -> None:
        super().__init__(
            f"Deep Agents stream produced no events for {timeout_seconds:g}s "
            "while waiting for the model."
        )
        self.timeout_seconds = timeout_seconds
        self.idle_scope = idle_scope
        self.partial_result: AgentAttemptResult | None = None
        self.reasoning_chars = 0
        self.active_tool_call = False


class ModelStreamDisconnectedError(AgentStreamIdleTimeoutError):
    """The provider connection dropped mid-stream (httpx ReadError et al.).

    Subclasses the idle-timeout error so the identical bounded recovery lane
    applies (budget ``model_stream_idle_max_recoveries``): a disconnect is the
    loud variant of a dead-open stream, and failing the whole run for one
    transient TCP reset wastes every completed tool result. Observed live
    2026-08-16: one mid-generation ``httpx.ReadError`` -> ``APIConnectionError``
    failed an otherwise healthy run while a concurrent run on the same
    endpoint finished normally.
    """

    def __init__(self) -> None:
        super().__init__(0.0, idle_scope="model_disconnect")


class ModelProtocolLeakError(RuntimeError):
    """Provider control syntax escaped its parser as assistant-visible text."""

    def __init__(self, *, protocol: str, signal: str) -> None:
        super().__init__(
            "Deep Agents model output contained malformed internal tool protocol text."
        )
        self.protocol = protocol
        self.signal = signal
        self.partial_result: AgentAttemptResult | None = None
        self.reasoning_chars = 0
        self.active_tool_call = False


_DEEPSEEK_DSML_MARKERS = ("<｜DSML｜", "</｜DSML｜", "<|DSML|", "</|DSML|")

# Under collapse the model also emits the SAME tool markup with the DSML
# prefix dropped — observed in production as floods of bare
# "<invoke name=…>" / "</invoke>" / "</tool_calls>" lines in the visible
# answer. A single quoted tag is legitimate prose (a user may ask about tool
# syntax), so bare markup only trips on sustained density inside a sliding
# window, mirroring the reasoning-quality guard's philosophy: require a local
# pathology, never an isolated stylistic occurrence.
_BARE_TOOL_MARKUP_RE = re.compile(
    r"</?(?:invoke|tool_calls|tool)(?:\s+[a-z_]+=\"[^\"]*\")*\s*>",
    flags=re.IGNORECASE,
)
_BARE_MARKUP_WINDOW_CHARS = 2048
_BARE_MARKUP_MIN_TAGS = 6
_BARE_MARKUP_MIN_DENSITY = 0.25


class _VisibleModelProtocolGuard:
    """Quarantine split control-token prefixes before message publication.

    vLLM's DeepSeek tool parser normally converts DSML into structured tool
    calls. If the model emits an invalid opening/closing sequence, vLLM passes
    the protocol through as ordinary content. Chunks can split inside a marker,
    so keep only the longest possible marker prefix and release all other text.
    Bare (prefix-dropped) tool markup is detected by window density instead.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._window = ""

    def _check_bare_markup(self, released: str) -> None:
        if not released:
            return
        self._window = (self._window + released)[-_BARE_MARKUP_WINDOW_CHARS:]
        matches = _BARE_TOOL_MARKUP_RE.findall(self._window)
        if len(matches) < _BARE_MARKUP_MIN_TAGS:
            return
        markup_chars = sum(len(m) for m in matches)
        if markup_chars / max(1, len(self._window)) >= _BARE_MARKUP_MIN_DENSITY:
            raise ModelProtocolLeakError(
                protocol="bare_tool_markup",
                signal="tool_markup_flood",
            )

    def feed(self, text: str) -> str:
        candidate = self._pending + text
        if any(marker in candidate for marker in _DEEPSEEK_DSML_MARKERS):
            raise ModelProtocolLeakError(
                protocol="deepseek_dsml",
                signal="deepseek_dsml_control_token",
            )
        keep = 0
        for marker in _DEEPSEEK_DSML_MARKERS:
            max_prefix = min(len(candidate), len(marker) - 1)
            for prefix_length in range(max_prefix, 0, -1):
                if candidate.endswith(marker[:prefix_length]):
                    keep = max(keep, prefix_length)
                    break
        if keep:
            safe = candidate[:-keep]
            self._pending = candidate[-keep:]
            self._check_bare_markup(safe)
            return safe
        self._pending = ""
        self._check_bare_markup(candidate)
        return candidate

    def finish(self) -> str:
        pending = self._pending
        self._pending = ""
        return pending

    @staticmethod
    def validate(text: str) -> None:
        if any(marker in text for marker in _DEEPSEEK_DSML_MARKERS):
            raise ModelProtocolLeakError(
                protocol="deepseek_dsml",
                signal="deepseek_dsml_control_token",
            )
        # Whole-text density check for the prefix-dropped variant: applied to
        # complete (non-streamed) visible text with the same thresholds, using
        # the worst window rather than the full-document average so a long
        # valid answer cannot dilute a trailing markup flood.
        text_tail_start = 0
        while text_tail_start < len(text):
            window = text[text_tail_start : text_tail_start + _BARE_MARKUP_WINDOW_CHARS]
            matches = _BARE_TOOL_MARKUP_RE.findall(window)
            if len(matches) >= _BARE_MARKUP_MIN_TAGS:
                markup_chars = sum(len(m) for m in matches)
                if markup_chars / max(1, len(window)) >= _BARE_MARKUP_MIN_DENSITY:
                    raise ModelProtocolLeakError(
                        protocol="bare_tool_markup",
                        signal="tool_markup_flood",
                    )
            text_tail_start += _BARE_MARKUP_WINDOW_CHARS // 2


class AgentProgressStalledError(RuntimeError):
    """Within-turn livelock: consecutive sandbox executes repeated already-seen
    commands with unchanged output (see progress_guard). Carries the partial
    attempt result so the recovery arm keeps everything produced so far — the
    guard ends the TURN, never the run."""

    def __init__(
        self,
        verdict: ProgressStallVerdict,
        partial_result: AgentAttemptResult,
    ) -> None:
        super().__init__(
            f"Deep Agents turn stalled: {verdict.stall_count} consecutive sandbox "
            "executions repeated earlier commands with unchanged output."
        )
        self.verdict = verdict
        self.partial_result = partial_result


class AgentEmptyResponseError(RuntimeError):
    """A visible run exhausted bounded recovery without producing an answer."""

    def __init__(self) -> None:
        super().__init__(
            "Deep Agents completed without a user-visible response after bounded recovery."
        )


def _extract_arxiv_references(*, goal: str, messages: list[dict[str, Any]]) -> list[str]:
    """Extract unique arXiv IDs/URLs from a run goal and transcript messages."""
    texts = [goal]
    for message in messages:
        texts.extend(_message_text_fragments(message.get("content")))
    combined = "\n".join(text for text in texts if text)
    candidates: list[str] = []
    candidates.extend(
        match.group(0)
        for match in re.finditer(
            r"https?://(?:www\.)?(?:export\.)?arxiv\.org/(?:abs|pdf)/[A-Za-z0-9._/-]+(?:\.pdf)?",
            combined,
            flags=re.IGNORECASE,
        )
    )
    candidates.extend(
        match.group(1)
        for match in re.finditer(
            r"\barxiv\s*:\s*([A-Za-z-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
            combined,
            flags=re.IGNORECASE,
        )
    )
    candidates.extend(
        match.group(0)
        for match in re.finditer(r"(?<![\w./-])\d{4}\.\d{4,5}(?:v\d+)?(?![\w/-])", combined)
    )

    seen_ids: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        try:
            normalized = normalize_arxiv_id(candidate)
        except ValueError:
            continue
        if normalized in seen_ids:
            continue
        seen_ids.add(normalized)
        unique.append(candidate)
    return unique


def _preload_arxiv_papers_for_context(
    context: AgentRunContext,
    *,
    goal: str,
    messages: list[dict[str, Any]],
    cache_root: str | Path,
) -> AgentRunContext:
    references = _extract_arxiv_references(goal=goal, messages=messages)
    if not references:
        return context

    ingested: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    for reference in references:
        try:
            result = ingest_arxiv_pdf(context, reference, cache_root=cache_root)
        except Exception as exc:
            warnings.append({"source": reference, "error": str(exc)})
            continue
        ingested.append(
            {
                "paper_id": str(result.get("paper_id") or ""),
                "source": reference,
                "page_count": int(result.get("page_count") or 0),
                "chunk_count": int(result.get("chunk_count") or 0),
                "extraction_status": str(result.get("extraction_status") or "unknown"),
            }
        )

    if not ingested and not warnings:
        return context
    knowledge_context = dict(context.knowledge_context)
    existing = [
        item for item in knowledge_context.get("ingested_papers", []) if isinstance(item, dict)
    ]
    knowledge_context["ingested_papers"] = existing + ingested
    if warnings:
        knowledge_context["paper_ingest_warnings"] = warnings
    return replace(context, knowledge_context=knowledge_context)


def _preload_uploaded_pdf_papers_for_context(
    context: AgentRunContext,
    *,
    upload_roots: tuple[str | Path, ...],
    cache_root: str | Path,
) -> AgentRunContext:
    if not context.selected_file_ids:
        return context

    ingested: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    try:
        staged = stage_uploaded_files(context, upload_roots=upload_roots)
    except Exception as exc:
        warnings.append({"source": "selected_uploads", "error": str(exc)})
        staged = {"staged_files": [], "missing_file_ids": []}

    for missing_file_id in staged.get("missing_file_ids") or []:
        warnings.append({"source": f"upload:{missing_file_id}", "error": "upload_file_missing"})

    for file_info in staged.get("staged_files") or []:
        if not isinstance(file_info, dict):
            continue
        staged_path = Path(str(file_info.get("staged_path") or ""))
        file_id = str(file_info.get("file_id") or "").strip()
        if staged_path.suffix.lower() != ".pdf":
            continue
        try:
            result = ingest_pdf_file(
                context,
                staged_path,
                paper_id=paper_id_from_pdf_path(staged_path),
                cache_root=cache_root,
                title=staged_path.name,
                source_url=f"upload:{file_id}" if file_id else "",
            )
        except Exception as exc:
            warnings.append(
                {"source": f"upload:{file_id}" if file_id else str(staged_path), "error": str(exc)}
            )
            continue
        ingested.append(
            {
                "paper_id": str(result.get("paper_id") or ""),
                "source": f"upload:{file_id}" if file_id else str(staged_path),
                "page_count": int(result.get("page_count") or 0),
                "chunk_count": int(result.get("chunk_count") or 0),
                "extraction_status": str(result.get("extraction_status") or "unknown"),
            }
        )

    if not ingested and not warnings:
        return context
    knowledge_context = dict(context.knowledge_context)
    existing = [
        item for item in knowledge_context.get("ingested_papers", []) if isinstance(item, dict)
    ]
    knowledge_context["ingested_papers"] = _dedupe_ingested_papers(existing + ingested)
    if warnings:
        existing_warnings = [
            item
            for item in knowledge_context.get("paper_ingest_warnings", [])
            if isinstance(item, dict)
        ]
        knowledge_context["paper_ingest_warnings"] = existing_warnings + warnings
    return replace(context, knowledge_context=knowledge_context)


def _dedupe_ingested_papers(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for paper in papers:
        paper_id = str(paper.get("paper_id") or "").strip()
        key = paper_id or str(paper.get("source") or "").strip()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        deduped.append(paper)
    return deduped


def _message_text_fragments(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if isinstance(item, dict):
                fragments.extend(_message_text_fragments(item.get("text") or item.get("content")))
            else:
                fragments.extend(_message_text_fragments(item))
        return fragments
    if isinstance(content, dict):
        return _message_text_fragments(content.get("text") or content.get("content"))
    return []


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
    evaluation_policy = evaluation_profile_policy(job.evaluation_profile)
    effective_messages, quarantined_history_message_count = (
        _effective_job_messages_with_diagnostics(job)
    )
    workspace_dir = (
        evaluation_workspace_dir(
            workspace_root,
            evaluation_policy.name,
            job.run_id,
        )
        if evaluation_policy is not None
        else workspace_root / job.run_id
    )
    artifact_root = Path(settings.artifact_root).expanduser()
    artifact_dir = (
        evaluation_artifact_dir(
            artifact_root,
            evaluation_policy.name,
            job.run_id,
        )
        if evaluation_policy is not None
        else artifact_root / job.run_id
    )
    # Opportunistically reclaim expired scratch workspaces before creating this
    # run's. Best-effort: never fail a run because retention GC could not run.
    if settings.workspace_retention_seconds > 0:
        try:
            await asyncio.to_thread(
                cleanup_expired_code_workspaces,
                root_dir=workspace_root,
                retention_seconds=settings.workspace_retention_seconds,
            )
        except Exception:
            pass
    evaluation_attestation: dict[str, Any] | None = None
    if evaluation_policy is not None:
        evaluation_attestation = build_evaluation_profile_attestation(
            profile=evaluation_policy.name,
            run_id=job.run_id,
            thread_id=job.thread_id,
            user_id=job.user_id,
            goal=effective_messages[0]["content"],
            provided_message_count=len(job.messages),
        )
        await asyncio.to_thread(
            materialize_evaluation_profile_attestation,
            memory_root=settings.memory_root,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            attestation=evaluation_attestation,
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
    if evaluation_policy is None:
        _seed_user_profile_memory(
            resolve_user_memory_root(settings, context.user_id, thread_id=context.thread_id),
            user_profile,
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
        _write_workspace_lease(context, status="running")
        if evaluation_attestation is not None:
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind=EVALUATION_PROFILE_EVENT_KIND,
                        event_type="run",
                        node_name="worker",
                        agent_role="worker",
                        level="info",
                        message="Worker enforced the trusted evaluation profile.",
                        payload=evaluation_attestation,
                    ).to_dict()
                )
            )

        if quarantined_history_message_count > 0:
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind="trace.history.quarantined",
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
                    event_kind="run.started",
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
        if evaluation_policy is None:
            context = await asyncio.to_thread(
                _preload_arxiv_papers_for_context,
                context,
                goal=job.goal,
                messages=messages,
                cache_root=Path(settings.memory_root).expanduser() / "papers",
            )
            context = await asyncio.to_thread(
                _preload_uploaded_pdf_papers_for_context,
                context,
                upload_roots=settings.rarespot_upload_roots,
                cache_root=Path(settings.memory_root).expanduser() / "papers",
            )
        evaluation_surface: dict[str, str] = {}
        trace_surface: dict[str, Any] = {}
        surface_attestation: dict[str, Any] | None = None
        # Mid-run steering: cleanroom evaluation profiles run with a sealed
        # surface, so they never grow a steering channel.
        steering_inbox = (
            build_steering_inbox(settings, run_id=context.run_id)
            if evaluation_policy is None and not notes_content_boundary
            else None
        )
        if steering_inbox is not None:
            # A fresh attempt accepts steers again: a JetStream redelivery
            # (no control-plane requeue) would otherwise inherit the crashed
            # attempt's closed finalization barrier for the whole retry.
            await steering_inbox.reopen_barrier()
        agent = _build_agent_with_optional_checkpointer(
            agent_factory,
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            context=context,
            checkpointer=checkpointer,
            surface_attestation_sink=evaluation_surface.update,
            trace_surface_sink=(
                trace_surface.update if settings.trace_lens_inputs_enabled else None
            ),
            steering_inbox=steering_inbox,
        )
        if evaluation_policy is not None and not evaluation_surface:
            if agent_factory is build_research_agent:
                raise EvaluationProfileError(
                    "production evaluation agent omitted its surface attestation"
                )
        elif evaluation_attestation is not None:
            surface_attestation = build_evaluation_surface_attestation(
                profile_attestation=evaluation_attestation,
                runtime_image_digest=sandbox_image_digest,
                surface=evaluation_surface,
                model_id=settings.openai_model,
                provider_id=settings.model_provider_id,
            )
            await asyncio.to_thread(
                materialize_evaluation_surface_attestation,
                memory_root=settings.memory_root,
                profile_attestation=evaluation_attestation,
                surface_attestation=surface_attestation,
            )
        run_config = run_graph_config(
            context.run_id, recursion_limit=settings.langgraph_recursion_limit
        )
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
        # It also leaves an existing terminal workspace lease untouched during
        # that reconciliation window instead of regressing it back to running.
        signal_event_emission_ready()
        await publish_run_prelude()

        if surface_attestation is not None:
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind=EVALUATION_SURFACE_EVENT_KIND,
                        event_type="run",
                        node_name="worker",
                        agent_role="worker",
                        level="info",
                        message="Worker sealed the constructed evaluation surface.",
                        payload=surface_attestation,
                    ).to_dict()
                )
            )

        # The sidebar title depends only on the request, so its model call runs
        # concurrently with the agent instead of extending the run; it is joined
        # right before run.completed is published.
        title_task = start_conversation_title_task(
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
                        event_kind="run.resumed",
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
        attempt_result = AgentAttemptResult(
            final_response_text="",
            streamed_response_text="",
            post_tool_streamed_response_text="",
        )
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
        run_usage_model = _first_nonempty_string(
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
                attempt_result = exc.partial_result or AgentAttemptResult(
                    final_response_text="",
                    streamed_response_text="",
                    post_tool_streamed_response_text="",
                )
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
                    attempt_result.final_response_text.strip()
                    or attempt_result.streamed_response_text.strip()
                    or attempt_result.post_tool_streamed_response_text.strip()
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
                            event_kind="trace.model.stalled",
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
                    _collect_output_artifacts,
                    context,
                    workspace_dir,
                    artifact_dir,
                    reference_text=_artifact_reference_text(attempt_result, workspace_dir),
                )
                current_response_text = attempt_result.response_text(artifact_events)
                if protocol_leaked:
                    recovery_prompt = _model_protocol_recovery_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_protocol_leak"
                    recovery_node_name = "model_protocol_recovery"
                    recovery_index = model_protocol_recoveries_used
                elif reasoning_degenerated:
                    recovery_prompt = _reasoning_degeneration_recovery_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "reasoning_degeneration"
                    recovery_node_name = "reasoning_degeneration"
                    recovery_index = model_stream_recoveries_used
                elif exc.idle_scope == "model_disconnect":
                    recovery_prompt = _model_stream_disconnect_recovery_prompt(
                        artifact_events=artifact_events,
                    )
                    recovery_reason = "model_stream_disconnect"
                    recovery_node_name = "model_stream_recovery"
                    recovery_index = model_stream_recoveries_used
                else:
                    recovery_prompt = _model_stream_idle_recovery_prompt(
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
                            event_kind="trace.message.delta",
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
                    if (
                        attempt_result.final_response_text.strip()
                        or attempt_result.post_tool_streamed_response_text.strip()
                    ):
                        continuation_answer_parts.append(current_response_text)
                messages.append({"role": "user", "content": recovery_prompt})
                continue
            except AgentProgressStalledError as exc:
                # Within-turn livelock (progress_guard): the model kept re-running
                # already-seen commands whose output never changed. End the TURN with
                # everything produced so far and either re-prompt (capped) or fall
                # through to finalize honestly with the partial results — never fail
                # the run for stalling.
                attempt_result = exc.partial_result
                resume_from_checkpoint = False
                artifact_events = await asyncio.to_thread(
                    _collect_output_artifacts,
                    context,
                    workspace_dir,
                    artifact_dir,
                    reference_text=_artifact_reference_text(attempt_result, workspace_dir),
                )
                exhausted = progress_stall_recoveries_used >= settings.progress_stall_max_recoveries
                stall_notice = (
                    _progress_stall_exhausted_notice(exc.verdict)
                    if exhausted
                    else _progress_stall_recovery_prompt(
                        verdict=exc.verdict,
                        artifact_events=artifact_events,
                    )
                )
                await publish_event(
                    sequencer.stamp(
                        RunEvent(
                            run_id=context.run_id,
                            thread_id=context.thread_id,
                            event_kind="trace.message.delta",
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
                    current_response_text = attempt_result.response_text(artifact_events)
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
                _collect_output_artifacts,
                context,
                workspace_dir,
                artifact_dir,
                reference_text=_artifact_reference_text(attempt_result, workspace_dir),
            )
            missing_kinds = [
                *_missing_requested_artifact_kinds(job, artifact_events),
                *_missing_requested_response_kinds(job, attempt_result),
                *_missing_render_proof_kinds(
                    settings,
                    artifact_events,
                    workspace_dir=workspace_dir,
                    artifact_dir=artifact_dir,
                ),
                *_missing_delegation_evidence_kinds(attempt_result),
                *_missing_rigor_contract_kinds(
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
            artifact_signature = _artifact_signature(artifact_events)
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

            current_response_text = attempt_result.response_text(artifact_events)
            continuation_prompt = _completion_continuation_prompt(
                missing_kinds=missing_kinds,
                artifact_events=artifact_events,
            )
            await publish_event(
                sequencer.stamp(
                    RunEvent(
                        run_id=context.run_id,
                        thread_id=context.thread_id,
                        event_kind="trace.message.delta",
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
                if (
                    attempt_result.final_response_text.strip()
                    or attempt_result.post_tool_streamed_response_text.strip()
                ):
                    continuation_answer_parts.append(current_response_text)
            messages.append({"role": "user", "content": continuation_prompt})
            completion_continuations_used += 1

        response_text = attempt_result.response_text(artifact_events)
        response_text = _stitch_continuation_answers(continuation_answer_parts, response_text)
        if attempt_result.has_response_phase and not response_text.strip():
            # Last resort: the run has no final_answer (e.g. an incomplete
            # response) and nothing else to deliver. Keep the commentary the user
            # already watched stream in rather than fail the run as empty.
            response_text = attempt_result.post_tool_streamed_response_text
        response_text = _link_response_artifact_paths(response_text, artifact_events)
        for artifact_event in artifact_events:
            await publish_event(sequencer.stamp(artifact_event))
        if _requires_user_visible_response(job) and not response_text.strip():
            raise AgentEmptyResponseError()
    except CheckpointReconciliationPendingError:
        # The completed graph is authoritative even when its terminal event has
        # not reached the control plane yet. Do not publish a replacement
        # failure or mutate the workspace lease into a terminal state; the
        # worker will retain the checkpoint and redeliver for reconciliation.
        _cancel_title_task(title_task)
        raise
    except asyncio.CancelledError:
        _cancel_title_task(title_task)
        _write_workspace_lease(context, status="canceled", error="canceled")
        raise
    except Exception as exc:
        _cancel_title_task(title_task)
        _write_workspace_lease(
            context,
            status="failed",
            error="notes_run_failed" if notes_content_boundary else str(exc),
        )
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

    _write_workspace_lease(context, status="succeeded")
    title_result = await resolve_conversation_title_task(
        title_task,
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


def _stitch_continuation_answers(parts: list[str], final_text: str) -> str:
    """Publish the FULL answer after continuation attempts.

    A continuation — steer barrier or completion guard — typically replies
    with an incremental addendum; the durable response must keep every
    earlier answer part it does not already contain (a model that re-emitted
    the whole thing wins).
    """
    if not parts:
        return final_text
    stitched: list[str] = []
    for part in parts:
        text = part.strip()
        if text and text not in final_text:
            stitched.append(text)
    stitched.append(final_text)
    return "\n\n".join(piece for piece in stitched if piece)


async def _steer_barrier_continuation(
    steering_inbox: Any | None,
    *,
    settings: RuntimeSettings,
    messages: list[dict[str, Any]],
    attempt_result: AgentAttemptResult,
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
                event_kind="trace.message.delta",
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
    current_response_text = attempt_result.response_text(artifact_events)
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


def _build_agent_with_optional_checkpointer(
    agent_factory: Callable[..., Any],
    settings: RuntimeSettings,
    *,
    workspace_dir: Any,
    artifact_dir: Any,
    context: AgentRunContext,
    checkpointer: Any | None,
    surface_attestation_sink: Callable[[dict[str, str]], None] | None = None,
    trace_surface_sink: Callable[[dict[str, Any]], None] | None = None,
    steering_inbox: Any | None = None,
) -> Any:
    """Build the agent, passing the checkpointer only when the factory accepts
    it so custom/test factories without that parameter still work."""
    kwargs: dict[str, Any] = {
        "workspace_dir": workspace_dir,
        "artifact_dir": artifact_dir,
        "context": context,
    }
    try:
        parameters = inspect.signature(agent_factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if checkpointer is not None:
        if "checkpointer" in parameters or accepts_var_kwargs:
            kwargs["checkpointer"] = checkpointer
    if surface_attestation_sink is not None and (
        "surface_attestation_sink" in parameters or accepts_var_kwargs
    ):
        kwargs["surface_attestation_sink"] = surface_attestation_sink
    if trace_surface_sink is not None and (
        "trace_surface_sink" in parameters or accepts_var_kwargs
    ):
        kwargs["trace_surface_sink"] = trace_surface_sink
    if steering_inbox is not None and ("steering_inbox" in parameters or accepts_var_kwargs):
        kwargs["steering_inbox"] = steering_inbox
    return agent_factory(settings, **kwargs)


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
) -> AgentAttemptResult:
    response_parts: list[str] = []
    post_tool_response_parts: list[str] = []
    final_state: dict[str, Any] | None = None
    # The values snapshot shows response phases only once a model call ends; a
    # stall during an attempt's first call leaves the stream as the only witness.
    streamed_response_phase = False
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
    visible_protocol_guard = _VisibleModelProtocolGuard()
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
    stream = _start_agent_event_stream(
        agent,
        payload,
        context=context,
        version="v3",
        config=config,
    )
    if inspect.isawaitable(stream):
        stream = await stream
    has_streamed_text = False
    saw_tool_event = False
    pending_task_subagent_names: list[str] = []
    dynamic_namespace_subagent_names: dict[str, str] = {}
    attempt_usage = _empty_token_usage()
    attempt_model = ""
    attempt_finish_reason = ""
    delegation_evidence: dict[str, int] = {}
    usage_index = 0
    trace_surface_attached = False
    stream_iter = stream.__aiter__()
    execute_progress_streamer = ExecuteProgressEventStreamer(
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
        except (
            AgentStreamIdleTimeoutError,
            ReasoningDegenerationError,
            APIConnectionError,
        ) as caught:
            if isinstance(caught, APIConnectionError):
                # Normalize a mid-stream transport drop into the idle-recovery
                # shape so the bounded recovery lane below applies unchanged.
                exc: AgentStreamIdleTimeoutError | ReasoningDegenerationError = (
                    ModelStreamDisconnectedError()
                )
                exc.__cause__ = caught
            else:
                exc = caught
            final_text, has_response_phase = _final_response_from_state(final_state)
            exc.partial_result = AgentAttemptResult(
                final_response_text=final_text,
                has_response_phase=has_response_phase or streamed_response_phase,
                streamed_response_text="".join(response_parts),
                post_tool_streamed_response_text=(
                    "".join(post_tool_response_parts) if saw_tool_event else "".join(response_parts)
                ),
                usage=dict(attempt_usage),
                model=attempt_model,
                delegation=dict(delegation_evidence),
            )
            exc.reasoning_chars = max(
                int(getattr(exc, "reasoning_chars", 0)),
                reasoning_streamer.observed_chars,
            )
            exc.active_tool_call = _has_active_tool_calls(active_tool_calls)
            # Flush pending coalesced reasoning deltas so nothing streamed
            # before the stall is lost to the recovery arm.
            await reasoning_streamer.aclose()
            await _close_execute_progress_context(
                execute_progress_streamer,
                execute_progress_token,
            )
            if trace_input_callback is not None:
                trace_input_callback.clear()
            raise exc
        last_stream_activity_at = loop.time()
        _bind_dynamic_task_namespace(
            event,
            pending_task_subagent_names,
            dynamic_namespace_subagent_names,
        )
        finish_reason = _finish_reason_from_stream_event(event)
        if finish_reason:
            attempt_finish_reason = finish_reason
        usage = _usage_from_stream_event(event)
        if usage is not None:
            # Every model call (coordinator + subagents) reports usage on its
            # ``on_chat_model_end`` event; sum them for the attempt-level total.
            model_name = _model_name_from_event(event)
            provider_name = _provider_name_from_event(event)
            if primary_provider_id and (not model_name or model_name == primary_model_id):
                # LangChain's ls_provider identifies its generic transport (or
                # is absent for v3/vLLM). The worker-owned provider identity is
                # the release evidence for the instantiated primary endpoint.
                provider_name = primary_provider_id
            usage_index += 1
            usage_event_id = _usage_event_id_from_stream_event(
                context,
                event,
                usage,
                usage_index,
            )
            usage_event = _annotate_usage_event_scope(
                normalize_token_usage(
                    context,
                    usage,
                    model=model_name,
                    provider=provider_name,
                    usage_event_id=usage_event_id,
                ),
                event,
                dynamic_namespace_subagent_names,
            )
            if trace_input_callback is not None:
                logical_input = trace_input_callback.take_exact_match(
                    event,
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
            if _is_coordinator_stream(event):
                explicit_model_output_activity_at = last_stream_activity_at
            continue
        tool_event = _tool_event_from_stream_event(context, event, tool_names_by_call_id)
        if tool_event is not None:
            tool_event = _annotate_execute_runtime_image(
                tool_event,
                execute_runtime_image_digest,
            )
            _track_task_subagent_start(tool_event, pending_task_subagent_names)
            tool_event = _annotate_tool_event_scope(
                tool_event,
                event,
                dynamic_namespace_subagent_names,
            )
            tool_event = _annotate_task_delegation_failure(tool_event)
            _track_delegation_evidence(delegation_evidence, tool_event)
            _track_active_tool_call(active_tool_calls, tool_event)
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
                and not _has_active_tool_calls(active_tool_calls)
                else 0.0
            )
            await publish_event(sequencer.stamp(tool_event))
            execute_progress_streamer.bind_tool_event(tool_event)
            saw_tool_event = True
            # A bookkeeping call (marking todos done after writing the report)
            # must not wipe answer text the model already streamed.
            if _tool_event_name(tool_event) not in _BOOKKEEPING_TOOL_NAMES:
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
                            kind=("stagnant_repeat" if observation.stagnant_repeat else "error"),
                            detail=observation.error_preview,
                        )
                    if observation.verdict is not None:
                        # Busy livelock: end the turn with everything produced so
                        # far. Flush pending reasoning deltas first so the trace
                        # stays ordered ahead of the recovery-arm warning event.
                        await reasoning_streamer.aclose()
                        await _close_execute_progress_context(
                            execute_progress_streamer,
                            execute_progress_token,
                        )
                        if trace_input_callback is not None:
                            trace_input_callback.clear()
                        final_text, has_response_phase = _final_response_from_state(final_state)
                        raise AgentProgressStalledError(
                            observation.verdict,
                            AgentAttemptResult(
                                final_response_text=final_text,
                                has_response_phase=has_response_phase or streamed_response_phase,
                                streamed_response_text="".join(response_parts),
                                post_tool_streamed_response_text="",
                                usage=attempt_usage,
                                model=attempt_model,
                                delegation=delegation_evidence,
                            ),
                        )
            continue
        subagent_event = _subagent_message_event_from_stream_event(
            context,
            event,
            dynamic_namespace_subagent_names,
        )
        if subagent_event is not None:
            model_output_boundary_at = last_stream_activity_at
            # A completed subagent message is also a coordinator handoff
            # boundary. Active task tools still suppress the short deadline;
            # otherwise the coordinator must resume within the bounded gap.
            explicit_model_output_activity_at = last_stream_activity_at
            await publish_event(sequencer.stamp(subagent_event))
            continue
        if not _is_coordinator_stream(event):
            continue
        values_state = _deepagents_values_state(event)
        if values_state is not None:
            final_state = values_state
            explicit_model_output_activity_at = last_stream_activity_at
            finish_reason = _finish_reason_from_final_state(values_state)
            if finish_reason:
                attempt_finish_reason = finish_reason
            continue
        if not streamed_response_phase:
            streamed_response_phase = _stream_event_has_response_phase(event)
        text = _stream_text_delta(event)
        if not text:
            continue
        explicit_model_output_activity_at = last_stream_activity_at
        try:
            text = visible_protocol_guard.feed(text)
        except ModelProtocolLeakError as exc:
            exc.partial_result = AgentAttemptResult(
                final_response_text="",
                streamed_response_text="".join(response_parts),
                post_tool_streamed_response_text=(
                    "".join(post_tool_response_parts) if saw_tool_event else "".join(response_parts)
                ),
                usage=dict(attempt_usage),
                model=attempt_model,
                delegation=dict(delegation_evidence),
            )
            exc.reasoning_chars = reasoning_streamer.observed_chars
            exc.active_tool_call = _has_active_tool_calls(active_tool_calls)
            await _close_agent_event_stream(stream)
            await reasoning_streamer.aclose()
            await _close_execute_progress_context(
                execute_progress_streamer,
                execute_progress_token,
            )
            if trace_input_callback is not None:
                trace_input_callback.clear()
            raise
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
    await _close_execute_progress_context(
        execute_progress_streamer,
        execute_progress_token,
    )
    await reasoning_streamer.aclose()
    if trace_input_callback is not None:
        trace_input_callback.clear()
    final_response_text, has_response_phase = _final_response_from_state(final_state)
    has_response_phase = has_response_phase or streamed_response_phase
    streamed_response_text = "".join(response_parts)
    try:
        visible_protocol_guard.validate(final_response_text)
    except ModelProtocolLeakError as exc:
        exc.partial_result = AgentAttemptResult(
            final_response_text="",
            has_response_phase=has_response_phase,
            streamed_response_text=streamed_response_text,
            post_tool_streamed_response_text=(
                "".join(post_tool_response_parts) if saw_tool_event else streamed_response_text
            ),
            usage=dict(attempt_usage),
            model=attempt_model,
            delegation=dict(delegation_evidence),
        )
        exc.reasoning_chars = reasoning_streamer.observed_chars
        exc.active_tool_call = _has_active_tool_calls(active_tool_calls)
        raise
    if not final_response_text.strip() and not streamed_response_text.strip():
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
    return AgentAttemptResult(
        final_response_text=final_response_text,
        has_response_phase=has_response_phase,
        streamed_response_text=streamed_response_text,
        post_tool_streamed_response_text=(
            "".join(post_tool_response_parts) if saw_tool_event else "".join(response_parts)
        ),
        usage=attempt_usage,
        model=attempt_model,
        delegation=delegation_evidence,
    )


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
        event_kind="trace.model.terminal",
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


def _has_active_tool_calls(active_tool_calls: dict[str, int]) -> bool:
    return any(count > 0 for count in active_tool_calls.values())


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
                and not _has_active_tool_calls(active_tool_calls)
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
                and not _has_active_tool_calls(active_tool_calls)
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


async def _close_agent_event_stream(stream: Any) -> None:
    close = getattr(stream, "aclose", None)
    if close is None:
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except RuntimeError:
        # The provider/graph may already be closing the iterator as the guard
        # aborts its current turn. The run-level recovery path owns the outcome.
        pass


def _track_active_tool_call(
    active_tool_calls: dict[str, int],
    tool_event: dict[str, Any],
) -> None:
    payload = tool_event.get("payload")
    if not isinstance(payload, dict):
        return
    tool_name = str(payload.get("tool_name") or "").strip()
    call_id = str(payload.get("tool_call_id") or "").strip()
    key = call_id or (f"anonymous:{tool_name}" if tool_name else "")
    if not key:
        return
    status = str(payload.get("status") or "").strip().lower()
    if status == "started":
        active_tool_calls[key] = active_tool_calls.get(key, 0) + 1
        return
    if status not in {"completed", "failed", "error", "canceled"}:
        return
    remaining = active_tool_calls.get(key, 0) - 1
    if remaining > 0:
        active_tool_calls[key] = remaining
    else:
        active_tool_calls.pop(key, None)


def _start_agent_event_stream(
    agent: Any,
    payload: dict[str, Any],
    *,
    context: AgentRunContext,
    version: str,
    config: dict[str, Any],
) -> Any:
    method = agent.astream_events
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return method(payload, config=config, context=context, version=version)
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if "config" in signature.parameters or accepts_var_kwargs:
        return method(payload, config=config, context=context, version=version)
    return method(payload, context=context, version=version)


def _track_delegation_evidence(evidence: dict[str, int], tool_event: dict[str, Any]) -> None:
    payload = tool_event.get("payload")
    if not isinstance(payload, dict):
        return
    tool_name = str(payload.get("tool_name") or "").strip()
    status = str(payload.get("status") or "").strip().lower()
    if tool_name == "task":
        task_failed_semantically = payload.get("delegation_failure") is True
        if status == "started":
            evidence["task_started"] = evidence.get("task_started", 0) + 1
        elif status == "completed" and not task_failed_semantically:
            evidence["task_completed"] = evidence.get("task_completed", 0) + 1
        elif status in {"failed", "error"} or task_failed_semantically:
            evidence["task_failed"] = evidence.get("task_failed", 0) + 1
    elif tool_name in ASYNC_TASK_TOOL_NAMES:
        if status == "completed" and payload.get("async_failure") is not True:
            evidence["async_completed"] = evidence.get("async_completed", 0) + 1
        elif status in {"failed", "error"} or payload.get("async_failure") is True:
            evidence["async_failed"] = evidence.get("async_failed", 0) + 1


_PROFILE_MEMORY_FIELDS = (
    ("Name", "display_name"),
    ("Title / role", "title"),
    ("Institution", "institution"),
    ("Research interests", "research_interests"),
    ("About", "bio"),
)


def _seed_user_profile_memory(memory_root: Path, profile: dict[str, Any] | None) -> None:
    """Write the user's Settings profile into app-owned ``user_profile.md``.

    Best-effort only. The agent-owned ``preferences.md`` file must not be
    overwritten here because Deep Agents can persist learned preferences there.
    """
    if not isinstance(profile, dict):
        return
    content = _format_profile_markdown(profile)
    if not content:
        return
    try:
        memory_root.mkdir(parents=True, exist_ok=True)
        (memory_root / "user_profile.md").write_text(content, encoding="utf-8")
    except OSError:
        return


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


def _write_workspace_lease(
    context: AgentRunContext,
    *,
    status: str,
    cleanup_state: str = "active",
    error: str | None = None,
) -> None:
    workspace = Path(context.workspace_root)
    workspace.mkdir(parents=True, exist_ok=True)
    lease_path = workspace / "lease.json"
    now = _utc_now()
    created_at = now
    if lease_path.exists():
        try:
            existing = json.loads(lease_path.read_text())
            if isinstance(existing, dict) and isinstance(existing.get("created_at"), str):
                created_at = existing["created_at"]
        except (OSError, json.JSONDecodeError):
            created_at = now
    lease: dict[str, Any] = {
        "run_id": context.run_id,
        "thread_id": context.thread_id,
        "user_id": context.user_id,
        "org_id": context.org_id,
        "status": status,
        "cleanup_state": cleanup_state,
        "workspace_root": context.workspace_root,
        "artifact_root": context.artifact_root,
        "created_at": created_at,
        "updated_at": now,
    }
    if error:
        lease["error"] = error
    tmp_path = lease_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(lease, indent=2, sort_keys=True))
    tmp_path.replace(lease_path)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


_ANIMATION_FRAME_RE = re.compile(
    r"(^|[_-])frames?[_-]?\d+\.(?:png|jpe?g|webp)$|^frame[_-]?\d+\.(?:png|jpe?g|webp)$",
    re.IGNORECASE,
)
# OCR/vision runs write working region crops (crop_350_450.png, crop_x5.png,
# crops/quote.png) while deciphering fine print — sandbox scratch, not
# deliverables. Promoting them buries the real figures under card noise in chat
# (same failure class as the RareSpot tiles below). "crop" must sit at a word
# boundary followed by a separator/digit/end so agriculture names (cropland_yield)
# stay collectable; a matched image is still collected when the answer or a
# report references it by name — a referenced crop is a deliberate figure.
_SCRATCH_CROP_RE = re.compile(r"(^|[_-])crop(?:s|ped)?(?=$|[_.\-\d])", re.IGNORECASE)
_SKIP_OUTPUT_DIRS = {
    ".cache",
    ".deepagents",
    "__pycache__",
    "diagnostics",
    "frames",
    "animation_frames",
    "tmp_frames",
    # RareSpot detector scratch — the CLI writes hundreds of intermediate crops/tiles under
    # the run dir (e.g. 704 stability_tiles + 176 tiles); these must NOT be registered as
    # durable Resources (they polluted the user's catalog). The deliverables — detections.csv,
    # predictions.json, report.md, the survey map, and overlays/ — live at the run root.
    "tiles",
    "stability_tiles",
    "stability_yolov5",
    "prediction_xml",
    "yolov5",
}
_SKIP_OUTPUT_FILES = {"lease.json", "run.lock", "matplotlibrc"}
_CODE_SUFFIXES = {".py", ".ipynb", ".r", ".R", ".js", ".ts", ".tsx", ".jsx", ".jl", ".m", ".sh"}
_TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".jsonl"}
_REPORT_SUFFIXES = {".md", ".txt", ".pdf", ".html"}
_MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
_MINIMUM_FIGURE_PPI = 300
_DPI_CAPABLE_FIGURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# Vector graphics are figures too. .svg/.eps are unambiguous plots; a .pdf is
# ambiguous (a matplotlib savefig OR a written report/memo), so it only counts as
# a figure when the path itself looks plot-like — otherwise it stays a "report".
# Without this, a run that saves its plots as PDF (common for publication-quality
# vector output) has zero "figure" artifacts, so a requested "figure" is deemed
# perpetually missing and the completion guard re-prompts until it hits the cap.
_VECTOR_FIGURE_SUFFIXES = {".svg", ".eps"}
_FIGURE_PATH_HINTS = ("fig", "plot", "chart", "diagram", "panel")
_MIME_TYPES_BY_SUFFIX = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".py": "text/x-python",
    ".r": "text/x-r",
    ".sh": "text/x-shellscript",
}


def _artifact_reference_text(
    attempt_result: AgentAttemptResult,
    workspace_dir: Path,
) -> str:
    """Text that 'references' workspace top-level scripts: answer + reports.

    A top-level script counts as a deliverable only when the model mentions it
    in the final answer or a written report; everything else is debugging
    scratch that should not become a durable artifact.
    """
    parts = [
        attempt_result.final_response_text,
        attempt_result.post_tool_streamed_response_text,
        attempt_result.streamed_response_text,
    ]
    report_roots = (workspace_dir / "outputs", workspace_dir)
    for root in report_roots:
        if not root.is_dir():
            continue
        for report in sorted(root.glob("*.md")):
            try:
                parts.append(report.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    return "\n".join(part for part in parts if part)


def _collect_output_artifacts(
    context: AgentRunContext,
    workspace_dir: Path,
    artifact_dir: Path,
    *,
    reference_text: str = "",
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_hashes: set[str] = set()
    output_roots = [
        (workspace_dir / "outputs", Path("outputs"), True),
        (workspace_dir, Path("."), False),
        (artifact_dir, Path("."), True),
    ]
    for root, prefix, recursive in output_roots:
        if not root.exists():
            continue
        # The top-level workspace sweep exists to rescue final files the model
        # left outside /outputs; unreferenced scripts there are debugging
        # scratch, and promoting them buries the real deliverables. Scripts
        # under /outputs (model-curated) and non-script files are unaffected.
        workspace_top_level = root == workspace_dir and not recursive
        candidates = root.rglob("*") if recursive else root.iterdir()
        for source in sorted(path for path in candidates if path.is_file()):
            if not _should_collect_output_file(source, root):
                continue
            if (
                workspace_top_level
                and source.suffix.lower() in _CODE_SUFFIXES
                and source.name not in reference_text
            ):
                continue
            if _looks_like_scratch_crop(source, root) and source.name not in reference_text:
                continue
            relative = (prefix / source.relative_to(root)).as_posix()
            if relative.startswith("./"):
                relative = relative[2:]
            if not relative or relative in seen:
                continue
            seen.add(relative)
            target = artifact_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copied = source.resolve() != target.resolve()
            if copied:
                shutil.copy2(source, target)
            figure_quality = _publication_figure_quality(target)
            content_hash = _file_sha256(target)
            if content_hash in seen_hashes:
                if copied:
                    try:
                        target.unlink()
                    except OSError:
                        pass
                continue
            seen_hashes.add(content_hash)
            events.append(
                _artifact_event_for_path(
                    context,
                    target,
                    relative,
                    figure_quality=figure_quality,
                    sha256=content_hash,
                )
            )
    return events


def _should_collect_output_file(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    if path.is_symlink():
        return False
    if path.name in _SKIP_OUTPUT_FILES:
        return False
    if any(part.startswith(".") or part in _SKIP_OUTPUT_DIRS for part in relative.parts):
        return False
    lowered_parts = {part.lower() for part in relative.parts[:-1]}
    if lowered_parts & _SKIP_OUTPUT_DIRS:
        return False
    if _ANIMATION_FRAME_RE.search(path.name):
        return False
    return True


def _looks_like_scratch_crop(path: Path, root: Path) -> bool:
    if not _artifact_mime_type(path).startswith("image/"):
        return False
    if _SCRATCH_CROP_RE.search(path.stem):
        return True
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    return any(_SCRATCH_CROP_RE.search(part) for part in relative.parts[:-1])


def _artifact_event_for_path(
    context: AgentRunContext,
    path: Path,
    relative_path: str,
    *,
    figure_quality: dict[str, Any] | None = None,
    sha256: str,
) -> dict[str, Any]:
    mime_type = _artifact_mime_type(path)
    kind = _artifact_kind(path, mime_type)
    path_digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    safe_run_id = re.sub(r"[^A-Za-z0-9_]+", "_", context.run_id).strip("_") or "run"
    artifact_id = f"artifact_{safe_run_id}_{path_digest}"
    output_id = f"output_{safe_run_id}_{path_digest}"
    title = _title_from_path(path)
    resolved_path = str(path.resolve())
    payload: dict[str, Any] = {
        "output_id": output_id,
        "kind": kind,
        "relative_path": relative_path,
        "source_path": resolved_path,
        "storage_uri": f"file://{resolved_path}",
        "mime_type": mime_type,
        "size_bytes": path.stat().st_size,
        "sha256": sha256,
        "tool_name": "outputs_collector",
    }
    if kind == "figure" and figure_quality is not None:
        payload["metadata"] = {"figure_quality": figure_quality}
    return normalize_artifact_created(
        context,
        artifact_id=artifact_id,
        path=relative_path,
        title=title,
        payload=payload,
    )


def _publication_figure_quality(path: Path) -> dict[str, Any] | None:
    """Inspect publication metadata without changing authored artifact bytes.

    Artifacts are durable, hash-addressed outputs. Re-encoding an image here to
    add DPI metadata invalidates manifests and makes an annotated-image archive
    disagree with the separately downloadable files. Figure-generation prompts
    and the sandbox matplotlib configuration request publication DPI upstream;
    collection only reports whether the authored file met that requirement.
    """

    if path.suffix.lower() not in _DPI_CAPABLE_FIGURE_SUFFIXES:
        return None
    if not _artifact_mime_type(path).startswith("image/"):
        return None
    try:
        with Image.open(path) as image:
            original_ppi = _image_ppi(image)
    except (OSError, UnidentifiedImageError):
        return None
    return _figure_quality_metadata(
        original_ppi=original_ppi,
        final_ppi=original_ppi,
        normalized=False,
    )


def _image_ppi(image: Image.Image) -> tuple[float, float] | None:
    value = image.info.get("dpi")
    if isinstance(value, int | float):
        ppi = float(value)
        return (ppi, ppi)
    if isinstance(value, tuple | list) and len(value) >= 2:
        try:
            return (float(value[0]), float(value[1]))
        except (TypeError, ValueError):
            return None
    return None


def _ppi_meets_minimum(ppi: tuple[float, float] | None) -> bool:
    if ppi is None:
        return False
    return min(ppi) >= _MINIMUM_FIGURE_PPI - 0.5


def _figure_quality_metadata(
    *,
    original_ppi: tuple[float, float] | None,
    final_ppi: tuple[float, float] | None,
    normalized: bool,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "minimum_ppi": _MINIMUM_FIGURE_PPI,
        "dpi_metadata_normalized": normalized,
        "meets_minimum_ppi": _ppi_meets_minimum(final_ppi),
    }
    if original_ppi is not None:
        metadata["original_ppi"] = [round(original_ppi[0], 3), round(original_ppi[1], 3)]
    if final_ppi is not None:
        metadata["final_ppi"] = [round(final_ppi[0], 3), round(final_ppi[1], 3)]
    return metadata


def _artifact_mime_type(path: Path) -> str:
    return (
        _MIME_TYPES_BY_SUFFIX.get(path.suffix.lower())
        or mimetypes.guess_type(path.name)[0]
        or "application/octet-stream"
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_figure_path(path: Path) -> bool:
    """A .pdf/.svg saved plot vs a written report — decide by the path.

    A matplotlib ``savefig("figures/fig3.pdf")`` is a figure; ``report.pdf`` or
    ``research_memo.pdf`` is not. Match a figure-ish filename hint or a plot
    directory so the disambiguation does not depend on MIME type alone.
    """
    name = path.name.lower()
    if any(hint in name for hint in _FIGURE_PATH_HINTS):
        return True
    return any(part.lower() in ("figure", "figures", "figs", "plots") for part in path.parts)


def _artifact_kind(path: Path, mime_type: str) -> str:
    suffix = path.suffix
    suffix_lower = suffix.lower()
    if mime_type.startswith("image/"):
        return "figure"
    if suffix in _CODE_SUFFIXES:
        return "code"
    if suffix_lower in _MODEL_SUFFIXES:
        return "model"
    if suffix_lower in _TABLE_SUFFIXES:
        return "table"
    # Vector graphics count as figures. .svg/.eps are unambiguous; a .pdf is a
    # figure only when the path looks plot-like, so a report/memo PDF stays a report.
    if suffix_lower in _VECTOR_FIGURE_SUFFIXES:
        return "figure"
    if suffix_lower == ".pdf" and _looks_like_figure_path(path):
        return "figure"
    if suffix_lower in _REPORT_SUFFIXES:
        return "report"
    return "artifact"


# Tools whose calls are pure bookkeeping and never invalidate answer text the
# model has already written. A trailing call to one of these (e.g. marking the
# todo list complete after writing the report) must not reset the post-tool
# stream buffer nor split the final answer in the state-based extraction —
# both resets were how a full report got truncated to its short coda (the
# truncated-response incident; re-fixed here after the original fix was
# stranded on an unmerged lineage).
_BOOKKEEPING_TOOL_NAMES = frozenset({"write_todos"})


def _whitespace_collapsed(text: str) -> str:
    return " ".join(text.split())


def _choose_response_text(
    *,
    final_response_text: str,
    streamed_response_text: str,
    post_tool_streamed_response_text: str,
    artifact_events: list[dict[str, Any]],
) -> str:
    final = final_response_text.strip()
    post_tool = post_tool_streamed_response_text.strip()
    if final:
        # Safety net for turn shapes the trailing-segment collector doesn't
        # recognize: when the final-state text is just a short tail of what
        # streamed after the last substantive tool call, the fuller streamed
        # text is the real answer (a trailing bookkeeping-style call split the
        # turn). Never fall back to streamed_response_text here — it spans the
        # whole run and would persist mid-run narration as the answer.
        if (
            post_tool
            and len(final) * 2 <= len(post_tool)
            and _whitespace_collapsed(post_tool).endswith(_whitespace_collapsed(final))
        ):
            return post_tool_streamed_response_text
        return final_response_text
    if post_tool:
        return post_tool_streamed_response_text
    artifact_fallback = _fallback_response_from_artifacts(artifact_events)
    if artifact_fallback.strip():
        return artifact_fallback
    return streamed_response_text


def _fallback_response_from_artifacts(artifact_events: list[dict[str, Any]]) -> str:
    if not artifact_events:
        return ""
    lines = ["Saved durable outputs:"]
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        title = str(payload.get("title") or event.get("message") or "Output").strip()
        kind = str(payload.get("kind") or "artifact").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        label = f"{kind.title()}: {title}" if title else kind.title()
        lines.append(f"- {label}{f' (`{path}`)' if path else ''}")
    return "\n".join(lines)


_INLINE_CODE_SPAN_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def _link_response_artifact_paths(
    response_text: str,
    artifact_events: list[dict[str, Any]],
) -> str:
    """Turn referenced collected-file paths into durable download links.

    The model writes its answer before the output collector assigns artifact
    IDs, so it can only cite workspace paths. At terminal assembly the IDs are
    known and deterministic; linking exact inline-code path references here
    gives the user real downloads without asking the model to guess URLs.
    """

    aliases: dict[str, str | None] = {}

    def register(alias: str, artifact_id: str) -> None:
        normalized = alias.strip()
        if not normalized:
            return
        if normalized not in aliases:
            aliases[normalized] = artifact_id
        elif aliases[normalized] != artifact_id:
            aliases[normalized] = None

    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        artifact_id = str(payload.get("artifact_id") or "").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        if not artifact_id or not path:
            continue
        path = path.removeprefix("./")
        register(path, artifact_id)
        register(f"/{path}", artifact_id)
        if path.startswith("outputs/"):
            relative_output = path.removeprefix("outputs/")
            register(relative_output, artifact_id)
            register(f"/outputs/{relative_output}", artifact_id)
            register(f"/workspace/outputs/{relative_output}", artifact_id)
        else:
            register(f"outputs/{path}", artifact_id)
            register(f"/outputs/{path}", artifact_id)
            register(f"/workspace/outputs/{path}", artifact_id)
        register(Path(path).name, artifact_id)

    def replace(match: re.Match[str]) -> str:
        # Preserve an explicit link the model already supplied.
        if (
            match.start() > 0
            and response_text[match.start() - 1] == "["
            and response_text[match.end() :].startswith("](")
        ):
            return match.group(0)
        label = match.group(1)
        artifact_id = aliases.get(label.strip())
        if not artifact_id:
            return match.group(0)
        return f"[`{label}`](/v2/artifacts/{artifact_id}/download)"

    return _INLINE_CODE_SPAN_RE.sub(replace, response_text)


_FIGURE_REQUEST_RE = re.compile(
    r"\b("
    r"plot|plots|figure|figures|visuali[sz]e|visuali[sz]ation|graph|graphs|"
    r"chart|charts|gif|animation|animations|qualitative\s+results?"
    r")\b",
    re.IGNORECASE,
)
_DIRECT_CODE_OUTPUT_REQUEST_RE = re.compile(
    r"\b(?:save|return|provide|download|export|include|deliver|attach)\b"
    r"(?:\s+(?:me|a|an|the|your|my|generated|final|training|inference|downloadable|source))*"
    r"\s+(?:code|script|notebook|python\s+file)\b"
    r"|\b(?:source\s+)?(?:code|script|notebook|python\s+file)\b"
    r"(?:\s+(?:file|artifact|output|deliverable))?"
    r"\s+(?:(?:must|should|needs?\s+to|is\s+to)\s+)?(?:be\s+)?"
    r"(?:saved|returned|provided|downloadable|exported|included|delivered|attached)\b",
    re.IGNORECASE,
)
_DIRECT_MODEL_OUTPUT_REQUEST_RE = re.compile(
    r"\b(?:save|return|provide|download|export|include|deliver|attach)\b"
    r"(?:\s+(?:me|a|an|the|your|my|generated|final|best|resulting|trained|fine[- ]?tuned))*"
    r"\s+(?:trained\s+|fine[- ]?tuned\s+|saved\s+)?"
    r"(?:model(?:\s+weights?)?|weights?|checkpoints?|ckpt|safetensors|onnx)\b"
    r"|\b(?:trained\s+|fine[- ]?tuned\s+|saved\s+)?"
    r"(?:model(?:\s+weights?)?|weights?|checkpoints?|ckpt|safetensors|onnx)\b"
    r"(?:\s+(?:file|artifact|output|deliverable))?"
    r"\s+(?:(?:must|should|needs?\s+to|is\s+to)\s+)?(?:be\s+)?"
    r"(?:saved|returned|provided|downloadable|exported|included|delivered|attached)\b",
    re.IGNORECASE,
)
_DURABLE_OUTPUT_REQUEST_RE = re.compile(
    r"\b(save|saved|return|provide|download|durable|outputs?|artifacts?|deliverables?)\b",
    re.IGNORECASE,
)


_RESPONSE_REQUEST_RE = re.compile(
    r"\b("
    r"briefly|explain|explanation|summari[sz]e|summary|interpret|interpretation|"
    r"compare|comparison|discuss|describe|walk\s+through|takeaways?|conclusions?|report"
    r")\b",
    re.IGNORECASE,
)


def _missing_requested_artifact_kinds(
    job: RunJobEnvelope,
    artifact_events: list[dict[str, Any]],
) -> list[str]:
    requested = _requested_artifact_kinds(_run_request_text(job))
    if not requested:
        return []
    present = _present_artifact_kinds(artifact_events)
    return [kind for kind in requested if kind not in present]


def _missing_requested_response_kinds(
    job: RunJobEnvelope,
    attempt_result: AgentAttemptResult,
) -> list[str]:
    if not _requires_user_visible_response(job):
        return []
    if (
        attempt_result.final_response_text.strip()
        or attempt_result.post_tool_streamed_response_text.strip()
    ):
        return []
    return ["response"]


def _requires_user_visible_response(job: RunJobEnvelope) -> bool:
    metadata = job.metadata if isinstance(job.metadata, dict) else {}
    return metadata.get("internal") is not True and metadata.get("visible_in_thread") is not False


_HTML_ARTIFACT_SUFFIXES = frozenset({".html", ".htm"})
# Bounded scan: render proofs live in known spots, never a full workspace walk.
_RENDER_PROOF_GLOBS = (
    "diagnostics/report_preview/*.console.json",
    "diagnostics/*browser_verify*.json",
    "*browser_verify*.json",
    "*render_verify*.json",
)
_RENDER_PROOF_MTIME_SLACK_SECONDS = 2.0


def _html_artifact_paths(artifact_events: list[dict[str, Any]]) -> list[str]:
    paths: list[str] = []
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        raw = str(payload.get("path") or payload.get("relative_path") or "").strip()
        if raw and Path(raw).suffix.lower() in _HTML_ARTIFACT_SUFFIXES:
            paths.append(raw)
    return paths


def _newest_html_mtime(html_paths: list[str], roots: tuple[Path, ...]) -> float | None:
    newest: float | None = None
    for raw in html_paths:
        candidates = [Path(raw)] if Path(raw).is_absolute() else []
        basename = Path(raw).name
        for root in roots:
            candidates.append(root / raw)
            candidates.extend(root.glob(f"**/{basename}"))
        for candidate in candidates:
            try:
                mtime = candidate.stat().st_mtime
            except OSError:
                continue
            if newest is None or mtime > newest:
                newest = mtime
    return newest


def _render_proof_is_valid(path: Path, *, not_older_than: float | None) -> bool:
    try:
        if not_older_than is not None:
            if path.stat().st_mtime + _RENDER_PROOF_MTIME_SLACK_SECONDS < not_older_than:
                return False  # proof predates the page's current build
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    console_errors = payload.get("console_errors")
    page_errors = payload.get("page_errors")
    return console_errors == [] and page_errors == []


def _has_render_proof(
    workspace_dir: Path,
    artifact_dir: Path,
    *,
    html_paths: list[str],
) -> bool:
    roots = (workspace_dir, artifact_dir)
    newest_html = _newest_html_mtime(html_paths, roots)
    for root in roots:
        for pattern in _RENDER_PROOF_GLOBS:
            try:
                matches = sorted(root.glob(pattern))
            except OSError:
                continue
            for match in matches:
                if _render_proof_is_valid(match, not_older_than=newest_html):
                    return True
    return False


def _missing_render_proof_kinds(
    settings: RuntimeSettings,
    artifact_events: list[dict[str, Any]],
    *,
    workspace_dir: Path,
    artifact_dir: Path,
) -> list[str]:
    """An .html deliverable without headless render evidence is an incomplete
    deliverable. Triggered by the ARTIFACT (not goal wording): a produced page
    is the commitment, whatever the request called it — the two live incidents
    ("interactive CNN page" that threw on load; "torus in HTML" that needed
    internet) had goals that respectively did and did not say "interactive"."""
    if not settings.render_proof_required:
        return []
    html_paths = _html_artifact_paths(artifact_events)
    if not html_paths:
        return []
    if _has_render_proof(workspace_dir, artifact_dir, html_paths=html_paths):
        return []
    return ["render_proof"]


_RIGOR_UNCERTAINTY_RE = re.compile(r"±|\+/-|\\pm\b")
_RIGOR_SAMPLING_RE = re.compile(
    r"\b(ICs?|initial conditions?|seeds?|n_ics|n_seeds)\b",
    re.IGNORECASE,
)
_RIGOR_DURATION_RE = re.compile(
    r"\b(durations?|observation durations?|measurement windows?|periods?)\b",
    re.IGNORECASE,
)
_RIGOR_STEP_SIZE_RE = re.compile(
    r"\b(step size|time step|dt\s*=|h\s*=|h\s+is|steps per)\b",
    re.IGNORECASE,
)
_RIGOR_DECISION_RULE_RE = re.compile(
    r"decision rule|3\s*[×x]\s*(?:σ|sigma|std|spread)|3\s*(?:σ|sigma)",
    re.IGNORECASE,
)
_RIGOR_DISCRIMINATOR_RE = re.compile(
    r"\b(discriminator|poincar[eé]|phase portrait|bifurcation|histogram|"
    r"independent check|independent evidence)\b",
    re.IGNORECASE,
)
_RIGOR_LIMITATIONS_RE = re.compile(r"limitation", re.IGNORECASE)
_DELEGATED_CLAIM_RE = re.compile(
    r"\b(delegated|subagent|code-runner|task verification|task confirmed)\b",
    re.IGNORECASE,
)
_DELEGATION_FALLBACK_RE = re.compile(
    r"\b(task delegation failed|delegation failed|subagent failed|local fallback|"
    r"fallback verification|verified locally|local verification)\b",
    re.IGNORECASE,
)
_TASK_DELEGATION_FAILURE_RE = re.compile(
    r"\b(?:cannot|can't|unable to|failed to)\s+(?:invoke|launch|run|call)\s+subagent\b"
    r"|\bsubagent\b[^.\n]{0,120}\b(?:does not exist|not registered|unknown|invalid)\b"
    r"|\b(?:unknown|invalid)\s+subagent(?:\s+type)?\b"
    r"|\bonly allowed types\b|\bonly available (?:types|subagents)\b",
    re.IGNORECASE,
)

_RIGOR_CONTRACT_INSTRUCTIONS = {
    "rigor:uncertainty": (
        "report every decision-relevant estimate as mean ± spread (from multiple "
        "seeds/initial conditions and durations), including clearly-resolved cases"
    ),
    "rigor:sampling": (
        "state the numeric sampling basis for each decision-relevant result: at least "
        "3 initial conditions or seeds and at least two observation durations"
    ),
    "rigor:step_size": (
        "state the actual numerical step size or time-step resolution used for the "
        "decision-relevant estimates"
    ),
    "rigor:decision_rule": (
        "state the classification decision rule verbatim (definitive class only when "
        "|estimate| > 3× its spread and an independent discriminator agrees; otherwise "
        "marginal) and show it applied per row"
    ),
    "rigor:discriminator": (
        "name the independent non-primary discriminator and whether it agrees with each "
        "classification (for example Poincare section, phase portrait, bifurcation, "
        "held-out metric, or other domain-appropriate check)"
    ),
    "rigor:limitations": (
        "include a short Limitations paragraph in the chat answer itself (finite "
        "observation time, integrator artifacts, basin/initial-condition coverage, "
        "absent literature lookup)"
    ),
    "rigor:artifact_references": (
        "reference the durable output artifacts by path in the chat answer so the "
        "user can trace the claims to collected code, data, figures, or reports"
    ),
}

_DELEGATION_CONTRACT_INSTRUCTIONS = {
    "delegation:failed_task_fallback": (
        "a task delegation failed and no task call completed successfully; revise "
        "the answer so it does not claim delegated/subagent verification succeeded. "
        "Explicitly state that task delegation failed and, if applicable, that a "
        "local fallback verification was used instead."
    ),
}


def _missing_rigor_contract_kinds(
    context: AgentRunContext,
    job: RunJobEnvelope,
    attempt_result: AgentAttemptResult,
    *,
    artifact_events: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Results-contract evidence missing from a rigor-tier final answer.

    Active only for Intelligence Pro runs (``workflow_hint.id == "pro_mode"``)
    whose canonical base goal requests a computational dynamical-regime study.
    Prompt injection and this guard both classify ``context.goal`` so messages
    or steering cannot retrofit the hard contract mid-run. Checks are
    intentionally lightweight: they decide whether to spend one completion
    continuation, not whether the science is right.
    """
    if not is_rigor_intelligence(context):
        return []
    if not looks_dynamical_system_rigor_goal(context.goal):
        return []
    response_text = "\n".join(
        part
        for part in (
            attempt_result.final_response_text,
            attempt_result.post_tool_streamed_response_text,
            attempt_result.streamed_response_text,
        )
        if part
    )
    if not response_text.strip():
        # The plain missing-response check owns this case.
        return []
    return _validate_quantitative_rigor_contract(
        response_text,
        artifact_events=artifact_events or [],
    ).missing_kinds


@dataclass(frozen=True)
class QuantitativeRigorValidation:
    has_uncertainty: bool
    has_sampling: bool
    has_step_size: bool
    has_decision_rule: bool
    has_discriminator_agreement: bool
    has_limitations: bool
    has_artifact_references: bool

    @property
    def missing_kinds(self) -> list[str]:
        missing: list[str] = []
        if not self.has_uncertainty:
            missing.append("rigor:uncertainty")
        if not self.has_sampling:
            missing.append("rigor:sampling")
        if not self.has_step_size:
            missing.append("rigor:step_size")
        if not self.has_decision_rule:
            missing.append("rigor:decision_rule")
        if not self.has_discriminator_agreement:
            missing.append("rigor:discriminator")
        if not self.has_limitations:
            missing.append("rigor:limitations")
        if not self.has_artifact_references:
            missing.append("rigor:artifact_references")
        return missing


def _validate_quantitative_rigor_contract(
    response_text: str,
    *,
    artifact_events: list[dict[str, Any]],
) -> QuantitativeRigorValidation:
    has_artifact_references = True
    if artifact_events:
        has_artifact_references = _response_references_artifacts(response_text, artifact_events)
    return QuantitativeRigorValidation(
        has_uncertainty=_has_decision_uncertainty(response_text),
        has_sampling=_has_sampling_basis(response_text),
        has_step_size=_has_step_size_value(response_text),
        has_decision_rule=_has_decision_rule(response_text),
        has_discriminator_agreement=_has_discriminator_agreement(response_text),
        has_limitations=bool(_RIGOR_LIMITATIONS_RE.search(response_text)),
        has_artifact_references=has_artifact_references,
    )


_RIGOR_UNCERTAINTY_VALUE_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?\s*(?:±|\+/-|\\pm)\s*"
    r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?",
    re.IGNORECASE,
)
_RIGOR_COUNT_AFTER_LABEL_RE = re.compile(
    r"\b(?:ICs?|initial conditions?|seeds?|n_ics?|n_seeds?)\b\s*(?:=|:)?\s*(\d+)",
    re.IGNORECASE,
)
_RIGOR_COUNT_BEFORE_LABEL_RE = re.compile(
    r"\b(\d+)\s+(?:ICs?|initial conditions?|seeds?)\b",
    re.IGNORECASE,
)
_RIGOR_COUNT_COLUMN_LABEL_RE = re.compile(
    r"\b(?:ICs?|initial conditions?|seeds?|n_ics?|n_seeds?)\b",
    re.IGNORECASE,
)
_RIGOR_INTEGER_RE = re.compile(r"\b\d+\b")
_RIGOR_DURATION_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b",
    re.IGNORECASE,
)
_RIGOR_DURATION_CELL_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\s*(?:T|periods?|cycles?)?\b",
    re.IGNORECASE,
)
_RIGOR_DURATION_COLUMN_LABEL_RE = re.compile(
    r"\b(?:n[_\s-]?obs|obs(?:ervation)?(?:\s+windows?)?|durations?|periods?)\b",
    re.IGNORECASE,
)
_RIGOR_STEP_SIZE_VALUE_RE = re.compile(
    r"\b(?:step size|time step|dt|h)\s*(?:=|:|is|was)?\s*"
    r"(?:[A-Za-z]?\s*/\s*\d+|\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
    r"|\bsteps\s+per\s+(?:period|drive|cycle)\s*(?:=|:|is|was)?\s*\d+",
    re.IGNORECASE,
)
_RIGOR_DECISION_RULE_RELATION_RE = re.compile(
    r"(?:\|[^|]{1,32}\|\s*(?:>|≥|>=)|estimate\s+magnitude\s+(?:>|exceeds|above))"
    r"[^.\n;]{0,80}3\s*[×x]\s*(?:its\s+)?(?:spread|std|sigma|σ)",
    re.IGNORECASE,
)
_RIGOR_MARGINAL_OUTCOME_RE = re.compile(
    r"\b(otherwise|else|failing that|if not)\b[^.\n;]{0,80}\b(marginal|unresolved|indeterminate)\b"
    r"|\b(marginal|unresolved|indeterminate)\b[^.\n;]{0,80}\b(otherwise|else)\b",
    re.IGNORECASE,
)
_RIGOR_DISCRIMINATOR_AGREEMENT_RE = re.compile(
    r"\b(poincar[eé]|phase portrait|bifurcation|histogram|held-out metric|"
    r"independent (?:check|evidence|discriminator)|discriminator)\b"
    r"[^.\n;]{0,120}\b(agree|agrees|agreed|agreeing|agreement|confirm|confirms|confirmed|"
    r"support|supports|consistent)\b"
    r"|\b(agree|agrees|agreed|agreeing|agreement|confirm|confirms|confirmed|support|supports|consistent)\b"
    r"[^.\n;]{0,120}\b(poincar[eé]|phase portrait|bifurcation|histogram|held-out metric|"
    r"independent (?:check|evidence|discriminator)|discriminator)\b",
    re.IGNORECASE,
)


def _has_decision_uncertainty(response_text: str) -> bool:
    return bool(_RIGOR_UNCERTAINTY_VALUE_RE.search(response_text))


def _has_sampling_basis(response_text: str) -> bool:
    return _has_minimum_ic_or_seed_count(response_text) and _has_two_observation_durations(
        response_text
    )


def _has_minimum_ic_or_seed_count(response_text: str) -> bool:
    counts: list[int] = []
    for pattern in (_RIGOR_COUNT_AFTER_LABEL_RE, _RIGOR_COUNT_BEFORE_LABEL_RE):
        for match in pattern.finditer(response_text):
            try:
                counts.append(int(match.group(1)))
            except (TypeError, ValueError):
                continue
    return any(count >= 3 for count in counts) or _has_markdown_table_count_column(response_text)


def _has_markdown_table_count_column(response_text: str) -> bool:
    lines = response_text.splitlines()
    for header_index, line in enumerate(lines):
        header_cells = _markdown_table_cells(line)
        if not header_cells:
            continue
        count_indexes = [
            index
            for index, cell in enumerate(header_cells)
            if _RIGOR_COUNT_COLUMN_LABEL_RE.search(cell)
        ]
        if not count_indexes:
            continue
        for row in lines[header_index + 1 :]:
            cells = _markdown_table_cells(row)
            if not cells:
                break
            if _markdown_separator_row(cells):
                continue
            for index in count_indexes:
                if index >= len(cells):
                    continue
                for match in _RIGOR_INTEGER_RE.finditer(cells[index]):
                    try:
                        if int(match.group(0)) >= 3:
                            return True
                    except ValueError:
                        continue
    return False


def _markdown_table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or "|" not in stripped[1:]:
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _markdown_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)


def _has_two_observation_durations(response_text: str) -> bool:
    for segment in re.split(r"[\n.;]", response_text):
        if not _RIGOR_DURATION_RE.search(segment):
            continue
        if len(_RIGOR_DURATION_VALUE_RE.findall(segment)) >= 2:
            return True
    return _has_markdown_table_duration_column(response_text)


def _has_markdown_table_duration_column(response_text: str) -> bool:
    lines = response_text.splitlines()
    for header_index, line in enumerate(lines):
        header_cells = _markdown_table_cells(line)
        if not header_cells:
            continue
        duration_indexes = [
            index
            for index, cell in enumerate(header_cells)
            if _RIGOR_DURATION_COLUMN_LABEL_RE.search(cell)
        ]
        if not duration_indexes:
            continue
        values: set[str] = set()
        for row in lines[header_index + 1 :]:
            cells = _markdown_table_cells(row)
            if not cells:
                break
            if _markdown_separator_row(cells):
                continue
            for index in duration_indexes:
                if index >= len(cells):
                    continue
                values.update(
                    match.group(0).strip().lower()
                    for match in _RIGOR_DURATION_CELL_VALUE_RE.finditer(cells[index])
                )
                if len(values) >= 2:
                    return True
    return False


def _has_step_size_value(response_text: str) -> bool:
    return bool(_RIGOR_STEP_SIZE_VALUE_RE.search(response_text))


def _has_decision_rule(response_text: str) -> bool:
    return (
        bool(re.search(r"\bdecision rule\b", response_text, re.IGNORECASE))
        and bool(_RIGOR_DECISION_RULE_RELATION_RE.search(response_text))
        and bool(_RIGOR_MARGINAL_OUTCOME_RE.search(response_text))
    )


def _has_discriminator_agreement(response_text: str) -> bool:
    return bool(_RIGOR_DISCRIMINATOR_AGREEMENT_RE.search(response_text))


def _missing_delegation_evidence_kinds(attempt_result: AgentAttemptResult) -> list[str]:
    response_text = "\n".join(
        part
        for part in (
            attempt_result.final_response_text,
            attempt_result.post_tool_streamed_response_text,
            attempt_result.streamed_response_text,
        )
        if part
    )
    if not response_text.strip():
        return []
    task_failed = int(attempt_result.delegation.get("task_failed", 0))
    task_completed = int(attempt_result.delegation.get("task_completed", 0))
    if task_failed <= 0 or task_completed > 0:
        return []
    if not _DELEGATED_CLAIM_RE.search(response_text):
        return []
    if _DELEGATION_FALLBACK_RE.search(response_text):
        return []
    return ["delegation:failed_task_fallback"]


def _annotate_task_delegation_failure(tool_event: dict[str, Any]) -> dict[str, Any]:
    payload = tool_event.get("payload")
    if not isinstance(payload, dict):
        return tool_event
    if str(payload.get("tool_name") or "").strip() != "task":
        return tool_event
    if str(payload.get("status") or "").strip().lower() != "completed":
        return tool_event
    failure_text = _task_delegation_failure_text(payload)
    if not failure_text:
        return tool_event
    annotated = dict(tool_event)
    annotated_payload = dict(payload)
    annotated_payload["delegation_failure"] = True
    annotated_payload["delegation_failure_reason"] = failure_text[:500]
    annotated["payload"] = annotated_payload
    return annotated


def _task_delegation_failure_text(payload: dict[str, Any]) -> str:
    parts = _payload_strings(payload.get("error"))
    parts.extend(_payload_strings(payload.get("output_preview")))
    parts.extend(_payload_strings(payload.get("output")))
    text = " ".join(" ".join(part.split()) for part in parts if part)
    if not text:
        return ""
    match = _TASK_DELEGATION_FAILURE_RE.search(text)
    if not match:
        return ""
    return text


def _response_references_artifacts(
    response_text: str,
    artifact_events: list[dict[str, Any]],
) -> bool:
    lowered = response_text.lower()
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        if not path:
            continue
        path_lower = path.lower()
        name_lower = Path(path).name.lower()
        if path_lower in lowered or name_lower in lowered:
            return True
    return False


def _is_steering_seed_message(message: dict[str, Any]) -> bool:
    metadata = message.get("metadata")
    return isinstance(metadata, dict) and metadata.get("kind") == "steering"


def _run_request_text(job: RunJobEnvelope) -> str:
    if evaluation_profile_policy(job.evaluation_profile) is not None:
        return job.goal
    parts = [job.goal]
    # The request = the last NON-steering user message. A requeue-seeded
    # steer ("also label the axes") must not become the whole request and
    # erase the original demand classification — steers only ADD, appended
    # after the request below.
    for message in reversed(job.messages or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or message.get("type") or "").lower()
        if role in {"user", "human"} and not _is_steering_seed_message(message):
            parts.append(_chunk_text(message.get("content")))
            break
    for message in job.messages or []:
        if not isinstance(message, dict) or not _is_steering_seed_message(message):
            continue
        # Only THIS run's steers add demands. Prior turns' steering rows are
        # ordinary history — folding them in resurrected long-satisfied
        # artifact demands on every requeue (review finding).
        if str(message.get("run_id") or "").strip() != job.run_id:
            continue
        parts.append(_chunk_text(message.get("content")))
    return "\n".join(part for part in parts if part)


def _effective_job_messages_with_diagnostics(
    job: RunJobEnvelope,
) -> tuple[list[dict[str, Any]], int]:
    policy = evaluation_profile_policy(job.evaluation_profile)
    if policy is not None:
        return list(goal_only_messages(policy.name, job.goal)), 0
    messages = list(job.messages or [{"role": "user", "content": job.goal}])
    # Requeue-seeded steering rows carry their thread message_id as the graph
    # message id, unifying the add_messages id-dedup invariant with the
    # steering middleware's injections (see steering.py).
    normalized: list[dict[str, Any]] = []
    quarantined = 0
    for message in messages:
        if (
            isinstance(message, dict)
            and _is_assistant_message(message)
            and any(
                marker in _chunk_text(message.get("content")) for marker in _DEEPSEEK_DSML_MARKERS
            )
        ):
            # Old workers could persist malformed DeepSeek control syntax as a
            # successful assistant response. Never feed that syntax back into
            # the next chat template: it can bias the model toward another
            # malformed tool turn or a lexical generation loop. The durable
            # transcript remains untouched for audit; only model input is
            # quarantined, with a structural trace emitted by run_job.
            quarantined += 1
            continue
        if isinstance(message, dict) and _is_steering_seed_message(message):
            row_id = str(message.get("message_id") or "").strip()
            if row_id and not message.get("id"):
                message = {**message, "id": row_id}
            content = str(message.get("content") or "")
            # A reseeded steer that carried uploads must keep its attachment
            # authority and point the model back at the staging tool — the
            # live injection's staged-path note does not survive into the
            # transcript row.
            metadata = message.get("metadata")
            attached = steer_file_ids(metadata if isinstance(metadata, dict) else {})
            if attached:
                authorize_steer_files(job.run_id, attached)
                note = (
                    "\n[This steer attached uploaded file ids "
                    + ", ".join(attached)
                    + " — stage them with stage_uploaded_files_for_analysis.]"
                )
                if note not in content:
                    content = content + note
            if content and not content.startswith(STEER_CONTENT_PREFIX):
                message = {**message, "content": steer_agent_content(content)}
            elif attached:
                message = {**message, "content": content}
        normalized.append(message)
    if not normalized:
        normalized.append({"role": "user", "content": job.goal})
    return normalized, quarantined


def _effective_job_messages(job: RunJobEnvelope) -> list[dict[str, Any]]:
    messages, _ = _effective_job_messages_with_diagnostics(job)
    return messages


def _requested_artifact_kinds(text: str) -> list[str]:
    text = request_classification_text(text)
    requested: list[str] = []
    if _FIGURE_REQUEST_RE.search(text):
        requested.append("figure")
    if _DIRECT_CODE_OUTPUT_REQUEST_RE.search(text):
        requested.append("code")
    if _DIRECT_MODEL_OUTPUT_REQUEST_RE.search(text):
        requested.append("model")
    return requested


def _present_artifact_kinds(artifact_events: list[dict[str, Any]]) -> set[str]:
    present: set[str] = set()
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = str(payload.get("kind") or "").strip()
        if kind:
            present.add(kind)
    return present


def _artifact_signature(
    artifact_events: list[dict[str, Any]],
) -> frozenset[tuple[str, str]]:
    """Stable (path, kind) fingerprint of the produced artifacts.

    Used by the completion guard to detect a no-progress continuation — same
    missing kinds AND same artifacts as the prior round means re-prompting cannot
    help, so it stops instead of looping to ``completion_max_continuations``.
    """
    signature: set[tuple[str, str]] = set()
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        path = str(payload.get("path") or payload.get("relative_path") or "")
        kind = str(payload.get("kind") or "")
        signature.add((path, kind))
    return frozenset(signature)


def _completion_continuation_prompt(
    *,
    missing_kinds: list[str],
    artifact_events: list[dict[str, Any]],
) -> str:
    rigor_kinds = [kind for kind in missing_kinds if kind.startswith("rigor:")]
    delegation_kinds = [kind for kind in missing_kinds if kind.startswith("delegation:")]
    delivery_kinds = [
        kind
        for kind in missing_kinds
        if not kind.startswith("rigor:") and not kind.startswith("delegation:")
    ]
    if not delivery_kinds:
        prompts = []
        if delegation_kinds:
            prompts.append(_delegation_contract_continuation_prompt(delegation_kinds))
        if rigor_kinds:
            prompts.append(_rigor_contract_continuation_prompt(rigor_kinds))
        return "\n\n".join(prompt for prompt in prompts if prompt)

    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    missing = ", ".join(delivery_kinds)
    if delivery_kinds == ["response"]:
        intro = "The previous attempt ended with a missing requested final response."
    else:
        intro = (
            "The previous attempt ended with missing requested durable outputs "
            f"or final response: {missing}."
        )
    prompt = (
        f"{intro}\n"
        "Continue autonomously in the same workspace. If code was written to generate "
        "the missing output, call execute to run it, fix any errors, and verify the "
        "requested files exist with ls or another lightweight file check. Save durable "
        "deliverables under /outputs, /workspace/outputs, or top-level /workspace so "
        "the backend can collect them. Do not treat the task as complete until the "
        f"missing artifact kinds exist: {missing}.\n"
        "If the only missing item is response, do not rewrite files unnecessarily; "
        "write the requested final answer now, including the requested explain, "
        "summary, comparison, interpretation, or limitations text based only on the "
        "verified outputs.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )
    if "render_proof" in delivery_kinds:
        prompt += "\n" + _RENDER_PROOF_CONTINUATION_PROMPT
    if delegation_kinds:
        prompt += "\n" + _delegation_contract_continuation_prompt(delegation_kinds)
    if rigor_kinds:
        prompt += "\n" + _rigor_contract_continuation_prompt(rigor_kinds)
    return prompt


_RENDER_PROOF_CONTINUATION_PROMPT = (
    "An HTML deliverable exists but no passing render proof was found. Load the FINAL "
    "page file in the sandbox's headless Chromium "
    "(PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright) with network disabled, and "
    "require all of: zero console errors, zero page errors, and at least one exercised "
    "interaction whose effect you assert (for example a control changes a readout or "
    "canvas pixels). Only when the check passes, save the evidence JSON — at minimum "
    '{"console_errors": [], "page_errors": []} — under diagnostics/report_preview/ in '
    "the workspace (e.g. diagnostics/report_preview/<page>.console.json). If the check "
    "fails, fix the page first; do not write the evidence file for a failing page. "
    "Bound the check with the execute tool's timeout parameter."
)


def _delegation_contract_continuation_prompt(delegation_kinds: list[str]) -> str:
    requirements = "\n".join(
        f"- {_DELEGATION_CONTRACT_INSTRUCTIONS[kind]}"
        for kind in delegation_kinds
        if kind in _DELEGATION_CONTRACT_INSTRUCTIONS
    )
    return (
        "The previous answer overstated delegation evidence. Revise the final "
        "answer now:\n"
        f"{requirements}\n"
        "Keep verified local results, but make the delegation status honest."
    )


def _rigor_contract_continuation_prompt(rigor_kinds: list[str]) -> str:
    requirements = "\n".join(
        f"- {_RIGOR_CONTRACT_INSTRUCTIONS[kind]}"
        for kind in rigor_kinds
        if kind in _RIGOR_CONTRACT_INSTRUCTIONS
    )
    return (
        "This Pro-intelligence run has a mandatory results contract, and the final "
        "answer is missing required elements. Revise the final answer now (rerun "
        "computations only if a required number was never computed):\n"
        f"{requirements}\n"
        "Keep everything already correct; output the complete revised final answer."
    )


def _model_stream_idle_recovery_prompt(
    *,
    timeout_seconds: float,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous Deep Agents model stream went idle after "
        f"{timeout_seconds:g}s with no new events while no tool call was active. "
        "Continue autonomously in the same workspace. Read the existing files and "
        "logs first — do NOT re-run a step whose output already exists. If an output "
        "exists but is empty or invalid, treat that as a KNOWN failure to diagnose "
        "differently: read its error/log, form a new hypothesis, and change your "
        "approach — do not blindly re-run the command that produced it. For a "
        "multi-step rebuild or debug loop, delegate the whole loop to a coding "
        "subagent (task tool) with a concrete, checkable done-when rather than "
        "re-running steps inline. Then either continue the next genuinely-new step "
        "or, if no further distinct approach remains, finalize the requested answer "
        "honestly with the current results and state clearly what did not converge.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def _model_stream_disconnect_recovery_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous Deep Agents model stream was cut off by a transient provider "
        "connection drop; the turn's partial output was discarded. Continue "
        "autonomously in the same workspace. Read the existing files and logs first — "
        "do NOT re-run a step whose output already exists. Resume from the last "
        "confirmed tool result and durable workspace state, complete the remaining "
        "genuinely-new steps, and return one complete final answer.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def _reasoning_degeneration_recovery_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous provider turn was stopped because its generated reasoning entered "
        "a malformed repetitive token loop. Discard that turn's reasoning and restart "
        "from the last confirmed user request, tool result, and durable workspace state. "
        "Do not quote, summarize, or continue the malformed text. Read existing outputs "
        "before running anything again; do not repeat completed work. Then finish the "
        "remaining analysis and return one complete, coherent final answer. If a valid "
        "answer cannot be produced from verified results, say exactly what remains "
        "unresolved instead of emitting partial reasoning.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def _model_protocol_recovery_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous provider turn was stopped because malformed internal tool protocol "
        "escaped into its visible response. Discard that entire response: do not quote, "
        "summarize, or continue it. Do not call another tool in this recovery. Use only the "
        "original user request, already-confirmed tool results, and durable workspace outputs "
        "to return one complete, self-contained final answer now. Include the substantive "
        "calculations, conclusions, and links to relevant durable outputs; do not mention this "
        "recovery or emit provider control syntax. If the verified state is insufficient, state "
        "the exact limitation in a normal user-facing answer instead of returning protocol text.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def _progress_stall_recovery_prompt(
    *,
    verdict: ProgressStallVerdict,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    scope_clause = f" (in {verdict.scope})" if verdict.scope else ""
    repeated_lines = (
        "\n".join(f"- {repeats}x: {command}" for command, repeats in verdict.repeated_commands)
        or "- (commands unavailable)"
    )
    return (
        f"Progress stall detected{scope_clause}: the last {verdict.stall_count} sandbox "
        "executions repeated earlier commands whose output did not change. Repeated most:\n"
        f"{repeated_lines}\n"
        "Stop re-running these. Choose ONE different path now:\n"
        "1. Diagnose differently - read the failing output/logs on disk, form a NEW "
        "hypothesis, and CHANGE the code or inputs before any re-run.\n"
        "2. If waiting on something, replace repeated polling with a single blocking "
        "command that has a timeout.\n"
        "3. Delegate the remaining build/debug loop to the builder subagent via task() "
        "with a precise, checkable done-when.\n"
        "4. If no further distinct approach remains, finalize the requested answer "
        "honestly with the current results and state clearly what did not converge and why.\n"
        "Do not re-run any repeated command unless you changed the code, inputs, or "
        "environment first.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def _progress_stall_exhausted_notice(verdict: ProgressStallVerdict) -> str:
    scope_clause = f" (in {verdict.scope})" if verdict.scope else ""
    return (
        f"Progress-stall guard{scope_clause}: corrective re-prompts are exhausted after "
        "repeated non-progressing sandbox executions. Ending the working loop and "
        "finalizing the run honestly with the results produced so far."
    )


def _current_output_summary(artifact_events: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = str(payload.get("kind") or "artifact").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        title = str(payload.get("title") or event.get("message") or path or "output").strip()
        if path:
            lines.append(f"- {kind}: {title} ({path})")
        else:
            lines.append(f"- {kind}: {title}")
    return lines


def _title_from_path(path: Path) -> str:
    title = re.sub(r"[_-]+", " ", path.stem).strip()
    return title.title() if title else path.name


def _is_coordinator_stream(event: dict[str, Any]) -> bool:
    metadata = event.get("metadata") or {}
    node = str(metadata.get("langgraph_node") or "").lower()
    agent_name = str(metadata.get("lc_agent_name") or "").lower()
    namespace = _event_namespace(event)
    if node and node not in {"agent", "coordinator", "main", "ultra-research-agent"}:
        return False
    if agent_name and agent_name not in {"ultra-research-agent", "main-agent", "coordinator"}:
        return False
    return not namespace


def _tool_event_name(tool_event: dict[str, Any]) -> str:
    payload = tool_event.get("payload")
    if isinstance(payload, dict):
        return str(payload.get("tool_name") or "")
    return ""


def _tool_event_from_stream_event(
    context: AgentRunContext,
    event: dict[str, Any],
    tool_names_by_call_id: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    raw_event = str(event.get("event") or event.get("method") or "").strip()
    if event.get("method") == "tools":
        return _tool_event_from_deepagents_tools_protocol(
            context,
            event,
            tool_names_by_call_id if tool_names_by_call_id is not None else {},
        )
    if raw_event == "on_tool_start":
        tool_name = _tool_name_from_event(event)
        if not tool_name:
            return None
        return _normalize_stream_tool_call(
            context,
            tool_name=tool_name,
            status="started",
            payload=_tool_start_payload(event),
        )
    if raw_event == "on_tool_end":
        tool_name = _tool_name_from_event(event)
        if not tool_name:
            return None
        return _normalize_stream_tool_call(
            context,
            tool_name=tool_name,
            status="completed",
            payload=_tool_end_payload(event),
        )
    if raw_event == "on_tool_error":
        tool_name = _tool_name_from_event(event)
        if not tool_name:
            return None
        return _normalize_stream_tool_call(
            context,
            tool_name=tool_name,
            status="failed",
            payload=_tool_error_payload(event),
        )
    return None


def _tool_event_from_deepagents_tools_protocol(
    context: AgentRunContext,
    event: dict[str, Any],
    tool_names_by_call_id: dict[str, str],
) -> dict[str, Any] | None:
    params = event.get("params")
    if not isinstance(params, dict):
        return None
    data = params.get("data")
    if not isinstance(data, dict):
        return None
    raw_status = _first_nonempty_string(data.get("event"), data.get("status"))
    status = _normalize_tool_status(raw_status)
    tool_call_id = _first_nonempty_string(
        data.get("tool_call_id"), data.get("id"), data.get("run_id")
    )
    tool_name = _first_nonempty_string(
        data.get("tool_name"),
        data.get("name"),
        tool_names_by_call_id.get(tool_call_id),
    )
    if tool_call_id and tool_name:
        tool_names_by_call_id[tool_call_id] = tool_name
    if not tool_name:
        return None
    if tool_name in NOTE_TOOL_NAMES:
        return _normalize_stream_tool_call(
            context,
            tool_name=tool_name,
            status=status,
            payload=_notes_tool_event_payload(
                tool_name,
                status,
                tool_call_id=tool_call_id,
                tool_input=data.get("input"),
                tool_output=data.get("output"),
            ),
        )
    payload: dict[str, Any] = {"tool_call_id": tool_call_id}
    tool_input = data.get("input")
    if isinstance(tool_input, dict):
        payload.update(_compact_payload_mapping(tool_input))
        payload["input"] = _compact_payload_value(tool_input)
    elif tool_input is not None:
        payload["input"] = _compact_payload_value(tool_input)
    output = data.get("output")
    if output is not None:
        payload["output_preview"] = _payload_preview_text(output)
        payload["output_size_chars"] = len(str(output))
        if tool_name == "execute":
            exit_code = _execute_exit_code_from_output(output)
            if exit_code is not None:
                payload["exit_code"] = exit_code
    error = data.get("error")
    if error is not None:
        payload["error"] = _payload_preview_text(error)
    return _normalize_stream_tool_call(
        context,
        tool_name=tool_name,
        status=status,
        payload=_drop_empty_payload_values(payload),
    )


def _tool_name_from_event(event: dict[str, Any]) -> str:
    data = event.get("data")
    data_mapping = data if isinstance(data, dict) else {}
    return _first_nonempty_string(
        event.get("name"),
        event.get("tool_name"),
        data_mapping.get("name"),
        data_mapping.get("tool_name"),
    )


def _tool_start_payload(event: dict[str, Any]) -> dict[str, Any]:
    raw_data = event.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    payload: dict[str, Any] = {
        "tool_call_id": _first_nonempty_string(
            event.get("run_id"), data.get("run_id"), data.get("id")
        ),
    }
    tool_input = data.get("input")
    tool_name = _tool_name_from_event(event)
    if tool_name in NOTE_TOOL_NAMES:
        return _notes_tool_event_payload(
            tool_name,
            "started",
            tool_call_id=str(payload.get("tool_call_id") or ""),
            tool_input=tool_input,
        )
    if isinstance(tool_input, dict):
        payload.update(_compact_payload_mapping(tool_input))
        payload["input"] = _compact_payload_value(tool_input)
    elif tool_input is not None:
        payload["input"] = _compact_payload_value(tool_input)
    return _drop_empty_payload_values(payload)


def _tool_end_payload(event: dict[str, Any]) -> dict[str, Any]:
    raw_data = event.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    output = data.get("output")
    payload: dict[str, Any] = {
        "tool_call_id": _first_nonempty_string(
            event.get("run_id"), data.get("run_id"), data.get("id")
        ),
    }
    tool_name = _tool_name_from_event(event)
    if tool_name in NOTE_TOOL_NAMES:
        return _notes_tool_event_payload(
            tool_name,
            "completed",
            tool_call_id=str(payload.get("tool_call_id") or ""),
            tool_output=output,
        )
    if output is not None:
        output_text = _payload_preview_text(output)
        payload["output_preview"] = output_text
        payload["output_size_chars"] = len(str(output))
        if tool_name == "execute":
            exit_code = _execute_exit_code_from_output(output)
            if exit_code is not None:
                payload["exit_code"] = exit_code
    return _drop_empty_payload_values(payload)


def _tool_error_payload(event: dict[str, Any]) -> dict[str, Any]:
    raw_data = event.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    error = data.get("error") or event.get("error")
    payload: dict[str, Any] = {
        "tool_call_id": _first_nonempty_string(
            event.get("run_id"), data.get("run_id"), data.get("id")
        ),
    }
    tool_name = _tool_name_from_event(event)
    if tool_name in NOTE_TOOL_NAMES:
        return _notes_tool_event_payload(
            tool_name,
            "failed",
            tool_call_id=str(payload.get("tool_call_id") or ""),
        )
    if error is not None:
        payload["error"] = _payload_preview_text(error)
    return _drop_empty_payload_values(payload)


def _notes_tool_event_payload(
    tool_name: str,
    status: str,
    *,
    tool_call_id: str = "",
    tool_input: Any = None,
    tool_output: Any = None,
) -> dict[str, Any]:
    """Project a Notes lifecycle event without retaining private note text.

    This runs before generic payload compaction. Queries, titles, excerpts,
    bodies, proposal Markdown, cursors, and read tokens therefore never enter a
    durable event even transiently through ``input`` or ``output_preview``.
    """

    payload: dict[str, Any] = {}
    normalized_call_id = str(tool_call_id or "").strip()
    if normalized_call_id:
        payload["tool_call_id"] = normalized_call_id[:256]

    source: Mapping[str, Any] | None = None
    if status == "started" and isinstance(tool_input, Mapping):
        source = tool_input
    elif status == "completed":
        if isinstance(tool_output, Mapping):
            source = tool_output
        else:
            output_text = _chunk_text(tool_output)
            source = _json_object_from_text(output_text) if output_text else None

    if source is not None:
        payload.update(_safe_notes_trace_metadata(tool_name, status, source))
    elif status in {"failed", "error"}:
        payload["error"] = "notes_tool_failed"
    return payload


def _redact_notes_tool_payload(
    tool_name: str,
    status: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Defense-in-depth for every current and future Notes event protocol."""

    safe: dict[str, Any] = {}
    tool_call_id = str(payload.get("tool_call_id") or "").strip()
    if tool_call_id:
        safe["tool_call_id"] = tool_call_id[:256]
    safe.update(_safe_notes_trace_metadata(tool_name, status, payload))
    if status in {"failed", "error"} and "error" not in safe:
        safe["error"] = "notes_tool_failed"
    return safe


def _safe_notes_trace_metadata(
    tool_name: str,
    status: str,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    if isinstance(source.get("ok"), bool):
        safe["ok"] = source["ok"]
    error = _safe_notes_trace_code(source.get("error"))
    if error:
        safe["error"] = error

    if tool_name == "search_notes":
        if status == "completed":
            result_count = source.get("result_count")
            if not isinstance(result_count, int) or isinstance(result_count, bool):
                notes = source.get("notes")
                result_count = len(notes) if isinstance(notes, list) else None
            if isinstance(result_count, int) and 0 <= result_count <= 20:
                safe["result_count"] = result_count
            if isinstance(source.get("has_more"), bool):
                safe["has_more"] = source["has_more"]
        return safe

    note_id = _safe_notes_trace_identifier(source.get("note_id"))
    if note_id:
        safe["note_id"] = note_id

    if tool_name == "read_note":
        if status == "completed":
            revision = _safe_notes_trace_int(source.get("revision"))
            if revision is not None:
                safe["revision"] = revision
            returned_bytes = _safe_notes_trace_int(
                source.get("returned_bytes"),
                allow_zero=True,
                maximum=64_000,
            )
            if returned_bytes is not None:
                safe["returned_bytes"] = returned_bytes
            if isinstance(source.get("has_more"), bool):
                safe["has_more"] = source["has_more"]
        return safe

    if tool_name == "propose_note_append":
        revision = _safe_notes_trace_int(
            source.get("expected_revision", source.get("base_revision"))
        )
        if revision is not None:
            safe["expected_revision"] = revision
        if status == "completed":
            proposal_id = _safe_notes_trace_identifier(source.get("proposal_id"))
            if proposal_id:
                safe["proposal_id"] = proposal_id
            expires_at = _safe_notes_trace_timestamp(source.get("expires_at"))
            if expires_at:
                safe["expires_at"] = expires_at
            proposal_status = _safe_notes_trace_code(
                source.get("proposal_status", source.get("status"))
            )
            if proposal_status:
                safe["proposal_status"] = proposal_status
        return safe
    return safe


def _safe_notes_trace_identifier(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip()
    if len(normalized) > 512:
        return ""
    return normalized if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", normalized) else ""


def _safe_notes_trace_timestamp(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip()
    if len(normalized) > 80:
        return ""
    return normalized if re.fullmatch(r"[0-9T:.+Z-]+", normalized) else ""


def _safe_notes_trace_code(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip().lower()
    if len(normalized) > 64:
        return ""
    return normalized if re.fullmatch(r"[a-z][a-z0-9_]*", normalized) else ""


def _safe_notes_trace_int(
    value: Any,
    *,
    allow_zero: bool = False,
    maximum: int = (1 << 63) - 1,
) -> int | None:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if minimum <= value <= maximum else None


def _normalize_stream_tool_call(
    context: AgentRunContext,
    *,
    tool_name: str,
    status: str,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized_payload = dict(payload or {})
    if tool_name in NOTE_TOOL_NAMES:
        normalized_payload = _redact_notes_tool_payload(
            tool_name,
            status,
            normalized_payload,
        )
    elif note_access_from_selection_context(context.selection_context).enabled:
        # A model can copy untrusted Note text into the arguments or result of
        # any other tool. Keep only lifecycle identity even if a future change
        # accidentally expands the deliberately narrow Notes agent surface.
        tool_call_id = str(normalized_payload.get("tool_call_id") or "").strip()
        normalized_payload = {"redacted": True}
        if tool_call_id:
            normalized_payload["tool_call_id"] = tool_call_id[:256]
        return normalize_tool_call(
            context,
            tool_name=tool_name,
            status=status,
            payload=normalized_payload,
        )
    return normalize_tool_call(
        context,
        tool_name=tool_name,
        status=status,
        payload=_annotate_async_delegation_payload(tool_name, status, normalized_payload),
    )


def _annotate_execute_runtime_image(
    tool_event: dict[str, Any],
    image_digest: str,
) -> dict[str, Any]:
    """Bind execute lifecycle evidence to the immutable launched image ID."""

    payload = tool_event.get("payload")
    if not isinstance(payload, dict) or payload.get("tool_name") != "execute":
        return tool_event
    normalized = str(image_digest or "").strip().lower()
    if re.fullmatch(r"sha256:[0-9a-f]{64}", normalized) is None:
        return tool_event
    annotated = dict(tool_event)
    annotated["payload"] = {**payload, "runtime_image_digest": normalized}
    return annotated


def _annotate_async_delegation_payload(
    tool_name: str,
    status: str,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    event_payload = dict(payload or {})
    if tool_name not in ASYNC_TASK_TOOL_NAMES:
        return event_payload

    event_payload.setdefault("delegation_mode", "async_subagent")
    task_ids = _payload_strings(event_payload.get("async_task_id"))
    task_ids += _payload_strings(event_payload.get("async_task_ids"))
    task_ids += _payload_strings(event_payload.get("task_id"))
    task_ids += _payload_strings(event_payload.get("thread_id"))

    subagent_names = _payload_strings(event_payload.get("async_subagent_name"))
    subagent_names += _payload_strings(event_payload.get("async_subagent_names"))
    subagent_names += _payload_strings(event_payload.get("subagent_type"))
    subagent_names += _payload_strings(event_payload.get("agent_name"))
    subagent_names += _payload_strings(event_payload.get("agent"))

    statuses = _payload_strings(event_payload.get("async_status"))
    statuses += _payload_strings(event_payload.get("async_statuses"))
    errors = _payload_strings(event_payload.get("async_error"))
    errors += _payload_strings(event_payload.get("async_errors"))
    errors += _payload_strings(event_payload.get("error"))

    output_text = str(event_payload.get("output_preview") or event_payload.get("output") or "")
    parsed = _json_object_from_text(output_text)
    if parsed:
        task_ids += _payload_strings(parsed.get("thread_id"))
        task_ids += _payload_strings(parsed.get("task_id"))
        subagent_names += _payload_strings(parsed.get("subagent_name"))
        subagent_names += _payload_strings(parsed.get("subagent_type"))
        subagent_names += _payload_strings(parsed.get("agent_name"))
        subagent_names += _payload_strings(parsed.get("agent"))
        statuses += _payload_strings(parsed.get("status"))
        errors += _payload_strings(parsed.get("error"))
        result = _first_nonempty_string(parsed.get("result"))
        if result:
            event_payload.setdefault("async_result_preview", _payload_preview_text(result))

    task_ids += _async_task_ids_from_text(output_text)
    subagent_names += _async_agent_names_from_text(output_text)
    statuses += _async_statuses_from_text(output_text)
    failure_text = _async_failure_text(output_text)
    if failure_text:
        errors.append(failure_text)
    else:
        errors += _async_errors_from_text(output_text)

    task_ids = _dedupe_strings(task_ids)
    subagent_names = _dedupe_strings(subagent_names)
    statuses = _dedupe_strings(statuses)
    errors = _dedupe_strings(errors)

    if task_ids:
        event_payload["async_task_ids"] = task_ids
        event_payload.setdefault("async_task_id", task_ids[0])
    if subagent_names:
        event_payload["async_subagent_names"] = subagent_names
        event_payload.setdefault("async_subagent_name", subagent_names[0])
    if statuses:
        event_payload["async_statuses"] = statuses
        event_payload.setdefault("async_status", statuses[0])
    if errors:
        event_payload["async_errors"] = errors
        event_payload.setdefault("async_error", errors[0])

    has_failure_status = any(status.lower() in ASYNC_FAILURE_STATUSES for status in statuses)
    if status in {"failed", "error"} or has_failure_status or errors:
        event_payload["async_failure"] = True
    return event_payload


def _payload_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list | tuple | set):
        values: list[str] = []
        for item in value:
            values.extend(_payload_strings(item))
        return values
    text = str(value).strip()
    return [text] if text else []


def _dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _async_task_ids_from_text(text: str) -> list[str]:
    ids: list[str] = []
    for match in re.finditer(r"\btask_id:\s*([^\s,;]+)", text):
        task_id = match.group(1).strip()
        if task_id:
            ids.append(task_id)
    for match in re.finditer(r"\bCancelled async subagent task:\s*([^\s,;]+)", text):
        task_id = match.group(1).strip()
        if task_id:
            ids.append(task_id)
    return ids


def _async_agent_names_from_text(text: str) -> list[str]:
    names: list[str] = []
    for match in re.finditer(r"\bagent:\s*([^\s,;]+)", text):
        name = match.group(1).strip()
        if name:
            names.append(name)
    for match in re.finditer(r"async subagent ['\"]([^'\"]+)['\"]", text, re.IGNORECASE):
        name = match.group(1).strip()
        if name:
            names.append(name)
    return names


def _async_statuses_from_text(text: str) -> list[str]:
    statuses: list[str] = []
    for match in re.finditer(r"\bstatus:\s*([A-Za-z_:-]+)", text):
        status = match.group(1).strip()
        if status:
            statuses.append(status)
    if re.search(r"\bCancelled async subagent task:\s*[^\s,;]+", text):
        statuses.append("cancelled")
    return statuses


def _async_errors_from_text(text: str) -> list[str]:
    errors: list[str] = []
    for line in text.splitlines():
        for match in re.finditer(
            r"\berror:\s*(.+?)(?=\s+\b(?:task_id|agent|status|error):|$)",
            line,
        ):
            error = " ".join(match.group(1).strip().split())
            if error:
                errors.append(error)
    return errors


def _async_failure_text(text: str) -> str:
    stripped = " ".join(text.strip().split())
    if not stripped:
        return ""
    lowered = stripped.lower()
    failure_prefixes = (
        "failed to launch async subagent",
        "failed to get run status",
        "failed to update async subagent",
        "failed to cancel run",
        "unknown async subagent type",
        "no async subagents are configured",
        "no tracked task found",
        "unknown async subagent task",
        "async subagent task is missing required state",
        "task_id is required",
        "start_async_task description is required",
        "update_async_task message is required",
        "agentruncontext is required",
    )
    if any(lowered.startswith(prefix) for prefix in failure_prefixes):
        return stripped[:500]
    if "requires async invocation" in lowered:
        return stripped[:500]
    return ""


def _json_object_from_text(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first >= 0 and last > first:
        candidates.append(stripped[first : last + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _normalize_tool_status(status: str) -> str:
    normalized = status.strip().lower()
    if normalized in {"end", "complete", "completed", "success", "succeeded", "tool-finished"}:
        return "completed"
    if normalized in {"error", "errored", "failed", "failure", "tool-error", "tool-failed"}:
        return "failed"
    return "started"


def _subagent_message_event_from_stream_event(
    context: AgentRunContext,
    event: dict[str, Any],
    dynamic_namespace_subagent_names: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    source = _subagent_source_from_event(event, dynamic_namespace_subagent_names)
    if not source:
        return None
    text = _stream_text_delta(event)
    if not text:
        return None
    namespace = _event_namespace_list(event)
    task_id = _first_nonempty_string(event.get("run_id"), _metadata_value(event, "run_id"))
    return normalize_subagent_message_delta(
        context,
        name=source,
        text=text,
        task_id=task_id or None,
        payload={"namespace": namespace} if namespace else None,
        redacted=note_access_from_selection_context(context.selection_context).enabled,
    )


def _annotate_tool_event_scope(
    tool_event: dict[str, Any],
    stream_event: dict[str, Any],
    dynamic_namespace_subagent_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    subagent_name = _subagent_source_from_event(
        stream_event,
        dynamic_namespace_subagent_names,
    )
    if not subagent_name:
        return tool_event
    namespace = _event_namespace_list(stream_event)
    payload = dict(tool_event.get("payload") or {})
    if namespace:
        payload.setdefault("namespace", namespace)
    payload.setdefault("subagent_name", subagent_name)
    scoped = dict(tool_event)
    scoped["payload"] = payload
    scoped["agent_role"] = subagent_name
    tool_name = str(payload.get("tool_name") or "").strip()
    if tool_name:
        scoped["node_name"] = f"{subagent_name}:tool:{tool_name}"
    return scoped


def _annotate_usage_event_scope(
    usage_event: dict[str, Any],
    stream_event: dict[str, Any],
    dynamic_namespace_subagent_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    subagent_name = _subagent_source_from_event(
        stream_event,
        dynamic_namespace_subagent_names,
    )
    if not subagent_name:
        return usage_event
    payload = dict(usage_event.get("payload") or {})
    namespace = _event_namespace_list(stream_event)
    if namespace:
        payload.setdefault("namespace", namespace)
    payload.setdefault("subagent_name", subagent_name)
    scoped = dict(usage_event)
    scoped["payload"] = payload
    scoped["agent_role"] = subagent_name
    scoped["node_name"] = f"{subagent_name}:model"
    return scoped


def _track_task_subagent_start(
    tool_event: dict[str, Any],
    pending_task_subagent_names: list[str],
) -> None:
    if tool_event.get("event_kind") != "tool_call.started":
        return
    payload = tool_event.get("payload")
    if not isinstance(payload, dict) or payload.get("tool_name") != "task":
        return
    subagent_name = _first_nonempty_string(payload.get("subagent_type"))
    if subagent_name:
        pending_task_subagent_names.append(subagent_name)


def _bind_dynamic_task_namespace(
    event: dict[str, Any],
    pending_task_subagent_names: list[str],
    dynamic_namespace_subagent_names: dict[str, str],
) -> None:
    source = _raw_subagent_source_from_event(event)
    if not source or not pending_task_subagent_names:
        return
    if source == pending_task_subagent_names[0]:
        pending_task_subagent_names.pop(0)
        return
    if source in dynamic_namespace_subagent_names:
        return
    if not _is_dynamic_task_namespace(source):
        return
    dynamic_namespace_subagent_names[source] = pending_task_subagent_names.pop(0)


def _is_dynamic_task_namespace(source: str) -> bool:
    return source.startswith("tools:")


def _subagent_source_from_event(
    event: dict[str, Any],
    dynamic_namespace_subagent_names: dict[str, str] | None = None,
) -> str:
    source = _raw_subagent_source_from_event(event)
    if source and dynamic_namespace_subagent_names:
        return dynamic_namespace_subagent_names.get(source, source)
    return source


def _raw_subagent_source_from_event(event: dict[str, Any]) -> str:
    namespace = _event_namespace_list(event)
    if namespace:
        return str(namespace[-1]).strip()
    agent_name = _metadata_value(event, "lc_agent_name")
    if not isinstance(agent_name, str) or not agent_name.strip():
        return ""
    normalized = agent_name.strip()
    if normalized.lower() in {"ultra-research-agent", "main-agent", "coordinator"}:
        return ""
    return normalized


def _event_namespace_list(event: dict[str, Any]) -> list[Any]:
    namespace = _event_namespace(event)
    if isinstance(namespace, list | tuple):
        return list(namespace)
    if namespace:
        return [namespace]
    return []


def _metadata_value(event: dict[str, Any], key: str) -> Any:
    metadata = event.get("metadata")
    if isinstance(metadata, dict) and key in metadata:
        return metadata.get(key)
    params = event.get("params")
    if isinstance(params, dict):
        data = params.get("data")
        if isinstance(data, list | tuple):
            for item in data:
                if isinstance(item, dict) and key in item:
                    return item.get(key)
        if isinstance(data, dict) and key in data:
            return data.get(key)
    return None


def _first_nonempty_string(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


_COMPACT_PAYLOAD_MAX_DEPTH = 8
_COMPACT_PAYLOAD_MAX_NODES = 256
_COMPACT_PAYLOAD_MAX_ITEMS = 20


def _compact_payload_mapping(
    value: dict[str, Any],
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    seen = _seen if _seen is not None else set()
    budget = _budget if _budget is not None else {"nodes": _COMPACT_PAYLOAD_MAX_NODES}
    if _depth >= _COMPACT_PAYLOAD_MAX_DEPTH:
        return {"_truncated": "depth_limit"}
    identity = id(value)
    if identity in seen:
        return {"_truncated": "cycle"}
    seen.add(identity)
    compact: dict[str, Any] = {}
    try:
        for index, (key, item) in enumerate(value.items()):
            if index >= _COMPACT_PAYLOAD_MAX_ITEMS or budget["nodes"] <= 0:
                compact["_truncated"] = "item_or_node_limit"
                break
            compact[str(key)[:128]] = _compact_payload_value(
                item,
                _depth=_depth + 1,
                _seen=seen,
                _budget=budget,
            )
    finally:
        seen.discard(identity)
    return compact


def _drop_empty_payload_values(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None and value != ""}


def _compact_payload_value(
    value: Any,
    *,
    max_chars: int = 2000,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _budget: dict[str, int] | None = None,
) -> Any:
    seen = _seen if _seen is not None else set()
    budget = _budget if _budget is not None else {"nodes": _COMPACT_PAYLOAD_MAX_NODES}
    if budget["nodes"] <= 0:
        return "[truncated: node limit]"
    budget["nodes"] -= 1
    if _depth >= _COMPACT_PAYLOAD_MAX_DEPTH:
        return "[truncated: depth limit]"
    if isinstance(value, dict):
        return _compact_payload_mapping(
            value,
            _depth=_depth,
            _seen=seen,
            _budget=budget,
        )
    if isinstance(value, list | tuple):
        identity = id(value)
        if identity in seen:
            return "[truncated: cycle]"
        seen.add(identity)
        try:
            compact = [
                _compact_payload_value(
                    item,
                    max_chars=max_chars,
                    _depth=_depth + 1,
                    _seen=seen,
                    _budget=budget,
                )
                for item in value[:_COMPACT_PAYLOAD_MAX_ITEMS]
                if budget["nodes"] > 0
            ]
        finally:
            seen.discard(identity)
        if len(value) > _COMPACT_PAYLOAD_MAX_ITEMS:
            compact.append("[truncated: item limit]")
        return compact
    if isinstance(value, str):
        return value if len(value) <= max_chars else f"{value[:max_chars]}... [truncated]"
    if isinstance(value, int | float | bool) or value is None:
        return value
    return _payload_preview_text(value, max_chars=max_chars)


def _payload_preview_text(value: Any, *, max_chars: int = 2000) -> str:
    text = _chunk_text(value) or str(value)
    return text if len(text) <= max_chars else f"{text[:max_chars]}... [truncated]"


def _execute_exit_code_from_output(value: Any) -> int | None:
    """Recover Deep Agents' terminal exit marker without parsing command stdout loosely."""

    direct = (
        value.get("exit_code") if isinstance(value, dict) else getattr(value, "exit_code", None)
    )
    if isinstance(direct, int) and not isinstance(direct, bool):
        return direct
    text = _chunk_text(value) or (value if isinstance(value, str) else "")
    if not text:
        return None
    match = re.search(
        r"\[Command (?:succeeded|failed) with exit code (-?\d+)\]"
        r"(?:\n\[Output was truncated due to size limits\])?\s*\Z",
        text,
    )
    return int(match.group(1)) if match else None


def _event_namespace(event: dict[str, Any]) -> Any:
    if "namespace" in event:
        return event.get("namespace")
    params = event.get("params")
    if isinstance(params, dict):
        return params.get("namespace")
    return None


def _deepagents_values_state(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("method") != "values":
        return None
    params = event.get("params")
    if not isinstance(params, dict):
        return None
    data = params.get("data")
    if isinstance(data, dict):
        return data
    return None


def _v3_message_finish_data(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return ``(chunk, metadata)`` for a v3 deepagents ``message-finish`` event.

    The runner streams the compiled graph with ``version="v3"``, whose Pregel
    "messages" protocol emits, once per model call, a chunk of the shape
    ``{"event": "message-finish", "usage": {...}, "metadata": {...}}`` as
    ``params.data[0]``; ``params.data[1]`` is the LangGraph metadata
    (``ls_model_name``, ``langgraph_checkpoint_ns``, etc.). This is where
    per-call token usage actually lives — the v3 protocol never emits the v2
    ``on_chat_model_end`` event the older extractor keyed on. Returns ``None``
    for any other event so the caller keeps streaming normally.
    """
    if event.get("method") != "messages":
        return None
    params = event.get("params")
    if not isinstance(params, dict):
        return None
    data = params.get("data")
    if not isinstance(data, list | tuple) or not data:
        return None
    chunk = data[0]
    if not isinstance(chunk, dict) or chunk.get("event") != "message-finish":
        return None
    metadata = data[1] if len(data) > 1 and isinstance(data[1], dict) else {}
    return chunk, metadata


def _finish_reason_from_stream_event(event: dict[str, Any]) -> str:
    finish = _v3_message_finish_data(event)
    if finish is not None:
        chunk, metadata = finish
        reason = _finish_reason_from_mapping(chunk)
        if reason:
            return reason
        chunk_metadata = chunk.get("metadata")
        if isinstance(chunk_metadata, dict):
            reason = _finish_reason_from_mapping(chunk_metadata)
            if reason:
                return reason
        return _finish_reason_from_mapping(metadata)
    if str(event.get("event") or "").strip() != "on_chat_model_end":
        return ""
    data = event.get("data")
    if not isinstance(data, dict):
        return ""
    output = data.get("output")
    response_metadata = (
        output.get("response_metadata")
        if isinstance(output, dict)
        else getattr(output, "response_metadata", None)
    )
    return (
        _finish_reason_from_mapping(response_metadata)
        if isinstance(response_metadata, dict)
        else ""
    )


def _finish_reason_from_final_state(state: dict[str, Any]) -> str:
    messages = state.get("messages")
    if not isinstance(messages, list | tuple):
        return ""
    for message in reversed(messages):
        if not _is_assistant_message(message):
            continue
        response_metadata = (
            message.get("response_metadata")
            if isinstance(message, dict)
            else getattr(message, "response_metadata", None)
        )
        if isinstance(response_metadata, dict):
            return _finish_reason_from_mapping(response_metadata)
        return ""
    return ""


def _finish_reason_from_mapping(metadata: dict[str, Any]) -> str:
    incomplete = metadata.get("incomplete_details")
    return _first_nonempty_string(
        metadata.get("finish_reason"),
        metadata.get("stop_reason"),
        incomplete.get("reason") if isinstance(incomplete, dict) else None,
    )


def _usage_from_stream_event(event: dict[str, Any]) -> dict[str, int] | None:
    """Extract per-call token usage from a model-call completion event.

    Handles the v3 Pregel ``message-finish`` event the runner actually streams,
    and falls back to the v2 ``on_chat_model_end`` event (used by direct-model
    streaming and the test harness). Returns ``None`` for every other event so
    the caller can keep streaming normally.
    """
    if not isinstance(event, dict):
        return None
    finish = _v3_message_finish_data(event)
    if finish is not None:
        return _normalize_usage_counts(finish[0].get("usage"))
    if str(event.get("event") or "").strip() == "on_chat_model_end":
        data = event.get("data")
        if isinstance(data, dict):
            return _usage_metadata_from_output(data.get("output"))
    return None


def _usage_metadata_from_output(output: Any) -> dict[str, int] | None:
    if isinstance(output, dict):
        meta = output.get("usage_metadata")
    else:
        meta = getattr(output, "usage_metadata", None)
    return _normalize_usage_counts(meta)


def _normalize_usage_counts(meta: Any) -> dict[str, int] | None:
    """Coerce a ``{input,output,total}_tokens`` mapping to non-negative ints.

    Shared by the v3 ``message-finish`` usage block and the v2
    ``usage_metadata`` output, which carry the same three keys.
    """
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


def _usage_event_id_from_stream_event(
    context: AgentRunContext,
    event: dict[str, Any],
    usage: dict[str, int],
    usage_index: int,
) -> str:
    # v3 message-finish: the LangGraph checkpoint namespace is unique per model
    # call within a run, so it is a stable dedup key across NATS redelivery and
    # checkpoint resume (the control plane and UI both dedup on usage_event_id).
    finish = _v3_message_finish_data(event)
    if finish is not None:
        _, finish_metadata = finish
        checkpoint_ns = _first_nonempty_string(
            finish_metadata.get("langgraph_checkpoint_ns"),
            finish_metadata.get("checkpoint_ns"),
        )
        if checkpoint_ns:
            return f"{context.run_id}:model:{_stable_id_component(checkpoint_ns)}"

    data = event.get("data")
    metadata = event.get("metadata")
    output = data.get("output") if isinstance(data, dict) else None
    response_metadata: Any
    if isinstance(output, dict):
        response_metadata = output.get("response_metadata")
        output_id = _first_nonempty_string(output.get("id"))
    else:
        response_metadata = getattr(output, "response_metadata", None)
        output_id = _first_nonempty_string(getattr(output, "id", None))

    event_run_id = _first_nonempty_string(
        event.get("run_id"),
        event.get("id"),
        metadata.get("run_id") if isinstance(metadata, dict) else "",
        metadata.get("langsmith_run_id") if isinstance(metadata, dict) else "",
        output_id,
        response_metadata.get("id") if isinstance(response_metadata, dict) else "",
        response_metadata.get("response_id") if isinstance(response_metadata, dict) else "",
    )
    if event_run_id:
        return f"{context.run_id}:model:{_stable_id_component(event_run_id)}"

    fingerprint_payload = {
        "event": event.get("event"),
        "index": usage_index,
        "metadata": {
            "checkpoint_id": metadata.get("checkpoint_id") if isinstance(metadata, dict) else "",
            "checkpoint_ns": metadata.get("checkpoint_ns") if isinstance(metadata, dict) else "",
            "langgraph_node": metadata.get("langgraph_node") if isinstance(metadata, dict) else "",
            "langgraph_step": metadata.get("langgraph_step") if isinstance(metadata, dict) else "",
            "task_id": metadata.get("task_id") if isinstance(metadata, dict) else "",
        },
        "model": _model_name_from_event(event),
        "usage": usage,
    }
    encoded = json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]
    return f"{context.run_id}:model:{digest}"


def _stable_id_component(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]+", "-", text).strip("-")
    if cleaned and len(cleaned) <= 96:
        return cleaned
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
    return digest


def _model_name_from_event(event: dict[str, Any]) -> str:
    finish = _v3_message_finish_data(event)
    if finish is not None:
        _, finish_metadata = finish
        name = _first_nonempty_string(
            finish_metadata.get("ls_model_name"),
            finish_metadata.get("model_name"),
        )
        if name:
            return name
    metadata = event.get("metadata")
    if isinstance(metadata, dict):
        name = _first_nonempty_string(metadata.get("ls_model_name"), metadata.get("model_name"))
        if name:
            return name
    data = event.get("data")
    if isinstance(data, dict):
        output = data.get("output")
        if isinstance(output, dict):
            response_metadata = output.get("response_metadata")
        else:
            response_metadata = getattr(output, "response_metadata", None)
        if isinstance(response_metadata, dict):
            return _first_nonempty_string(
                response_metadata.get("model_name"),
                response_metadata.get("model"),
            )
    return ""


def _provider_name_from_event(event: dict[str, Any]) -> str:
    finish = _v3_message_finish_data(event)
    if finish is not None:
        _, finish_metadata = finish
        provider = _first_nonempty_string(
            finish_metadata.get("ls_provider"),
            finish_metadata.get("provider"),
            finish_metadata.get("provider_name"),
        )
        if provider:
            return provider
    metadata = event.get("metadata")
    if isinstance(metadata, dict):
        provider = _first_nonempty_string(
            metadata.get("ls_provider"),
            metadata.get("provider"),
            metadata.get("provider_name"),
        )
        if provider:
            return provider
    return ""


def _coerce_int(value: Any) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return 0
    return result if result > 0 else 0


def _usage_from_prior_payload(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return _empty_token_usage()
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


def _stream_text_delta(event: dict[str, Any]) -> str:
    if event.get("event") == "on_chat_model_stream":
        return _chunk_text((event.get("data") or {}).get("chunk"))
    if event.get("method") != "messages":
        return ""
    params = event.get("params")
    if not isinstance(params, dict):
        return ""
    data = params.get("data")
    if not isinstance(data, list | tuple) or not data:
        return ""
    chunk = data[0]
    if not isinstance(chunk, dict):
        if isinstance(chunk, AIMessage | AIMessageChunk):
            return _chunk_text(chunk)
        if isinstance(chunk, HumanMessage | SystemMessage):
            return ""
        return ""
    if chunk.get("event") != "content-block-delta":
        return ""
    return _chunk_text(chunk.get("delta"))


def _stream_event_has_response_phase(event: dict[str, Any]) -> bool:
    """A streamed chunk labels its text block with a Responses phase.

    v3 ``content-block-start``/``-finish`` events carry the whole block, and a
    raw Responses chunk carries the phase on a message's first block. Deltas
    never do, and Chat Completions blocks have no phase.
    """
    if event.get("event") == "on_chat_model_stream":
        chunk = (event.get("data") or {}).get("chunk")
    elif event.get("method") == "messages":
        params = event.get("params")
        data = params.get("data") if isinstance(params, dict) else None
        if not isinstance(data, list | tuple) or not data:
            return False
        chunk = data[0]
        if isinstance(chunk, dict):
            block = chunk.get("content")
            return isinstance(block, dict) and block.get("phase") in RESPONSE_PHASES
    else:
        return False
    blocks = getattr(chunk, "content", None)
    return isinstance(blocks, list | tuple) and any(
        isinstance(block, dict) and block.get("phase") in RESPONSE_PHASES for block in blocks
    )


def _response_text_from_final_state(state: dict[str, Any] | None) -> str:
    return _final_response_from_state(state)[0]


def _final_response_from_state(state: dict[str, Any] | None) -> tuple[str, bool]:
    """Text of the turn's closing assistant segment(s), not just the last one.

    A finished turn can be shaped ``[report AIMessage(tool_calls=[write_todos]),
    ToolMessage(write_todos), coda AIMessage]``: the model writes its report,
    marks its todos complete, then signs off. Taking only the last AIMessage
    persists the coda and silently drops the report (the truncated-response
    incident). Walk back from the end collecting every trailing assistant
    segment, treating bookkeeping-only tool results as transparent, and stop at
    the first substantive boundary so mid-turn narration stays out.
    """
    if not isinstance(state, dict):
        return "", False
    messages = state.get("messages")
    if not isinstance(messages, list | tuple):
        return "", False
    last_user_index = _last_user_message_index(messages)
    candidate_messages = messages[last_user_index + 1 :] if last_user_index >= 0 else messages
    segments: list[str] = []
    has_response_phase = False
    for message in reversed(candidate_messages):
        if _is_assistant_message(message):
            content = (
                message.get("content")
                if isinstance(message, dict)
                else getattr(message, "content", None)
            )
            text, phased = assistant_answer_text(content)
            has_response_phase |= phased
            if text.strip():
                segments.append(text)
            continue
        if _is_tool_message(message) and _tool_message_name(message) in _BOOKKEEPING_TOOL_NAMES:
            continue
        if segments or has_response_phase:
            break
    return "\n\n".join(reversed(segments)), has_response_phase


def _last_user_message_index(messages: list[Any] | tuple[Any, ...]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if _is_user_message(messages[index]):
            return index
    return -1


def _is_user_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role in {"user", "human"}
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role in {"user", "human"}:
        return True
    return message.__class__.__name__ == "HumanMessage"


def _is_assistant_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role in {"assistant", "ai"}
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role in {"assistant", "ai"}:
        return True
    return message.__class__.__name__ == "AIMessage"


def _is_tool_message(message: Any) -> bool:
    if isinstance(message, dict):
        role = str(message.get("role") or message.get("type") or "").lower()
        return role == "tool"
    role = str(getattr(message, "role", "") or getattr(message, "type", "") or "").lower()
    if role == "tool":
        return True
    return message.__class__.__name__ == "ToolMessage"


def _tool_message_name(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("name") or "")
    return str(getattr(message, "name", "") or "")


def _chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list | tuple):
        return "".join(content_block_text(item) for item in content)
    if isinstance(content, dict):
        return content_block_text(content)
    return ""
