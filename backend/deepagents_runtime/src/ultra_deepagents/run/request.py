"""What a run was asked to do, and with which messages it starts."""

from __future__ import annotations

from typing import Any

from ultra_deepagents.context_tools import authorize_steer_files
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.run.messages import is_assistant_message, text_of
from ultra_deepagents.run.protocol_guard import DEEPSEEK_DSML_MARKERS
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.steering import STEER_CONTENT_PREFIX, steer_agent_content, steer_file_ids


def reads_notes(job: RunJobEnvelope) -> bool:
    """Then nothing that the run reads may leave it but its answer, not even with an error."""
    return note_access_from_selection_context(job.selection_context).enabled


def needs_answer(job: RunJobEnvelope) -> bool:
    metadata = job.metadata if isinstance(job.metadata, dict) else {}
    return metadata.get("internal") is not True and metadata.get("visible_in_thread") is not False


def request_text(job: RunJobEnvelope) -> str:
    parts = [job.goal]
    # The request = the last NON-steering user message. A requeue-seeded
    # steer ("also label the axes") must not become the whole request and
    # erase the original demand classification — steers only ADD, appended
    # after the request below.
    for message in reversed(job.messages or []):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or message.get("type") or "").lower()
        if role in {"user", "human"} and not _is_steering_seed(message):
            parts.append(text_of(message.get("content")))
            break
    for message in job.messages or []:
        if not isinstance(message, dict) or not _is_steering_seed(message):
            continue
        # Only THIS run's steers add demands. Prior turns' steering rows are
        # ordinary history — folding them in resurrected long-satisfied
        # artifact demands on every requeue (review finding).
        if str(message.get("run_id") or "").strip() != job.run_id:
            continue
        parts.append(text_of(message.get("content")))
    return "\n".join(part for part in parts if part)


def starting_messages(
    job: RunJobEnvelope,
) -> tuple[list[dict[str, Any]], int]:
    messages = list(job.messages or [{"role": "user", "content": job.goal}])
    # Requeue-seeded steering rows carry their thread message_id as the graph
    # message id, unifying the add_messages id-dedup invariant with the
    # steering middleware's injections (see steering.py).
    normalized: list[dict[str, Any]] = []
    quarantined = 0
    for message in messages:
        if (
            isinstance(message, dict)
            and is_assistant_message(message)
            and any(marker in text_of(message.get("content")) for marker in DEEPSEEK_DSML_MARKERS)
        ):
            # Old workers could persist malformed DeepSeek control syntax as a
            # successful assistant response. Never feed that syntax back into
            # the next chat template: it can bias the model toward another
            # malformed tool turn or a lexical generation loop. The durable
            # transcript remains untouched for audit; only model input is
            # quarantined, with a structural trace emitted by run_job.
            quarantined += 1
            continue
        if isinstance(message, dict) and _is_steering_seed(message):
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


def _is_steering_seed(message: dict[str, Any]) -> bool:
    metadata = message.get("metadata")
    return isinstance(metadata, dict) and metadata.get("kind") == "steering"
