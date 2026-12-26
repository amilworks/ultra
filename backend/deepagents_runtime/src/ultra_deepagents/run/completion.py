"""What a run still owes: requested files, an answer, the proof that a page works, honest claims."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.run.request import needs_answer, request_text
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.run_outputs import has_render_proof
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.words import request_classification_text

_FIGURE_REQUEST_RE = re.compile(
    r"\b("
    r"plot|plots|figure|figures|visuali[sz]e|visuali[sz]ation|graph|graphs|"
    r"chart|charts|gif|animation|animations|qualitative\s+results?"
    r")\b",
    re.IGNORECASE,
)
_CODE_REQUEST_RE = re.compile(
    r"\b(?:save|return|provide|download|export|include|deliver|attach)\b"
    r"(?:\s+(?:me|a|an|the|your|my|generated|final|training|inference|downloadable|source))*"
    r"\s+(?:code|script|notebook|python\s+file)\b"
    r"|\b(?:source\s+)?(?:code|script|notebook|python\s+file)\b"
    r"(?:\s+(?:file|artifact|output|deliverable))?"
    r"\s+(?:(?:must|should|needs?\s+to|is\s+to)\s+)?(?:be\s+)?"
    r"(?:saved|returned|provided|downloadable|exported|included|delivered|attached)\b",
    re.IGNORECASE,
)
_MODEL_REQUEST_RE = re.compile(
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
_HTML_SUFFIXES = frozenset({".html", ".htm"})
_DELEGATED_CLAIM_RE = re.compile(
    r"\b(delegated|subagent|code-runner|task verification|task confirmed)\b",
    re.IGNORECASE,
)
_DELEGATION_FALLBACK_RE = re.compile(
    r"\b(task delegation failed|delegation failed|subagent failed|local fallback|"
    r"fallback verification|verified locally|local verification)\b",
    re.IGNORECASE,
)


def missing_artifacts(
    job: RunJobEnvelope,
    artifact_events: list[dict[str, Any]],
) -> list[str]:
    requested = requested_artifact_kinds(request_text(job))
    if not requested:
        return []
    present = _present_artifact_kinds(artifact_events)
    return [kind for kind in requested if kind not in present]


def requested_artifact_kinds(text: str) -> list[str]:
    text = request_classification_text(text)
    requested: list[str] = []
    if _FIGURE_REQUEST_RE.search(text):
        requested.append("figure")
    if _CODE_REQUEST_RE.search(text):
        requested.append("code")
    if _MODEL_REQUEST_RE.search(text):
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


def missing_answer(
    job: RunJobEnvelope,
    attempt_result: TurnResult,
) -> list[str]:
    if not needs_answer(job):
        return []
    if attempt_result.final_text.strip() or attempt_result.text_after_tools.strip():
        return []
    return ["response"]


def missing_render_proof(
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
    if has_render_proof(workspace_dir, artifact_dir, html_paths):
        return []
    return ["render_proof"]


def _html_artifact_paths(artifact_events: list[dict[str, Any]]) -> list[str]:
    paths: list[str] = []
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        raw = str(payload.get("path") or payload.get("relative_path") or "").strip()
        if raw and Path(raw).suffix.lower() in _HTML_SUFFIXES:
            paths.append(raw)
    return paths


def missing_delegation_evidence(attempt_result: TurnResult) -> list[str]:
    response_text = attempt_result.written_text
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


def artifact_signature_of(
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
