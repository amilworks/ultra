"""What a run still owes: requested files, an answer, the proof that a page works, honest claims."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ultra_deepagents.run.request import needs_answer, request_text
from ultra_deepagents.run.results_contract import missing_rigor_kinds
from ultra_deepagents.run.setup import Run
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.run_outputs import has_render_proof
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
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


def missing_kinds(run: Run, turn: TurnResult, outputs: list[dict[str, Any]]) -> list[str]:
    """All that is missing after this turn. It reads files, so it belongs in a thread."""
    return [
        *_missing_files(run.job, outputs),
        *_missing_answer(run.job, turn),
        *missing_render_proof(
            run.settings, outputs, workspace_dir=run.workspace_dir, artifact_dir=run.artifact_dir
        ),
        *_missing_honesty(turn),
        *missing_rigor_kinds(run.context, turn, outputs),
    ]


def _missing_files(job: RunJobEnvelope, outputs: list[dict[str, Any]]) -> list[str]:
    present = {output["payload"]["kind"] for output in outputs}
    return [kind for kind in requested_artifact_kinds(request_text(job)) if kind not in present]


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


def _missing_answer(job: RunJobEnvelope, turn: TurnResult) -> list[str]:
    return ["response"] if needs_answer(job) and not turn.has_answer else []


def missing_render_proof(
    settings: RuntimeSettings,
    outputs: list[dict[str, Any]],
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
    paths = [output["payload"]["path"] for output in outputs]
    pages = [path for path in paths if Path(path).suffix.lower() in _HTML_SUFFIXES]
    if not pages or has_render_proof(workspace_dir, artifact_dir, pages):
        return []
    return ["render_proof"]


def _missing_honesty(turn: TurnResult) -> list[str]:
    """An answer must not claim the work of a subagent when none did its work."""
    if not turn.delegation_failed or not _DELEGATED_CLAIM_RE.search(turn.written_text):
        return []
    if _DELEGATION_FALLBACK_RE.search(turn.written_text):
        return []
    return ["delegation:failed_task_fallback"]
