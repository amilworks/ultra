"""The results contract: what the answer to a computational study must state.

The checks read the text of the answer. They decide whether the model is asked once more, not
whether the science is right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.agent.rigor import is_rigor_intelligence, looks_dynamical_system_rigor_goal
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.schemas import RunJobEnvelope

_DURATION_RE = re.compile(
    r"\b(durations?|observation durations?|measurement windows?|periods?)\b",
    re.IGNORECASE,
)
_LIMITATIONS_RE = re.compile(r"limitation", re.IGNORECASE)
_UNCERTAINTY_VALUE_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?\s*(?:±|\+/-|\\pm)\s*"
    r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?",
    re.IGNORECASE,
)
_COUNT_AFTER_LABEL_RE = re.compile(
    r"\b(?:ICs?|initial conditions?|seeds?|n_ics?|n_seeds?)\b\s*(?:=|:)?\s*(\d+)",
    re.IGNORECASE,
)
_COUNT_BEFORE_LABEL_RE = re.compile(
    r"\b(\d+)\s+(?:ICs?|initial conditions?|seeds?)\b",
    re.IGNORECASE,
)
_COUNT_COLUMN_LABEL_RE = re.compile(
    r"\b(?:ICs?|initial conditions?|seeds?|n_ics?|n_seeds?)\b",
    re.IGNORECASE,
)
_INTEGER_RE = re.compile(r"\b\d+\b")
_DURATION_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b",
    re.IGNORECASE,
)
_DURATION_CELL_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\s*(?:T|periods?|cycles?)?\b",
    re.IGNORECASE,
)
_DURATION_COLUMN_LABEL_RE = re.compile(
    r"\b(?:n[_\s-]?obs|obs(?:ervation)?(?:\s+windows?)?|durations?|periods?)\b",
    re.IGNORECASE,
)
_STEP_SIZE_VALUE_RE = re.compile(
    r"\b(?:step size|time step|dt|h)\s*(?:=|:|is|was)?\s*"
    r"(?:[A-Za-z]?\s*/\s*\d+|\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
    r"|\bsteps\s+per\s+(?:period|drive|cycle)\s*(?:=|:|is|was)?\s*\d+",
    re.IGNORECASE,
)
_DECISION_RULE_RELATION_RE = re.compile(
    r"(?:\|[^|]{1,32}\|\s*(?:>|≥|>=)|estimate\s+magnitude\s+(?:>|exceeds|above))"
    r"[^.\n;]{0,80}3\s*[×x]\s*(?:its\s+)?(?:spread|std|sigma|σ)",
    re.IGNORECASE,
)
_MARGINAL_OUTCOME_RE = re.compile(
    r"\b(otherwise|else|failing that|if not)\b[^.\n;]{0,80}\b(marginal|unresolved|indeterminate)\b"
    r"|\b(marginal|unresolved|indeterminate)\b[^.\n;]{0,80}\b(otherwise|else)\b",
    re.IGNORECASE,
)
_DISCRIMINATOR_AGREEMENT_RE = re.compile(
    r"\b(poincar[eé]|phase portrait|bifurcation|histogram|held-out metric|"
    r"independent (?:check|evidence|discriminator)|discriminator)\b"
    r"[^.\n;]{0,120}\b(agree|agrees|agreed|agreeing|agreement|confirm|confirms|confirmed|"
    r"support|supports|consistent)\b"
    r"|\b(agree|agrees|agreed|agreeing|agreement|confirm|confirms|confirmed|support|supports|consistent)\b"
    r"[^.\n;]{0,120}\b(poincar[eé]|phase portrait|bifurcation|histogram|held-out metric|"
    r"independent (?:check|evidence|discriminator)|discriminator)\b",
    re.IGNORECASE,
)


def missing_rigor_kinds(
    context: AgentRunContext,
    job: RunJobEnvelope,
    attempt_result: TurnResult,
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
    response_text = attempt_result.written_text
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
        has_limitations=bool(_LIMITATIONS_RE.search(response_text)),
        has_artifact_references=has_artifact_references,
    )


def _has_decision_uncertainty(response_text: str) -> bool:
    return bool(_UNCERTAINTY_VALUE_RE.search(response_text))


def _has_sampling_basis(response_text: str) -> bool:
    return _has_minimum_ic_or_seed_count(response_text) and _has_two_observation_durations(
        response_text
    )


def _has_minimum_ic_or_seed_count(response_text: str) -> bool:
    counts: list[int] = []
    for pattern in (_COUNT_AFTER_LABEL_RE, _COUNT_BEFORE_LABEL_RE):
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
            index for index, cell in enumerate(header_cells) if _COUNT_COLUMN_LABEL_RE.search(cell)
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
                for match in _INTEGER_RE.finditer(cells[index]):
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
        if not _DURATION_RE.search(segment):
            continue
        if len(_DURATION_VALUE_RE.findall(segment)) >= 2:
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
            if _DURATION_COLUMN_LABEL_RE.search(cell)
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
                    for match in _DURATION_CELL_VALUE_RE.finditer(cells[index])
                )
                if len(values) >= 2:
                    return True
    return False


def _has_step_size_value(response_text: str) -> bool:
    return bool(_STEP_SIZE_VALUE_RE.search(response_text))


def _has_decision_rule(response_text: str) -> bool:
    return (
        bool(re.search(r"\bdecision rule\b", response_text, re.IGNORECASE))
        and bool(_DECISION_RULE_RELATION_RE.search(response_text))
        and bool(_MARGINAL_OUTCOME_RE.search(response_text))
    )


def _has_discriminator_agreement(response_text: str) -> bool:
    return bool(_DISCRIMINATOR_AGREEMENT_RE.search(response_text))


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
