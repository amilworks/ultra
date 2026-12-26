"""Recognizes requests to compute how a dynamical system behaves, which owe a results contract."""

from __future__ import annotations

import re
import unicodedata

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.words import FENCED_CODE_BLOCK

_DYNAMICAL_RIGOR_CLAUSE_SPLIT_RE = re.compile(r"[?!;\n]+|\.(?!\d)")
_DYNAMICAL_RIGOR_TASK_TRANSITION_RE = re.compile(
    r"\b(?:and\s+instead|instead|rather)\b",
    re.IGNORECASE,
)
_DYNAMICAL_RIGOR_LEADING_PLOT_CONSTRAINT_RE = re.compile(
    r"^\s*(?:do\s+not|don't|dont|avoid(?:ing)?|without)\s+plot(?:ting)?\b"
    r"\s*,?\s*(?:(?:but|then)\s+)?",
    re.IGNORECASE,
)
_DYNAMICAL_RIGOR_NEGATED_ACTION_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|avoid(?:ing)?|without)\s+"
    r"(?:(?:run|running|perform|performing|conduct|conducting)\s+)?"
    r"(?:comput\w*|calculat\w*|estimat\w*|simulat\w*|integrat\w*|sweep\w*|"
    r"classif\w*|distinguish\w*|determin\w*|generat\w*|construct\w*|plot\w*|"
    r"map\w*|analy[sz]\w*|study\w*)"
    r"(?:(?!\b(?:but|yet|and\s+instead|instead|rather)\b)[^,])*"
    r"(?:,|(?=\b(?:but|yet|and\s+instead|instead|rather)\b)|$)",
    re.IGNORECASE,
)
_DYNAMICAL_ACTION_BOUNDARY = r"(?:^|,\s*(?:(?:then|but|yet)\s+)?|\b(?:then|but|yet)\s+)"
_DYNAMICAL_REQUEST_WRAPPER = (
    r"(?:please\s+)?(?:"
    r"(?:can|could|would)\s+you\s+(?:please\s+)?"
    r"|i\s+(?:want|need)\s+you\s+to\s+"
    r"|i\s+would\s+like\s+you\s+to\s+"
    r")?"
)
_DYNAMICAL_DIRECT_MODEL_MODIFIER = (
    r"(?:"
    r"(?:lorenz|rossler)(?:\s+(?:systems?|models?|equations?|attractors?|dynamics))?"
    r"|duffing(?:\s+(?:oscillators?|equations?|systems?|models?|responses?|dynamics))?"
    r"|henon(?:\s+maps?)?"
    r"|logistic\s+maps?"
    r"|(?:driven|double)\s+pendulums?"
    r"|(?:nonlinear|dynamical)\s+(?:systems?|models?|equations?|oscillators?)"
    r")"
)
_DYNAMICAL_GENERIC_MODEL_OBJECT = (
    r"(?:(?!(?:about|of|on|for|while|before|after|with|using|from|in|into|"
    r"within|between|through)\b)[a-z0-9]+\s+){0,3}"
    r"(?:nonlinear|dynamical)\s+(?:systems?|models?|equations?|oscillators?)"
    r"(?:\s+models?)?"
)
_DYNAMICAL_EXPLICIT_MODEL_OBJECT = (
    r"(?:"
    r"(?:lorenz|rossler)\s+(?:systems?|models?|equations?|attractors?|dynamics)"
    r"|duffing\s+(?:oscillators?|equations?|systems?|models?|responses?|dynamics)"
    r"|henon\s+maps?"
    r"|logistic\s+maps?"
    r"|(?:driven|double)\s+pendulums?"
    r"|" + _DYNAMICAL_GENERIC_MODEL_OBJECT + r")"
)
_DYNAMICAL_BOUND_MODEL_PREFIX = (
    r"(?:" + _DYNAMICAL_DIRECT_MODEL_MODIFIER + r"|" + _DYNAMICAL_GENERIC_MODEL_OBJECT + r")"
)
_DYNAMICAL_DIRECT_EVIDENCE_OBJECT = (
    r"(?:lyapunov\s+(?:exponents?|spectrum)|bifurcations?"
    r"(?:\s+(?:maps?|diagrams?))?|poincare\s+(?:sections?|maps?)|phase\s+portraits?|"
    r"basins?\s+of\s+attraction|stroboscopic\s+(?:maps?|sections?)|return\s+maps?|"
    r"regime\s+maps?|stability\s+maps?)"
)
_DYNAMICAL_DIRECT_COMPUTE_HEAD = (
    r"(?:simulations?|integrations?|parameter\s+sweeps?|"
    r"(?:numerical|computational)\s+(?:bifurcation\s+)?"
    r"(?:analys(?:is|es)|experiments?|stud(?:y|ies)))"
)
_DYNAMICAL_DIRECT_STUDY_HEAD = (
    r"(?:chaos|regime|bifurcation|stability|dynamical)\s+"
    r"(?:study|analysis|experiment|mapping)"
)
_DYNAMICAL_MODEL_COMPLEMENT = (
    r"(?:of|on|for|over|across|with|using|from|in|at)\s+"
    r"(?:(?:a|an|the)\s+)?" + _DYNAMICAL_EXPLICIT_MODEL_OBJECT
)
_DYNAMICAL_DIRECT_OBJECT_TAIL = (
    r"(?=$|[,):]|\s+(?:and|on|of|for|across|over|with|using|from|under|at|by|to|"
    r"in|into|within|between|through|then|but)\b)"
)
_DYNAMICAL_COORDINATED_SEGMENT_END = r"(?=$|\s+(?:and|then|but|yet)\b)"
_DYNAMICAL_BOUND_COMPUTED_OBJECT = (
    r"(?:(?:its|their)\s+(?:simulated\s+)?|the\s+simulated\s+)"
    r"(?:trajector(?:y|ies)|orbits?|time\s+series|state\s+series|solutions?|responses?)"
)
_DYNAMICAL_PARAMETER_DOMAIN_OBJECT = (
    r"(?:(?:a|an|the)\s+)?parameters?\s+(?:values?|ranges?|grids?|spaces?)"
)
_DYNAMICAL_NAMED_PARAMETER_ASSIGNMENT = (
    r"[a-z][a-z0-9_]{0,15}\s*=\s*[+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
)
_DYNAMICAL_DIRECT_SEGMENT_OBJECT_TAIL = (
    r"(?:"
    + _DYNAMICAL_COORDINATED_SEGMENT_END
    + r"|\s+(?:of|on|for|over|across|with|using|from|in|at|under|by)\s+"
    r"(?:"
    r"(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_EXPLICIT_MODEL_OBJECT
    + r"|"
    + _DYNAMICAL_BOUND_COMPUTED_OBJECT
    + r")"
    + _DYNAMICAL_COORDINATED_SEGMENT_END
    + r"|\s+(?:over|across)\s+"
    + _DYNAMICAL_PARAMETER_DOMAIN_OBJECT
    + _DYNAMICAL_COORDINATED_SEGMENT_END
    + r"|\s+at\s+"
    + _DYNAMICAL_NAMED_PARAMETER_ASSIGNMENT
    + _DYNAMICAL_COORDINATED_SEGMENT_END
    + r")"
)
_DYNAMICAL_DIRECT_SEGMENT_OBJECT_RE = re.compile(
    r"^(?:"
    r"(?:"
    + _DYNAMICAL_DIRECT_EVIDENCE_OBJECT
    + r"|"
    + _DYNAMICAL_EXPLICIT_MODEL_OBJECT
    + r")|"
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"[a-z]+\b\s+"
    r"(?:(?:a|an|the|this|that|these|those|my|our|your|its|their)\s+)?"
    r"(?:" + _DYNAMICAL_DIRECT_EVIDENCE_OBJECT + r"|" + _DYNAMICAL_EXPLICIT_MODEL_OBJECT + r")"
    r")" + _DYNAMICAL_DIRECT_SEGMENT_OBJECT_TAIL,
    re.IGNORECASE,
)
_DYNAMICAL_STUDY_TASK_TAIL = (
    r"(?=$|(?:[,):]\s*|\s+)(?:(?:and|then|but|yet)\s+)?(?:classif\w*|"
    r"distinguish\w*|identif\w*|determin\w*|on|of|for|across|over|with|using|"
    r"from|under|at|by|to|in|into|within|between|through)\b)"
)
_DYNAMICAL_SYSTEM_MODEL_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"(?:nonlinear|dynamical)\s+(?:systems?|models?|equations?|oscillators?)"
    r"|logistic\s+maps?"
    r"|lorenz\s+(?:systems?|models?|equations?|attractors?|dynamics|bifurcations?|"
    r"chaos(?:\s+study)?)"
    r"|duffing\s+(?:oscillators?|equations?|systems?|models?|responses?|dynamics|"
    r"bifurcations?)"
    r"|rossler\s+(?:systems?|models?|equations?|attractors?|dynamics|chaos(?:\s+study)?)"
    r"|henon\s+maps?"
    r"|(?:driven|double)\s+pendulums?"
    r")\b",
    re.IGNORECASE,
)
_DYNAMICAL_REGIME_EVIDENCE_RE = re.compile(
    r"\b(?:"
    r"lyapunov\s+(?:exponents?|spectrum)|bifurcations?|poincare\s+(?:sections?|maps?)"
    r"|phase\s+portraits?|basins?\s+of\s+attraction|stroboscopic\s+"
    r"(?:maps?|sections?|sampling|plots?)|return\s+maps?|chaos|chaotic|regimes?"
    r"|stability|periodic|quasiperiodic|oscillatory"
    r")\b",
    re.IGNORECASE,
)
_DYNAMICAL_ACTIVE_COMPUTE_RE = re.compile(
    _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:comput\w*|calculat\w*|estimat\w*|simulat\w*|integrat\w*|sweep\w*)\b\s+"
    r"(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_EXPLICIT_MODEL_OBJECT
    + _DYNAMICAL_DIRECT_OBJECT_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:comput\w*|calculat\w*|estimat\w*|simulat\w*|integrat\w*|sweep\w*)\b\s+"
    r"(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_DIRECT_EVIDENCE_OBJECT
    + r"\s+"
    + _DYNAMICAL_MODEL_COMPLEMENT
    + _DYNAMICAL_DIRECT_OBJECT_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:generat\w*|construct\w*|plot\w*|map)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_BOUND_MODEL_PREFIX
    + r"\s+"
    + _DYNAMICAL_DIRECT_EVIDENCE_OBJECT
    + _DYNAMICAL_DIRECT_OBJECT_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:generat\w*|construct\w*|plot\w*|map)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_DIRECT_EVIDENCE_OBJECT
    + r"\s+"
    + _DYNAMICAL_MODEL_COMPLEMENT
    + _DYNAMICAL_DIRECT_OBJECT_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:run|perform|conduct)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_BOUND_MODEL_PREFIX
    + r"\s+"
    + _DYNAMICAL_DIRECT_COMPUTE_HEAD
    + _DYNAMICAL_DIRECT_OBJECT_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:run|perform|conduct)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_DIRECT_COMPUTE_HEAD
    + r"\s+"
    + _DYNAMICAL_MODEL_COMPLEMENT
    + _DYNAMICAL_DIRECT_OBJECT_TAIL,
    re.IGNORECASE,
)
_DYNAMICAL_ACTIVE_REGIME_DECISION_RE = re.compile(
    r"\b(?:classif\w*|distinguish\w*|identif\w*)\s+"
    r"(?:only\s+)?(?:(?:the|its|these|those)\s+)?"
    r"(?:(?:stable|unstable|oscillatory|periodic|quasiperiodic|chaotic|dynamical|"
    r"parameter)\s+(?:and\s+)?)*(?:regimes?|stability|bifurcations?)\b"
    r"|\bdetermin\w*\s+(?:whether|if)\s+"
    r"(?:(?!\b(?:then|while|before|after|whereas)\b)[^,;]){0,96}"
    r"\b(?:chaotic|periodic|quasiperiodic|stable|unstable|oscillatory)\b"
    r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"map\b(?:(?!\b(?:then|while|before|after|whereas)\b)[^,;]){0,64}"
    r"\b(?:regimes?|bifurcations?|poincare|phase\s+portraits?|basins?|stability)\b",
    re.IGNORECASE,
)
_DYNAMICAL_ACTIVE_BOUNDED_STUDY_RE = re.compile(
    _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:run|perform|conduct)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_BOUND_MODEL_PREFIX
    + r"\s+"
    + _DYNAMICAL_DIRECT_STUDY_HEAD
    + _DYNAMICAL_STUDY_TASK_TAIL
    + r"|"
    + _DYNAMICAL_ACTION_BOUNDARY
    + _DYNAMICAL_REQUEST_WRAPPER
    + r"(?:run|perform|conduct)\b\s+(?:(?:a|an|the)\s+)?"
    + _DYNAMICAL_DIRECT_STUDY_HEAD
    + r"\s+"
    + _DYNAMICAL_MODEL_COMPLEMENT
    + _DYNAMICAL_STUDY_TASK_TAIL,
    re.IGNORECASE,
)
_DYNAMICAL_TASK_ASSOCIATION_BARRIER_RE = re.compile(
    r"\b(?:while|before|after|whereas|cit(?:e|es|ed|ing)|discuss(?:es|ed|ing)?|"
    r"compar(?:e|es|ed|ing)|reviews?|summar(?:y|ies|ize[ds]?|izing)|reports?|"
    r"critiques?|literature)\b",
    re.IGNORECASE,
)
_DYNAMICAL_COORDINATED_SEGMENT_RE = re.compile(
    r"(?:[,:]\s*(?:(?:and|then|but|yet)\s+)?|\b(?:and|then|but|yet)\s+)",
    re.IGNORECASE,
)


def _dynamical_rigor_clauses(goal: str) -> tuple[str, ...]:
    """Normalize affirmative task clauses without changing shared request guards."""
    text = FENCED_CODE_BLOCK.sub(" ", str(goal or ""))
    text = "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )
    text = re.sub(r"[\u2010-\u2015\u2212-]+", " ", text).lower()
    clauses: list[str] = []
    for raw_clause in _DYNAMICAL_RIGOR_CLAUSE_SPLIT_RE.split(text):
        for task_clause in _DYNAMICAL_RIGOR_TASK_TRANSITION_RE.split(raw_clause):
            clause = _DYNAMICAL_RIGOR_LEADING_PLOT_CONSTRAINT_RE.sub("", task_clause)
            clause = _DYNAMICAL_RIGOR_NEGATED_ACTION_RE.sub(" ", clause)
            clause = " ".join(clause.strip(" ,").split())
            if clause:
                clauses.append(clause)
    return tuple(clauses)


def _next_non_dynamical_action_start(clause: str, start: int) -> int | None:
    """Return the next coordinated segment not bound to the dynamics task."""
    transitions = list(_DYNAMICAL_COORDINATED_SEGMENT_RE.finditer(clause, start))
    decisions = list(_DYNAMICAL_ACTIVE_REGIME_DECISION_RE.finditer(clause, start))
    for index, transition in enumerate(transitions):
        if any(
            decision.start() == transition.end()
            or decision.start() < transition.start() < decision.end()
            for decision in decisions
        ):
            continue
        segment_end = (
            transitions[index + 1].start() if index + 1 < len(transitions) else len(clause)
        )
        segment = clause[transition.end() : segment_end].strip(" ,:")
        if not segment:
            return transition.start()
        if _DYNAMICAL_ACTIVE_REGIME_DECISION_RE.match(segment):
            continue
        if _DYNAMICAL_DIRECT_SEGMENT_OBJECT_RE.match(segment):
            continue
        if _DYNAMICAL_ACTIVE_COMPUTE_RE.search(
            segment
        ) or _DYNAMICAL_ACTIVE_BOUNDED_STUDY_RE.search(segment):
            continue
        return transition.start()
    return None


def _has_bound_dynamical_compute_task(clause: str) -> bool:
    """Require one active computation to bind its model, evidence, and decision."""
    for active_match in _DYNAMICAL_ACTIVE_COMPUTE_RE.finditer(clause):
        barrier = _DYNAMICAL_TASK_ASSOCIATION_BARRIER_RE.search(clause, active_match.end())
        decision_limit = barrier.start() if barrier is not None else len(clause)
        task_switch = _next_non_dynamical_action_start(clause, active_match.end())
        if task_switch is not None:
            decision_limit = min(decision_limit, task_switch)
        for decision_match in _DYNAMICAL_ACTIVE_REGIME_DECISION_RE.finditer(
            clause, active_match.start(), decision_limit
        ):
            if decision_match.end() < active_match.end():
                continue
            task_span = clause[active_match.start() : decision_match.end()]
            if _DYNAMICAL_REGIME_EVIDENCE_RE.search(task_span):
                return True
    return False


def looks_dynamical_system_rigor_goal(goal: str) -> bool:
    """True only for affirmative computational dynamical-regime studies.

    Each qualifying clause must identify a genuine system/model, name
    dynamics-specific evidence, and actively request either a regime study or
    both evidence generation and a regime decision. Generic verbs, reviews,
    plots, measurements, and overloaded scientific terms fail closed.
    """
    for clause in _dynamical_rigor_clauses(goal):
        if not _DYNAMICAL_SYSTEM_MODEL_ANCHOR_RE.search(clause):
            continue
        if not _DYNAMICAL_REGIME_EVIDENCE_RE.search(clause):
            continue
        if _DYNAMICAL_ACTIVE_BOUNDED_STUDY_RE.search(clause):
            return True
        if _has_bound_dynamical_compute_task(clause):
            return True
    return False


def is_rigor_intelligence(context: AgentRunContext | None) -> bool:
    """True when the run's Intelligence selection maps to the rigor tier.

    UI vocabulary: Intelligence "High" (default) keeps standard behavior;
    Intelligence "Pro" arrives as ``workflow_hint.id == "pro_mode"`` on the
    run envelope and activates the enforced results contract.
    """
    if context is None:
        return False
    hint = context.workflow_hint if isinstance(context.workflow_hint, dict) else {}
    return str(hint.get("id") or "").strip().lower() == "pro_mode"
