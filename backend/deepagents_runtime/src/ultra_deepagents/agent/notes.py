"""The agent of a run about the user's Notes, which gets the Notes tools and nothing else."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel

from ultra_deepagents.agent.middleware import UltraRunContextPromptMiddleware
from ultra_deepagents.agent.run_context import build_notes_prompt_suffix
from ultra_deepagents.agent.sections import NOTES_SECTIONS, compose
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.agent.trace import trace_configuration
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.multimodal import TextOnlyMultimodalMiddleware
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.notes.tools import build_notes_tools
from ultra_deepagents.prompt_trace import PromptTrace
from ultra_deepagents.settings import RuntimeSettings

_PRODUCT_NOTES_GOAL_TARGET_RE = re.compile(
    r"\b(?:ultra\s+notes?|my\s+(?:notes?|notebook|lab\s+(?:notes?|log|notebook))|"
    r"my\s+(?:[\w.+#'’/-]+\s+){1,6}notes?|"
    r"(?:(?:the|a|my)\s+)?note\s+i\s+(?:wrote|saved|made|created)|"
    r"(?:(?:the|a|my)\s+)?(?:[\w.+#'’/-]+\s+){1,6}notes?\s+i\s+"
    r"(?:wrote|saved|made|created))\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_DIRECT_RE = re.compile(
    r"^(?:(?:please|kindly)\s+)?(?:access|search|find|read|look\s+(?:at|in|through|up|for)|"
    r"check|scan|use|review|open|show|list|summari[sz]e)\b|"
    r"^(?:can|could|would|will)\s+you(?:\s+please)?\s+"
    r"(?:access|search|find|read|look\s+(?:at|in|through|up|for)|check|scan|use|review|"
    r"open|show|list|summari[sz]e)\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_SOFT_DIRECT_RE = re.compile(
    r"^(?:(?:please|kindly)\s+)?(?:explain|compare|answer|tell)\b|"
    r"^(?:can|could|would|will)\s+you(?:\s+please)?\s+(?:explain|compare|answer|tell)\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_CONTENT_PREDICATE_RE = re.compile(
    r"\b(?:about|using|from)\b|\bwhat\b[^.?!;]{0,80}\bnotes?\b[^.?!;]{0,30}"
    r"\b(?:say|says|said|mention|mentions|contain|contains|include|includes)\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_BARE_SEARCH_RE = re.compile(
    r"^(?:(?:please|kindly)\s+)?search\s+notes?\b|"
    r"^(?:can|could|would|will)\s+you(?:\s+please)?\s+search\s+notes?\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_RECALL_RE = re.compile(
    r"^(?:(?:what|where|when)\s+did\s+i\s+"
    r"(?:write|note|jot|save|add|append|update|record)(?:\s+down)?\b|"
    r"(?:did|didn['’]t)\s+i(?:\s+(?:not|never))?\s+"
    r"(?:write|note|jot|save|add|append|update|record)\b|"
    r"(?:have|had)\s+i\s+(?:written|noted|jotted|saved|added|appended|updated|recorded)\b|"
    r"do\s+i\s+have\s+(?:a|any)\s+notes?\b|"
    r"(?:what\s+(?:do|does)|do)\s+my\s+notes?\s+"
    r"(?:say|says|mention|mentions|contain|contains|include|includes)\b|"
    r"what(?:['’]s|\s+is)\s+in\s+my\s+notes?\b|"
    r"(?:what|which)\s+(?:is|was)\s+my\s+"
    r"(?:(?:most\s+)?recent|latest|last|newest)\s+notes?\b)",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_ELLIPTICAL_FRAME_RE = re.compile(
    r"^(?:(?:and|also|then|okay|ok)\s*,?\s*)*(?:what|how)\s+about\s+|"
    r"^(?:and|also|then)\s*,?\s+",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_ELLIPTICAL_TARGET_RE = re.compile(
    r"^(?:my\s+(?:notes?|notebook|lab\s+(?:notes?|log|notebook))\s+"
    r"(?:about|on|regarding|concerning)\s+.+|"
    r"(?:the\s+)?(?:[\w.+#'’/-]+\s+){1,8}(?:in|from)\s+my\s+"
    r"(?:notes?|notebook|lab\s+(?:notes?|log|notebook))|"
    r"my\s+(?:[\w.+#'’/-]+\s+){1,6}notes?|"
    r"(?:the\s+)?(?:[\w.+#'’/-]+\s+){1,6}notes?\s+i\s+"
    r"(?:wrote|saved|made|created)|"
    r"(?:(?:the|a|my)\s+)?note\s+i\s+(?:wrote|saved|made|created)\s+"
    r"(?:about|on|regarding|concerning)\s+.+)$",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_CONTEXTUAL_RE = re.compile(
    r"\bnotes?\s+(?:below|above|here|attached|provided|included)\b|"
    r"\bnotes?\b[^.?!;]{0,100}\b(?:in|on|from|inside|within)\s+"
    r"(?:(?:(?:this|that|my|our|uploaded|attached|selected|the|a|an)\s+){0,3}"
    r"(?:pdf|attachment|document|file|email|message|section|slide|page|upload|report)\b|"
    r"[\w.-]+\.(?:pdf|docx?|txt|md)\b)|"
    r"\bmy\s+(?:meeting|document|pdf|slide|section|email|attachment|file|page)\s+notes?\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_META_RE = re.compile(
    r"^how\s+(?:do|can|could|would|should)\b|"
    r"\b(?:explain|show|tell)\s+(?:me\s+)?how\s+to\b|"
    r"^(?:can|could|would|will)\s+(?:(?:the\s+)?(?:model|assistant)|ultra)\b|"
    r"^are\s+you\s+able\s+to\b|^tell\s+me\s+whether\b|"
    r"^what\s+happens\s+if\b|^would\s+it\s+help\b|^should\s+(?:i|we|ultra)\b|"
    r"^(?:did\s+you|why\s+did\s+(?:you|ultra|the\s+(?:model|assistant)))\b|"
    r"^(?:(?:the\s+)?(?:assistant|model|system|prompt|instruction|example|command|source|"
    r"author|paper|email)\b[^.?!;]{0,100}\b(?:said|says|stated|states|asked|asks|"
    r"instructed|suggests?|suggested|recommends?|recommended|was|is)\b)|"
    r"^(?:review|explain|summari[sz]e|compare)\s+(?:this|the|an?)\s+"
    r"(?:question|prompt|command|instruction|example|sentence|request|phrase|wording|text)\b",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_UI_RE = re.compile(
    r"^(?:(?:and|also|then|okay|ok)\s*,?\s*)*(?:what|how)\s+about\s+"
    r"(?:(?:my\s+)?ultra\s+notes?|my\s+notes?\s+"
    r"(?:app|page|library|privacy|settings|permissions|security|search|access))\s*[?.!]*$",
    re.IGNORECASE,
)
_PRODUCT_NOTES_GOAL_DENIAL_RE = re.compile(
    r"(?:^|[.?!;]\s*(?:(?:but|actually|then)\s*,?\s*)?|"
    r"\b(?:but|actually|then)\s*,?\s+)(?:please\s+)?"
    r"(?:do\s+not|don['’]t|dont|never)\s+"
    r"(?:access|search|find|read|look|check|scan|use|review|open|show|list|summari[sz]e|"
    r"add|append|save|update|write|record|jot)\b|"
    r"\bwithout\b[^.?!;]{0,80}\b(?:accessing|searching|finding|reading|looking|checking|"
    r"scanning|using|reviewing|opening|showing|listing|summari[sz]ing)\b|"
    r"\bstop\s+(?:accessing|searching|finding|reading|looking|checking|scanning|using|"
    r"reviewing|opening|showing|listing|summari[sz]ing)\b|"
    r"\b(?:not|except|excluding|but\s+not)\b[^.?!;]{0,60}\b(?:my\s+(?:notes?|notebook)|"
    r"ultra\s+notes?)\b|"
    r"(?:^|[.?!;]\s*)(?:(?:actually\s+)?no|never\s*mind|scratch\s+that|"
    r"cancel(?:\s+that)?|forget\s+(?:it|that))\s*[?.!]*$",
    re.IGNORECASE,
)


def build_notes_agent(
    settings: RuntimeSettings,
    *,
    model: BaseChatModel,
    context: AgentRunContext,
    trace_surface_sink: Callable[[dict[str, Any]], None] | None,
    prompt_trace: PromptTrace | None,
) -> Any:
    """The agent of every run that may read Notes, or that asks for them.

    It is a plain LangChain agent. Deep Agents always adds files, the sandbox and helpers, and each
    of them could keep a copy of a private Note, or carry one out of the run. A tool that is added
    here needs a review of its own.

    It has no checkpointer either, because a checkpoint holds the text of the Notes that were read.
    After a failure such a run starts again from its job. The control plane keeps count of what it
    may read, and takes the same proposal only once. Messages that the user sends during the run
    become a new request: the rights to the Notes are fixed for a turn.
    """
    tools = build_notes_tools(settings, context=context)
    surface = RunSurface.of(tools)
    middleware: list[Any] = [
        UltraRunContextPromptMiddleware(partial(build_notes_prompt_suffix, context, surface))
    ]
    if not settings.model_supports_multimodal:
        middleware.append(TextOnlyMultimodalMiddleware())

    instructions, section_names = compose(NOTES_SECTIONS, surface, settings)
    if prompt_trace is not None:
        prompt_trace.describe(instructions, [*section_names, "run_context"])
    trace_configuration(trace_surface_sink, settings, tools)

    return create_agent(
        name="ultra-research-agent",
        model=model,
        tools=tools,
        system_prompt=instructions,
        context_schema=AgentRunContext,
        middleware=middleware,
        checkpointer=None,
    )


def needs_notes(context: AgentRunContext) -> bool:
    """Whether a run may read Notes, or asks for them."""
    access = note_access_from_selection_context(context.selection_context)
    return access.enabled or goal_requests_notes_access(context.goal)


def goal_requests_notes_access(goal: str) -> bool:
    """Fail closed when a client asks for Notes but omitted typed Notes scope.

    This classifier never grants Notes authority. It only removes the ordinary
    agent's memory, filesystem, resource, and delegation surfaces so an older or
    non-browser client cannot receive a plausible answer from the wrong corpus.
    Keep this deliberately narrower than the browser's authority parser: an
    ambiguous request can safely remain on the ordinary surface because that
    surface is independently forbidden from substituting memory for Ultra Notes.
    """

    normalized = re.sub(r"\s+", " ", str(goal or "")).strip()
    if not normalized:
        return False
    if normalized.startswith(("`", ">", '"', "'", "“", "‘")):
        return False
    if (
        _PRODUCT_NOTES_GOAL_CONTEXTUAL_RE.search(normalized)
        or _PRODUCT_NOTES_GOAL_META_RE.search(normalized)
        or _PRODUCT_NOTES_GOAL_UI_RE.search(normalized)
        or _PRODUCT_NOTES_GOAL_DENIAL_RE.search(normalized)
    ):
        return False
    if re.match(r"^(?:review|explain|summari[sz]e|compare)\b", normalized, re.IGNORECASE) and (
        re.search(r"[`\"'“”‘’]", normalized)
        or re.search(
            r"\b(?:question|prompt|command|instruction|example|sentence|request|phrase|"
            r"wording|quoted\s+text)\b",
            normalized,
            re.IGNORECASE,
        )
    ):
        return False

    elliptical_frame = _PRODUCT_NOTES_GOAL_ELLIPTICAL_FRAME_RE.match(normalized)
    if elliptical_frame is not None:
        elliptical_target = normalized[elliptical_frame.end() :].strip().rstrip("?.!").strip()
        if _PRODUCT_NOTES_GOAL_ELLIPTICAL_TARGET_RE.fullmatch(elliptical_target):
            return True

    target = _PRODUCT_NOTES_GOAL_TARGET_RE.search(normalized)
    if target is not None and _PRODUCT_NOTES_GOAL_RECALL_RE.search(normalized):
        return True

    first_clause = re.split(r"[.?!;\n]", normalized, maxsplit=1)[0].strip()
    if _PRODUCT_NOTES_GOAL_BARE_SEARCH_RE.search(first_clause):
        return True
    if _PRODUCT_NOTES_GOAL_TARGET_RE.search(first_clause) is None:
        return False
    if _PRODUCT_NOTES_GOAL_DIRECT_RE.search(first_clause):
        return True
    return bool(
        _PRODUCT_NOTES_GOAL_SOFT_DIRECT_RE.search(first_clause)
        and _PRODUCT_NOTES_GOAL_CONTENT_PREDICATE_RE.search(first_clause)
    )
