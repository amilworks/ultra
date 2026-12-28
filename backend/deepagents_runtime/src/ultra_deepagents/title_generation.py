from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ultra_deepagents.run.messages import message_text, role_of
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.words import whole_words

logger = logging.getLogger(__name__)

MAX_TITLE_CHARS = 52
TITLE_PROMPT_SYSTEM = (
    "You write short, specific sidebar titles for a scientific AI workspace. "
    'Return exactly one JSON object: {"title": "..."}. '
    "Title the user's core task or question, not incidental details from the "
    "answer. The title must be 2 to 6 words, Title Case, at most 52 characters, "
    "and name the concrete subject (dataset, file type, method, or organism) "
    "when there is one. Write the title in English. Do not use quotes, trailing "
    "punctuation, dates, or generic words such as chat, conversation, request, "
    "help, or discussion."
)

# Canonical casing for domain terms so titles read consistently regardless of
# how the model (or the deterministic fallback) emitted them.
_ACRONYMS: dict[str, str] = {
    "2d": "2D",
    "3d": "3D",
    "api": "API",
    "arxiv": "arXiv",
    "bisque": "BisQue",
    "csv": "CSV",
    "ct": "CT",
    "dicom": "DICOM",
    "fmri": "fMRI",
    "hdf5": "HDF5",
    "json": "JSON",
    "mri": "MRI",
    "nifti": "NIfTI",
    "npm1": "NPM1",
    "nph": "NPH",
    "ome": "OME",
    "ome-tiff": "OME-TIFF",
    "pca": "PCA",
    "png": "PNG",
    "rarespot": "RareSpot",
    "roi": "ROI",
    "sha": "SHA",
    "tif": "TIF",
    "tiff": "TIFF",
    "unet": "UNet",
    "yolo": "YOLO",
}

# Lowercased mid-title connectors (kept lowercase unless first/last word).
_SMALL_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "vs",
        "with",
    }
)

# Structural/filler words that carry no concrete subject. A title made entirely
# of these (e.g. "Image Content Analysis") is generic and worth regenerating
# with the answer once it exists.
_GENERIC_TITLE_WORDS = frozenset(
    {
        "analysis",
        "analyze",
        "assessment",
        "content",
        "contents",
        "data",
        "dataset",
        "describe",
        "description",
        "details",
        "file",
        "files",
        "identification",
        "image",
        "images",
        "info",
        "information",
        "inquiry",
        "inspection",
        "overview",
        "result",
        "results",
        "review",
        "summary",
        "task",
    }
)

# Titles of frequent subjects: the first one whose words all occur in the text counts.
_SUBJECT_TITLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("RareSpot Burrow Quantification", ("rarespot", r"burrow\w*")),
    ("RareSpot Prairie Dog Analysis", ("rarespot", "prairie dogs?")),
    (
        "UNet Segmentation Training",
        (
            "(?:nn)?unets?",
            "segmentations?|mask(?:s|ed|ing)?",
            "train(?:s|ed|ing)?|weights|curves",
        ),
    ),
    ("UNet Segmentation", ("(?:nn)?unets?", "segmentations?|mask(?:s|ed|ing)?")),
    (
        "Attention Paper Comparison",
        ("arxiv|papers?", "attention", "compare[ds]?|limitations|tables?"),
    ),
    ("Attention Paper Review", ("arxiv|papers?", "attention")),
    ("Matplotlib Function Plot", ("matplotlib", r"(?:sub)?plot\w*|figures?|visualize[ds]?")),
    ("OME-TIFF Channel Drift", ("ome[- ]tiff?", "channels?", r"drift\w*")),
    ("OME-TIFF Channel Metadata", ("ome[- ]tiff?", "channels?")),
    ("Bubble Sort Visualization", (r"bubble sort\w*",)),
    ("PCA Visualization", ("pca", "iris|plot(?:s|ted|ting)?|tables?")),
    ("CT Slice Alignment", ("ct", r"align\w*")),
)


@dataclass(frozen=True)
class ConversationTitleResult:
    title: str
    strategy: str
    model: str
    reason: str = ""

    def to_payload(self) -> dict[str, str]:
        payload = {"strategy": self.strategy, "model": self.model}
        return payload | {"reason": self.reason} if self.reason else payload


class ConversationTitle:
    """Finds a title for a new conversation.

    The request alone mostly says enough, so the model is asked while the agent works, and the run
    takes no longer.
    """

    def __init__(
        self,
        run_id: str,
        settings: RuntimeSettings,
        *,
        goal: str,
        messages: list[dict[str, Any]],
        model_factory: Callable[[RuntimeSettings], Any],
    ) -> None:
        self._run_id = run_id
        self._settings = settings
        self._goal = goal
        self._user_texts = [
            message_text(message) for message in messages if role_of(message) == "user"
        ]
        self._is_new = all(role_of(message) != "assistant" for message in messages)
        self._model_factory = model_factory
        self._call: asyncio.Task[tuple[str, str]] | None = None
        # What the model took for its titles so far.
        self.usage = TokenUsage()

    def start(self) -> None:
        # The control plane ignores a title for a conversation that has one.
        if self._settings.title_generation_enabled and self._is_new:
            self._call = asyncio.create_task(self._ask())

    def cancel(self) -> None:
        if self._call is not None:
            self._call.cancel()

    async def result(
        self, answer: str, outputs: list[dict[str, Any]], *, grace_seconds: float = 2.0
    ) -> ConversationTitleResult:
        """The title that the model gave, or one made of the words of the request and the answer."""
        title, reason = await self._from_model(answer, outputs, grace_seconds)
        model = self._settings.openai_model
        if title:
            return ConversationTitleResult(title, "llm", model, reason)
        known = [self._goal, *self._user_texts[:1], answer, _artifact_summary(outputs)]
        return ConversationTitleResult(
            fallback_conversation_title("\n".join(known)), "fallback", model, reason
        )

    async def _from_model(
        self, answer: str, outputs: list[dict[str, Any]], grace_seconds: float
    ) -> tuple[str, str]:
        """The title, empty if there is none, and what to know about it."""
        if self._call is None:
            enabled = self._settings.title_generation_enabled
            return "", "thread_already_titled" if enabled else "disabled"
        try:
            # Only a run that was shorter than the call has to wait here.
            title, reason = await asyncio.wait_for(self._call, timeout=grace_seconds)
        except TimeoutError:
            return "", "early_title_unresolved"
        if answer.strip() and title and _is_generic_title(title):
            better, _ = await self._ask(answer, outputs)
            if better and not _is_generic_title(better):
                return better, "response_aware_upgrade"
        return title, reason

    async def _ask(
        self, answer: str = "", outputs: Sequence[dict[str, Any]] = ()
    ) -> tuple[str, str]:
        try:
            said = await self._call_model(self._prompt(answer, outputs))
        except Exception:  # A run must not fail for its title.
            logger.warning(
                "The title model failed; the thread gets a title made of its keywords.",
                extra={"run_id": self._run_id},
                exc_info=True,
            )
            return "", "title_model_error"
        title = sanitize_generated_title(said)
        return title, "" if title else "empty_title"

    async def _call_model(self, prompt: str) -> str:
        model = _build_title_model(self._settings, self._model_factory)
        messages = [
            {"role": "system", "content": TITLE_PROMPT_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        # A limit of 0 means none.
        async with asyncio.timeout(self._settings.title_generation_timeout_seconds or None):
            answer = await model.ainvoke(messages)
        self.usage += TokenUsage.read(answer.usage_metadata, model=self._settings.openai_model)
        return message_text(answer)

    def _prompt(self, answer: str, outputs: Sequence[dict[str, Any]]) -> str:
        sections = [
            ("Goal", self._goal),
            ("First user message", self._user_texts[0] if self._user_texts else ""),
            ("Latest user message", self._user_texts[-1] if self._user_texts else ""),
            ("Assistant result", _trim(answer, 400)),
            ("Artifacts/tools", _artifact_summary(outputs)),
        ]
        lines = [f"{label}: {_trim(text, 900)}" for label, text in sections if text.strip()]
        lines.append('Return JSON only, for example: {"title":"RareSpot Burrow Quantification"}')
        return "\n".join(lines)


def fallback_conversation_title(text: str) -> str:
    normalized = _normalize_text(text)
    for title, subject in _SUBJECT_TITLES:
        if all(whole_words(words).search(normalized) for words in subject):
            return title
    return _keyword_title(normalized)


def sanitize_generated_title(value: str) -> str:
    # Reasoning models can wrap the answer in <think>...</think> before the JSON;
    # strip that first so the title parse never trips on the chain-of-thought.
    title = _normalize_text(_strip_reasoning(str(value or "")))
    if not title:
        return ""
    parsed = _json_title(title)
    if parsed:
        title = parsed
    elif "{" in title:  # an object without a title, or one that was cut off
        return ""
    title = re.sub(r"^(title|conversation title|name)\s*:\s*", "", title, flags=re.IGNORECASE)
    title = title.strip(" \t\r\n\"'`“”‘’.:;,-")
    title = re.sub(r"\s+", " ", title)
    title = _strip_generic_edges(title)
    if not title or title.lower() in {"new conversation", "chat", "conversation"}:
        return ""
    title = _to_title_case(title)
    if len(title) <= MAX_TITLE_CHARS:
        return title
    truncated = title[:MAX_TITLE_CHARS].rstrip(" -,:;")
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return truncated.strip() or title[:MAX_TITLE_CHARS].rstrip()


def _strip_reasoning(text: str) -> str:
    """Remove <think>...</think> reasoning blocks (closed or trailing-unclosed)."""
    cleaned = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _to_title_case(title: str) -> str:
    words = title.split()
    last = len(words) - 1
    out: list[str] = []
    for index, word in enumerate(words):
        out.append(_title_case_word(word, is_edge=index == 0 or index == last))
    return " ".join(out)


def _title_case_word(word: str, *, is_edge: bool) -> str:
    lowered = word.lower()
    if lowered in _ACRONYMS:
        return _ACRONYMS[lowered]
    # Preserve intentional internal casing or alphanumerics (NPM1, fMRI, x^2).
    if any(ch.isdigit() for ch in word) or any(ch.isupper() for ch in word[1:]):
        return word
    if not is_edge and lowered in _SMALL_WORDS:
        return lowered
    if "-" in word:
        return "-".join(_capitalize_token(part) for part in word.split("-"))
    return _capitalize_token(word)


def _capitalize_token(token: str) -> str:
    lowered = token.lower()
    if lowered in _ACRONYMS:
        return _ACRONYMS[lowered]
    return f"{token[:1].upper()}{token[1:].lower()}" if token else token


def _is_generic_title(title: str) -> bool:
    """True when a title names no concrete subject — only filler words.

    Such a title is what a request-only call produces for a vague prompt
    ("describe this image" -> "Image Content Analysis"); regenerating it with
    the answer usually recovers a specific subject (the modality, dataset, etc.).
    """
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+/.#-]*", title)
    significant = [word for word in words if word.lower() not in _SMALL_WORDS]
    if not significant:
        return True
    for word in significant:
        lowered = word.lower()
        if lowered in _ACRONYMS:  # NPH, CT, NPM1, BisQue-family acronyms
            return False
        if any(ch.isdigit() for ch in word):
            return False
        if any(ch.isupper() for ch in word[1:]):  # internal caps: BisQue, fMRI
            return False
        if lowered not in _GENERIC_TITLE_WORDS:
            return False
    return True


def _build_title_model(
    settings: RuntimeSettings,
    model_factory: Callable[[RuntimeSettings], Any],
) -> Any:
    """The run model, re-bound for a cheap single-purpose title call.

    Hybrid-reasoning models think for thousands of tokens before a 12-token
    title, which is what used to eat the whole title timeout; vLLM-style chat
    templates accept ``chat_template_kwargs.enable_thinking`` to skip that
    phase (servers whose template lacks the variable ignore it; endpoints that
    reject the body land in the existing fallback path).
    """
    model = model_factory(settings)
    if not settings.title_thinking_disabled:
        # No cap on the tokens here: it would cut the reasoning off and leave no title.
        return model
    options: dict[str, Any] = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    if settings.title_max_tokens > 0:
        options["max_tokens"] = settings.title_max_tokens
    return model.bind(**options)


def _artifact_summary(outputs: Sequence[dict[str, Any]]) -> str:
    files = [output["payload"] for output in outputs[:8]]
    keys = ("kind", "title", "path", "tool_name")
    return "; ".join(" ".join(file[key] for key in keys) for file in files)


def _json_title(text: str) -> str:
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("title"):
            return str(parsed["title"])
    # The title JSON can be embedded in surrounding prose; find the first object
    # that carries a title field.
    for match in re.finditer(r"\{[^{}]*\}", text, flags=re.DOTALL):
        try:
            candidate = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate.get("title"):
            return str(candidate["title"])
    return ""


def _keyword_title(text: str) -> str:
    normalized = _normalize_text(text)
    tokens = [
        _display_token(token)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+.-]*|x\^\d+|y\s*=\s*x\^\d+", normalized)
        if _keep_token(token)
    ]
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(token)
        if len(deduped) >= 5:
            break
    title = " ".join(deduped).strip()
    return sanitize_generated_title(title) or "New conversation"


def _display_token(token: str) -> str:
    normalized = token.strip()
    acronym = _ACRONYMS.get(normalized.lower())
    if acronym:
        return acronym
    return normalized[:1].upper() + normalized[1:]


def _keep_token(token: str) -> bool:
    value = token.strip().lower()
    return (len(value) >= 3 or value in _ACRONYMS) and value not in {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "please",
        "create",
        "generate",
        "write",
        "make",
        "show",
        "run",
        "analyze",
        "analysis",
        "summarize",
        "discuss",
        "conversation",
        "chat",
        "uploaded",
        "latest",
    }


def _strip_generic_edges(title: str) -> str:
    generic_prefixes = ("Chat About ", "Conversation About ", "Analysis Of ", "Discussion Of ")
    generic_suffixes = (" Discussion", " Chat", " Conversation", " Request")
    changed = True
    while changed:
        changed = False
        for prefix in generic_prefixes:
            if title.lower().startswith(prefix.lower()):
                title = title[len(prefix) :].strip()
                changed = True
        for suffix in generic_suffixes:
            if title.lower().endswith(suffix.lower()) and len(title) > len(suffix) + 4:
                title = title[: -len(suffix)].strip()
                changed = True
    return title


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _trim(value: str, max_chars: int) -> str:
    text = _normalize_text(value)
    return text if len(text) <= max_chars else f"{text[:max_chars].rstrip()}..."
