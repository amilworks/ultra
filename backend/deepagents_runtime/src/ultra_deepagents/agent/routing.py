"""What a request calls for, read from its words, its files and its accounts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from ultra_deepagents.agent.subagents import (
    CODE_RUNNER,
    LITERATURE_REVIEWER,
    OCR_READER,
    QWEN_CODE_RUNNER,
    VISION_REASONER,
    SubagentSpec,
)
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.words import whole_words

_VISION_WORDS = whole_words(
    r"imag(?:e|es|ing)",
    r"photos?|photographs?|pictures?|screenshots?|snapshots?",
    r"figures?|plot(?:s|ted|ting)?|charts?|diagrams?|overlays?",
    r"visual(?:s|ly)?|visuali[sz]\w*",
    r"ocr|transcribed?|extract text|read the text|text in the|subtitles?",
    r"handwriting|handwritten|scan(?:s|ned)?",
    r"look at|second pair of eyes",
    r"false[ -]positives?|detections?|detectors?|yolo|segmentations?",
    r"rarespot|prairie[ -]dogs?|burrows?",
    r"microscop(?:y|e|es|ic)|histolog(?:y|ical)|cells?",
)
_PAPER_WORDS = whole_words(r"tables?|pages?|papers?|pdfs?")
_CODE_WORDS = whole_words(
    r"analy(?:[sz]|tic)\w*|metrics?|statistic\w*",
    r"code[ds]?|scripts?|debug\w*|workflows?",
    r"experiments?|simulat\w*|reproduc(?:e[ds]?|ing|ib\w+)",
    r"model(?:s|l?ed|l?ing)?|train(?:s|ed|ing)?|plot(?:s|ted|ting)?",
)
# RareSpot detection is not handed to a coding helper.
_RARESPOT_WORDS = whole_words(r"rarespot|prairie[ -]dogs?|burrows?")

# Tables that the resource catalog files under "file".
_SPREADSHEET_SUFFIXES = (".xls", ".xlsx", ".ods", ".parquet")
# Documents whose pages can be looked at. All others are plain text.
_PAGED_DOCUMENT_SUFFIXES = (".pdf", ".doc", ".docx", ".ppt", ".pptx")


def _attached_file_type(file: Mapping[str, Any]) -> str:
    """``table``, ``text``, or ``visual``, which an unknown file also may be."""
    name = str(file.get("original_name") or "").lower()
    kind = file.get("resource_kind")
    if kind == "table" or name.endswith(_SPREADSHEET_SUFFIXES):
        return "table"
    if kind == "document" and not name.endswith(_PAGED_DOCUMENT_SUFFIXES):
        return "text"
    return "visual"


def _attached_file_types(context: AgentRunContext) -> set[str]:
    files = {
        file.get("file_id"): file
        for file in context.resource_descriptors
        if file.get("type") == "selected_resource"
    }
    types = {_attached_file_type(files.get(file_id, {})) for file_id in context.selected_file_ids}
    if context.selected_resource_uris or context.selected_dataset_uris:
        types.add("visual")
    return types


def _vision_model_configured(settings: RuntimeSettings) -> bool:
    if not settings.qwen_vlm_enabled:
        return False
    missing = [
        name
        for name, value in (
            ("QWEN_VLM_BASE_URL", settings.qwen_vlm_base_url),
            ("QWEN_VLM_API_KEY or QWEN_VLM_API_KEY_FILE", settings.qwen_vlm_api_key),
        )
        if value in ("", "EMPTY")
    ]
    if missing:
        logging.getLogger(__name__).warning(
            "The vision model is enabled without %s: the run gets no helper that can see images.",
            " and ".join(missing),
        )
    return not missing


def select_subagents(
    context: AgentRunContext | None, settings: RuntimeSettings
) -> list[SubagentSpec]:
    """The helpers that this run gets.

    The types of the attached files decide first, then the words of the request. The user's
    earlier messages count too, so that "now do the same for the second file" has the helpers
    of the turn before.
    """
    if context is None:
        return []
    file_types = _attached_file_types(context)
    requests = [" ".join(text.split()) for text in (context.goal, *context.user_messages)]
    vision_model = _vision_model_configured(settings)
    specs: list[SubagentSpec] = []
    if needs_papers(context):
        specs.append(LITERATURE_REVIEWER)
    if vision_model and (
        "visual" in file_types
        or any(_VISION_WORDS.search(request) for request in requests)
        or (
            _has_ingested_papers(context)
            and any(_PAPER_WORDS.search(request) for request in requests)
        )
    ):
        specs += [VISION_REASONER, OCR_READER]
    if "table" in file_types or any(
        _CODE_WORDS.search(request) and not _RARESPOT_WORDS.search(request) for request in requests
    ):
        specs.append(CODE_RUNNER)
        if vision_model:
            specs.append(QWEN_CODE_RUNNER)
    return specs


def needs_papers(context: AgentRunContext | None) -> bool:
    if context is None:
        return False
    if (
        _has_ingested_papers(context)
        or context.arxiv_papers_not_loaded
        or context.arxiv_papers_not_read
    ):
        return True
    goal = str(context.goal or "").lower()
    return "arxiv" in goal or ".pdf" in goal


def _has_ingested_papers(context: AgentRunContext) -> bool:
    ingested = context.knowledge_context.get("ingested_papers")
    return isinstance(ingested, list) and any(isinstance(item, dict) for item in ingested)


def needs_bisque(context: AgentRunContext | None) -> bool:
    if context is None:
        return False
    if has_bisque_account(context):
        return True
    if context.selected_resource_uris or context.selected_dataset_uris:
        return True
    if any(str(pack).lower() == "bisque" for pack in context.allowed_tool_packs):
        return True
    return any(token in str(context.goal or "").lower() for token in ("bisque", "bqapi"))


def has_bisque_account(context: AgentRunContext) -> bool:
    if str(context.run_metadata.get("bisque_session_id") or "").strip():
        return True
    binding = context.run_metadata.get("bisque_account_binding")
    return isinstance(binding, dict) and str(binding.get("session_sha256") or "").strip() != ""


_GIT_GOAL_TOKENS = (
    "git clone",
    "clone the repo",
    "clone my repo",
    "clone a repo",
    "clone this repo",
    "git repository",
    ".git",
)


def needs_git(context: AgentRunContext | None, settings: RuntimeSettings) -> bool:
    """Register the git staging tool only when the goal references a repo.

    Keeps the tool surface lean (like paper/bisque/rarespot gating): triggers on
    explicit git phrases or any allowlisted clone host appearing in the goal.
    """
    if context is None or not settings.git_staging_enabled:
        return False
    goal = str(context.goal or "").lower()
    if any(token in goal for token in _GIT_GOAL_TOKENS):
        return True
    return any(
        host.strip().lower() in goal
        for host in settings.git_staging_allowed_hosts
        if str(host or "").strip()
    )


def has_user(context: AgentRunContext | None) -> bool:
    """Whether somebody is signed in. Without an identity there are no resources and no past
    research to search, so the run gets no tools for them."""
    return context is not None and bool(str(context.user_id or "").strip())
