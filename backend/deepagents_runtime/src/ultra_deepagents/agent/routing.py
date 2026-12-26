"""What a request calls for, read from its words, its files and its accounts.

The types of the files decide first, then the words. For helpers, the user's earlier messages count
too, with their words and their files, so that "now do the same for the second one" has the helpers of
the turn before. ``surface`` turns the answers into tools and helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.words import whole_words

logger = logging.getLogger(__name__)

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
_GIT_PHRASES = (
    "git clone",
    "clone the repo",
    "clone my repo",
    "clone a repo",
    "clone this repo",
    "git repository",
    ".git",
)

# Tables that the resource catalog files under "file".
_SPREADSHEET_SUFFIXES = (".xls", ".xlsx", ".ods", ".parquet")
# Documents whose pages can be looked at. All others are plain text.
_PAGED_DOCUMENT_SUFFIXES = (".pdf", ".doc", ".docx", ".ppt", ".pptx")


def has_user(context: AgentRunContext) -> bool:
    """Whether somebody is signed in. Nobody else has resources and past research to search."""
    return bool(context.user_id.strip())


def needs_papers(context: AgentRunContext) -> bool:
    goal = context.goal.lower()
    return bool(
        _has_ingested_papers(context)
        or context.arxiv_papers_not_loaded
        or context.arxiv_papers_not_read
        # A paper that an earlier run has read is still there for the paper tools.
        or any(_file_name(file).endswith(".pdf") for file in context.earlier_files)
        or "arxiv" in goal
        or ".pdf" in goal
    )


def needs_bisque(context: AgentRunContext) -> bool:
    goal = context.goal.lower()
    return bool(
        has_bisque_account(context)
        or context.selected_resource_uris
        or context.selected_dataset_uris
        or any(pack.lower() == "bisque" for pack in context.allowed_tool_packs)
        or "bisque" in goal
        or "bqapi" in goal
    )


def has_bisque_account(context: AgentRunContext) -> bool:
    if str(context.run_metadata.get("bisque_session_id") or "").strip():
        return True
    binding = context.run_metadata.get("bisque_account_binding")
    return isinstance(binding, dict) and bool(str(binding.get("session_sha256") or "").strip())


def needs_git(context: AgentRunContext, settings: RuntimeSettings) -> bool:
    """Whether the request speaks of a repository, or of a host that may be cloned from."""
    goal = context.goal.lower()
    hosts = (host.strip().lower() for host in settings.git_staging_allowed_hosts)
    return settings.git_staging_enabled and any(
        phrase in goal for phrase in (*_GIT_PHRASES, *hosts) if phrase
    )


def needs_vision(context: AgentRunContext) -> bool:
    """Whether there is something to look at."""
    requests = _requests(context)
    return (
        "visual" in _file_types(context)
        or any(_VISION_WORDS.search(request) for request in requests)
        or (
            _has_ingested_papers(context)
            and any(_PAPER_WORDS.search(request) for request in requests)
        )
    )


def needs_code(context: AgentRunContext) -> bool:
    """Whether there is something to compute."""
    return "table" in _file_types(context) or any(
        _CODE_WORDS.search(request) and not _RARESPOT_WORDS.search(request)
        for request in _requests(context)
    )


def has_vision_model(settings: RuntimeSettings) -> bool:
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
        logger.warning(
            "The vision model is enabled without %s: the run gets no helper that can see images.",
            " and ".join(missing),
        )
    return not missing


def _requests(context: AgentRunContext) -> list[str]:
    """The request and the user's earlier messages, each on one line."""
    return [" ".join(text.split()) for text in (context.goal, *context.user_messages)]


def _has_ingested_papers(context: AgentRunContext) -> bool:
    ingested = context.knowledge_context.get("ingested_papers")
    return isinstance(ingested, list) and any(isinstance(item, dict) for item in ingested)


def _file_types(context: AgentRunContext) -> set[str]:
    described = {
        file.get("file_id"): file
        for file in context.resource_descriptors
        if file.get("type") == "selected_resource"
    }
    attached = [described.get(file_id, {}) for file_id in context.selected_file_ids]
    types = {_file_type(file) for file in (*attached, *context.earlier_files)}
    if context.selected_resource_uris or context.selected_dataset_uris:
        types.add("visual")
    return types


def _file_type(file: Mapping[str, Any]) -> str:
    """``table``, ``text``, or ``visual``, which an unknown file also may be."""
    name = _file_name(file)
    kind = file.get("resource_kind")
    if kind == "table" or name.endswith(_SPREADSHEET_SUFFIXES):
        return "table"
    if kind == "document" and not name.endswith(_PAGED_DOCUMENT_SUFFIXES):
        return "text"
    return "visual"


def _file_name(file: Mapping[str, Any]) -> str:
    return str(file.get("original_name") or "").lower()
