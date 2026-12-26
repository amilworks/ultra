"""The papers a run starts with: those its thread names on arXiv, and the PDFs among its uploads."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import (
    selected_upload_ids,
    stage_uploaded_files,
    uploaded_file_name,
)
from ultra_deepagents.papers.tools import (
    ingest_arxiv_pdf,
    ingest_pdf_file,
    paper_id_from_pdf_path,
)

logger = logging.getLogger(__name__)

# Papers loaded before a run starts. Any others are only named to the model, which
# can load them with its tools.
_MAX_ARXIV_PAPERS = 3

_ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-z-]{2,8}(?:\.[A-Z]{2})?/\d{7})(?!\d)(?:v\d+)?"
# A bare number is a measurement more often than a paper. It counts in an arxiv.org
# link, next to the word arXiv (also as a list), or with a version such as v2.
_ARXIV_MENTION_RE = re.compile(
    r"(?i:\barxiv)"
    r"(?:\.org/(?:abs|pdf|html)/|\.|[^\w.,;!?]{0,4}(?i:(?:id|paper|preprint)s?[^\w.,;!?]{1,3})?)"
    rf"{_ARXIV_ID}(?:\s*(?:,\s*and\b|,|and\b|&)\s*{_ARXIV_ID})*"
    r"|(?<![\w./-])\d{4}\.\d{4,5}v\d+(?![\w/-])"
)


def load_arxiv_papers(
    context: AgentRunContext,
    *,
    goal: str,
    messages: list[dict[str, Any]],
    cache_root: str | Path,
) -> AgentRunContext:
    references = arxiv_references(goal=goal, messages=messages)
    papers: list[dict[str, Any]] = []
    not_read: list[str] = []
    for arxiv_id in references[:_MAX_ARXIV_PAPERS]:
        source = f"arXiv:{arxiv_id}"
        try:
            result = ingest_arxiv_pdf(context, arxiv_id, cache_root=cache_root)
        except Exception as exc:
            not_read.append(f"{source} ({_log_unread(context, source, exc)})")
        else:
            papers.append(_ingested_paper(source, result))
    return replace(
        _with_ingested_papers(context, papers),
        arxiv_papers_not_loaded=tuple(references[_MAX_ARXIV_PAPERS:]),
        arxiv_papers_not_read=tuple(not_read),
    )


def load_uploads(
    context: AgentRunContext,
    *,
    upload_roots: tuple[str | Path, ...],
    cache_root: str | Path,
) -> AgentRunContext:
    """Copy the uploads into the workspace and index the PDFs among them, each on its own:
    a file that fails takes no other with it."""
    if not context.selected_file_ids:
        return context
    papers: list[dict[str, Any]] = []
    not_read: list[str] = []
    for file_id in selected_upload_ids(context):
        source = f"upload:{file_id}"
        try:
            staged = stage_uploaded_files(context, upload_roots=upload_roots, file_ids=[file_id])
            if staged["missing_file_ids"]:
                raise LookupError("missing")
            path = Path(staged["staged_files"][0]["staged_path"])
            if path.suffix.lower() == ".pdf":
                result = ingest_pdf_file(
                    context,
                    path,
                    paper_id=paper_id_from_pdf_path(path),
                    cache_root=cache_root,
                    title=path.name,
                    source_url=source,
                )
                papers.append(_ingested_paper(source, result))
        except Exception as exc:
            reason = _log_unread(context, source, exc)
            not_read.append(f"{uploaded_file_name(context, file_id)} ({reason})")
    return replace(_with_ingested_papers(context, papers), uploads_not_read=tuple(not_read))


def arxiv_references(*, goal: str, messages: list[dict[str, Any]]) -> list[str]:
    """The arXiv papers a thread names: first those of the request, then what the
    user named, then the rest, each newest first."""
    texts = [goal]
    for message in sorted(reversed(messages), key=lambda message: message.get("role") != "user"):
        texts.extend(_message_text_fragments(message.get("content")))
    papers: dict[str, str] = {}
    for text in texts:
        for mention in _ARXIV_MENTION_RE.finditer(text):
            for arxiv_id in re.findall(_ARXIV_ID, mention[0]):
                papers.setdefault(re.sub(r"v\d+$", "", arxiv_id), arxiv_id)
    return list(papers.values())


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


def _log_unread(context: AgentRunContext, source: str, error: Exception) -> str:
    """Log why the run goes on without a source. The reason that is returned is for the
    model, so it has no host paths."""
    logger.warning(
        "A run goes on without a source that could not be read.",
        extra={"run_id": context.run_id, "source": source},
        exc_info=error,
    )
    reason = error.strerror if isinstance(error, OSError) else str(error).partition("\n")[0]
    return reason or type(error).__name__


def _ingested_paper(source: str, result: dict[str, Any]) -> dict[str, Any]:
    keys = ("paper_id", "page_count", "chunk_count", "extraction_status")
    return {"source": source} | {key: result[key] for key in keys}


def _with_ingested_papers(
    context: AgentRunContext, papers: list[dict[str, Any]]
) -> AgentRunContext:
    known = context.knowledge_context.get("ingested_papers") or []
    known = [item for item in known if isinstance(item, dict)]
    ingested = {"ingested_papers": _dedupe_ingested_papers(known + papers)}
    return replace(context, knowledge_context=context.knowledge_context | ingested)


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
