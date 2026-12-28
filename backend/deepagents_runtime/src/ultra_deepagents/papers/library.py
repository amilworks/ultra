"""The papers of a run: indexed once, then searched, read, quoted and rendered from its folder."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import httpx

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import staged_upload_id
from ultra_deepagents.papers.table_values import (
    PaperTableEvidenceValidationError,
    parse_exact_numeric_literal,
)
from ultra_deepagents.papers.text import (
    MAX_EXACT_ANCHOR_CHARS,
    MAX_EXACT_LITERAL_CHARS,
    MAX_PAGE_TEXT_CHARS,
    PAPER_PAGE_TEXT_SCHEMA,
    PaperError,
    _bounded_exact_text,
    _chunk_pages,
    _exact_occurrence_starts,
    _extract_pdf_page_from_bytes,
    _extract_pdf_pages_from_bytes,
    _fitz,
    _open_pdf,
    _paper_text_extractor_binding,
    _reject_nonexact_adjacent_numeric_context,
    _text_extraction,
    _text_fail,
    _tokens,
)
from ultra_deepagents.run_folders import RunFolder
from ultra_deepagents.tool_support import RunPaths

ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[A-Za-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
# A local paper operation reads the complete immutable PDF bytes for hashing and
# PyMuPDF replay. Keep that allocation below a fixed worker-safe ceiling even though
# the general upload service intentionally accepts multi-gigabyte scientific data.
MAX_PDF_BYTES = 128 * 1024 * 1024
ARXIV_TIMEOUT_SECONDS = 120.0
RENDER_ZOOM = 2.0
# A drawn page takes three bytes of memory for each pixel. A page of A0 has 32 million of them.
MAX_PAGE_PIXELS = 50_000_000
PAPER_TEXT_LITERAL_BINDING_SCHEMA = "ultra.paper-text-literal-binding.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STABLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def normalize_arxiv_id(value: str) -> str:
    """Normalize an arXiv identifier or arXiv abs/pdf URL."""
    raw = str(value or "").strip()
    if not raw:
        raise PaperError("invalid_arxiv_id", "Invalid arXiv identifier: empty value.")

    candidate = raw
    parsed = urlparse(raw)
    if parsed.scheme or parsed.netloc:
        host = parsed.netloc.lower()
        if host not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            raise PaperError(
                "unsupported_url", "Only arXiv URLs are supported for paper ingestion."
            )
        path = parsed.path.strip("/")
        parts = path.split("/")
        if len(parts) >= 2 and parts[0] in {"abs", "pdf"}:
            candidate = "/".join(parts[1:])
        else:
            raise PaperError(
                "invalid_arxiv_id", "Invalid arXiv URL. Expected /abs/<id> or /pdf/<id>."
            )

    candidate = candidate.removeprefix("arxiv:").strip().strip("/")
    candidate = re.sub(r"\.pdf$", "", candidate, flags=re.IGNORECASE)
    if not ARXIV_ID_RE.fullmatch(candidate):
        raise PaperError("invalid_arxiv_id", f"Invalid arXiv identifier: {raw!r}.")
    return candidate


def ingest_pdf_file(
    context: AgentRunContext,
    source_pdf: str | Path,
    *,
    cache_root: str | Path,
) -> dict[str, Any]:
    """Copy one of the run's PDFs into the paper cache and index its text."""
    files = RunPaths.of_run(context)
    source = files.find(str(source_pdf))
    if source.suffix.lower() != ".pdf":
        raise PaperError("not_a_pdf", f"Expected a PDF file, got {source.name!r}.")
    with files.open(source) as stream:
        pdf = _read_bounded_pdf(stream)
    name = re.sub(r"^(?:file_[A-Za-z0-9]+__)+", "", source.stem)
    upload_id = staged_upload_id(context, source)
    return _index_pdf(
        context,
        pdf,
        # Two PDFs with the same name are two papers.
        paper_id=_safe_paper_id(f"{name}_{hashlib.sha256(pdf).hexdigest()[:8]}"),
        cache_root=cache_root,
        source_url=f"upload:{upload_id}" if upload_id else "",
        title=source.name,
    )


def ingest_arxiv_pdf(
    context: AgentRunContext,
    arxiv_id_or_url: str,
    *,
    cache_root: str | Path,
) -> dict[str, Any]:
    arxiv_id = normalize_arxiv_id(arxiv_id_or_url)
    paper_id = _safe_paper_id(f"arxiv_{arxiv_id}")
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    _, cached_pdf = _cached_paper(_paper_dir(context, paper_id, cache_root=cache_root))
    return _index_pdf(
        context,
        cached_pdf or _download_arxiv_pdf(url),
        paper_id=paper_id,
        cache_root=cache_root,
        source_url=url,
        title=f"arXiv {arxiv_id}",
    )


def _download_arxiv_pdf(url: str) -> bytes:
    pdf = io.BytesIO()
    try:
        with (
            httpx.Client(timeout=ARXIV_TIMEOUT_SECONDS, follow_redirects=True) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            for chunk in response.iter_bytes():
                pdf.write(chunk)
                if pdf.tell() > MAX_PDF_BYTES:
                    raise _pdf_too_large()
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status == 404:
            raise PaperError(
                "arxiv_paper_not_found", "arXiv has no PDF for this identifier."
            ) from None
        raise PaperError(
            "arxiv_unavailable",
            f"arXiv did not send the PDF (HTTP {status}).",
            retryable=status == 429 or status >= 500,
        ) from None
    except httpx.HTTPError as error:
        raise PaperError(
            "arxiv_unavailable",
            f"No answer from arXiv ({type(error).__name__}).",
            retryable=True,
        ) from None
    if "pdf" not in content_type.lower() and not pdf.getvalue().startswith(b"%PDF"):
        raise PaperError("not_a_pdf", "What arXiv sent is not a PDF.")
    return pdf.getvalue()


def _index_pdf(
    context: AgentRunContext,
    pdf: bytes,
    *,
    paper_id: str,
    cache_root: str | Path,
    source_url: str,
    title: str,
) -> dict[str, Any]:
    text_extraction = _text_extraction()
    papers = _paper_root(context, cache_root=cache_root)
    # Other runs of this user may be reading the paper. It stays if it is there already, and gets
    # its place in one step if not. The same PDF from another upload takes its place: a paper goes
    # with the upload that it names (see ``cleanup``), which has to be the one in use.
    known, cached_pdf = _cached_paper(papers / paper_id)
    if (
        cached_pdf == pdf
        and known.get("text_extraction") == text_extraction
        and source_url in ("", known.get("source_url"))
    ):
        return _ingested(known)

    sha256 = hashlib.sha256(pdf).hexdigest()
    pages = _extract_pdf_pages_from_bytes(pdf, source_pdf_sha256=sha256)
    chunks = _chunk_pages(paper_id, pages)
    manifest = {
        "paper_id": paper_id,
        "title": title,
        "source_url": source_url,
        "sha256": sha256,
        "page_count": len(pages),
        "pages_with_text": sum(1 for page in pages if page["text"].strip()),
        "chunk_count": len(chunks),
        "extraction_status": "ok" if any(page["text"].strip() for page in pages) else "no_text",
        "text_extraction": text_extraction,
    }
    with RunFolder(papers.parent).replace(f"{papers.name}/{paper_id}") as folder:
        folder.mkdir()
        (folder / "paper.pdf").write_bytes(pdf)
        _write_jsonl(folder / "pages.jsonl", pages)
        _write_jsonl(folder / "chunks.jsonl", chunks)
        _write_json(folder / "manifest.json", manifest)
    return _ingested(manifest)


def _cached_paper(paper_dir: Path) -> tuple[dict[str, Any], bytes | None]:
    """The manifest and the PDF of a paper, if the PDF is still the one that was ingested."""
    try:
        manifest = _read_json(paper_dir / "manifest.json")
        pdf = _read_bounded_pdf_bytes(paper_dir / "paper.pdf")
    except (OSError, ValueError):
        return {}, None
    if hashlib.sha256(pdf).hexdigest() != manifest.get("sha256"):
        return {}, None
    return manifest, pdf


def _ingested(manifest: dict[str, Any]) -> dict[str, Any]:
    keys = ("paper_id", "page_count", "chunk_count", "extraction_status", "sha256")
    return {
        "ok": True,
        **{key: manifest[key] for key in keys},
        "text_extractor_id": manifest["text_extraction"]["extractor_id"],
        "text_extractor_revision": manifest["text_extraction"]["extractor_revision"],
    }


def _pdf_too_large() -> PaperError:
    return PaperError(
        "pdf_too_large", f"PDF exceeds the {MAX_PDF_BYTES}-byte local processing limit"
    )


def _read_bounded_pdf(stream: BinaryIO) -> bytes:
    """Read a PDF once, so that what is hashed, parsed and kept are the same bytes."""
    size = os.fstat(stream.fileno()).st_size
    if size > MAX_PDF_BYTES:
        raise _pdf_too_large()
    pdf = stream.read(size + 1)
    if len(pdf) != size:
        raise PaperError("pdf_changed", "The PDF changed while it was read.", retryable=True)
    return pdf


def _read_bounded_pdf_bytes(path: Path) -> bytes:
    with path.open("rb") as stream:
        return _read_bounded_pdf(stream)


def paper_manifest_cache(
    context: AgentRunContext,
    *,
    cache_root: str | Path,
) -> dict[str, Any]:
    papers = []
    root = _paper_root(context, cache_root=cache_root)
    if root.exists():
        for manifest_path in sorted(root.glob("*/manifest.json")):
            manifest = _read_json(manifest_path)
            papers.append(
                {
                    "paper_id": manifest.get("paper_id"),
                    "title": manifest.get("title"),
                    "source_url": manifest.get("source_url"),
                    "page_count": manifest.get("page_count"),
                    "chunk_count": manifest.get("chunk_count"),
                    "extraction_status": manifest.get("extraction_status"),
                    "text_extraction": manifest.get("text_extraction"),
                }
            )
    return {"ok": True, "papers": papers}


def search_paper_cache(
    context: AgentRunContext,
    *,
    paper_id: str,
    query: str,
    max_chunks: int = 8,
    cache_root: str | Path,
) -> dict[str, Any]:
    safe_paper_id, paper_dir = _resolve_cached_paper(context, paper_id, cache_root=cache_root)
    chunks = _load_jsonl(paper_dir / "chunks.jsonl")
    if not chunks:
        raise _no_text(paper_id)
    query_tokens = _tokens(query)
    scored = []
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        text_tokens = _tokens(text)
        if query_tokens:
            overlap = sum(text_tokens.count(token) for token in query_tokens)
            score = overlap / max(len(query_tokens), 1)
        else:
            score = 0.0
        if score > 0 or not query_tokens:
            item = dict(chunk)
            item["score"] = round(float(score), 3)
            item["citation"] = f"{safe_paper_id}:p{item.get('page')}"
            scored.append(item)
    scored.sort(key=lambda item: (-float(item.get("score") or 0), int(item.get("page") or 0)))
    limit = max(1, min(int(max_chunks or 8), 20))
    return {"ok": True, "paper_id": safe_paper_id, "matches": scored[:limit]}


def read_paper_pages_from_cache(
    context: AgentRunContext,
    *,
    paper_id: str,
    pages: str,
    cache_root: str | Path,
) -> dict[str, Any]:
    safe_paper_id, paper_dir = _resolve_cached_paper(context, paper_id, cache_root=cache_root)
    all_pages = _load_jsonl(paper_dir / "pages.jsonl")
    if not all_pages:
        raise _no_text(paper_id)
    page_map = {int(page["page"]): page for page in all_pages}
    requested = _parse_page_spec(pages, max_page=max(page_map))
    return {
        "ok": True,
        "paper_id": safe_paper_id,
        "pages": [
            _public_page_text_record(
                safe_paper_id,
                page_number,
                page_map[page_number],
            )
            for page_number in requested
        ],
    }


def bind_paper_text_literal_from_cache(
    context: AgentRunContext,
    *,
    paper_id: str,
    page: int,
    exact_text: str,
    numeric_binding: bool = False,
    exact_prefix: str = "",
    exact_suffix: str = "",
    row_id: str = "",
    column_id: str = "",
    cache_root: str | Path,
) -> dict[str, Any]:
    """Bind one exact born-digital substring to a verified cached PDF page.

    Matching is case- and whitespace-sensitive. Optional exact prefix/suffix anchors may
    disambiguate a repeated literal, but the returned span always covers ``exact_text`` only.
    Numeric mode accepts one exact decimal/scientific literal and rejects uncertainty,
    inequalities, ranges, and approximation qualifiers rather than selecting one endpoint.
    """

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        _text_fail("invalid_page", "$.page", "page must be a positive integer")
    if not isinstance(numeric_binding, bool):
        _text_fail(
            "invalid_numeric_binding",
            "$.numeric_binding",
            "numeric_binding must be true or false",
        )
    literal = _bounded_exact_text(
        exact_text,
        "$.exact_text",
        maximum=MAX_EXACT_LITERAL_CHARS,
        allow_empty=False,
    )
    prefix = _bounded_exact_text(
        exact_prefix,
        "$.exact_prefix",
        maximum=MAX_EXACT_ANCHOR_CHARS,
        allow_empty=True,
    )
    suffix = _bounded_exact_text(
        exact_suffix,
        "$.exact_suffix",
        maximum=MAX_EXACT_ANCHOR_CHARS,
        allow_empty=True,
    )
    row = str(row_id or "").strip()
    column = str(column_id or "").strip()
    if bool(row) != bool(column):
        _text_fail(
            "cross_check_coordinate_incomplete",
            "$.row_id",
            "row_id and column_id must either both be supplied or both be omitted",
        )
    if row and (not _STABLE_ID_RE.fullmatch(row) or not _STABLE_ID_RE.fullmatch(column)):
        _text_fail(
            "invalid_cross_check_coordinate",
            "$.row_id",
            "row_id and column_id must be stable ASCII identifiers",
        )

    safe_paper_id, page_record, source_pdf_sha256 = _verified_cached_page_text(
        context,
        paper_id=paper_id,
        page=page,
        cache_root=cache_root,
    )
    page_text = str(page_record["text"])
    anchor = f"{prefix}{literal}{suffix}"
    starts = _exact_occurrence_starts(page_text, anchor, limit=2)
    if not starts:
        _text_fail(
            "paper_text_literal_missing",
            "$.exact_text",
            "the exact case- and whitespace-sensitive literal/anchor was not found on the page",
        )
    if len(starts) != 1:
        _text_fail(
            "paper_text_literal_ambiguous",
            "$.exact_text",
            "the exact literal/anchor occurs more than once; supply bounded exact prefix/suffix anchors",
        )
    anchor_start = starts[0]
    start_char = anchor_start + len(prefix)
    end_char = start_char + len(literal)
    if page_text[start_char:end_char] != literal:
        _text_fail(
            "paper_text_span_inconsistent",
            "$.exact_text",
            "the resolved character span does not reproduce the exact literal",
        )

    numeric_value_decimal: str | None = None
    if numeric_binding:
        try:
            numeric_value = parse_exact_numeric_literal(literal, "$.exact_text")
        except PaperTableEvidenceValidationError as exc:
            _text_fail(exc.code, exc.path, exc.message)
        _reject_nonexact_adjacent_numeric_context(page_text, start_char, end_char)
        numeric_value_decimal = str(numeric_value)

    text_sha256 = hashlib.sha256(literal.encode("utf-8")).hexdigest()
    extractor_id = str(page_record["extractor_id"])
    extractor_revision = str(page_record["extractor_revision"])
    page_text_sha256 = str(page_record["page_text_sha256"])
    cell_check: dict[str, Any] = {
        "text": literal,
        "text_sha256": text_sha256,
        "start_char": start_char,
        "end_char": end_char,
    }
    result: dict[str, Any] = {
        "ok": True,
        "schema": PAPER_TEXT_LITERAL_BINDING_SCHEMA,
        "paper_id": safe_paper_id,
        "page": page,
        "citation": f"{safe_paper_id}:p{page}",
        "source_pdf_sha256": source_pdf_sha256,
        "page_text_sha256": page_text_sha256,
        "page_text_char_count": len(page_text),
        "extractor_id": extractor_id,
        "extractor_revision": extractor_revision,
        "start_char": start_char,
        "end_char": end_char,
        "exact_substring": page_text[start_char:end_char],
        "text_sha256": text_sha256,
        "span_semantics": "zero-based Unicode code-point offsets; end_char is exclusive",
        "numeric_binding_requested": numeric_binding,
        "numeric_value_decimal": numeric_value_decimal,
        "match_count": 1,
        "disambiguation": {
            "anchor_start_char": anchor_start,
            "anchor_end_char": anchor_start + len(anchor),
            "anchor_sha256": hashlib.sha256(anchor.encode("utf-8")).hexdigest(),
            "prefix_char_count": len(prefix),
            "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
            "suffix_char_count": len(suffix),
            "suffix_sha256": hashlib.sha256(suffix.encode("utf-8")).hexdigest(),
        },
        "born_digital_cell_source_span": cell_check,
    }
    if row and column:
        cell_check = {"row_id": row, "column_id": column, **cell_check}
        result["born_digital_cross_check"] = {
            "extractor_id": extractor_id,
            "extractor_revision": extractor_revision,
            "page_text_sha256": page_text_sha256,
            "cells": [cell_check],
        }
    return result


def render_paper_page_from_cache(
    context: AgentRunContext,
    *,
    paper_id: str,
    page: int,
    cache_root: str | Path,
) -> dict[str, Any]:
    safe_paper_id, paper_dir = _resolve_cached_paper(context, paper_id, cache_root=cache_root)
    manifest = _read_json(paper_dir / "manifest.json")
    page_count = int(manifest.get("page_count") or 0)
    if not 1 <= page <= page_count:
        raise PaperError(
            "page_out_of_range",
            f"Page {page} out of range for {safe_paper_id} with {page_count} pages.",
        )

    # Render the exact bytes whose digest was recorded at ingestion. Opening the
    # path after hashing would leave a hash/render TOCTOU window, while trusting the
    # mutable manifest alone could bind a newly rendered page to stale source
    # provenance. Reading once and opening that byte string closes both gaps.
    source_pdf_bytes = _read_bounded_pdf_bytes(paper_dir / "paper.pdf")
    source_pdf_sha256 = hashlib.sha256(source_pdf_bytes).hexdigest()
    if manifest.get("sha256") != source_pdf_sha256:
        raise PaperError(
            "cached_pdf_sha256_mismatch",
            "Cached paper PDF no longer matches its ingested SHA-256.",
        )

    with _open_pdf(source_pdf_bytes) as document:
        if document.page_count != page_count:
            raise PaperError(
                "cached_pdf_page_count_mismatch",
                "Cached paper PDF page count no longer matches its manifest.",
            )
        pdf_page = document.load_page(page - 1)
        zoom = _fitz().Matrix(RENDER_ZOOM, RENDER_ZOOM)
        size = (pdf_page.rect * zoom).irect
        if size.width * size.height > MAX_PAGE_PIXELS:
            raise PaperError(
                "page_too_large",
                f"Page {page} of {safe_paper_id} has {size.width} x {size.height} pixels. "
                f"Pages of up to {MAX_PAGE_PIXELS // 1_000_000} million pixels are drawn.",
            )
        pixmap = pdf_page.get_pixmap(matrix=zoom, alpha=False)
        rendered_png_bytes = pixmap.tobytes(output="png")
    relative_path = f"paper_pages/{safe_paper_id}_page_{page:03d}.png"
    RunPaths.of_run(context).write_output(relative_path, rendered_png_bytes)

    return {
        "ok": True,
        "paper_id": safe_paper_id,
        "page": page,
        "source_pdf_sha256": source_pdf_sha256,
        "render_zoom": RENDER_ZOOM,
        "render_width_px": pixmap.width,
        "render_height_px": pixmap.height,
        "rendered_png_sha256": hashlib.sha256(rendered_png_bytes).hexdigest(),
        "relative_path": relative_path,
        "sandbox_path": f"/outputs/{relative_path}",
        "citation": f"{safe_paper_id}:p{page}",
    }


def _public_page_text_record(
    paper_id: str,
    page_number: int,
    page: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "page": page_number,
        "citation": f"{paper_id}:p{page_number}",
        "text": str(page.get("text") or ""),
    }
    for key in (
        "schema",
        "source_pdf_sha256",
        "extractor_id",
        "extractor_revision",
        "page_text_sha256",
        "char_count",
        "span_semantics",
    ):
        if key in page:
            result[key] = page[key]
    return result


def _verified_cached_page_text(
    context: AgentRunContext,
    *,
    paper_id: str,
    page: int,
    cache_root: str | Path,
) -> tuple[str, dict[str, Any], str]:
    safe_paper_id, paper_dir = _resolve_cached_paper(context, paper_id, cache_root=cache_root)
    try:
        manifest = _read_json(paper_dir / "manifest.json")
        source_pdf_bytes = _read_bounded_pdf_bytes(paper_dir / "paper.pdf")
        pages = _load_jsonl(paper_dir / "pages.jsonl")
    except (OSError, ValueError) as exc:
        _text_fail(
            "paper_text_cache_unreadable",
            "$.paper_id",
            f"the cached paper text evidence could not be read safely ({type(exc).__name__})",
        )

    declared_pdf_sha256 = manifest.get("sha256")
    if not isinstance(declared_pdf_sha256, str) or not _SHA256_RE.fullmatch(declared_pdf_sha256):
        _text_fail(
            "paper_text_identity_unavailable",
            "$.paper_id",
            "the paper cache has no valid ingested PDF identity; re-ingest the selected PDF",
        )
    observed_pdf_sha256 = hashlib.sha256(source_pdf_bytes).hexdigest()
    if not hmac.compare_digest(declared_pdf_sha256, observed_pdf_sha256):
        _text_fail(
            "cached_pdf_sha256_mismatch",
            "$.paper_id",
            "the cached PDF no longer matches its ingested SHA-256",
        )

    extractor_id, extractor_revision = _paper_text_extractor_binding()
    if manifest.get("text_extraction") != _text_extraction():
        _text_fail(
            "paper_text_identity_unavailable",
            "$.paper_id",
            "the paper cache predates this exact text extractor or uses another revision; re-ingest it",
        )

    matching_pages = [
        record
        for record in pages
        if isinstance(record.get("page"), int)
        and not isinstance(record.get("page"), bool)
        and record.get("page") == page
    ]
    if len(matching_pages) != 1:
        code = "paper_page_text_missing" if not matching_pages else "paper_page_text_duplicate"
        _text_fail(
            code,
            "$.page",
            "the cache must contain exactly one extracted text record for the requested page",
        )
    cached_record = matching_pages[0]
    cached_text = cached_record.get("text")
    cached_text_sha256 = cached_record.get("page_text_sha256")
    if (
        cached_record.get("schema") != PAPER_PAGE_TEXT_SCHEMA
        or cached_record.get("source_pdf_sha256") != declared_pdf_sha256
        or cached_record.get("extractor_id") != extractor_id
        or cached_record.get("extractor_revision") != extractor_revision
        or not isinstance(cached_text, str)
        or len(cached_text) > MAX_PAGE_TEXT_CHARS
        or not isinstance(cached_text_sha256, str)
        or not _SHA256_RE.fullmatch(cached_text_sha256)
        or isinstance(cached_record.get("char_count"), bool)
        or cached_record.get("char_count") != len(cached_text)
        or cached_record.get("span_semantics")
        != "zero-based Unicode code-point offsets; end_char is exclusive"
    ):
        _text_fail(
            "paper_page_text_record_invalid",
            "$.page",
            "the cached page-text record is incomplete or internally inconsistent",
        )
    computed_text_sha256 = hashlib.sha256(cached_text.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(cached_text_sha256, computed_text_sha256):
        _text_fail(
            "cached_page_text_sha256_mismatch",
            "$.page",
            "the cached page text no longer matches its recorded SHA-256",
        )

    reextracted, actual_page_count = _extract_pdf_page_from_bytes(
        source_pdf_bytes,
        source_pdf_sha256=declared_pdf_sha256,
        page=page,
    )
    declared_page_count = manifest.get("page_count")
    if (
        isinstance(declared_page_count, bool)
        or not isinstance(declared_page_count, int)
        or declared_page_count != actual_page_count
    ):
        _text_fail(
            "cached_pdf_page_count_mismatch",
            "$.paper_id",
            "the cached PDF page count no longer matches its manifest",
        )
    exact_fields = (
        "schema",
        "page",
        "source_pdf_sha256",
        "extractor_id",
        "extractor_revision",
        "page_text_sha256",
        "char_count",
        "span_semantics",
        "text",
    )
    if any(cached_record.get(key) != reextracted.get(key) for key in exact_fields):
        _text_fail(
            "cached_page_text_replay_mismatch",
            "$.page",
            "re-extracting the exact cached PDF bytes did not reproduce the page-text record",
        )
    return safe_paper_id, reextracted, declared_pdf_sha256


def _no_text(paper_id: str) -> PaperError:
    return PaperError(
        "paper_has_no_text",
        f"Paper {paper_id!r} has no extracted text. Its pages can still be rendered.",
    )


def _parse_page_spec(pages: str, *, max_page: int) -> list[int]:
    requested: list[int] = []
    for token in pages.split(","):
        if not token.strip():
            continue
        first, dash, last = token.partition("-")
        try:
            start, end = int(first), int(last if dash else first)
        except ValueError:
            raise PaperError(
                "invalid_pages", f"Cannot read {token.strip()!r} as a page or a range of pages."
            ) from None
        if start > end:
            raise PaperError("invalid_pages", f"Invalid page range {token.strip()!r}.")
        if start < 1 or end > max_page:
            raise PaperError(
                "page_out_of_range",
                f"Page {token.strip()} out of range for paper with {max_page} pages.",
            )
        requested.extend(range(start, end + 1))
    if not requested:
        raise PaperError("invalid_pages", "At least one page must be requested.")
    return list(dict.fromkeys(requested))


def _paper_root(
    context: AgentRunContext,
    *,
    cache_root: str | Path,
) -> Path:
    root = Path(cache_root).expanduser().resolve()
    return root / _safe_paper_id(context.org_id) / _safe_paper_id(context.user_id)


def _paper_dir(
    context: AgentRunContext,
    paper_id: str,
    *,
    cache_root: str | Path,
) -> Path:
    return _paper_root(context, cache_root=cache_root) / _safe_paper_id(paper_id)


def _resolve_cached_paper(
    context: AgentRunContext,
    paper_id: str,
    *,
    cache_root: str | Path,
) -> tuple[str, Path]:
    safe_paper_id = _safe_paper_id(paper_id)
    paper_dir = _paper_dir(context, safe_paper_id, cache_root=cache_root)
    if not (paper_dir / "manifest.json").exists():
        raise PaperError(
            "paper_not_ingested",
            f"There is no ingested paper {paper_id!r}. paper_manifest lists the papers there are.",
        )
    return safe_paper_id, paper_dir


def _safe_paper_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._")
    if not safe:
        raise PaperError("invalid_paper_id", "paper_id cannot be empty.")
    return safe


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected object in {path.name}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            rows.append(value)
    return rows
