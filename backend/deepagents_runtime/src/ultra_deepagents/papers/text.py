"""The text of a PDF: by page, in pieces for the search, and the exact words of a quotation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NoReturn

from ultra_deepagents.tool_support import ToolFailure

MAX_CHARS_PER_CHUNK = 1400
CHUNK_OVERLAP_CHARS = 180
MAX_PAGE_TEXT_CHARS = 5_000_000
MAX_EXACT_LITERAL_CHARS = 4_096
MAX_EXACT_ANCHOR_CHARS = 1_024
PAPER_PAGE_TEXT_SCHEMA = "ultra.paper-page-text.v1"
PAPER_TEXT_CHUNK_SCHEMA = "ultra.paper-text-chunk.v1"
PAPER_TEXT_EXTRACTION_SCHEMA = "ultra.paper-text-extraction.v1"
PAPER_TEXT_EXTRACTOR_ID = "pymupdf-page-get-text"
PAPER_TEXT_PIPELINE_REVISION = "ultra-page-text-v1"
_NONEXACT_NUMERIC_PREFIX_RE = re.compile(
    r"(?:"
    r"[<>≤≥~≈≃∼]\s*|"
    r"\b(?:about|approx(?:imately)?\.?|around|circa|ca\.?|roughly|near(?:ly)?|"
    r"less\s+than|greater\s+than|at\s+least|at\s+most|more\s+than|"
    r"no\s+more\s+than|no\s+less\s+than|up\s+to|below|above|under|over|between)\s*|"
    r"\d\s*(?:-|–|—|to)\s*"
    r")$",
    re.IGNORECASE,
)
_NONEXACT_NUMERIC_SUFFIX_RE = re.compile(
    r"^\s*(?:"
    r"±|\+/-|plus(?:\s+or)?\s+minus|"
    r"(?:-|–|—|to)\s*[+−-]?(?:\d|\.)|"
    r"\(\s*\d|"
    r"or\s+(?:less|more)|and\s+(?:below|above)|at\s+(?:least|most)"
    r")",
    re.IGNORECASE,
)


class PaperError(ToolFailure, ValueError):
    """Why a paper cannot be ingested, read or quoted.

    It is a ``ValueError`` too, for a run, which ingests papers before its agent starts.
    """


def _text_extraction() -> dict[str, str]:
    """How this version extracts the text of a paper, as the paper's manifest says it."""
    extractor_id, extractor_revision = _paper_text_extractor_binding()
    return {
        "schema": PAPER_TEXT_EXTRACTION_SCHEMA,
        "extractor_id": extractor_id,
        "extractor_revision": extractor_revision,
        "page_record_schema": PAPER_PAGE_TEXT_SCHEMA,
        "chunk_record_schema": PAPER_TEXT_CHUNK_SCHEMA,
        "span_semantics": "zero-based Unicode code-point offsets; end_char is exclusive",
    }


def _fitz() -> Any:
    import fitz  # type: ignore[import-untyped]  # 0.1 s to import, and most runs read no paper

    return fitz


@contextmanager
def _open_pdf(pdf: bytes) -> Iterator[Any]:
    fitz = _fitz()
    try:
        with fitz.open(stream=pdf, filetype="pdf") as document:
            if document.needs_pass:
                raise PaperError("unreadable_pdf", "The PDF is protected with a password.")
            yield document
    except PaperError:
        raise
    except (RuntimeError, ValueError, fitz.mupdf.FzErrorBase):  # also from one of its pages
        raise PaperError("unreadable_pdf", "The file is damaged or not a PDF.") from None


def _paper_text_extractor_binding() -> tuple[str, str]:
    return PAPER_TEXT_EXTRACTOR_ID, f"pymupdf-{_fitz().VersionBind}+{PAPER_TEXT_PIPELINE_REVISION}"


def _page_text_record(
    page_object: Any,
    *,
    page_number: int,
    source_pdf_sha256: str,
    extractor_id: str,
    extractor_revision: str,
) -> dict[str, Any]:
    # The normalization is deliberately tiny and versioned: preserve PyMuPDF's exact
    # character order/whitespace inside the page and remove only document-edge whitespace.
    text = str(page_object.get_text("text", sort=False)).strip()
    if len(text) > MAX_PAGE_TEXT_CHARS:
        _text_fail(
            "paper_page_text_budget_exceeded",
            "$.page",
            f"extracted page text exceeds {MAX_PAGE_TEXT_CHARS} Unicode code points",
        )
    return {
        "schema": PAPER_PAGE_TEXT_SCHEMA,
        "page": page_number,
        "source_pdf_sha256": source_pdf_sha256,
        "extractor_id": extractor_id,
        "extractor_revision": extractor_revision,
        "page_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "char_count": len(text),
        "span_semantics": "zero-based Unicode code-point offsets; end_char is exclusive",
        "text": text,
    }


def _extract_pdf_pages_from_bytes(
    source_pdf_bytes: bytes,
    *,
    source_pdf_sha256: str,
) -> list[dict[str, Any]]:
    extractor_id, extractor_revision = _paper_text_extractor_binding()
    with _open_pdf(source_pdf_bytes) as document:
        return [
            _page_text_record(
                document.load_page(index),
                page_number=index + 1,
                source_pdf_sha256=source_pdf_sha256,
                extractor_id=extractor_id,
                extractor_revision=extractor_revision,
            )
            for index in range(document.page_count)
        ]


def _extract_pdf_page_from_bytes(
    source_pdf_bytes: bytes,
    *,
    source_pdf_sha256: str,
    page: int,
) -> tuple[dict[str, Any], int]:
    extractor_id, extractor_revision = _paper_text_extractor_binding()
    with _open_pdf(source_pdf_bytes) as document:
        page_count = int(document.page_count)
        if page < 1 or page > page_count:
            _text_fail(
                "paper_page_out_of_range",
                "$.page",
                f"page {page} is outside the cached PDF's {page_count} pages",
            )
        record = _page_text_record(
            document.load_page(page - 1),
            page_number=page,
            source_pdf_sha256=source_pdf_sha256,
            extractor_id=extractor_id,
            extractor_revision=extractor_revision,
        )
    return record, page_count


def _chunk_pages(paper_id: str, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for page in pages:
        page_number = int(page["page"])
        text = str(page.get("text") or "")
        if not text:
            continue
        start = 0
        chunk_index = 1
        while start < len(text):
            end = min(len(text), start + MAX_CHARS_PER_CHUNK)
            segment = text[start:end]
            start_char = start + (len(segment) - len(segment.lstrip()))
            end_char = end - (len(segment) - len(segment.rstrip()))
            chunk_text = text[start_char:end_char]
            if chunk_text:
                chunks.append(
                    {
                        "schema": PAPER_TEXT_CHUNK_SCHEMA,
                        "paper_id": paper_id,
                        "chunk_id": f"{paper_id}:p{page_number}:c{chunk_index}",
                        "page": page_number,
                        "source_pdf_sha256": page["source_pdf_sha256"],
                        "extractor_id": page["extractor_id"],
                        "extractor_revision": page["extractor_revision"],
                        "page_text_sha256": page["page_text_sha256"],
                        "start_char": start_char,
                        "end_char": end_char,
                        "span_semantics": page["span_semantics"],
                        "text": chunk_text,
                    }
                )
            if end >= len(text):
                break
            start = max(end - CHUNK_OVERLAP_CHARS, start + 1)
            chunk_index += 1
    return chunks


def _bounded_exact_text(
    value: Any,
    path: str,
    *,
    maximum: int,
    allow_empty: bool,
) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        _text_fail("invalid_exact_text", path, "expected bounded non-empty exact text")
    if len(value) > maximum:
        _text_fail("exact_text_budget_exceeded", path, f"text exceeds {maximum} characters")
    if any(ord(character) < 32 and character not in {"\t", "\n", "\r"} for character in value):
        _text_fail("invalid_exact_text", path, "text contains a forbidden control character")
    return value


def _exact_occurrence_starts(value: str, needle: str, *, limit: int) -> list[int]:
    starts: list[int] = []
    cursor = 0
    while len(starts) < limit:
        found = value.find(needle, cursor)
        if found < 0:
            break
        starts.append(found)
        cursor = found + 1
    return starts


def _reject_nonexact_adjacent_numeric_context(
    page_text: str,
    start_char: int,
    end_char: int,
) -> None:
    before = page_text[max(0, start_char - 96) : start_char]
    after = page_text[end_char : min(len(page_text), end_char + 96)]
    if _NONEXACT_NUMERIC_PREFIX_RE.search(before) or _NONEXACT_NUMERIC_SUFFIX_RE.match(after):
        _text_fail(
            "nonliteral_numeric_context",
            "$.exact_text",
            "adjacent page text marks the literal as an inequality, range, approximation, or uncertainty",
        )


def _text_fail(code: str, path: str, message: str) -> NoReturn:
    raise PaperError(code, f"{path}: {message}")


def _tokens(value: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", value.lower())
