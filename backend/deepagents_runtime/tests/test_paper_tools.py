from __future__ import annotations

import errno
import hashlib
import io
import json
import re
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fitz
import httpx
import pytest
from PIL import Image, ImageDraw
from tool_harness import call_tool
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.papers import library
from ultra_deepagents.papers import text as text_module
from ultra_deepagents.papers.library import (
    PAPER_TEXT_LITERAL_BINDING_SCHEMA,
    bind_paper_text_literal_from_cache,
    ingest_arxiv_pdf,
    ingest_pdf_file,
    normalize_arxiv_id,
    paper_manifest_cache,
    read_paper_pages_from_cache,
    render_paper_page_from_cache,
    search_paper_cache,
)
from ultra_deepagents.papers.text import PAPER_PAGE_TEXT_SCHEMA, PAPER_TEXT_CHUNK_SCHEMA, PaperError
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.tool_support import RunPaths


def _context(tmp_path: Path) -> AgentRunContext:
    return AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-1",
        workspace_root=str(tmp_path / "workspace"),
        artifact_root=str(tmp_path / "artifacts" / "run-1"),
    )


def _call(name: str, context: AgentRunContext, /, **arguments: Any) -> dict[str, Any]:
    folder = Path(context.workspace_root).parent
    tools = build_paper_tools((folder / "uploads",), cache_root=folder / "papers")
    return json.loads(call_tool(tools, name, context, **arguments))


def _ingest(context: AgentRunContext, pdf: Path) -> str:
    """Put a PDF of the run into the paper cache, and return the id of the paper."""
    papers = Path(context.workspace_root).parent / "papers"
    return ingest_pdf_file(context, pdf, cache_root=papers)["paper_id"]


def _paper_folder(tmp_path: Path, paper_id: str) -> Path:
    return tmp_path / "papers" / "local-org" / "user-1" / paper_id


def _write_fixture_pdf(path: Path) -> None:
    doc = fitz.open()
    page1 = doc.new_page(width=400, height=400)
    page1.insert_text(
        (48, 72),
        "Abstract\n"
        "This paper introduces scaled dot-product attention for sequence modeling.\n"
        "The attention scaling equation is softmax(Q K^T / sqrt(d_k)) V.\n",
        fontsize=11,
    )
    page2 = doc.new_page(width=400, height=400)
    page2.insert_text(
        (48, 72),
        "Methods\n"
        "Figure 1 shows the encoder-decoder architecture.\n"
        "The scaling term prevents large dot products from saturating softmax.\n",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def _write_image_only_pdf(path: Path) -> None:
    image_bytes = io.BytesIO()
    image = Image.new("RGB", (320, 180), color=(245, 245, 245))
    drawing = ImageDraw.Draw(image)
    drawing.text((12, 18), "Raster-only CALPHAD table", fill=(0, 0, 0))
    drawing.text((12, 62), "Solidus / K: 1720.15", fill=(0, 0, 0))
    drawing.text((12, 96), "Liquidus / K: 1760.15", fill=(0, 0, 0))
    image.save(image_bytes, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_image((40, 50, 360, 230), stream=image_bytes.getvalue())
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def _write_born_digital_table_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((54, 72), "Synthetic CALPHAD-style table benchmark", fontsize=18)
    page.insert_text((54, 120), "Table 1. Nominal alloy compositions (at.%)", fontsize=13)
    lines = [
        "Source              Al       Co       W",
        "Tomaszewska         9.1      81.7     9.2",
        "Migas               9.0      82.0     9.0",
    ]
    for index, line in enumerate(lines):
        page.insert_text((70, 165 + index * 30), line, fontsize=12, fontname="cour")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def _write_numeric_ambiguity_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    lines = [
        "Exact 125",
        "Inequality <126",
        "Uncertainty 127 ± 2",
        "Range 128-130",
        "Approx approximately 131",
        "Bypass about 132",
        "Partial 133 ± 3",
    ]
    for index, line in enumerate(lines):
        page.insert_text((54, 72 + index * 30), line, fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def test_normalize_arxiv_id_accepts_valid_forms_and_rejects_non_arxiv_urls() -> None:
    assert normalize_arxiv_id("1706.03762") == "1706.03762"
    assert normalize_arxiv_id("1706.03762v7") == "1706.03762v7"
    assert normalize_arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"
    assert normalize_arxiv_id("https://arxiv.org/pdf/1706.03762.pdf") == "1706.03762"
    assert normalize_arxiv_id("https://export.arxiv.org/pdf/2509.26626v1") == "2509.26626v1"

    with pytest.raises(ValueError, match="Only arXiv"):
        normalize_arxiv_id("https://example.com/paper.pdf")
    with pytest.raises(ValueError, match="Invalid arXiv"):
        normalize_arxiv_id("../1706.03762")


def test_ingest_pdf_file_stores_manifest_pages_and_chunks(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)

    result = ingest_pdf_file(context, source_pdf, cache_root=tmp_path / "papers")

    sha256 = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    assert result["ok"] is True
    assert result["paper_id"] == f"attention_{sha256[:8]}"
    assert result["page_count"] == 2
    paper_dir = _paper_folder(tmp_path, result["paper_id"])
    assert (paper_dir / "paper.pdf").is_file()
    assert (paper_dir / "manifest.json").is_file()
    assert (paper_dir / "pages.jsonl").is_file()
    assert (paper_dir / "chunks.jsonl").is_file()
    manifest = json.loads((paper_dir / "manifest.json").read_text())
    assert manifest["sha256"] == sha256
    assert manifest["extraction_status"] == "ok"
    assert manifest["page_count"] == 2
    assert "scaled dot-product attention" in (paper_dir / "pages.jsonl").read_text()
    pages = [json.loads(line) for line in (paper_dir / "pages.jsonl").read_text().splitlines()]
    chunks = [json.loads(line) for line in (paper_dir / "chunks.jsonl").read_text().splitlines()]
    assert manifest["text_extraction"]["page_record_schema"] == PAPER_PAGE_TEXT_SCHEMA
    assert manifest["text_extraction"]["chunk_record_schema"] == PAPER_TEXT_CHUNK_SCHEMA
    for page in pages:
        assert page["schema"] == PAPER_PAGE_TEXT_SCHEMA
        assert page["page_text_sha256"] == hashlib.sha256(page["text"].encode()).hexdigest()
        assert page["char_count"] == len(page["text"])
    page_by_number = {page["page"]: page for page in pages}
    for chunk in chunks:
        page = page_by_number[chunk["page"]]
        assert chunk["schema"] == PAPER_TEXT_CHUNK_SCHEMA
        assert chunk["page_text_sha256"] == page["page_text_sha256"]
        assert chunk["text"] == page["text"][chunk["start_char"] : chunk["end_char"]]


def test_pdf_byte_cap_rejects_before_copy_or_text_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_pdf = tmp_path / "workspace" / "oversized.pdf"
    source_pdf.parent.mkdir(parents=True)
    with source_pdf.open("wb") as stream:
        stream.truncate(65)
    extraction_called = False

    def unexpected_extraction(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        nonlocal extraction_called
        extraction_called = True
        return []

    monkeypatch.setattr(library, "MAX_PDF_BYTES", 64)
    monkeypatch.setattr(library, "_extract_pdf_pages_from_bytes", unexpected_extraction)
    context = _context(tmp_path)

    with pytest.raises(ValueError, match="64-byte local processing limit"):
        _ingest(context, source_pdf)

    assert extraction_called is False
    assert not (tmp_path / "papers").exists()


def test_bounded_pdf_reader_accepts_exact_limit_and_rejects_one_byte_over(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exact = tmp_path / "exact.pdf"
    oversized = tmp_path / "oversized.pdf"
    exact.write_bytes(b"%PDF1234")
    oversized.write_bytes(b"%PDF12345")
    monkeypatch.setattr(library, "MAX_PDF_BYTES", 8)

    assert library._read_bounded_pdf_bytes(exact) == b"%PDF1234"
    with pytest.raises(ValueError, match="8-byte local processing limit"):
        library._read_bounded_pdf_bytes(oversized)


def test_a_pdf_that_changes_while_it_is_read_is_not_ingested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    growing = tmp_path / "growing.pdf"
    growing.write_bytes(b"%PDF12345")
    monkeypatch.setattr(library.os, "fstat", lambda _: SimpleNamespace(st_size=8))

    with pytest.raises(PaperError) as raised:
        library._read_bounded_pdf_bytes(growing)

    assert raised.value.code == "pdf_changed"
    assert raised.value.retryable is True


def test_a_paper_gets_its_place_only_when_it_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    papers = tmp_path / "papers"

    def disk_is_full(*_: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    def the_disk_is_full_at_the_last_file() -> None:
        with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left"):
            patch.setattr(library, "_write_json", disk_is_full)
            ingest_pdf_file(context, source_pdf, cache_root=papers)

    the_disk_is_full_at_the_last_file()
    assert not _paper_folder(tmp_path, "").exists()
    assert paper_manifest_cache(context, cache_root=papers)["papers"] == []

    paper_id = _ingest(context, source_pdf)
    ask = partial(
        bind_paper_text_literal_from_cache,
        context,
        paper_id=paper_id,
        page=1,
        exact_text="softmax(Q",
        cache_root=papers,
    )
    with monkeypatch.context() as patch:
        patch.setattr(text_module, "PAPER_TEXT_PIPELINE_REVISION", "ultra-page-text-v2")
        the_disk_is_full_at_the_last_file()

    [paper] = paper_manifest_cache(context, cache_root=papers)["papers"]
    assert (paper["paper_id"], paper["page_count"]) == (paper_id, 2)
    # The earlier version is whole: a literal is only bound in a PDF that fits its text.
    assert ask()["exact_substring"] == "softmax(Q"
    assert list((papers / ".private").iterdir()) == []


def _answer_for_arxiv(
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response | Exception
) -> list[str]:
    """Let arXiv give this answer, and return the list of the addresses that are asked for."""
    asked: list[str] = []

    def arxiv(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = partial(httpx.Client, transport=httpx.MockTransport(arxiv))
    monkeypatch.setattr(httpx, "Client", client)
    return asked


def test_an_arxiv_paper_is_downloaded_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(pdf)
    asked = _answer_for_arxiv(monkeypatch, httpx.Response(200, content=pdf.read_bytes()))
    context = _context(tmp_path)

    first = _call("ingest_arxiv_paper", context, arxiv_id_or_url="https://arxiv.org/abs/1706.03762")
    second = _call("ingest_arxiv_paper", context, arxiv_id_or_url="1706.03762")

    assert asked == ["https://arxiv.org/pdf/1706.03762.pdf"]
    assert first["paper_id"] == "arxiv_1706.03762"
    assert first["sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert second == first


def test_an_arxiv_pdf_over_the_limit_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library, "MAX_PDF_BYTES", 8)
    _answer_for_arxiv(monkeypatch, httpx.Response(200, content=b"%PDF12345"))
    context = _context(tmp_path)

    with pytest.raises(ValueError, match="8-byte local processing limit"):
        ingest_arxiv_pdf(context, "1706.03762", cache_root=tmp_path / "papers")

    assert not _paper_folder(tmp_path, "arxiv_1706.03762").exists()


@pytest.mark.parametrize(
    ("answer", "code", "message", "retryable"),
    [
        (httpx.Response(400), "arxiv_unavailable", "HTTP 400", False),
        (httpx.Response(403), "arxiv_unavailable", "HTTP 403", False),
        (httpx.Response(404), "arxiv_paper_not_found", "no PDF for this identifier", False),
        (httpx.Response(409), "arxiv_unavailable", "HTTP 409", False),
        (httpx.Response(429), "arxiv_unavailable", "HTTP 429", True),
        (httpx.Response(500), "arxiv_unavailable", "HTTP 500", True),
        (httpx.ReadTimeout("10.0.0.1 is slow"), "arxiv_unavailable", "ReadTimeout", True),
        (httpx.ConnectError("10.0.0.1 refused"), "arxiv_unavailable", "ConnectError", True),
        (httpx.Response(200, html="<p>Busy</p>"), "not_a_pdf", "not a PDF", False),
    ],
)
def test_the_model_reads_why_there_is_no_arxiv_paper_but_no_address(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: httpx.Response | Exception,
    code: str,
    message: str,
    retryable: bool,
) -> None:
    _answer_for_arxiv(monkeypatch, answer)

    failure = _call("ingest_arxiv_paper", _context(tmp_path), arxiv_id_or_url="1706.03762")

    assert (failure["ok"], failure["error"], failure["retryable"]) == (False, code, retryable)
    assert message in failure["message"]
    assert "arxiv.org" not in failure["message"]
    assert "10.0.0.1" not in failure["message"]


def test_search_and_read_paper_cache_are_page_grounded(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    search = search_paper_cache(
        context,
        paper_id=paper_id,
        query="softmax scaling",
        max_chunks=3,
        cache_root=tmp_path / "papers",
    )

    assert search["ok"] is True
    assert search["matches"]
    assert search["matches"][0]["page"] == 1
    assert "sqrt(d_k)" in search["matches"][0]["text"]

    pages = read_paper_pages_from_cache(
        context, paper_id=paper_id, pages="1-2", cache_root=tmp_path / "papers"
    )

    assert pages["ok"] is True
    assert [page["page"] for page in pages["pages"]] == [1, 2]
    assert "encoder-decoder" in pages["pages"][1]["text"]

    with pytest.raises(ValueError, match="out of range"):
        read_paper_pages_from_cache(
            context, paper_id=paper_id, pages="3", cache_root=tmp_path / "papers"
        )

    section = _call(
        "read_paper_section", context, paper_id=paper_id, section_query="encoder", max_chunks=1
    )
    assert section["section_query"] == "encoder"
    assert [match["page"] for match in section["matches"]] == [2]


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        (" 2, 1-2 ,", [2, 1]),
        ("1-1", [1]),
        ("", "invalid_pages"),
        ("first", "invalid_pages"),
        ("1-", "invalid_pages"),
        ("-1", "invalid_pages"),
        ("1, 2-1", "invalid_pages"),
        ("0", "page_out_of_range"),
        ("2-3", "page_out_of_range"),
        ("1-99999999999999", "page_out_of_range"),
    ],
)
def test_pages_are_numbers_and_ranges_of_the_paper(
    tmp_path: Path, pages: str, expected: list[int] | str
) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    answer = _call("read_paper_pages", context, paper_id=paper_id, pages=pages)

    if isinstance(expected, list):
        assert [page["page"] for page in answer["pages"]] == expected
    else:
        assert answer["error"] == expected


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("search_paper", {"query": "attention"}),
        ("read_paper_pages", {"pages": "1"}),
        ("read_paper_section", {"section_query": "Methods"}),
        ("bind_paper_text_literal", {"page": 1, "exact_text": "9.1"}),
        ("render_paper_page", {"page": 1}),
    ],
)
def test_a_paper_has_to_be_ingested_first(
    tmp_path: Path, name: str, arguments: dict[str, Any]
) -> None:
    failure = _call(name, _context(tmp_path), paper_id="attention", **arguments)

    assert failure["error"] == "paper_not_ingested"
    assert "'attention'" in failure["message"]
    assert _call(name, _context(tmp_path), paper_id="..", **arguments)["error"] == (
        "invalid_paper_id"
    )


def _run_with_report(tmp_path: Path, number: int, finding: str) -> AgentRunContext:
    """One of several runs of a user. Each has an upload with the name report.pdf."""
    upload = tmp_path / "uploads" / f"file-{number}__report.pdf"
    upload.parent.mkdir(exist_ok=True)
    with fitz.open() as report:
        report.new_page().insert_text((48, 72), finding)
        report.save(upload)
    return replace(
        _context(tmp_path),
        run_id=f"run-{number}",
        workspace_root=str(tmp_path / f"workspace-{number}"),
        artifact_root=str(tmp_path / "artifacts" / f"run-{number}"),
        selected_file_ids=(f"file-{number}",),
    )


def _ingest_upload(run: AgentRunContext) -> str:
    [paper] = _call("ingest_pdf_resource", run)["ingested"]
    return paper["paper_id"]


def _ingest_from_arxiv(run: AgentRunContext) -> str:
    return _call("ingest_arxiv_paper", run, arxiv_id_or_url="1706.03762")["paper_id"]


@pytest.mark.parametrize("at_once", [1, 2])
def test_two_files_with_one_name_are_two_papers(tmp_path: Path, at_once: int) -> None:
    findings = ["The alloy melts.", "The alloy holds."]
    runs = [_run_with_report(tmp_path, number, text) for number, text in enumerate(findings)]

    def quote(run: AgentRunContext, paper_id: str) -> dict[str, Any]:
        [page] = _call("read_paper_pages", run, paper_id=paper_id, pages="1")["pages"]
        [match] = _call("search_paper", run, paper_id=paper_id, query="alloy")["matches"]
        rendered = _call("render_paper_page", run, paper_id=paper_id, page=1)
        assert page["source_pdf_sha256"] == rendered["source_pdf_sha256"]
        return {"read": page["text"], "found": match["text"], "citation": match["citation"]}

    # Every run ingests its file before one of them reads.
    with ThreadPoolExecutor(at_once) as pool:
        paper_ids = list(pool.map(_ingest_upload, runs * 3))[-2:]
        quotes = list(pool.map(quote, runs, paper_ids))

    assert quotes == [
        {"read": finding, "found": finding, "citation": f"{paper_id}:p1"}
        for finding, paper_id in zip(findings, paper_ids, strict=True)
    ]
    assert all(re.fullmatch("report_[0-9a-f]{8}", paper_id) for paper_id in paper_ids)
    papers = _call("paper_manifest", runs[0])["papers"]
    assert [paper["title"] for paper in papers] == ["report.pdf"] * 2


def test_an_older_paper_is_found_by_its_id_but_not_by_a_file_name(tmp_path: Path) -> None:
    older = _run_with_report(tmp_path, 0, "The alloy melts.")
    newer = _run_with_report(tmp_path, 1, "The alloy holds.")
    # An id was once only the name of the file.
    _paper_folder(tmp_path, _ingest_upload(older)).rename(_paper_folder(tmp_path, "report"))
    _ingest_upload(newer)

    [page] = _call("read_paper_pages", newer, paper_id="report", pages="1")["pages"]
    failure = _call("read_paper_pages", newer, paper_id="report.pdf", pages="1")

    assert (page["text"], page["citation"]) == ("The alloy melts.", "report:p1")
    assert failure["error"] == "paper_not_ingested"


def test_two_papers_whose_hashes_begin_alike_are_not_mistaken(tmp_path: Path) -> None:
    runs = [
        _run_with_report(tmp_path, number, finding)
        for number, finding in enumerate(["The alloy melts.", "The alloy holds."])
    ]
    first, second = map(_ingest_upload, runs)
    shutil.rmtree(_paper_folder(tmp_path, second))
    _paper_folder(tmp_path, first).rename(_paper_folder(tmp_path, second))

    assert _ingest_upload(runs[1]) == second
    [page] = _call("read_paper_pages", runs[1], paper_id=second, pages="1")["pages"]
    assert page["text"] == "The alloy holds."


def test_a_paper_that_is_there_already_stays_as_it_is(tmp_path: Path) -> None:
    run = _run_with_report(tmp_path, 0, "The alloy melts.")
    paper_id = _ingest_upload(run)
    folder = _paper_folder(tmp_path, paper_id).stat()

    assert _ingest_upload(run) == paper_id
    assert _paper_folder(tmp_path, paper_id).stat().st_ino == folder.st_ino


@pytest.mark.parametrize(("ingest", "downloads"), [(_ingest_upload, 0), (_ingest_from_arxiv, 1)])
def test_the_text_of_a_paper_is_extracted_again_for_another_extractor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ingest: Callable[[AgentRunContext], str],
    downloads: int,
) -> None:
    run = _run_with_report(tmp_path, 0, "The alloy melts.")
    report = (tmp_path / "uploads" / "file-0__report.pdf").read_bytes()
    asked = _answer_for_arxiv(monkeypatch, httpx.Response(200, content=report))
    with monkeypatch.context() as patch:
        patch.setattr(text_module, "PAPER_TEXT_PIPELINE_REVISION", "ultra-page-text-v0")
        paper_id = ingest(run)
    bind = partial(
        _call, "bind_paper_text_literal", run, paper_id=paper_id, page=1, exact_text="melts"
    )

    assert bind()["error"] == "paper_text_identity_unavailable"
    assert ingest(run) == paper_id
    assert bind()["exact_substring"] == "melts"
    assert len(asked) == downloads


@pytest.mark.parametrize(("ingest", "downloads"), [(_ingest_upload, 0), (_ingest_from_arxiv, 2)])
def test_a_paper_whose_pdf_is_damaged_in_the_cache_is_ingested_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ingest: Callable[[AgentRunContext], str],
    downloads: int,
) -> None:
    run = _run_with_report(tmp_path, 0, "The alloy melts.")
    report = (tmp_path / "uploads" / "file-0__report.pdf").read_bytes()
    asked = _answer_for_arxiv(monkeypatch, httpx.Response(200, content=report))
    cached_pdf = _paper_folder(tmp_path, ingest(run)) / "paper.pdf"
    cached_pdf.write_bytes(report[:100])

    ingest(run)

    assert cached_pdf.read_bytes() == report
    assert len(asked) == downloads


def test_the_name_of_a_pdf_needs_no_latin_letter(tmp_path: Path) -> None:
    _write_fixture_pdf(tmp_path / "workspace" / "論文.pdf")
    context = _context(tmp_path)

    paper = _call("ingest_pdf_resource", context, path_or_uri="論文.pdf")

    [listed] = _call("paper_manifest", context)["papers"]
    assert paper["paper_id"] == listed["paper_id"] == paper["sha256"][:8]
    assert listed["title"] == "論文.pdf"


def test_render_paper_page_writes_downloadable_artifact_candidate(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    rendered = render_paper_page_from_cache(
        context, paper_id=paper_id, page=2, cache_root=tmp_path / "papers"
    )

    assert rendered["ok"] is True
    assert rendered["page"] == 2
    assert rendered["relative_path"] == f"paper_pages/{paper_id}_page_002.png"
    output_path = Path(context.artifact_root) / rendered["relative_path"]
    assert output_path.is_file()
    assert output_path.read_bytes().startswith(b"\x89PNG")
    cached_pdf = _paper_folder(tmp_path, paper_id) / "paper.pdf"
    assert rendered["source_pdf_sha256"] == hashlib.sha256(cached_pdf.read_bytes()).hexdigest()
    assert rendered["render_zoom"] == 2.0
    assert rendered["render_width_px"] > 0
    assert rendered["render_height_px"] > 0
    assert rendered["rendered_png_sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest()


def test_render_paper_page_re_render_preserves_source_lineage_and_binds_pixels(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    first = render_paper_page_from_cache(
        context, paper_id=paper_id, page=1, cache_root=tmp_path / "papers"
    )
    second = render_paper_page_from_cache(
        context, paper_id=paper_id, page=2, cache_root=tmp_path / "papers"
    )
    repeated = render_paper_page_from_cache(
        context, paper_id=paper_id, page=1, cache_root=tmp_path / "papers"
    )

    source_pdf_sha256 = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    assert first["source_pdf_sha256"] == second["source_pdf_sha256"] == source_pdf_sha256
    assert (first["render_width_px"], first["render_height_px"]) == (800, 800)
    assert first["rendered_png_sha256"] != second["rendered_png_sha256"]
    assert repeated == first
    page = Path(context.artifact_root) / first["relative_path"]
    assert first["rendered_png_sha256"] == hashlib.sha256(page.read_bytes()).hexdigest()


@pytest.mark.parametrize("page", [0, 3])
def test_a_page_that_the_paper_does_not_have_is_not_rendered(tmp_path: Path, page: int) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    failure = _call("render_paper_page", context, paper_id=paper_id, page=page)

    assert failure["error"] == "page_out_of_range"
    assert failure["message"] == f"Page {page} out of range for {paper_id} with 2 pages."


def test_a_page_is_drawn_up_to_a_number_of_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)
    pixels = 800 * 800  # a page of 400 x 400 points at the zoom of 2

    monkeypatch.setattr(library, "MAX_PAGE_PIXELS", pixels)
    drawn = _call("render_paper_page", context, paper_id=paper_id, page=1)
    monkeypatch.setattr(library, "MAX_PAGE_PIXELS", pixels - 1)
    monkeypatch.delattr(fitz.Page, "get_pixmap")
    refused = _call("render_paper_page", context, paper_id=paper_id, page=2)

    assert drawn["render_width_px"] * drawn["render_height_px"] == pixels
    assert refused["error"] == "page_too_large"
    assert f"Page 2 of {paper_id} has 800 x 800 pixels." in refused["message"]


def test_a_rendered_page_takes_the_place_of_a_link(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)
    other = tmp_path / "other.png"
    other.write_bytes(b"not a file of this run")
    page = Path(context.artifact_root) / "paper_pages" / f"{paper_id}_page_001.png"
    page.parent.mkdir(parents=True)
    page.symlink_to(other)

    rendered = _call("render_paper_page", context, paper_id=paper_id, page=1)

    assert rendered["ok"] is True
    assert hashlib.sha256(page.read_bytes()).hexdigest() == rendered["rendered_png_sha256"]
    assert other.read_bytes() == b"not a file of this run"


def test_render_paper_page_rejects_mutated_cached_pdf(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)
    cached_pdf = _paper_folder(tmp_path, paper_id) / "paper.pdf"
    cached_pdf.write_bytes(cached_pdf.read_bytes() + b"\n% post-ingestion mutation\n")

    with pytest.raises(ValueError, match="no longer matches its ingested SHA-256"):
        render_paper_page_from_cache(
            context, paper_id=paper_id, page=1, cache_root=tmp_path / "papers"
        )


def test_a_page_is_not_rendered_when_the_manifest_counts_other_pages(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)
    manifest_path = _paper_folder(tmp_path, paper_id) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "page_count": 3}))

    failure = _call("render_paper_page", context, paper_id=paper_id, page=1)

    assert failure["error"] == "cached_pdf_page_count_mismatch"


def test_image_only_paper_is_renderable_but_not_represented_as_extracted_text(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "workspace" / "raster-table.pdf"
    _write_image_only_pdf(source_pdf)
    context = _context(tmp_path)

    ingested = ingest_pdf_file(context, source_pdf, cache_root=tmp_path / "papers")
    paper_id = ingested["paper_id"]
    paper_dir = _paper_folder(tmp_path, paper_id)
    manifest = json.loads((paper_dir / "manifest.json").read_text())
    pages = [json.loads(line) for line in (paper_dir / "pages.jsonl").read_text().splitlines()]

    assert ingested["extraction_status"] == "no_text"
    assert ingested["chunk_count"] == 0
    assert manifest["pages_with_text"] == 0
    assert len(pages) == 1
    assert pages[0]["schema"] == PAPER_PAGE_TEXT_SCHEMA
    assert pages[0]["page"] == 1
    assert pages[0]["text"] == ""
    assert pages[0]["char_count"] == 0
    assert pages[0]["page_text_sha256"] == hashlib.sha256(b"").hexdigest()
    assert (paper_dir / "chunks.jsonl").read_text() == ""

    search = _call("search_paper", context, paper_id=paper_id, query="Solidus")
    assert search["error"] == "paper_has_no_text"

    rendered = render_paper_page_from_cache(
        context, paper_id=paper_id, page=1, cache_root=tmp_path / "papers"
    )
    page = Path(context.artifact_root) / rendered["relative_path"]
    assert rendered["source_pdf_sha256"] == manifest["sha256"]
    assert rendered["rendered_png_sha256"] == hashlib.sha256(page.read_bytes()).hexdigest()


def test_table_1_exact_numeric_literal_binds_to_replayed_page_text_span(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "workspace" / "synthetic-calphad-tables.pdf"
    _write_born_digital_table_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    binding = bind_paper_text_literal_from_cache(
        context,
        paper_id=paper_id,
        page=1,
        exact_text="9.1",
        numeric_binding=True,
        row_id="tomaszewska",
        column_id="al-at-pct",
        cache_root=tmp_path / "papers",
    )

    assert binding["ok"] is True
    assert binding["schema"] == PAPER_TEXT_LITERAL_BINDING_SCHEMA
    assert binding["exact_substring"] == "9.1"
    assert binding["numeric_value_decimal"] == "9.1"
    assert binding["end_char"] - binding["start_char"] == len("9.1")
    page = read_paper_pages_from_cache(
        context, paper_id=paper_id, pages="1", cache_root=tmp_path / "papers"
    )["pages"][0]
    assert page["text"][binding["start_char"] : binding["end_char"]] == "9.1"
    assert binding["page_text_sha256"] == page["page_text_sha256"]
    cross_check = binding["born_digital_cross_check"]
    assert cross_check["extractor_id"] == page["extractor_id"]
    assert cross_check["extractor_revision"] == page["extractor_revision"]
    assert cross_check["page_text_sha256"] == page["page_text_sha256"]
    assert cross_check["cells"] == [
        {
            "row_id": "tomaszewska",
            "column_id": "al-at-pct",
            "text": "9.1",
            "text_sha256": hashlib.sha256(b"9.1").hexdigest(),
            "start_char": binding["start_char"],
            "end_char": binding["end_char"],
        }
    ]


def test_repeated_table_literal_requires_exact_disambiguation_anchors(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "synthetic-calphad-tables.pdf"
    _write_born_digital_table_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    with pytest.raises(PaperError) as ambiguous:
        bind_paper_text_literal_from_cache(
            context,
            paper_id=paper_id,
            page=1,
            exact_text="9.0",
            numeric_binding=True,
            cache_root=tmp_path / "papers",
        )
    assert ambiguous.value.code == "paper_text_literal_ambiguous"

    anchored = bind_paper_text_literal_from_cache(
        context,
        paper_id=paper_id,
        page=1,
        exact_text="9.0",
        numeric_binding=True,
        exact_prefix="Migas               ",
        exact_suffix="      82.0",
        cache_root=tmp_path / "papers",
    )
    assert anchored["exact_substring"] == "9.0"
    assert anchored["numeric_value_decimal"] == "9.0"
    assert anchored["match_count"] == 1

    with pytest.raises(PaperError) as missing:
        bind_paper_text_literal_from_cache(
            context,
            paper_id=paper_id,
            page=1,
            exact_text="99.9",
            numeric_binding=True,
            cache_root=tmp_path / "papers",
        )
    assert missing.value.code == "paper_text_literal_missing"
    assert missing.value.message.startswith("$.exact_text: the exact case- and whitespace-")


def test_exact_literal_replay_and_response_stay_bounded(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "synthetic-calphad-tables.pdf"
    _write_born_digital_table_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    started = time.perf_counter()
    results = [
        bind_paper_text_literal_from_cache(
            context,
            paper_id=paper_id,
            page=1,
            exact_text="9.1",
            numeric_binding=True,
            cache_root=tmp_path / "papers",
        )
        for _ in range(25)
    ]
    elapsed = time.perf_counter() - started

    assert all(result["exact_substring"] == "9.1" for result in results)
    assert len(json.dumps(results[0])) < 8_000
    # Regression tripwire only; this is not a production latency SLO.
    assert elapsed < 5.0


def test_literal_binding_reextracts_pdf_and_rejects_forged_page_cache(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "synthetic-calphad-tables.pdf"
    _write_born_digital_table_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)
    pages_path = _paper_folder(tmp_path, paper_id) / "pages.jsonl"
    pages = [json.loads(line) for line in pages_path.read_text().splitlines()]
    pages[0]["text"] = pages[0]["text"].replace("9.1", "9.9")
    pages[0]["page_text_sha256"] = hashlib.sha256(pages[0]["text"].encode()).hexdigest()
    pages[0]["char_count"] = len(pages[0]["text"])
    pages_path.write_text("".join(json.dumps(page, sort_keys=True) + "\n" for page in pages))

    with pytest.raises(PaperError) as caught:
        bind_paper_text_literal_from_cache(
            context,
            paper_id=paper_id,
            page=1,
            exact_text="9.9",
            numeric_binding=True,
            cache_root=tmp_path / "papers",
        )
    assert caught.value.code == "cached_page_text_replay_mismatch"


@pytest.mark.parametrize(
    ("exact_text", "exact_prefix", "exact_suffix", "expected_code"),
    [
        ("Inequality <126", "", "", "nonliteral_numeric_text"),
        ("Uncertainty 127 ± 2", "", "", "nonliteral_numeric_text"),
        ("Range 128-130", "", "", "ambiguous_numeric_text"),
        ("Approx approximately 131", "", "", "nonliteral_numeric_text"),
        ("132", "Bypass about ", "", "nonliteral_numeric_context"),
        ("133", "Partial ", " ± 3", "nonliteral_numeric_context"),
    ],
)
def test_numeric_binding_refuses_ranges_inequalities_uncertainty_and_approximation(
    tmp_path: Path,
    exact_text: str,
    exact_prefix: str,
    exact_suffix: str,
    expected_code: str,
) -> None:
    source_pdf = tmp_path / "workspace" / "numeric-ambiguity.pdf"
    _write_numeric_ambiguity_pdf(source_pdf)
    context = _context(tmp_path)
    paper_id = _ingest(context, source_pdf)

    with pytest.raises(PaperError) as caught:
        bind_paper_text_literal_from_cache(
            context,
            paper_id=paper_id,
            page=1,
            exact_text=exact_text,
            exact_prefix=exact_prefix,
            exact_suffix=exact_suffix,
            numeric_binding=True,
            cache_root=tmp_path / "papers",
        )

    assert caught.value.code == expected_code


def test_the_answers_name_files_as_the_run_knows_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = tmp_path / "uploads" / "file-1__attention.pdf"
    _write_fixture_pdf(upload)
    _answer_for_arxiv(monkeypatch, httpx.Response(200, content=upload.read_bytes()))
    context = replace(_context(tmp_path), selected_file_ids=("file-1",))

    uploaded = _call("ingest_pdf_resource", context)
    [staged] = uploaded["staged"]["staged_files"]
    paper_id = uploaded["ingested"][0]["paper_id"]
    rendered = _call("render_paper_page", context, paper_id=paper_id, page=1)
    others = [
        _call("ingest_pdf_resource", context, path_or_uri=staged["staged_path"]),
        _call("ingest_arxiv_paper", context, arxiv_id_or_url="1706.03762"),
        _call("ingest_arxiv_paper", context, arxiv_id_or_url="1706.03762"),
        _call("paper_manifest", context),
    ]

    assert staged["staged_path"] == "/workspace/staged_uploads/file-1/attention.pdf"
    assert rendered["sandbox_path"] == f"/outputs/paper_pages/{paper_id}_page_001.png"
    assert all(answer["ok"] for answer in others)
    assert tmp_path.name not in json.dumps([uploaded, rendered, others])


def test_ingest_pdf_resource_can_index_selected_uploaded_pdf(tmp_path: Path) -> None:
    _write_fixture_pdf(tmp_path / "uploads" / "file-paper__file_abcd1234__attention.pdf")
    context = replace(_context(tmp_path), selected_file_ids=("file-paper",))

    result = _call("ingest_pdf_resource", context)

    assert result["ok"] is True
    [paper] = result["ingested"]
    assert paper["paper_id"] == f"attention_{paper['sha256'][:8]}"
    [listed] = _call("paper_manifest", context)["papers"]
    assert listed["paper_id"] == paper["paper_id"]
    assert listed["page_count"] == 2
    assert listed["title"] == "file_abcd1234__attention.pdf"


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/attention v1.pdf",
        "attention v1.pdf",
        "file:///workspace/attention v1.pdf",
        "file:///workspace/attention%20v1.pdf",
    ],
)
def test_ingest_pdf_resource_can_index_a_pdf_of_the_run(tmp_path: Path, path: str) -> None:
    _write_fixture_pdf(tmp_path / "workspace" / "attention v1.pdf")

    result = _call("ingest_pdf_resource", _context(tmp_path), path_or_uri=path)

    assert result["paper_id"] == f"attention_v1_{result['sha256'][:8]}"
    assert result["page_count"] == 2


def _protected_pdf() -> bytes:
    document = fitz.open()
    document.new_page()
    return document.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")


def _pdf_with_three_pages() -> bytes:
    document = fitz.open()
    for _ in range(3):
        document.new_page().insert_text((48, 72), "Methods")
    return document.tobytes()


@pytest.mark.parametrize(
    ("path", "code", "message"),
    [
        ("https://example.org/a.pdf", "unsupported_url", "Only arXiv links"),
        ("http://example.org/a.pdf", "unsupported_url", "Only arXiv links"),
        ("/workspace/gone.pdf", "file_not_found", "/workspace/gone.pdf"),
        ("/workspace/../other.pdf", "file_not_found", "/workspace/../other.pdf"),
        ("/workspace/linked.pdf", "file_not_found", "/workspace/linked.pdf"),
        ("/workspace/notes.txt", "not_a_pdf", "Expected a PDF file, got 'notes.txt'."),
        ("/workspace/damaged.pdf", "unreadable_pdf", "The file is damaged or not a PDF."),
        ("/workspace/empty.pdf", "unreadable_pdf", "The file is damaged or not a PDF."),
        ("/workspace/protected.pdf", "unreadable_pdf", "The PDF is protected with a password."),
        ("/workspace/circular.pdf", "unreadable_pdf", "The file is damaged or not a PDF."),
        ("/workspace/miscounted.pdf", "unreadable_pdf", "The file is damaged or not a PDF."),
    ],
)
def test_the_model_reads_why_a_file_is_not_ingested(
    tmp_path: Path, path: str, code: str, message: str
) -> None:
    workspace = tmp_path / "workspace"
    _write_fixture_pdf(tmp_path / "other.pdf")
    workspace.mkdir()
    (workspace / "linked.pdf").symlink_to(tmp_path / "other.pdf")
    (workspace / "notes.txt").write_text("notes")
    (workspace / "damaged.pdf").write_bytes(b"not a PDF")
    (workspace / "empty.pdf").write_bytes(b"")
    (workspace / "protected.pdf").write_bytes(_protected_pdf())
    # These two open. The damage shows at one of the pages.
    pdf = _pdf_with_three_pages()
    (workspace / "circular.pdf").write_bytes(re.sub(rb"/Kids\[.*?\]", b"/Kids[2 0 R]", pdf))
    (workspace / "miscounted.pdf").write_bytes(pdf.replace(b"/Count 3", b"/Count 9"))

    failure = _call("ingest_pdf_resource", _context(tmp_path), path_or_uri=path)

    assert (failure["ok"], failure["error"]) == (False, code)
    assert message in failure["message"]
    assert str(tmp_path) not in failure["message"]
    assert not (tmp_path / "papers").exists()


def test_a_pdf_that_cannot_be_read_does_not_keep_the_others_from_the_model(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    _write_fixture_pdf(uploads / "file-1__attention.pdf")
    (uploads / "file-2__damaged.pdf").write_bytes(b"not a PDF")
    (uploads / "file-3__protected.pdf").write_bytes(_protected_pdf())
    selected = ("file-1", "file-2", "file-3")
    context = replace(_context(tmp_path), selected_file_ids=selected)

    some = _call("ingest_pdf_resource", context)
    none = _call("ingest_pdf_resource", context, file_ids=["file-2", "file-3"])

    assert (some["ok"], some["error"]) == (True, "")
    assert (none["ok"], none["error"]) == (False, "no_pdf_ingested")
    [paper] = some["ingested"]
    assert paper["paper_id"].startswith("attention_")
    assert none["ingested"] == []
    assert (
        some["failed"]
        == none["failed"]
        == [
            {
                "path": f"/workspace/staged_uploads/{file}",
                "ok": False,
                "error": "unreadable_pdf",
                "message": message,
                "retryable": False,
            }
            for file, message in (
                ("file-2/damaged.pdf", "The file is damaged or not a PDF."),
                ("file-3/protected.pdf", "The PDF is protected with a password."),
            )
        ]
    )


def test_only_the_file_that_was_found_is_ingested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fixture_pdf(tmp_path / "workspace" / "attention.pdf")
    find = RunPaths.find

    def find_before_it_is_replaced(self: RunPaths, path: str) -> Path:
        file = find(self, path)
        file.rename(tmp_path / "other.pdf")
        file.symlink_to(tmp_path / "other.pdf")
        return file

    monkeypatch.setattr(RunPaths, "find", find_before_it_is_replaced)

    failure = _call("ingest_pdf_resource", _context(tmp_path), path_or_uri="attention.pdf")

    assert failure["error"] == "file_not_found"


def test_the_model_reads_why_no_upload_is_ingested(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "file_table__table.csv").write_text("a,b")
    context = _context(tmp_path)

    def failure(**arguments: Any) -> dict[str, Any]:
        selected = replace(context, selected_file_ids=("file_table", "file_gone"))
        return _call("ingest_pdf_resource", selected, **arguments)

    assert failure() == {
        "ok": False,
        "error": "no_selected_pdf_uploads",
        "message": "not a PDF: file_table; no longer in the upload store: file_gone",
        "retryable": False,
    }
    other = "not selected for this run: file_other"
    assert failure(path_or_uri="file_other")["message"] == other
    assert failure(file_ids=["file_other"])["message"] == other
    assert _call("ingest_pdf_resource", context)["message"] == "No upload is selected."


def test_paper_cache_can_be_reused_across_followup_run_contexts(tmp_path: Path) -> None:
    source_pdf = tmp_path / "workspace" / "attention.pdf"
    _write_fixture_pdf(source_pdf)
    cache_root = tmp_path / "paper-cache"
    first_context = _context(tmp_path)
    second_context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id=first_context.org_id,
        user_id=first_context.user_id,
        project_id="local-project",
        thread_id=first_context.thread_id,
        run_id="run-2",
        workspace_root=str(tmp_path / "workspace-2"),
        artifact_root=str(tmp_path / "artifacts" / "run-2"),
    )

    paper_id = ingest_pdf_file(first_context, source_pdf, cache_root=cache_root)["paper_id"]
    search = search_paper_cache(
        second_context,
        paper_id=paper_id,
        query="softmax scaling",
        cache_root=cache_root,
    )

    assert search["ok"] is True
    assert search["matches"][0]["citation"] == f"{paper_id}:p1"


def test_build_paper_tools_registers_narrow_research_tools() -> None:
    tools = {tool.name: tool for tool in build_paper_tools(cache_root="papers")}

    assert {
        "ingest_arxiv_paper",
        "ingest_pdf_resource",
        "paper_manifest",
        "search_paper",
        "read_paper_pages",
        "read_paper_section",
        "bind_paper_text_literal",
        "render_paper_page",
    }.issubset(tools)

    binding_tool = tools["bind_paper_text_literal"]
    assert set(binding_tool.args) == {
        "paper_id",
        "page",
        "exact_text",
        "numeric_binding",
        "exact_prefix",
        "exact_suffix",
        "row_id",
        "column_id",
    }
    assert not set(binding_tool.args).intersection({"path", "pdf_path", "cache_root", "code"})


def test_literature_reviewer_subagent_has_narrow_paper_tools(monkeypatch) -> None:
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-paper",
        goal="Review the uploaded paper and explain its methods.",
        knowledge_context={
            "ingested_papers": [
                {"paper_id": "attention", "page_count": 2, "extraction_status": "ok"}
            ]
        },
    )

    build_research_agent(settings, model=object(), backend=object(), context=context)

    literature = next(
        subagent for subagent in captured["subagents"] if subagent["name"] == "literature-reviewer"
    )
    tool_names = {tool.name for tool in literature["tools"]}
    assert "search_paper" in tool_names
    assert "bind_paper_text_literal" in tool_names
    assert "rarespot_ecology_inference" not in tool_names
    assert "page-grounded" in literature["system_prompt"].lower()
    assert literature["response_format"]["required"] == [
        "summary",
        "key_findings",
        "artifacts",
        "failures",
        "confidence",
        "confidence_basis",
    ]
    assert "render_paper_page" in captured["system_prompt"]
