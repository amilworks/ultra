from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import fitz
import httpx
import pytest
from fake_agent import FakeAgent, agent_arguments, text_delta
from ultra_deepagents import context_tools
from ultra_deepagents.agent.run_context import build_run_context_brief
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run.papers import arxiv_references, load_arxiv_papers, load_uploads
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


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


def test_extract_arxiv_references_deduplicates_goal_and_messages() -> None:
    references = arxiv_references(
        goal="Read https://arxiv.org/pdf/1706.03762.pdf",
        messages=[
            {"role": "user", "content": "Follow up on arXiv:1706.03762 and 2509.26626v1."},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "https://arxiv.org/abs/1706.03762"}],
            },
        ],
    )

    assert references == ["1706.03762", "2509.26626v1"]


@pytest.mark.parametrize(
    ("text", "arxiv_ids"),
    [
        ("Read arXiv:1706.03762.", ["1706.03762"]),
        ("Read arxiv 1706.03762v5 and explain it.", ["1706.03762v5"]),
        ("The arXiv ID: 1706.03762", ["1706.03762"]),
        ("See https://arxiv.org/abs/1706.03762.", ["1706.03762"]),
        ("arxiv.org/pdf/1706.03762v2.pdf", ["1706.03762v2"]),
        ("https://arxiv.org/html/2401.00001v1", ["2401.00001v1"]),
        ("doi:10.48550/arXiv.1706.03762", ["1706.03762"]),
        ("https://arxiv.org/abs/hep-th/9901001", ["hep-th/9901001"]),
        ("arXiv:math.GT/0309136", ["math.GT/0309136"]),
        ("Compare 2509.26626v1 with our data.", ["2509.26626v1"]),
        (
            "Compare the arXiv papers 1706.03762, 1810.04805, and 2005.14165v4.",
            ["1706.03762", "1810.04805", "2005.14165v4"],
        ),
        ("arXiv:1706.03762v1 or arXiv:1706.03762v5", ["1706.03762v1"]),
        ("The line sits at 1203.4567 nm.", []),
        ("mass (u)\n1203.4567\n1534.8812\n1890.0021\n", []),
        ("I read it on arXiv. 1203.4567 nm is the wavelength.", []),
        ("arXiv 1203.456789", []),
        ("file /data/2509.26626v1/frames", []),
    ],
)
def test_arxiv_papers_are_told_from_measurements(text: str, arxiv_ids: list[str]) -> None:
    assert arxiv_references(goal=text, messages=[]) == arxiv_ids


def test_preload_loads_a_few_papers_and_names_the_others(monkeypatch, tmp_path: Path) -> None:
    loaded = []

    def fake_ingest(_context, arxiv_id, *, cache_root):
        loaded.append(arxiv_id)
        return {
            "paper_id": f"arxiv_{arxiv_id}",
            "page_count": 9,
            "chunk_count": 20,
            "extraction_status": "ok",
        }

    monkeypatch.setattr("ultra_deepagents.run.papers.ingest_arxiv_pdf", fake_ingest)
    goal = "Compare arXiv:2401.00001 and arXiv:2401.00002."

    context = load_arxiv_papers(
        _context(tmp_path),
        goal=goal,
        messages=[
            {"role": "user", "content": "Read arXiv:2301.00001."},
            {"role": "assistant", "content": "It builds on arXiv:2201.00001."},
            {"role": "user", "content": "And arXiv:2301.00002?"},
            {"role": "user", "content": goal},
        ],
        cache_root=tmp_path / "papers",
    )

    assert loaded == ["2401.00001", "2401.00002", "2301.00002"]
    assert (
        "2 more arXiv papers were named but not loaded: 2301.00001, 2201.00001 | "
        "load the ones the answer needs with ingest_arxiv_paper"
    ) in build_run_context_brief(context, RunSurface.of(()))


def test_preload_arxiv_papers_ingests_links_and_surfaces_runtime_context(
    monkeypatch, tmp_path: Path
) -> None:
    calls = []

    def fake_ingest(context, arxiv_id_or_url, *, cache_root):
        calls.append((context.run_id, arxiv_id_or_url, Path(cache_root)))
        return {
            "ok": True,
            "paper_id": "arxiv_1706.03762",
            "page_count": 15,
            "chunk_count": 40,
            "extraction_status": "ok",
        }

    monkeypatch.setattr("ultra_deepagents.run.papers.ingest_arxiv_pdf", fake_ingest)
    context = _context(tmp_path)

    updated = load_arxiv_papers(
        context,
        goal="Read https://arxiv.org/pdf/1706.03762.pdf",
        messages=[],
        cache_root=tmp_path / "papers",
    )

    assert calls == [("run-1", "1706.03762", tmp_path / "papers")]
    assert updated is not context
    assert updated.knowledge_context["ingested_papers"] == [
        {
            "paper_id": "arxiv_1706.03762",
            "source": "arXiv:1706.03762",
            "page_count": 15,
            "chunk_count": 40,
            "extraction_status": "ok",
        }
    ]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            RuntimeError("404 Not Found for arxiv.org\nSee the manual."),
            "404 Not Found for arxiv.org",
        ),
        (PermissionError(13, "Permission denied", "/host/memory/papers"), "Permission denied"),
        (httpx.ReadTimeout(""), "ReadTimeout"),
    ],
)
def test_an_arxiv_paper_that_cannot_be_loaded_is_logged_and_told_to_the_model(
    monkeypatch, caplog, tmp_path: Path, error: Exception, reason: str
) -> None:
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr("ultra_deepagents.run.papers.ingest_arxiv_pdf", fail)

    context = load_arxiv_papers(
        _context(tmp_path),
        goal="And what does its second table say?",
        messages=[{"role": "user", "content": "Read arXiv:2401.00001."}],
        cache_root=tmp_path / "papers",
    )

    assert (
        f"- arXiv papers that could not be loaded: arXiv:2401.00001 ({reason}) | "
        "try again with ingest_arxiv_paper, and tell the user if that fails too"
    ) in build_run_context_brief(context, RunSurface.of(()))
    settings = RuntimeSettings(openai_base_url="http://example.test/v1", openai_model="test-model")
    tools = {tool.name for tool in agent_arguments(settings, context)["tools"]}
    assert "ingest_arxiv_paper" in tools
    [warning] = caplog.records
    assert (warning.run_id, warning.source) == ("run-1", "arXiv:2401.00001")
    assert warning.exc_info[1] is error


@pytest.mark.parametrize(
    ("selection_context", "loaded"),
    [({}, ["2401.00001"]), ({"note_access": {"mode": "search"}}, [])],
)
def test_papers_are_loaded_only_for_runs_that_can_read_them(
    monkeypatch, tmp_path: Path, selection_context, loaded
) -> None:
    asked = []

    def fake_ingest(_context, arxiv_id, **_kwargs):
        asked.append(arxiv_id)
        raise FileNotFoundError

    monkeypatch.setattr("ultra_deepagents.run.papers.ingest_arxiv_pdf", fake_ingest)
    goal = "Do I have anything on arXiv:2401.00001?"
    job = RunJobEnvelope(
        run_id="run-1",
        thread_id="thread-1",
        user_id="user-1",
        goal=goal,
        messages=[{"role": "user", "content": goal}],
        selection_context=selection_context,
    )
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="test-model",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        memory_root=str(tmp_path / "memory"),
        title_generation_enabled=False,
    )

    async def publish(_event) -> None:
        return None

    asyncio.run(
        run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent([text_delta("Two notes.")]),
        )
    )

    assert asked == loaded


def _with_uploads(context: AgentRunContext, names: dict[str, str]) -> AgentRunContext:
    descriptors = [
        {
            "type": "selected_resource",
            "binding_schema": "ultra.selected_resource.v1",
            "authority": "control_resource_catalog",
            "resource_id": file_id,
            "file_id": file_id,
            "original_name": name,
        }
        for file_id, name in names.items()
    ]
    return replace(context, selected_file_ids=tuple(names), resource_descriptors=tuple(descriptors))


def test_uploads_that_cannot_be_read_are_logged_and_told_to_the_model(
    caplog, tmp_path: Path
) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "file-1__report.pdf").write_bytes(b"%PDF-1.7 cut off")
    (uploads / "file-2__cells.tif").write_bytes(b"II")

    context = load_uploads(
        _with_uploads(
            _context(tmp_path),
            {"file-3": "masks.tif", "file-1": "report.pdf", "file-2": "cells.tif"},
        ),
        upload_roots=(uploads,),
        cache_root=tmp_path / "papers",
    )

    assert (
        "- uploaded files that could not be read: masks.tif (missing), "
        "report.pdf (The file is damaged or not a PDF.) | tell the user"
    ) in build_run_context_brief(context, RunSurface.of(()))
    missing, unreadable = caplog.records
    assert (missing.run_id, missing.source) == ("run-1", "upload:file-3")
    assert (unreadable.run_id, unreadable.source) == ("run-1", "upload:file-1")


def test_an_upload_that_cannot_be_copied_is_told_to_the_model_and_the_others_stay(
    monkeypatch, caplog, tmp_path: Path
) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "file-1__counts.csv").write_text("cell,count")
    (uploads / "file-2__scan.tif").write_bytes(b"II")
    (uploads / "file-3__notes.md").write_text("Day 1")
    copy = context_tools.shutil.copy2

    def copy_on_a_full_disk(source: Path, target: Path) -> Path:
        if source.suffix == ".tif":
            raise OSError(28, "No space left on device", str(target))
        return copy(source, target)

    monkeypatch.setattr(context_tools.shutil, "copy2", copy_on_a_full_disk)

    context = load_uploads(
        _with_uploads(
            _context(tmp_path),
            {"file-1": "counts.csv", "file-2": "scan.tif", "file-3": "notes.md"},
        ),
        upload_roots=(uploads,),
        cache_root=tmp_path / "papers",
    )

    assert (
        "- uploaded files that could not be read: scan.tif (No space left on device) | "
    ) in build_run_context_brief(context, RunSurface.of(()))
    staged = Path(context.workspace_root) / "staged_uploads"
    assert (staged / "file-1" / "counts.csv").read_text() == "cell,count"
    assert (staged / "file-3" / "notes.md").read_text() == "Day 1"
    [warning] = caplog.records
    assert (warning.run_id, warning.source) == ("run-1", "upload:file-2")


def test_two_uploads_with_one_name_are_two_papers_of_the_run(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    for file_id, page_count in (("file-1", 1), ("file-2", 2)):
        with fitz.open() as report:
            for _ in range(page_count):
                report.new_page()
            report.save(uploads / f"{file_id}__report.pdf")

    context = load_uploads(
        _with_uploads(_context(tmp_path), {"file-1": "report.pdf", "file-2": "report.pdf"}),
        upload_roots=(uploads,),
        cache_root=tmp_path / "papers",
    )

    first, second = context.knowledge_context["ingested_papers"]
    assert (first["source"], first["page_count"]) == ("upload:file-1", 1)
    assert (second["source"], second["page_count"]) == ("upload:file-2", 2)


def test_preload_uploaded_pdf_papers_ingests_file_ids_and_surfaces_runtime_context(
    monkeypatch, tmp_path: Path
) -> None:
    staged_pdf = (
        tmp_path
        / "workspace"
        / "staged_uploads"
        / "file-1"
        / "file_abcd1234__attention_is_all_you_need.pdf"
    )
    staged_pdf.parent.mkdir(parents=True, exist_ok=True)
    staged_pdf.write_bytes(b"%PDF fixture")
    calls = []

    def fake_stage(context, *, upload_roots, file_ids=None):
        calls.append(("stage", context.selected_file_ids, tuple(upload_roots), file_ids))
        return {
            "ok": True,
            "staged_files": [
                {
                    "file_id": "file-1",
                    "staged_path": str(staged_pdf),
                }
            ],
            "missing_file_ids": [],
        }

    def fake_ingest(context, source_pdf, *, cache_root, source_url):
        calls.append(("ingest", context.run_id, source_pdf, cache_root, source_url))
        return {
            "ok": True,
            "paper_id": "attention_is_all_you_need_1a2b3c4d",
            "page_count": 15,
            "chunk_count": 40,
            "extraction_status": "ok",
        }

    monkeypatch.setattr("ultra_deepagents.run.papers.stage_uploaded_files", fake_stage)
    monkeypatch.setattr("ultra_deepagents.run.papers.ingest_pdf_file", fake_ingest)
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="local-org",
        user_id="user-1",
        project_id="local-project",
        thread_id="thread-1",
        run_id="run-1",
        workspace_root=str(tmp_path / "workspace"),
        artifact_root=str(tmp_path / "artifacts" / "run-1"),
        selected_file_ids=("file-1",),
    )

    updated = load_uploads(
        context,
        upload_roots=(tmp_path / "uploads",),
        cache_root=tmp_path / "papers",
    )

    assert calls == [
        ("stage", ("file-1",), (tmp_path / "uploads",), ["file-1"]),
        ("ingest", "run-1", staged_pdf, tmp_path / "papers", "upload:file-1"),
    ]
    assert updated is not context
    assert updated.knowledge_context["ingested_papers"] == [
        {
            "paper_id": "attention_is_all_you_need_1a2b3c4d",
            "source": "upload:file-1",
            "page_count": 15,
            "chunk_count": 40,
            "extraction_status": "ok",
        }
    ]
