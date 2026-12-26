"""A paper leaves the library when its upload is deleted for good, and only then."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import fitz
import nats
import pytest
from tool_harness import call_tool
from ultra_deepagents import nats_worker
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import stage_catalog_resources, stage_uploaded_files
from ultra_deepagents.papers import cleanup
from ultra_deepagents.papers.tools import build_paper_tools
from ultra_deepagents.run.papers import load_uploads
from ultra_deepagents.run_folders import RunFolder
from ultra_deepagents.settings import RuntimeSettings
from worker_stand_ins import NATS, until


class Storage:
    """The uploads of one user, and the papers that the runs of this user have indexed."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.library = folder / "memory" / "papers"
        self.uploads = folder / "uploads"
        self.uploads.mkdir()
        # The worker knows another folder, which is not mounted.
        self.upload_roots = (str(folder / "sessions"), str(self.uploads))

    def upload(self, upload_id: str, pdf: bytes = b"") -> AgentRunContext:
        """Upload a report.pdf, and return a run that it is attached to."""
        (self.uploads / f"{upload_id}__report.pdf").write_bytes(pdf or _pdf(upload_id))
        return AgentRunContext(
            "agent",
            "org",
            "user",
            "project",
            "thread",
            f"run-{upload_id}",
            workspace_root=str(self.folder / "workspaces" / upload_id),
            artifact_root=str(self.folder / "artifacts" / upload_id),
            selected_file_ids=(upload_id,),
        )

    def index(self, run: AgentRunContext, **arguments: Any) -> Path:
        """Let the agent index the PDF of a run. Returns the folder of the paper."""
        tools = build_paper_tools(self.upload_roots, cache_root=self.library)
        answer = json.loads(call_tool(tools, "ingest_pdf_resource", run, **arguments))
        [paper] = answer.get("ingested", [answer])
        return self.library / "org" / "user" / paper["paper_id"]

    def delete(self, upload_id: str, kind: str = "permanent") -> None:
        """Delete an upload as the control plane does it."""
        tombstone = self.uploads / ".tombstones" / kind / upload_id
        tombstone.parent.mkdir(parents=True, exist_ok=True)
        tombstone.write_text("deleted\n")
        (self.uploads / f"{upload_id}__report.pdf").unlink()

    def sweep(self) -> int:
        return cleanup.remove_papers_of_deleted_uploads(self.library, self.upload_roots)

    def sources(self) -> list[str]:
        """Where each paper in the library is from."""
        manifests = self.library.glob("org/user/*/manifest.json")
        return sorted(json.loads(manifest.read_text())["source_url"] for manifest in manifests)


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path)


def _pdf(text: str) -> bytes:
    with fitz.open() as report:
        report.new_page().insert_text((48, 72), text)
        return report.tobytes()


def test_a_paper_goes_with_its_upload(storage: Storage) -> None:
    storage.index(storage.upload("file_1"))
    storage.index(storage.upload("file_2"))
    storage.delete("file_1")

    assert storage.sweep() == 1

    assert storage.sources() == ["upload:file_2"]
    assert len([*storage.library.rglob("*.pdf")]) == 1
    assert storage.sweep() == 0


@pytest.mark.parametrize(
    "happens",
    [
        pytest.param(lambda storage: None, id="nothing"),
        pytest.param(lambda storage: storage.delete("file_1", "deleted"), id="into the trash"),
        pytest.param(
            lambda storage: (storage.uploads / "file_1__report.pdf").unlink(), id="empty folder"
        ),
        pytest.param(lambda storage: shutil.rmtree(storage.uploads), id="missing folder"),
    ],
)
def test_a_paper_stays_while_its_upload_is_not_deleted_for_good(
    storage: Storage, caplog: pytest.LogCaptureFixture, happens: Callable[[Storage], None]
) -> None:
    storage.index(storage.upload("file_1"))

    happens(storage)

    assert storage.sweep() == 0
    assert storage.sources() == ["upload:file_1"]
    assert not caplog.records


@pytest.mark.parametrize("source", ["https://arxiv.org/pdf/1706.03762.pdf", ""])
def test_a_paper_from_no_upload_stays(storage: Storage, source: str) -> None:
    manifest = storage.index(storage.upload("file_1")) / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "source_url": source}))
    storage.delete("file_1")

    assert storage.sweep() == 0
    assert storage.sources() == [source]


def test_papers_that_cannot_be_checked_stay_and_are_logged_once(
    storage: Storage, caplog: pytest.LogCaptureFixture
) -> None:
    manifests = [b"", b"\xff", b"[]", b"{}", b'{"source_url": null}', b'{"source_url": "upload:x"}']
    for number, manifest in enumerate(manifests):
        paper = storage.library / "org" / "user" / f"paper-{number}"
        paper.mkdir(parents=True)
        (paper / "manifest.json").write_bytes(manifest)
    storage.index(storage.upload("file_1"))
    storage.delete("file_1")
    (storage.uploads / ".tombstones" / "permanent" / "x").mkdir()

    assert storage.sweep() == 1

    assert len([*storage.library.glob("org/user/paper-*")]) == len(manifests)
    [record] = caplog.records
    assert record.count == len(manifests)
    assert "org/user/paper-" in record.example


def test_a_paper_that_a_run_is_still_indexing_is_left_alone(storage: Storage) -> None:
    paper = storage.index(storage.upload("file_1"))
    storage.delete("file_1")

    with RunFolder(storage.library / "org").private() as private:
        paper.rename(private / "new")

        assert storage.sweep() == 0
        assert (private / "new" / "manifest.json").exists()


def test_another_worker_can_be_faster(
    storage: Storage, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage.index(storage.upload("file_1"))
    storage.delete("file_1")

    def while_the_other_worker_sweeps(*_: Any) -> bool:
        with monkeypatch.context() as other:
            other.setattr(cleanup, "has_tombstone", lambda *_: True)
            assert storage.sweep() == 1
        return True

    monkeypatch.setattr(cleanup, "has_tombstone", while_the_other_worker_sweeps)

    assert storage.sweep() == 0
    assert not caplog.records


def test_a_paper_goes_with_the_last_of_the_uploads_that_hold_it(storage: Storage) -> None:
    pdf = _pdf("The alloy melts.")
    runs = [storage.upload(upload_id, pdf) for upload_id in ("file_1", "file_2", "file_3")]
    for run in runs:
        storage.index(run)
    assert storage.sources() == ["upload:file_3"]

    storage.delete("file_1")
    assert storage.sweep() == 0

    storage.delete("file_3")
    assert storage.sweep() == 1

    storage.index(runs[1])
    assert storage.sources() == ["upload:file_2"]


def test_a_copy_in_the_workspace_is_no_upload(storage: Storage) -> None:
    pdf = _pdf("The alloy melts.")
    run = storage.upload("file_1", pdf)
    RunFolder(run.workspace_root).write("report.pdf", pdf)

    storage.index(run, path_or_uri="/workspace/report.pdf")
    assert storage.sources() == [""]

    # The paper is known now, and gets the upload. It does not lose it to the copy.
    storage.index(run)
    storage.index(run, path_or_uri="/workspace/report.pdf")
    assert storage.sources() == ["upload:file_1"]


def test_a_paper_that_is_loaded_before_the_run_names_its_upload(storage: Storage) -> None:
    run = storage.upload("file_1")

    load_uploads(run, upload_roots=storage.upload_roots, cache_root=storage.library)

    assert storage.sources() == ["upload:file_1"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"file_ids": ["file_1"]},
        {"path_or_uri": "file_1"},
        {"path_or_uri": "/workspace/staged_uploads/file_1/report.pdf"},
        {"path_or_uri": "/workspace/staged_resources/file_1/report.pdf"},
    ],
)
def test_a_paper_that_the_agent_indexes_names_its_upload(
    storage: Storage, arguments: dict[str, Any]
) -> None:
    run = storage.upload("file_1")
    stage_uploaded_files(run, upload_roots=storage.upload_roots)
    stage_catalog_resources(
        run, upload_roots=storage.upload_roots, resources=[{"resource_id": "file_1"}]
    )

    storage.index(run, **arguments)

    assert storage.sources() == ["upload:file_1"]


def _run_worker(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, scenario: Callable[[], Awaitable[None]]
) -> None:
    """Run a worker that has no jobs until ``scenario`` has ended."""
    settings = RuntimeSettings(
        memory_root=str(storage.library.parent), rarespot_upload_roots=storage.upload_roots
    )
    monkeypatch.setattr(nats, "connect", NATS().connect)
    monkeypatch.setattr(nats_worker, "reap_orphaned_sandbox_containers", lambda **_: [])

    async def run() -> None:
        running = asyncio.create_task(nats_worker.NATSDeepAgentsWorker(settings).run_forever())
        try:
            await scenario()
        finally:
            running.cancel()
            await asyncio.wait([running], timeout=5)

    asyncio.run(run())


def test_a_worker_sweeps_when_it_starts_and_logs_how_many_papers_went(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, nats_worker.logger.name)
    storage.index(storage.upload("file_1"))
    storage.delete("file_1")

    async def scenario() -> None:
        await until(lambda: [record for record in caplog.records if hasattr(record, "papers")])

    _run_worker(storage, monkeypatch, scenario)

    assert [record.papers for record in caplog.records if hasattr(record, "papers")] == [1]
    assert storage.sources() == []


def test_a_worker_sweeps_again_also_after_a_sweep_that_failed(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweeps = 0

    def fail(*_: Any) -> int:
        nonlocal sweeps
        sweeps += 1
        raise OSError("Stale file handle")

    monkeypatch.setattr(nats_worker, "remove_papers_of_deleted_uploads", fail)
    monkeypatch.setattr(nats_worker, "_PAPER_SWEEP_SECONDS", 0.01)

    async def scenario() -> None:
        await until(lambda: sweeps >= 2)

    _run_worker(storage, monkeypatch, scenario)
