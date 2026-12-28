"""Which of the files that a run leaves behind become its artifacts."""

from __future__ import annotations

import errno
import hashlib
import io
import os
import struct
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest
from PIL import Image
from ultra_deepagents import run_outputs
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run_outputs import collect_output_artifacts, has_render_proof


@pytest.fixture
def run(tmp_path: Path) -> Path:
    for folder in ("workspace/outputs", "outputs", "elsewhere"):
        (tmp_path / folder).mkdir(parents=True)
    return tmp_path


def _collect(run: Path, answer_text: str = "") -> dict[str, dict[str, Any]]:
    """The payload of each event by the path of its artifact, in the order of the events."""
    context = AgentRunContext("agent", "org", "user", "project", "thread", "run-1")
    events = collect_output_artifacts(
        context, run / "workspace", run / "outputs", answer_text=answer_text
    )
    return {event["payload"]["path"]: event["payload"] for event in events}


def _file(path: Path, content: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else (content or path.name).encode())
    return path


def _png(color: str, **options: Any) -> bytes:
    encoded = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(encoded, "PNG", **options)
    return encoded.getvalue()


def test_an_artifact_is_described_by_the_bytes_that_are_kept(run: Path) -> None:
    picture = _png("red", dpi=(300, 300))
    source = _file(run / "workspace/outputs/figures/fig.png", picture)
    source.chmod(0o755)
    os.utime(source, (1_000, 2_000))
    _file(run / "outputs/table.csv", "a,b\n")

    collected = _collect(run)

    assert list(collected) == ["outputs/figures/fig.png", "table.csv"]
    figure = collected["outputs/figures/fig.png"]
    copy = run / "outputs/outputs/figures/fig.png"
    assert (figure["kind"], figure["mime_type"]) == ("figure", "image/png")
    assert (figure["size_bytes"], figure["sha256"]) == (
        len(picture),
        hashlib.sha256(picture).hexdigest(),
    )
    assert figure["metadata"]["figure_quality"]["meets_minimum_ppi"] is True
    assert figure["source_path"] == str(copy)
    assert copy.read_bytes() == source.read_bytes() == picture
    assert (copy.stat().st_mode & 0o777, copy.stat().st_mtime) == (0o755, 2_000)
    assert collected["table.csv"]["size_bytes"] == 4


def test_the_address_of_an_artifact_can_be_read_whatever_its_name_is(run: Path) -> None:
    name = "50% of #1, what?.csv"
    _file(run / "outputs" / name)

    address = urlsplit(_collect(run)[name]["storage_uri"])

    assert (address.scheme, unquote(address.path)) == ("file", str(run / "outputs" / name))


def test_equal_files_are_announced_once(run: Path) -> None:
    _file(run / "workspace/outputs/table.csv", "a,b\n")
    _file(run / "workspace/table.csv", "a,b\n")
    _file(run / "outputs/copy.csv", "a,b\n")

    assert list(_collect(run)) == ["outputs/table.csv"]
    assert not (run / "outputs/table.csv").exists()
    assert (run / "outputs/copy.csv").exists()


def test_a_script_beside_the_outputs_counts_only_when_it_is_named(run: Path) -> None:
    for name in ("named_in_answer.py", "named_in_report.py", "scratch_v2.py", "data.csv"):
        _file(run / "workspace" / name)
    _file(run / "workspace/diagnostics/probe.py")
    _file(run / "workspace/outputs/curated.py")
    _file(run / "workspace/outputs/report.md", "# Report\nFinal code: named_in_report.py\n")

    assert list(_collect(run, "See named_in_answer.py.")) == [
        "outputs/curated.py",
        "outputs/report.md",
        "data.csv",
        "named_in_answer.py",
        "named_in_report.py",
    ]


def test_a_working_crop_counts_only_when_it_is_named(run: Path) -> None:
    ocr = run / "workspace/outputs/ocr"
    for number, name in enumerate(
        ("crop_350_450.png", "crop_x5.png", "crops/quote.png", "crop_named.png")
    ):
        _file(ocr / name, _png("red", dpi=(10 + number, 10)))
    _file(ocr / "crop_notes.txt")
    _file(run / "workspace/outputs/cropland_yield.png", _png("white"))

    assert list(_collect(run, "The disputed glyph is shown in crop_named.png.")) == [
        "outputs/cropland_yield.png",
        "outputs/ocr/crop_named.png",
        "outputs/ocr/crop_notes.txt",
    ]


def _huge_png() -> bytes:
    def chunk(kind: bytes, content: bytes) -> bytes:
        checksum = zlib.crc32(kind + content)
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"")


@pytest.mark.parametrize("picture", [_huge_png(), b"no picture"], ids=["huge", "damaged"])
def test_a_picture_that_cannot_be_inspected_is_still_an_artifact(run: Path, picture: bytes) -> None:
    _file(run / "outputs/fig.png", picture)

    assert "metadata" not in _collect(run)["fig.png"]


def test_what_is_no_file_is_not_collected_but_logged(
    run: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _file(run / "elsewhere/other.csv", "of another run")
    _file(run / "elsewhere/other.md", "named_there.py")
    for root in ("workspace/outputs", "workspace", "outputs"):
        _file(run / root / f"kept-{root.replace('/', '-')}.csv")
        (run / root / "link.csv").symlink_to(run / "elsewhere/other.csv")
        (run / root / "linked").symlink_to(run / "elsewhere")
        (run / root / "report.md").symlink_to(run / "elsewhere/other.md")
        os.mkfifo(run / root / "pipe.md")
    _file(run / "workspace/named_there.py")
    (run / "workspace/outputs/.cache").symlink_to(run / "elsewhere")

    assert list(_collect(run)) == [
        "outputs/kept-workspace-outputs.csv",
        "kept-workspace.csv",
        "kept-outputs.csv",
    ]

    [record] = caplog.records
    assert (record.run_id, record.count, record.example) == ("run-1", 12, "outputs/link.csv")


def test_a_linked_folder_of_outputs_is_not_followed(run: Path) -> None:
    _file(run / "elsewhere/other.csv")
    (run / "workspace/outputs").rmdir()
    (run / "workspace/outputs").symlink_to(run / "elsewhere")
    _file(run / "outputs/kept.csv")

    assert list(_collect(run)) == ["kept.csv"]


def test_a_copy_goes_to_no_place_but_the_outputs(
    run: Path, caplog: pytest.LogCaptureFixture
) -> None:
    other = _file(run / "elsewhere/table.csv", "of another run")
    _file(run / "workspace/outputs/blocked.csv", "blocked")
    _file(run / "workspace/table.csv", "of this run")
    (run / "outputs/table.csv").symlink_to(other)
    (run / "outputs/outputs").symlink_to(run / "elsewhere")

    assert list(_collect(run)) == ["table.csv"]

    assert not (run / "outputs/table.csv").is_symlink()
    assert (run / "outputs/table.csv").read_text() == "of this run"
    assert other.read_text() == "of another run"
    assert os.listdir(run / "elsewhere") == ["table.csv"]
    assert [(record.count, record.example) for record in caplog.records] == [
        (2, "outputs/blocked.csv")
    ]


def test_a_file_that_is_closed_to_the_worker_does_not_end_the_run(run: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("nothing is closed to root")
    _file(run / "outputs/closed.csv").chmod(0)
    _file(run / "outputs/open.csv")

    assert list(_collect(run)) == ["open.csv"]


def test_a_full_disk_ends_the_collection_without_naming_a_host_path(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(_source: object, path: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", str(path))

    monkeypatch.setattr(run_outputs, "copy_open_file", full)
    _file(run / "workspace/outputs/table.csv")

    with pytest.raises(OSError, match="No space left on device: 'outputs'") as failure:
        _collect(run)
    assert str(run) not in str(failure.value)
    assert not (run / "outputs/outputs").exists()


def test_a_page_stays_proven_after_it_was_collected(run: Path) -> None:
    page = _file(run / "workspace/outputs/page.html")
    os.utime(page, (1_000, 1_000))
    proof = _file(
        run / "workspace/diagnostics/browser_verify.json",
        '{"console_errors": [], "page_errors": []}',
    )
    os.utime(proof, (1_010, 1_010))

    assert list(_collect(run)) == ["outputs/page.html"]
    assert has_render_proof(run / "workspace", run / "outputs", ["outputs/page.html"])
