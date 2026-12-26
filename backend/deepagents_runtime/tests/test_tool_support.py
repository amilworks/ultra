from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.errors import GraphInterrupt
from ultra_deepagents.control_plane import (
    Conflict,
    ControlPlaneError,
    Refused,
    TimedOut,
    Unavailable,
)
from ultra_deepagents.tool_support import RunPaths, ToolFailure, string_list, tool_result


class _Tools:
    """One tool that does what the test tells it to."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.context = SimpleNamespace(run_id="run-of-the-object")

    @tool_result
    def look_up(self, runtime=None):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_a_result_becomes_json_and_text_is_left_alone() -> None:
    assert _Tools({"b": "é", "a": [1]}).look_up() == (
        '{\n  "a": [\n    1\n  ],\n  "b": "\\u00e9"\n}'
    )
    assert json.loads(_Tools({"seen": date(2026, 1, 2)}).look_up()) == {"seen": "2026-01-02"}
    assert _Tools("[inspected 1 image]").look_up() == "[inspected 1 image]"


def test_a_failure_becomes_a_code_and_what_there_is_to_say() -> None:
    assert json.loads(_Tools(ToolFailure("busy", "Try later.", retryable=True)).look_up()) == {
        "ok": False,
        "error": "busy",
        "message": "Try later.",
        "retryable": True,
    }
    assert json.loads(_Tools(ToolFailure("note_not_found")).look_up()) == {
        "ok": False,
        "error": "note_not_found",
        "retryable": False,
    }


def test_a_failure_reads_well_as_an_exception() -> None:
    assert str(ToolFailure("busy", "Try later.")) == "Try later."
    assert str(ToolFailure("note_not_found")) == "note_not_found"


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (Refused(400, "limit must be positive"), "invalid_request", False),
        (Refused(401, "no such token"), "access_denied", False),
        (Refused(403, "not yours"), "access_denied", False),
        (Refused(404, "no such dataset"), "not_found", False),
        (Conflict(409, "already imported"), "conflict", False),
        (Refused(413, "over 100 MB"), "too_large", False),
        (Refused(422, "bad filter"), "invalid_request", False),
        (Refused(429, "slow down"), "rate_limited", False),
        (Refused(500, "internal error"), "service_error", False),
        (Refused(501, "BisQue is not configured"), "not_configured", False),
        (Unavailable(503, "starting up"), "unavailable", True),
        (Unavailable(None, "No answer (ConnectError)"), "unavailable", True),
        (TimedOut(None, "No answer in time"), "timeout", True),
    ],
)
def test_the_control_planes_refusal_reaches_the_model_with_its_reason(
    error: ControlPlaneError, code: str, retryable: bool
) -> None:
    assert json.loads(_Tools(error).look_up()) == {
        "ok": False,
        "error": code,
        "message": error.reason,
        "retryable": retryable,
    }


def test_a_fault_is_logged_and_the_model_learns_only_that_there_was_one(caplog) -> None:
    tools = _Tools(KeyError("/srv/ultra/secret"))

    with caplog.at_level(logging.ERROR):
        answer = tools.look_up(runtime=SimpleNamespace(context=SimpleNamespace(run_id="run-7")))
        tools.look_up()

    assert json.loads(answer) == {
        "ok": False,
        "error": "internal_error",
        "message": "internal error",
        "retryable": False,
    }
    assert [record.getMessage() for record in caplog.records] == [
        "Tool look_up failed in run run-7",
        "Tool look_up failed in run run-of-the-object",
    ]
    assert "KeyError: '/srv/ultra/secret'" in caplog.text


def test_a_result_that_cannot_be_written_as_json_is_a_fault_too() -> None:
    assert json.loads(_Tools({1: "a", "b": 2}).look_up())["error"] == "internal_error"


@pytest.mark.parametrize("way_out", [GraphInterrupt(), asyncio.CancelledError()])
def test_the_graph_and_a_cancellation_can_leave_a_tool(way_out: BaseException) -> None:
    with pytest.raises(type(way_out)):
        _Tools(way_out).look_up()


@pytest.mark.parametrize(
    ("value", "items"),
    [
        (None, []),
        ("", []),
        (" a ", ["a"]),
        ("a, b", ["a, b"]),
        (["a", " ", " b ", 3], ["a", "b", "3"]),
        ('["a", " ", "b"]', ["a", "b"]),
        ("[a, b", ["[a, b"]),
    ],
)
def test_a_list_may_come_as_one_item_or_as_json(value, items: list[str]) -> None:
    assert string_list(value) == items


def test_a_list_may_be_separated() -> None:
    assert string_list("a, b,, c ", separator=",") == ["a", "b", "c"]
    assert string_list('["a", "b"]', separator=",") == ["a", "b"]
    assert string_list(["a, b"], separator=",") == ["a, b"]


@pytest.fixture
def folders(tmp_path: Path) -> Path:
    # The real path: on macOS the temporary folder itself is behind a link.
    root = tmp_path.resolve()
    for name in ("workspace", "outputs", "uploads", "elsewhere"):
        (root / name).mkdir()
    return root


def _paths(folders: Path) -> RunPaths:
    return RunPaths(folders / "workspace", folders / "outputs", [folders / "uploads"])


def _write(file: Path, text: str = "content") -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text)
    return file


def _assert_missing(paths: RunPaths, path: str) -> None:
    with pytest.raises(ToolFailure) as raised:
        paths.find(path)
    assert raised.value.code == "file_not_found"


@pytest.mark.parametrize(
    ("path", "place"),
    [
        ("/workspace/a.png", "workspace/a.png"),
        ("/workspace/a.png", "workspace/outputs/a.png"),
        ("/workspace/plots/a.png", "workspace/plots/a.png"),
        ("/outputs/a.png", "outputs/a.png"),
        ("/outputs/a.png", "outputs/outputs/a.png"),
        ("/outputs/a.png", "workspace/outputs/a.png"),
        ("/outputs/a.png", "workspace/a.png"),
        ("a.png", "workspace/a.png"),
        ("a.png", "workspace/outputs/a.png"),
        ("outputs/a.png", "outputs/outputs/a.png"),
        (" a.png ", "outputs/a.png"),
    ],
)
def test_a_path_is_found_where_the_file_may_be(folders: Path, path: str, place: str) -> None:
    file = _write(folders / place)

    assert _paths(folders).find(path) == file


def test_the_folder_that_the_model_names_comes_first(folders: Path) -> None:
    for name in ("workspace", "workspace/outputs", "outputs", "outputs/outputs"):
        _write(folders / name / "a.png")
    paths = _paths(folders)

    assert paths.find("/workspace/a.png") == folders / "workspace/a.png"
    assert paths.find("/outputs/a.png") == folders / "outputs/a.png"
    assert paths.find("a.png") == folders / "workspace/a.png"


def test_a_host_path_is_accepted_inside_the_runs_folders_only(folders: Path) -> None:
    paths = _paths(folders)
    for name in ("workspace", "outputs", "uploads"):
        file = _write(folders / name / "a.png")
        assert paths.find(str(file)) == file

    _assert_missing(paths, str(_write(folders / "elsewhere/a.png")))


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/../elsewhere/a.png",
        "/outputs/../elsewhere/a.png",
        "../elsewhere/a.png",
        "/workspace/link.png",
        "/workspace/folder/a.png",
        "/workspace/gone.png",
        "/workspace/plots",
        "/workspace",
        "/outputs",
        "",
        # Names that the file system itself does not accept.
        "/workspace/circle",
        "/workspace/" + "x" * 5000,
        "/workspace/a\0.png",
    ],
)
def test_everything_else_is_missing(folders: Path, path: str) -> None:
    _write(folders / "elsewhere/a.png")
    (folders / "workspace/plots").mkdir()
    (folders / "workspace/link.png").symlink_to(folders / "elsewhere/a.png")
    (folders / "workspace/folder").symlink_to(folders / "elsewhere")
    (folders / "workspace/circle").symlink_to(folders / "workspace/circle")

    _assert_missing(_paths(folders), path)


def test_a_link_may_lead_to_another_file_of_the_run(folders: Path) -> None:
    file = _write(folders / "outputs/a.png")
    (folders / "workspace/latest.png").symlink_to(file)

    assert _paths(folders).find("/workspace/latest.png") == file


def test_a_run_without_folders_has_no_files(folders: Path) -> None:
    file = _write(folders / "workspace/a.png")

    for path in ("/workspace/a.png", "/outputs/a.png", "a.png", str(file)):
        _assert_missing(RunPaths(None, None), path)


def test_the_model_is_told_which_file_is_missing_and_no_host_path(folders: Path) -> None:
    with pytest.raises(ToolFailure) as raised:
        _paths(folders).find("/workspace/" + "x" * 5000)

    assert "/workspace/xxx" in raised.value.message
    assert len(raised.value.message) < 300
    assert str(folders) not in raised.value.message


def test_a_found_file_can_be_opened(folders: Path) -> None:
    _write(folders / "workspace/plots/a.txt", "line one")
    paths = _paths(folders)

    with paths.open(paths.find("/workspace/plots/a.txt")) as handle:
        assert handle.read() == b"line one"


def _link_the_file(file: Path, other: Path) -> None:
    file.unlink()
    file.symlink_to(other)


def _link_the_folder(file: Path, other: Path) -> None:
    shutil.rmtree(file.parent)
    file.parent.symlink_to(other.parent)


def _make_a_pipe(file: Path, _other: Path) -> None:
    file.unlink()
    os.mkfifo(file)


def _make_a_folder(file: Path, _other: Path) -> None:
    file.unlink()
    file.mkdir()


@pytest.mark.parametrize("change", [_link_the_file, _link_the_folder, _make_a_pipe, _make_a_folder])
def test_only_the_file_that_was_found_is_opened(folders: Path, change) -> None:
    file = _write(folders / "workspace/plots/a.txt")
    other = _write(folders / "elsewhere/a.txt", "not for this run")
    paths = _paths(folders)
    found = paths.find("/workspace/plots/a.txt")

    change(file, other)

    open_before = len(os.listdir("/dev/fd"))
    with pytest.raises(ToolFailure) as raised:
        paths.open(found)
    assert raised.value.code == "file_not_found"
    assert str(folders) not in str(raised.value)
    assert len(os.listdir("/dev/fd")) == open_before


def test_an_output_is_written_in_place_of_what_has_its_name(folders: Path) -> None:
    paths = _paths(folders)
    shutil.rmtree(folders / "outputs")

    first = paths.write_output("pages/one/page.png", b"first")
    assert first == folders / "outputs/pages/one/page.png"
    assert first.read_bytes() == b"first"
    assert paths.write_output("pages/one/page.png", b"second").read_bytes() == b"second"

    other = _write(folders / "elsewhere/page.png", "another file")
    _link_the_file(first, other)
    assert paths.write_output("pages/one/page.png", b"third").read_bytes() == b"third"
    assert not first.is_symlink()
    assert other.read_text() == "another file"


def test_an_output_that_is_written_once_is_never_replaced(folders: Path) -> None:
    paths = _paths(folders)
    file = paths.write_output("evidence.json", b"sealed", once=True)
    before = file.stat()

    assert paths.write_output("evidence.json", b"sealed", once=True) == file
    after = file.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)

    for other in (b"other", b"sealed and more", b""):
        with pytest.raises(ToolFailure) as failure:
            paths.write_output("evidence.json", other, once=True)
        assert failure.value.code == "file_exists"
        assert str(folders) not in str(failure.value)
    assert file.read_bytes() == b"sealed"


@pytest.mark.parametrize("change", [_link_the_file, _make_a_pipe, _make_a_folder])
def test_only_a_file_counts_as_written_before(folders: Path, change) -> None:
    paths = _paths(folders)
    file = paths.write_output("evidence.json", b"sealed", once=True)
    other = _write(folders / "outputs" / "other.json", "sealed")
    change(file, other)

    with pytest.raises(ToolFailure):
        paths.write_output("evidence.json", b"sealed", once=True)

    assert other.read_text() == "sealed"


def test_an_output_is_not_written_through_a_linked_folder(folders: Path) -> None:
    (folders / "outputs/pages").symlink_to(folders / "elsewhere")

    with pytest.raises(OSError):
        _paths(folders).write_output("pages/page.png", b"page")

    assert not (folders / "elsewhere/page.png").exists()


def test_a_run_without_an_output_folder_writes_nothing(folders: Path) -> None:
    with pytest.raises(ToolFailure) as raised:
        RunPaths(folders / "workspace", None).write_output("page.png", b"page")
    assert raised.value.code == "no_output_folder"


def test_a_file_outside_the_run_is_not_opened(folders: Path) -> None:
    with pytest.raises(ToolFailure):
        _paths(folders).open(_write(folders / "elsewhere/a.txt"))
