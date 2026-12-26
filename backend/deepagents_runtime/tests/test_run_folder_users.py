"""What the worker reads and writes in a run's folders, when the run's code has changed them.

A new use of these folders gets a line in one of the two tables.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run_outputs import collect_output_artifacts, has_render_proof
from ultra_deepagents.tool_support import RunPaths


class Use(NamedTuple):
    """``call`` gets the folder that holds the run's folders. It reads or writes ``place``."""

    place: str
    call: Callable[[Path], Any]
    text: str = "a,b\n1,2\n"


def _context(run: Path) -> AgentRunContext:
    return AgentRunContext(
        "agent",
        "org",
        "user",
        "project",
        "thread",
        "run-1",
        workspace_root=str(run / "workspace"),
        artifact_root=str(run / "outputs"),
    )


def _collected(run: Path) -> list[str]:
    events = collect_output_artifacts(_context(run), run / "workspace", run / "outputs")
    return [event["payload"]["path"] for event in events]


def _collected_script(run: Path) -> bool:
    (run / "workspace/final.py").write_text("print()")
    return "final.py" in _collected(run)


def _collect_a_table(run: Path) -> None:
    (run / "workspace/outputs").mkdir()
    (run / "workspace/outputs/table.csv").write_text("new")
    _collected(run)


READERS = {
    "a result in the workspace": Use("workspace/outputs/table.csv", _collected),
    "a result in the outputs": Use("outputs/tables/table.csv", _collected),
    "a report that names a script": Use(
        "workspace/outputs/report.md", _collected_script, "Code: final.py"
    ),
    "a proof that a page works": Use(
        "workspace/diagnostics/browser_verify.json",
        lambda run: has_render_proof(run / "workspace", run / "outputs", ["page.html"]),
        '{"console_errors": [], "page_errors": []}',
    ),
}

WRITERS = {
    "the copy of a result": Use("outputs/outputs/table.csv", _collect_a_table),
    "an output of a tool": Use(
        "outputs/tables/table.csv",
        lambda run: RunPaths.of_run(_context(run)).write_output("tables/table.csv", b"new"),
    ),
}


@pytest.fixture
def run(tmp_path: Path) -> Path:
    for folder in ("workspace", "outputs", "elsewhere"):
        (tmp_path / folder).mkdir()
    return tmp_path


def _file(place: Path, _elsewhere: Path) -> None:
    place.parent.mkdir()
    place.write_text("old")


def _link_in_place_of_the_file(place: Path, elsewhere: Path) -> None:
    place.parent.mkdir()
    place.symlink_to(elsewhere / place.name)


def _link_in_place_of_the_folder(place: Path, elsewhere: Path) -> None:
    place.parent.symlink_to(elsewhere)


def _pipe_in_place_of_the_file(place: Path, _elsewhere: Path) -> None:
    place.parent.mkdir()
    os.mkfifo(place)


@pytest.mark.parametrize("name", READERS)
def test_what_is_read_is_a_file_of_the_run(run: Path, name: str) -> None:
    place, call, text = READERS[name]
    missing = call(run)

    (run / place).parent.mkdir()
    (run / place).write_text(text)

    assert call(run) != missing


@pytest.mark.parametrize(
    "change",
    [_link_in_place_of_the_file, _link_in_place_of_the_folder, _pipe_in_place_of_the_file],
)
@pytest.mark.parametrize("name", READERS)
def test_everything_else_is_as_good_as_missing(
    run: Path, name: str, change: Callable[[Path, Path], None]
) -> None:
    place, call, text = READERS[name]
    missing = call(run)
    other = run / "elsewhere" / Path(place).name
    other.write_text(text)

    change(run / place, run / "elsewhere")

    assert call(run) == missing
    assert other.read_text() == text
    assert os.listdir(run / "elsewhere") == [other.name]


@pytest.mark.parametrize(
    "change",
    [_file, _link_in_place_of_the_file, _link_in_place_of_the_folder, _pipe_in_place_of_the_file],
)
@pytest.mark.parametrize("name", WRITERS)
def test_what_is_written_stays_in_the_run_s_folder(
    run: Path, name: str, change: Callable[[Path, Path], None]
) -> None:
    place, call, _text = WRITERS[name]
    other = run / "elsewhere" / Path(place).name
    other.write_text("not of this run")
    change(run / place, run / "elsewhere")
    folder_is_a_link = (run / place).parent.is_symlink()

    if folder_is_a_link:
        try:
            call(run)
        except OSError as refused:
            assert str(run) not in str(refused)
    else:
        call(run)
        assert (run / place).is_file()
        assert not (run / place).is_symlink()
        assert (run / place).read_text() == "new"

    assert other.read_text() == "not of this run"
    assert os.listdir(run / "elsewhere") == [other.name]
    assert not os.listdir(run / ".private")
