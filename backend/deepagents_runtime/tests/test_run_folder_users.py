"""What the worker reads and writes in a run's folders, when the run's code has changed them.

A new use of these folders gets a line in one of the two tables.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from ultra_deepagents import context_tools, map_task
from ultra_deepagents.code_execution.docker import DockerSandboxBackend, DockerSandboxConfig
from ultra_deepagents.code_execution.git_staging import GitStagingConfig
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import (
    stage_artifact,
    stage_catalog_resources,
    stage_git_repo,
    stage_uploaded_files,
)
from ultra_deepagents.run_outputs import collect_output_artifacts, has_render_proof
from ultra_deepagents.tool_support import RunPaths
from ultra_deepagents.training import serving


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
    _file(run / "workspace/outputs/table.csv", "new")
    _collected(run)


def _sandbox(run: Path) -> DockerSandboxBackend:
    config = DockerSandboxConfig(image="sandbox:test")
    return DockerSandboxBackend(workspace_dir=run / "workspace", config=config)


def _read_for_the_model(run: Path) -> bytes | None:
    [answer] = _sandbox(run).download_files(["/workspace/data/table.csv"])
    return answer.content


def _write_for_the_model(run: Path) -> None:
    [answer] = _sandbox(run).upload_files([("/workspace/data/table.csv", b"new")])
    if answer.error:
        raise OSError(answer.error)


def _map_a_batch(run: Path) -> None:
    class Analyst:
        async def ainvoke(self, _state: Any, _config: Any) -> dict[str, Any]:
            return {"messages": [AIMessage("new")]}

    runtime = SimpleNamespace(context=_context(run), tool_call_id="call-1")
    with patch.object(map_task, "_compile_subagent_graphs", lambda *_: {"analyst": Analyst()}):
        tool = map_task.build_map_task_tool([], model=None, workspace_dir=run / "workspace")
        asyncio.run(tool.coroutine(runtime, "analyst", ["a question"]))


def _stage_an_artifact(run: Path) -> bool:
    """For this, the outputs are those of an earlier run."""
    artifact = {
        "type": "artifact",
        "artifact_id": "artifact-1",
        "run_id": "outputs",
        "path": "tables/table.csv",
    }
    context = replace(_context(run), resource_descriptors=(artifact,))
    return bool(stage_artifact(context, artifact_id="artifact-1")["ok"])


def _stage_a_new_artifact(run: Path) -> None:
    _file(run / "outputs/tables/table.csv", "new")
    _stage_an_artifact(run)


def _stage_an_upload(run: Path) -> None:
    _file(run / "uploads/file-1__table.csv", "new")
    context = replace(_context(run), selected_file_ids=("file-1",))
    stage_uploaded_files(context, upload_roots=[run / "uploads"])


def _clone_a_repository(run: Path) -> None:
    def clone(_url: str, folder: Path, **_options: Any) -> dict[str, Any]:
        _file(folder / "table.csv", "new")
        return {"resolved_commit": "", "total_bytes": 3, "file_count": 1}

    url = "https://github.com/owner/repository"
    with patch.object(context_tools, "clone_repo_to_dir", clone):
        stage_git_repo(_context(run), repo_url=url, config=GitStagingConfig())


def _stage_a_folder(run: Path) -> None:
    _file(run / "uploads/bundles/file-1/image.zarr/table.csv", "new")
    resources = [{"resource_id": "file-1"}]
    stage_catalog_resources(_context(run), upload_roots=[run / "uploads"], resources=resources)


READERS = {
    "a result in the workspace": Use("workspace/outputs/table.csv", _collected),
    "a result in the outputs": Use("outputs/tables/table.csv", _collected),
    "a report that names a script": Use(
        "workspace/outputs/report.md", _collected_script, "Code: final.py"
    ),
    "an artifact of an earlier run": Use("outputs/tables/table.csv", _stage_an_artifact),
    "a file for the model": Use("workspace/data/table.csv", _read_for_the_model),
    "the note of a trial": Use(
        "workspace/.tmp/rarespot-trial.json",
        lambda run: serving._trial_metrics(run / "workspace", "v2"),
        '{"version_id": "v2", "metrics": {}}',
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
    "a file of the model": Use("workspace/data/table.csv", _write_for_the_model),
    "the results of a batch": Use("workspace/map_task/analyst_call-1.jsonl", _map_a_batch),
    "a staged artifact": Use("workspace/staged_artifacts/outputs/table.csv", _stage_a_new_artifact),
    "a staged upload": Use("workspace/staged_uploads/file-1/table.csv", _stage_an_upload),
    "a file of a repository": Use(
        "workspace/staged_repos/owner_repository/table.csv", _clone_a_repository
    ),
    "a file in a staged folder": Use(
        "workspace/staged_resources/file-1/image.zarr/table.csv", _stage_a_folder
    ),
}


@pytest.fixture
def run(tmp_path: Path) -> Path:
    for folder in ("workspace", "outputs", "elsewhere"):
        (tmp_path / folder).mkdir()
    return tmp_path


def _file(place: Path, text: str) -> None:
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(text)


def _older_file(place: Path, _elsewhere: Path) -> None:
    _file(place, "old")


def _link_in_place_of_the_file(place: Path, elsewhere: Path) -> None:
    place.parent.mkdir(parents=True)
    place.symlink_to(elsewhere / place.name)


def _link_in_place_of_the_folder(place: Path, elsewhere: Path) -> None:
    place.parent.parent.mkdir(parents=True, exist_ok=True)
    place.parent.symlink_to(elsewhere)


def _pipe_in_place_of_the_file(place: Path, _elsewhere: Path) -> None:
    place.parent.mkdir(parents=True)
    os.mkfifo(place)


@pytest.mark.parametrize("name", READERS)
def test_what_is_read_is_a_file_of_the_run(run: Path, name: str) -> None:
    place, call, text = READERS[name]
    missing = call(run)

    _file(run / place, text)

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
    [
        _older_file,
        _link_in_place_of_the_file,
        _link_in_place_of_the_folder,
        _pipe_in_place_of_the_file,
    ],
)
@pytest.mark.parametrize("name", WRITERS)
def test_what_is_written_stays_in_the_run_s_folder(
    run: Path, name: str, change: Callable[[Path, Path], None]
) -> None:
    place, call, _text = WRITERS[name]
    other = run / "elsewhere" / Path(place).name
    other.write_text("not of this run")
    change(run / place, run / "elsewhere")

    try:
        call(run)
    except OSError as refused:
        assert "link" in change.__name__
        assert str(run) not in str(refused)
    else:
        if not (run / place).parent.is_symlink():
            assert (run / place).is_file()
            assert not (run / place).is_symlink()
            assert "new" in (run / place).read_text()

    assert other.read_text() == "not of this run"
    assert os.listdir(run / "elsewhere") == [other.name]
    assert not list((run / ".private").glob("*"))
