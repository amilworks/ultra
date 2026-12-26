"""What the worker copies into a run's workspace: uploads, resources and artifacts of earlier runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import (
    stage_artifact,
    stage_artifact_for_analysis_text,
    stage_uploaded_files,
)


@pytest.fixture
def run(tmp_path: Path) -> Path:
    for folder in ("workspaces/run-2", "artifacts/run-1/outputs", "artifacts/run-2", "uploads"):
        (tmp_path / folder).mkdir(parents=True)
    return tmp_path


def _context(run: Path, *artifacts: Path) -> AgentRunContext:
    """The second run of a thread. Its first run left these artifacts."""
    return AgentRunContext(
        "agent",
        "org",
        "user",
        "project",
        "thread",
        "run-2",
        workspace_root=str(run / "workspaces/run-2"),
        artifact_root=str(run / "artifacts/run-2"),
        selected_file_ids=("file-1",),
        resource_descriptors=tuple(
            {
                "type": "artifact",
                "artifact_id": file.name,
                "run_id": "run-1",
                "path": f"outputs/{file.name}",
                "source_path": str(file),
                "storage_uri": file.as_uri(),
            }
            for file in artifacts
        ),
    )


def _stage_upload(run: Path) -> dict[str, Any]:
    return stage_uploaded_files(_context(run), upload_roots=[run / "uploads"])


def test_an_artifact_is_staged_whatever_its_name_is(run: Path) -> None:
    artifact = run / "artifacts/run-1/outputs/50% of #1, what?.csv"
    artifact.write_text("a,b\n")

    staged = stage_artifact(_context(run, artifact), artifact_id=artifact.name)

    assert staged["sandbox_path"] == "/workspace/staged_artifacts/run-1/50_of_1_what_.csv"
    assert Path(staged["staged_path"]).read_text() == "a,b\n"


def test_an_artifact_is_found_after_the_artifacts_have_moved(run: Path) -> None:
    (run / "artifacts/run-1/outputs/table.csv").write_text("a,b\n")
    announced = run / "older-disk/artifacts/run-1/outputs/table.csv"

    staged = stage_artifact(_context(run, announced), artifact_id="table.csv")

    assert Path(staged["staged_path"]).read_text() == "a,b\n"


def test_the_model_reads_that_an_artifact_is_gone(run: Path, caplog) -> None:
    gone = run / "artifacts/run-1/outputs/table.csv"

    answer = stage_artifact_for_analysis_text(_context(run, gone), artifact_id="table.csv")

    assert json.loads(answer)["error"] == "artifact_file_missing"
    assert str(run) not in answer
    assert {record.message for record in caplog.records} == {
        "The file of an artifact cannot be opened."
    }


def test_an_artifact_lies_in_the_folder_of_a_run(run: Path) -> None:
    (run / "table.csv").write_text("not of a run")
    context = _context(run, run / "table.csv")
    context.resource_descriptors[0]["path"] = "../../table.csv"

    assert stage_artifact(context, artifact_id="table.csv")["error"] == (
        "artifact_source_not_resolved"
    )


def test_staging_a_folder_again_brings_the_original_back(run: Path) -> None:
    upload = run / "uploads/bundles/file-1/image.zarr"
    upload.mkdir(parents=True)
    (upload / ".zattrs").write_text("{}")
    [staged] = _stage_upload(run)["staged_files"]
    folder = Path(staged["staged_path"])
    (folder / ".zattrs").write_text("changed by the run")
    (folder / "labels").mkdir()

    _stage_upload(run)

    assert os.listdir(folder) == [".zattrs"]
    assert (folder / ".zattrs").read_text() == "{}"


def test_a_folder_that_cannot_be_copied_leaves_nothing_behind(run: Path) -> None:
    upload = run / "uploads/bundles/file-1/image.zarr"
    upload.mkdir(parents=True)
    (upload / ".zattrs").write_text("{}")
    (upload / "0").symlink_to(upload / "gone")

    with pytest.raises(OSError, match="Not everything could be copied") as failure:
        _stage_upload(run)

    assert str(run) not in str(failure.value)
    assert not (run / "workspaces/run-2/staged_uploads").exists()
    assert not os.listdir(run / "workspaces/.private")
