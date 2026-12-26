"""What the worker copies into a run's workspace: uploads, resources and artifacts of earlier runs."""

from __future__ import annotations

from pathlib import Path

import pytest
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import stage_artifact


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


def test_an_artifact_is_staged_whatever_its_name_is(run: Path) -> None:
    artifact = run / "artifacts/run-1/outputs/50% of #1, what?.csv"
    artifact.write_text("a,b\n")

    staged = stage_artifact(_context(run, artifact), artifact_id=artifact.name)

    assert staged["sandbox_path"] == "/workspace/staged_artifacts/run-1/50_of_1_what_.csv"
    assert Path(staged["staged_path"]).read_text() == "a,b\n"
