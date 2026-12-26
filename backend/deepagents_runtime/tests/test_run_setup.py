"""What a run has before its first turn: its folders, the profile of its user, its checkpoint."""

from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_agent import BARE_RUN, FakeAgent, Published, run_of
from ultra_deepagents.checkpointing import DurableCheckpointer, InMemoryCheckpointStateStore
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.setup import has_begun, make_folders, write_profile
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

JOB = RunJobEnvelope(run_id="run-1", thread_id="thread-1", user_id="ada", goal="Say hello.")
ADA = replace(BARE_RUN, user_id="ada")


@pytest.fixture
def settings(tmp_path: Path) -> RuntimeSettings:
    return RuntimeSettings(
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        memory_root=str(tmp_path / "memory"),
    )


def test_a_run_has_its_folders_and_those_of_expired_runs_are_gone(
    settings: RuntimeSettings, tmp_path: Path
):
    expired = tmp_path / "workspaces" / "run-0"
    papers = tmp_path / "memory" / "papers"
    left_by_a_killed_worker = papers / ".private" / "left-over"
    being_added = papers / ".private" / "being-added"
    paper = papers / "org" / "ada" / "1706.03762"
    for folder in (expired, left_by_a_killed_worker, being_added, paper):
        folder.mkdir(parents=True)
    for old in (expired, left_by_a_killed_worker, paper):
        os.utime(old, (0, 0))

    folders = asyncio.run(make_folders(JOB, settings))

    assert folders == (tmp_path / "workspaces" / "run-1", tmp_path / "artifacts" / "run-1")
    assert all(folder.is_dir() for folder in folders)
    assert not expired.exists()
    assert not left_by_a_killed_worker.exists()
    assert being_added.exists()
    assert paper.exists()


def test_a_run_has_its_folders_when_the_clean_up_fails(
    settings: RuntimeSettings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def no_access(**_roots: Any) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("ultra_deepagents.run.setup.cleanup_expired_code_workspaces", no_access)

    folders = asyncio.run(make_folders(JOB, settings))

    assert all(folder.is_dir() for folder in folders)
    [record] = caplog.records
    assert (record.message, record.run_id) == ("Expired workspaces could not be removed.", "run-1")


def test_the_profile_is_beside_what_the_agent_has_learned(
    settings: RuntimeSettings, tmp_path: Path
):
    memory = tmp_path / "memory" / "users" / "ada"
    memory.mkdir(parents=True)
    (memory / "preferences.md").write_text("Use concise equations.\n")

    write_profile(
        settings,
        ADA,
        {
            "bio": "Studies general-purpose computation. ",
            "display_name": "Ada Lovelace",
            "institution": "  ",
            "research_interests": None,
            "email": "ada@example.test",
        },
    )

    profile = (memory / "user_profile.md").read_text()
    assert profile.startswith("# User profile\n\nThis researcher described themselves")
    assert profile.endswith(
        "\n\n## Name\nAda Lovelace\n\n## About\nStudies general-purpose computation.\n"
    )
    assert "ada@example.test" not in profile
    assert (memory / "preferences.md").read_text() == "Use concise equations.\n"


@pytest.mark.parametrize("profile", [None, {}, {"display_name": "   ", "bio": ""}])
def test_an_empty_profile_is_not_written(
    settings: RuntimeSettings, tmp_path: Path, profile: dict[str, Any] | None
):
    write_profile(settings, ADA, profile)

    assert not (tmp_path / "memory").exists()


def test_a_run_goes_on_without_a_profile_that_cannot_be_written(
    settings: RuntimeSettings, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    (tmp_path / "memory").write_text("a file where the folder should be")

    write_profile(settings, ADA, {"display_name": "Ada"})

    [record] = caplog.records
    assert record.message == "The user's profile could not be written to memory."
    assert record.run_id == ADA.run_id


class Checkpointer(DurableCheckpointer):
    def __init__(self, found: bool | Exception) -> None:
        super().__init__(InMemoryCheckpointStateStore())
        self._found = found

    async def hydrate(self, thread_id: str) -> bool:
        assert thread_id == BARE_RUN.run_id
        if isinstance(self._found, Exception):
            raise self._found
        return self._found


@pytest.mark.parametrize(
    ("found", "pending", "begun"), [(False, (), False), (True, ("tools",), True)]
)
def test_a_run_goes_on_from_the_checkpoint_of_an_earlier_attempt(
    found: bool, pending: tuple[str, ...], begun: bool
):
    run = run_of(FakeAgent(pending=pending), Published())

    assert asyncio.run(has_begun(run, Checkpointer(found))) is begun


@pytest.mark.parametrize(
    ("found", "agent"),
    [
        pytest.param(True, FakeAgent(), id="the agent had finished"),
        pytest.param(ConnectionError("away"), FakeAgent(), id="the checkpoint cannot be loaded"),
        pytest.param(True, SimpleNamespace(), id="the agent cannot tell"),
    ],
)
def test_a_run_waits_when_it_must_not_start_again(found: bool | Exception, agent: Any):
    run = run_of(agent, Published())

    with pytest.raises(CheckpointReconciliationPendingError):
        asyncio.run(has_begun(run, Checkpointer(found)))
