"""What the workers make of the variables that a deployment sets."""

import asyncio
import os
import re
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from pydantic import ValidationError
from ultra_deepagents.imaging.worker import run_worker_loop
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.training.worker import TrainingWorkerSettings

REPOSITORY = Path(__file__).parents[3]
SETTINGS = RuntimeSettings.model_fields


def from_env(**variables: str) -> RuntimeSettings:
    with mock.patch.dict(os.environ, variables, clear=True):
        return RuntimeSettings.from_env()


@pytest.mark.parametrize("name", SETTINGS)
def test_a_setting_comes_from_the_first_of_its_variables_that_is_set(name: str):
    text, value = _another_value(SETTINGS[name])
    variables = SETTINGS[name].validation_alias.choices
    for place, variable in enumerate(variables):
        given = {"ULTRA_CONTROL_BASE_URL": "http://control.test"}  # one of the switches needs it
        given |= dict.fromkeys(variables[place + 1 :], "7")
        given[variable] = f" {text} "
        assert getattr(from_env(**given), name) == value


def _another_value(setting: Any) -> tuple[str, object]:
    """One that the setting does not have by default, as text and as it has to arrive."""
    if setting.annotation is bool:
        return str(not setting.default), not setting.default
    if setting.annotation in (int, float):
        return "256", 256  # within the limits of all of them
    return "other", "other" if setting.annotation is str else ("other",)


def test_a_blank_variable_counts_as_not_set():
    # Compose hands over the variables that nobody has set as blanks.
    variables = [name for setting in SETTINGS.values() for name in setting.validation_alias.choices]

    assert from_env(**dict.fromkeys(variables, " ")) == RuntimeSettings()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("ULTRA_DEEPAGENTS_MAX_RETRIES", "two"),
        ("ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY", "0"),
        ("ULTRA_CONTROL_NATS_EVENT_PARTITIONS", "300"),
        ("ULTRA_DEEPAGENTS_SANDBOX_NO_NEW_PRIVILEGES", "perhaps"),
        ("ULTRA_DEEPAGENTS_GIT_STAGING_ALLOWED_HOSTS", ","),
    ],
)
def test_a_value_that_cannot_be_right_ends_the_start_and_names_the_variable(variable, value):
    with pytest.raises(ValidationError, match=variable):
        from_env(**{variable: value})


def test_an_error_names_all_mistakes_and_shows_no_value():
    with pytest.raises(ValidationError, match="stable provider identifier") as refused:
        from_env(
            ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID="https://user:hunter2@example.test",
            QWEN_VLM_MAX_TOKENS="hunter2",
        )

    message = str(refused.value)
    assert "ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID" in message and "QWEN_VLM_MAX_TOKENS" in message
    assert "hunter2" not in message


def test_a_printout_of_the_settings_shows_no_secret():
    settings = from_env(
        OPENAI_API_KEY="hunter2",
        QWEN_VLM_API_KEY="hunter2",
        ULTRA_CONTROL_WORKER_TOKEN="hunter2",
        ULTRA_CONTROL_DATABASE_URL="postgresql://ultra:hunter2@db.test/ultra",
        ULTRA_NATS_URL="nats://hunter2@queue.test",
    )

    assert "hunter2" not in repr(settings)


@pytest.mark.parametrize(
    "example",
    [".env.example", ".env.docker.example", *REPOSITORY.glob("deploy/env/*.example")],
    ids=lambda path: Path(path).name,
)
def test_a_worker_accepts_the_values_in_the_examples(example):
    text = (REPOSITORY / example).read_text(encoding="utf-8")

    from_env(**dict(re.findall(r"^(?:# )?([A-Z][A-Z0-9_]*)=(.*)$", text, re.MULTILINE)))


def test_settings_made_by_hand_leave_the_environment_alone(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "from-the-shell")

    assert RuntimeSettings(max_retries=3).openai_model == "deepseek_v4"


def test_defaults_that_keep_a_worker_going():
    """A call that hangs or a run that goes in circles must not hold a worker for ever."""
    settings = RuntimeSettings()

    assert settings.model_stream_idle_timeout_seconds == 3600
    assert settings.model_output_idle_timeout_seconds == 120
    assert settings.model_stream_idle_max_recoveries == 2
    assert settings.model_protocol_max_recoveries == 1
    assert settings.progress_stall_threshold == 12
    assert settings.progress_stall_max_recoveries == 2
    assert settings.completion_max_continuations == 8
    assert settings.langgraph_recursion_limit == 1000
    assert settings.sandbox_timeout_seconds == 6 * 3600
    assert settings.worker_max_concurrency == 64


def test_long_runs_have_no_other_limit_by_default():
    settings = RuntimeSettings()

    assert settings.request_timeout_seconds == 0
    assert settings.sandbox_cpus == 0
    assert settings.sandbox_memory == ""
    assert settings.sandbox_pids_limit == 0
    assert settings.sandbox_output_limit_bytes == 0
    # Docker's own /dev/shm, and no GPU.
    assert (settings.sandbox_shm_size, settings.sandbox_gpus) == ("", "")
    assert settings.sandbox_network == "none"


def test_a_worker_that_needs_leases_needs_the_address_of_the_control_plane():
    required = {"ULTRA_DEEPAGENTS_REQUIRE_CONTROL_RUN_LEASE": "true"}

    settings = from_env(ULTRA_CONTROL_BASE_URL="http://control.test/", **required)
    assert settings.control_base_url == "http://control.test"

    for address in ({}, {"ULTRA_CONTROL_BASE_URL": ""}):
        with pytest.raises(ValidationError, match="ULTRA_CONTROL_BASE_URL"):
            from_env(**address, **required)
    with pytest.raises(ValidationError, match="ULTRA_CONTROL_BASE_URL"):
        RuntimeSettings(control_base_url="", control_run_lease_required=True)


def test_a_worker_does_not_start_with_the_old_name_of_its_queue():
    """It would open a second queue beside the one that the other workers share."""
    old, new = "ULTRA_DEEPAGENTS_WORKER_DURABLE", "ULTRA_CONTROL_NATS_WORKER_DURABLE"

    for refused in ({old: "lab"}, {old: "lab", new: "other"}):
        with pytest.raises(ValidationError, match=f"{old} must be renamed to {new}") as error:
            from_env(**refused)
        assert "lab" not in str(error.value)
    for accepted in ({old: "ultra-deepagents-worker"}, {old: "lab", new: "lab"}, {new: "lab"}):
        expected = accepted.get(new, "ultra-deepagents-worker")
        assert from_env(**accepted).nats_worker_durable == expected


def test_the_key_of_the_vision_model_can_be_in_a_file(tmp_path: Path):
    file = tmp_path / "key"
    file.write_text("from-the-file\n", encoding="utf-8")

    def key(**variables: str) -> str:
        return from_env(**variables).qwen_vlm_api_key

    assert key(QWEN_VLM_API_KEY_FILE=str(file)) == "from-the-file"
    assert key(QWEN_VLM_API_KEY_FILE=str(file), QWEN_VLM_API_KEY="given") == "given"
    assert key(QWEN_VLM_API_KEY_FILE=str(tmp_path / "missing")) == "EMPTY"


@pytest.mark.parametrize(
    ("variables", "folders"),
    [
        ({}, ("data/uploads",)),
        ({"SESSION_UPLOAD_ROOT": "/session"}, ("/session", "data/uploads")),
        (
            {"UPLOAD_STORE_ROOT": "/store", "SESSION_UPLOAD_ROOT": "/session"},
            ("/store", "/session", "data/uploads"),
        ),
        ({"UPLOAD_STORE_ROOT": "/store", "ULTRA_UPLOAD_ROOTS": "/a: /b"}, ("/a", "/b")),
    ],
)
def test_the_folders_of_uploads_can_come_from_older_variables(variables, folders):
    assert from_env(**variables).rarespot_upload_roots == folders


def test_a_folder_can_be_in_the_home_folder(monkeypatch):
    monkeypatch.setenv("HOME", "/home/ultra")
    names = ("workspace_root", "memory_root", "artifact_root", "skills_root", "policies_root")

    settings = RuntimeSettings(**dict.fromkeys(names, "~/srv"))

    assert {getattr(settings, name) for name in names} == {"/home/ultra/srv"}
    assert settings.paper_library == Path("/home/ultra/srv/papers")
    assert RuntimeSettings(memory_root="/srv").paper_library == Path("/srv/papers")


def test_the_hosts_of_repositories_can_be_written_with_commas_or_spaces():
    settings = from_env(
        ULTRA_DEEPAGENTS_GIT_STAGING_ALLOWED_HOSTS="GitHub.com, gitlab.com git.test"
    )

    assert settings.git_staging_allowed_hosts == ("github.com", "gitlab.com", "git.test")


@pytest.mark.parametrize(
    ("environment", "queue"),
    [
        ({}, ("nats://127.0.0.1:4222", "ULTRA_RUNS")),
        (
            {
                "ULTRA_CONTROL_NATS_URL": "nats://control.test",
                "ULTRA_CONTROL_NATS_STREAM": "CONTROL",
            },
            ("nats://control.test", "CONTROL"),
        ),
        (
            {
                "ULTRA_CONTROL_NATS_URL": "nats://control.test",
                "ULTRA_CONTROL_NATS_STREAM": "CONTROL",
                "ULTRA_NATS_URL": "nats://workers.test",
                "ULTRA_NATS_STREAM": "WORKERS",
            },
            ("nats://workers.test", "WORKERS"),
        ),
    ],
)
def test_all_workers_find_the_same_queue(environment, queue, monkeypatch):
    image_worker = mock.Mock(return_value=mock.AsyncMock())
    monkeypatch.setattr("ultra_deepagents.imaging.worker.WorkerLoop", image_worker)
    with mock.patch.dict(os.environ, environment, clear=True):
        chat, training = RuntimeSettings.from_env(), TrainingWorkerSettings.from_env()
        asyncio.run(run_worker_loop())

    assert (chat.nats_url, chat.nats_stream) == queue
    assert (training.nats_url, training.stream) == queue
    assert image_worker.call_args.args[:2] == queue
