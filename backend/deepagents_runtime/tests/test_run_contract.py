"""The names that this side uses must be those of the common list, which the control plane and the frontend follow too."""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

import pytest
from ultra_deepagents import run_contract
from ultra_deepagents.imaging import worker as image_worker
from ultra_deepagents.run_contract import ENDING_EVENTS, FINISHED_STATUSES, EventKind, RunStatus
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.training.envelope import TrainingJobEnvelope
from ultra_deepagents.training.worker import TrainingWorkerSettings

_BACKEND = Path(__file__).resolve().parents[2]
_CONTRACT = json.loads((_BACKEND / "shared/run_contract.json").read_text(encoding="utf-8"))


def test_run_statuses():
    statuses = _CONTRACT["run_statuses"]
    assert set(RunStatus) == set(statuses)
    assert {name for name, status in statuses.items() if status["finished"]} == FINISHED_STATUSES


def test_run_events():
    sent = {
        kind: event for kind, event in _CONTRACT["run_events"].items() if "worker" in event["from"]
    }
    assert set(EventKind) == set(sent)
    assert {kind for kind, event in sent.items() if "ends_run_as" in event} == ENDING_EVENTS


def test_every_event_kind_written_out_in_the_code_is_in_the_list():
    source = Path(run_contract.__file__).parent
    kinds = {
        keyword.value.value
        for path in source.rglob("*.py")
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        for keyword in call.keywords
        if keyword.arg == "event_kind" and isinstance(keyword.value, ast.Constant)
    }
    assert kinds <= set(EventKind)


@pytest.fixture
def settings(monkeypatch) -> RuntimeSettings:
    """What a worker goes by when nobody has set anything."""
    for name in list(os.environ):
        if name.startswith("ULTRA_"):
            monkeypatch.delenv(name)
    return RuntimeSettings.from_env()


def test_control_plane_port(settings):
    assert settings.control_base_url == f"http://127.0.0.1:{_CONTRACT['control_plane_port']}"


def test_queue_names(settings):
    training = TrainingWorkerSettings.from_env(settings)
    assert _CONTRACT["queue"] == {
        "stream": settings.nats_stream,
        "run_jobs": settings.nats_jobs_subject,
        "run_worker": settings.nats_worker_durable,
        "run_events": settings.nats_events_subject,
        "run_event_partitions": settings.nats_event_partitions,
        "run_cancel": settings.nats_cancel_subject,
        "image_jobs": image_worker.DEFAULT_SUBJECT,
        "image_worker": image_worker.DEFAULT_DURABLE,
        "training_jobs": training.jobs_subject,
        "training_worker": training.durable,
    }
    assert training.stream == settings.nats_stream


class _Recorder(dict):
    """A message that remembers which of its fields were read."""

    def __init__(self, **fields):
        super().__init__(fields)
        self.read: set[str] = set()

    def get(self, name, default=None):
        self.read.add(name)
        return super().get(name, default)


@pytest.mark.parametrize(
    ("job", "envelope", "message"),
    [
        ("run", RunJobEnvelope, _Recorder()),
        (
            "training",
            TrainingJobEnvelope,
            _Recorder(job_id="job", model_key="model", job_type="training.sync"),
        ),
    ],
)
def test_a_worker_reads_only_fields_that_are_sent(job, envelope, message):
    envelope.from_dict(message)
    assert message.read <= set(_CONTRACT["job_fields"][job])


def test_worker_headers():
    written = set()
    for file in (_BACKEND / "deepagents_runtime/src").rglob("*.py"):
        written |= set(re.findall(r"X-Ultra-[A-Za-z-]+", file.read_text(encoding="utf-8")))
    assert written == set(_CONTRACT["worker_headers"])
