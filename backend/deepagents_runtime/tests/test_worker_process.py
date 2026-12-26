"""The process of a worker: its logs, its signals and its end, each in a real process."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import ultra_deepagents
from ultra_deepagents.worker.process import run_worker
from worker_stand_ins import NATS, ControlPlane, Docker, Message

SOURCES = Path(ultra_deepagents.__file__).parents[1]


def _start(worker: Callable[[], None], **env: str) -> subprocess.Popen[str]:
    """Run one of the functions below in a process of its own, until it says that it is ready."""
    process = subprocess.Popen(
        [sys.executable, __file__, worker.__name__],
        env={**os.environ, "PYTHONPATH": str(SOURCES), **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = process.stdout.readline()
    if line != "ready\n":
        process.kill()
        pytest.fail(line + process.communicate()[1])
    return process


def _say(text: str) -> None:
    print(text, flush=True)


def worker_with_a_busy_thread() -> None:
    async def main() -> None:
        try:
            _say("ready")
            await asyncio.to_thread(time.sleep, 60)
        finally:
            await asyncio.sleep(0.05)
            _say("job given back")

    run_worker(main)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_lets_the_worker_give_back_its_job(signum: signal.Signals) -> None:
    process = _start(worker_with_a_busy_thread)

    process.send_signal(signum)
    out, err = process.communicate(timeout=5)

    assert (process.returncode, out) == (0, "job given back\n")
    assert [json.loads(line)["signal"] for line in err.splitlines()] == [signum.name]


def worker_that_hangs_while_it_stops() -> None:
    async def main() -> None:
        try:
            _say("ready")
            await asyncio.Event().wait()
        finally:
            _say("stopping")
            time.sleep(60)  # holds up the event loop too

    run_worker(main)


def test_a_second_signal_ends_the_process_at_once() -> None:
    process = _start(worker_that_hangs_while_it_stops)
    process.terminate()
    assert process.stdout.readline() == "stopping\n"

    process.terminate()

    process.communicate(timeout=5)
    assert process.returncode == 128 + signal.SIGTERM


def worker_that_logs_and_fails() -> None:
    async def main() -> None:
        _say("ready")
        log = logging.getLogger("ultra_deepagents.some.worker")
        log.debug("not shown")
        log.warning(
            "Two\nlines about %s",
            "a job",
            extra={"run_id": "run-1", "path": Path("/x"), "tries": 2},
        )
        logging.getLogger("httpx").info("HTTP Request: GET http://control/v2/runs/run-1")
        threading.Thread(target=time.sleep, args=(60,)).start()
        raise ValueError("no such setting")

    run_worker(main)


def test_every_record_is_one_line_of_json_with_its_extra_fields() -> None:
    process = _start(worker_that_logs_and_fails)

    _, err = process.communicate(timeout=5)

    warning, failure = (json.loads(line) for line in err.splitlines())
    assert warning.pop("time").endswith("+00:00")
    assert warning == {
        "level": "WARNING",
        "logger": "ultra_deepagents.some.worker",
        "message": "Two\nlines about a job",
        "run_id": "run-1",
        "path": "/x",
        "tries": 2,
    }
    assert failure["level"] == "ERROR"
    assert failure["exception"].startswith("Traceback")
    assert failure["exception"].endswith("ValueError: no such setting")
    assert process.returncode == 1


class _Reported(Message):
    """A message that also prints its answers, for the test in the other process."""

    def _answer(self, answer: str) -> None:
        super()._answer(answer)
        _say(answer)


def chat_worker_with_a_sandbox_command() -> None:
    from ultra_deepagents import nats_worker
    from ultra_deepagents.code_execution.docker import DockerSandboxBackend, DockerSandboxConfig

    async def run_job(job: object, settings: object, **_kwargs: object) -> str:
        backend = DockerSandboxBackend(
            workspace_dir=Path(settings.workspace_root) / job.run_id,
            config=DockerSandboxConfig(image="sandbox", run_id=job.run_id),
        )
        _say("ready")
        return (await backend.aexecute("sleep 3600")).output

    class Worker(nats_worker.NATSDeepAgentsWorker):
        def __init__(self) -> None:
            super().__init__(run_job_func=run_job)

    job = {"run_id": "run-1", "thread_id": "thread-1", "user_id": "user-1", "goal": "wait"}
    nats_worker.nats.connect = NATS(_Reported(job)).connect
    nats_worker.NATSDeepAgentsWorker = Worker
    nats_worker.main()


def test_the_chat_worker_gives_back_its_run_when_it_is_stopped(tmp_path: Path) -> None:
    docker = Docker(tmp_path)
    with ControlPlane() as control:
        process = _start(
            chat_worker_with_a_sandbox_command,
            PATH=f"{docker.path}{os.pathsep}{os.environ['PATH']}",
            OPENAI_BASE_URL="http://model.test/v1",
            OPENAI_MODEL="model",
            ULTRA_CONTROL_BASE_URL=control.url,
            ULTRA_DEEPAGENTS_WORKER_ID="worker-1",
            ULTRA_DEEPAGENTS_WORKSPACE_ROOT=str(tmp_path / "workspaces"),
            ULTRA_DEEPAGENTS_CHECKPOINTER_ENABLED="false",
        )
        while not docker.running:
            time.sleep(0.01)

        process.terminate()
        out, err = process.communicate(timeout=5)

    assert process.returncode == 0, err
    # Sent again only when this worker no longer takes jobs, and only once.
    assert out == "nak 3.0\n"
    assert control.sent("DELETE", "/v2/runs/run-1/lease") == [{"lease_token": "lease-1"}]
    assert docker.calls("rm") == ["rm -f container-1"]
    assert not docker.running


def training_worker_with_a_long_job() -> None:
    from ultra_deepagents.training import worker as training_worker

    class Processor(training_worker.TrainingJobProcessor):
        async def process(self, job: object, adapter: object) -> dict[str, object]:
            _say("ready")
            await asyncio.sleep(0.5)
            _say("trained")
            return {}

    class Worker(training_worker.NATSTrainingWorker):
        def __init__(self) -> None:
            super().__init__(processor_factory=Processor)

    jobs = [
        _Reported(
            {"job_id": f"job-{n}", "model_key": "yolov5_rarespot", "job_type": "training.sync"}
        )
        for n in (1, 2)
    ]
    training_worker.nats.connect = NATS(*jobs).connect
    training_worker.NATSTrainingWorker = Worker
    training_worker.main()


def test_the_training_worker_finishes_the_job_in_hand_when_it_is_stopped() -> None:
    with ControlPlane() as control:
        process = _start(
            training_worker_with_a_long_job,
            OPENAI_BASE_URL="http://model.test/v1",
            OPENAI_MODEL="model",
            ULTRA_CONTROL_BASE_URL=control.url,
        )
        process.terminate()
        out, err = process.communicate(timeout=5)

    assert (process.returncode, out) == (0, "trained\nack\n"), err
    statuses = control.sent("PATCH", "/v2/training/jobs/job-1/status")
    assert [body["status"] for body in statuses] == ["running", "succeeded"]


if __name__ == "__main__":
    globals()[sys.argv[1]]()
