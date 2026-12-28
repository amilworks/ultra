"""The process of a worker: its logs, its signals and its end, each in a real process."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import nats
import pytest
import ultra_deepagents
from ultra_deepagents.worker.process import run_worker
from worker_stand_ins import NATS, ControlPlane, Docker, Message

SOURCES = Path(ultra_deepagents.__file__).parents[1]


@pytest.fixture
def start() -> Iterator[Callable[..., subprocess.Popen[str]]]:
    """Runs one of the functions below in a process of its own, until it says that it is ready."""
    processes: list[subprocess.Popen[str]] = []

    def start_worker(worker: Callable[[], None], **env: str) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [sys.executable, __file__, worker.__name__],
            env={**os.environ, "PYTHONPATH": str(SOURCES), **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
        line = process.stdout.readline()
        if line != "ready\n":
            process.kill()
            pytest.fail(line + process.communicate()[1])
        return process

    yield start_worker
    # Nothing goes on after a test that has failed.
    for process in processes:
        with process:
            process.kill()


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
def test_a_signal_lets_the_worker_give_back_its_job(start, signum: signal.Signals) -> None:
    process = start(worker_with_a_busy_thread)

    process.send_signal(signum)
    out, err = process.communicate(timeout=5)

    assert (process.returncode, out) == (0, "job given back\n")
    assert [json.loads(line)["signal"] for line in err.splitlines()] == [signum.name]


def worker_whose_loop_sleeps_through_the_signal() -> None:
    async def main() -> None:
        # This thread takes the signal, so nothing interrupts the sleep of the loop. The same
        # happens to a signal that comes just before the loop goes to sleep.
        threading.Thread(target=time.sleep, args=(60,)).start()
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        _say("ready")
        await asyncio.Event().wait()

    run_worker(main)


def test_a_signal_wakes_a_worker_that_waits(start) -> None:
    process = start(worker_whose_loop_sleeps_through_the_signal)

    process.terminate()

    process.communicate(timeout=5)
    assert process.returncode == 0


def worker_that_hangs_while_it_stops() -> None:
    async def main() -> None:
        try:
            _say("ready")
            await asyncio.Event().wait()
        finally:
            _say("stopping")
            while True:  # holds up the event loop too
                time.sleep(0.01)

    run_worker(main)


def test_a_second_signal_ends_the_process_at_once(start) -> None:
    process = start(worker_that_hangs_while_it_stops)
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


def test_every_record_is_one_line_of_json_with_its_extra_fields(start) -> None:
    process = start(worker_that_logs_and_fails)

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
    nats.connect = NATS(_Reported(job)).connect
    nats_worker.NATSDeepAgentsWorker = Worker
    nats_worker.main()


def test_the_chat_worker_gives_back_its_run_when_it_is_stopped(start, tmp_path: Path) -> None:
    docker = Docker(tmp_path)
    with ControlPlane() as control:
        process = start(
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
    nats.connect = NATS(*jobs).connect
    training_worker.NATSTrainingWorker = Worker
    training_worker.main()


def test_the_training_worker_finishes_the_job_in_hand_when_it_is_stopped(start) -> None:
    with ControlPlane() as control:
        process = start(
            training_worker_with_a_long_job,
            OPENAI_BASE_URL="http://model.test/v1",
            OPENAI_MODEL="model",
            ULTRA_CONTROL_BASE_URL=control.url,
        )
        process.terminate()
        out, err = process.communicate(timeout=5)

    assert (process.returncode, out) == (0, "trained\nack\n"), err
    statuses = control.sent("PATCH", "/v2/training/jobs/job-1/status")
    assert [body["status"] for body in statuses] == ["succeeded"]


@pytest.mark.parametrize("module", ["imaging.worker", "image_convert_worker", "training.worker"])
def test_a_worker_without_an_agent_does_not_load_one(module: str) -> None:
    """The agent runtime takes a second and 170 MB."""
    code = f"import sys, ultra_deepagents.{module}; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(SOURCES)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert not {"langgraph", "langchain", "langchain_core", "deepagents"} & set(loaded)


def worker_that_waits_for_jobs() -> None:
    module = importlib.import_module(os.environ["WORKER_MODULE"])
    sys.argv = [module.__name__]
    _say("ready")
    module.main()


def test_a_worker_that_waits_for_jobs_ends_at_once(start) -> None:
    """With a real server: what it still sends to a worker that stops cannot be imitated well."""
    url = os.getenv("ULTRA_DEEPAGENTS_TEST_NATS_URL", "").strip()
    if not url:
        pytest.skip("ULTRA_DEEPAGENTS_TEST_NATS_URL is not set")
    stream = f"TEST_{uuid.uuid4().hex}"
    workers = {
        "ultra-deepagents-worker": "ultra_deepagents.nats_worker",
        "ultra-image-convert-worker": "ultra_deepagents.image_convert_worker",
        "ultra-training-worker": "ultra_deepagents.training.worker",
    }

    async def until_all_wait(js: nats.js.JetStreamContext) -> None:
        for durable in workers:
            while True:
                try:
                    if (await js.consumer_info(stream, durable)).num_waiting:
                        break
                except nats.js.errors.NotFoundError:
                    await asyncio.sleep(0.1)
        # Longer than one request waits, so that each worker has seen one expire.
        await asyncio.sleep(3)

    async def scenario(control: ControlPlane) -> dict[str, tuple[float, int, str]]:
        nc = await nats.connect(url)
        js = nc.jetstream()
        await js.add_stream(name=stream, subjects=[f"{stream}.>"], storage="memory")
        processes = {
            module: start(
                worker_that_waits_for_jobs,
                WORKER_MODULE=module,
                OPENAI_BASE_URL="http://model.test/v1",
                OPENAI_MODEL="model",
                ULTRA_CONTROL_BASE_URL=control.url,
                ULTRA_DEEPAGENTS_CHECKPOINTER_ENABLED="false",
                ULTRA_CONTROL_NATS_URL=url,
                ULTRA_CONTROL_NATS_STREAM=stream,
                ULTRA_CONTROL_NATS_JOBS_SUBJECT=f"{stream}.runs",
                ULTRA_CONTROL_NATS_EVENTS_SUBJECT=f"{stream}.events",
                ULTRA_CONTROL_NATS_CANCEL_SUBJECT=f"{stream}.cancel",
                ULTRA_CONTROL_NATS_IMAGE_JOBS_SUBJECT=f"{stream}.images",
                ULTRA_CONTROL_NATS_TRAINING_JOBS_SUBJECT=f"{stream}.training",
            )
            for module in workers.values()
        }
        ends = {}
        try:
            await asyncio.wait_for(until_all_wait(js), timeout=30)
            for module, process in processes.items():
                process.terminate()
                told = time.monotonic()
                _, err = process.communicate(timeout=40)
                ends[module] = (time.monotonic() - told, process.returncode, err)
        finally:
            for process in processes.values():
                process.kill()
            await js.delete_stream(stream)
            await nc.close()
        return ends

    with ControlPlane() as control:
        ends = asyncio.run(scenario(control))

    for module, (seconds, code, err) in ends.items():
        assert code == 0, err
        assert seconds < 2, f"{module} took {seconds:.1f} s"
        records = [json.loads(line) for line in err.splitlines()]
        messages = [record["message"] for record in records]
        after_the_signal = records[messages.index("The worker stops.") + 1 :]
        assert [r for r in after_the_signal if r["level"] != "INFO"] == [], module


if __name__ == "__main__":
    globals()[sys.argv[1]]()
