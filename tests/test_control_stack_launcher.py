from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Listens on a port, and ends some seconds after it was asked to.
LISTENER = """
import signal, socket, sys, time

def stop(*_):
    time.sleep(float(sys.argv[2]))
    sys.exit()

signal.signal(signal.SIGTERM, stop)
server = socket.create_server(("127.0.0.1", int(sys.argv[1])))
while True:
    signal.pause()
"""


class Launcher:
    """The launcher in a copy of the repository's layout, with programs that do nothing."""

    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path
        self.repository = tmp_path / "ultra"
        self.script = self.repository / "scripts" / "restart_control_stack.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "restart_control_stack.sh", self.script)
        self.requests = tmp_path / "requests"
        self.requests.touch()
        self.programs = tmp_path / "bin"
        self.programs.mkdir()
        self.state = self.repository / ".tmp" / "control-stack"
        self.state.mkdir(parents=True)
        self.replace("curl", f'echo "$2" >>"{self.requests}"; echo "{{}}"')
        for name in ("go", "pnpm", "screen"):
            self.replace(name, "exit 0")

    def replace(self, program: str, body: str) -> None:
        (self.programs / program).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (self.programs / program).chmod(0o755)

    def run(self, command: str, settings: str) -> subprocess.CompletedProcess[str]:
        (self.repository / ".env").write_text(settings, encoding="utf-8")
        return subprocess.run(
            ["bash", str(self.script), command],
            env={
                "HOME": str(self.home),
                "PATH": f"{self.programs}{os.pathsep}{os.environ['PATH']}",
                "ULTRA_STACK_START_NATS": "0",
                "ULTRA_STACK_USE_POSTGRES": "0",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )

    def environment(self, process: str) -> str:
        """What the launcher wrote for one of its processes."""
        return (self.state / f"run-ultra-main-{process}.env").read_text(encoding="utf-8")


@pytest.fixture
def launcher(tmp_path):
    return Launcher(tmp_path)


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


@pytest.fixture
def listen():
    """Start programs that listen on a port; the test sees whether they survive."""
    started = []

    def start(port: int, folder: Path, stops_after: float = 0) -> subprocess.Popen[bytes]:
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-c", LISTENER, str(port), str(stops_after)]
        process = subprocess.Popen(command, cwd=folder)
        # A process that has ended still exists for the launcher until somebody waits for it.
        threading.Thread(target=process.wait, daemon=True).start()
        started.append(process)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return process
            except OSError:
                time.sleep(0.05)
        raise AssertionError(f"nothing listens on port {port}")

    yield start
    for process in started:
        process.kill()
        process.wait()


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", ""])
def test_every_part_uses_the_control_planes_address(launcher, host):
    api, web = free_port(), free_port()
    example = (ROOT / ".env.example").read_text(encoding="utf-8")

    result = launcher.run(
        "start", f"{example}ULTRA_CONTROL_HTTP_ADDR={host}:{api}\nFRONTEND_PORT={web}\n"
    )

    assert result.returncode == 0, result.stderr
    address = f"http://127.0.0.1:{api}"
    assert f"export ULTRA_CONTROL_HTTP_ADDR={host}:{api}\n" in launcher.environment("control")
    assert f"{address}/v1/health" in launcher.requests.read_text(encoding="utf-8").splitlines()
    assert f"export ULTRA_CONTROL_BASE_URL={address}\n" in launcher.environment("worker")
    assert f"export VITE_PROXY_API_TARGET={address}\n" in launcher.environment("frontend")


@pytest.mark.parametrize("taken", ["ULTRA_CONTROL_HTTP_ADDR", "FRONTEND_PORT"])
def test_a_port_of_another_program_stops_the_start_and_not_the_program(
    launcher, listen, tmp_path, taken
):
    ports = {"ULTRA_CONTROL_HTTP_ADDR": free_port(), "FRONTEND_PORT": free_port()}
    other = listen(ports[taken], tmp_path / "another program")

    result = launcher.run(
        "restart",
        f"ULTRA_CONTROL_HTTP_ADDR=127.0.0.1:{ports['ULTRA_CONTROL_HTTP_ADDR']}\n"
        f"FRONTEND_PORT={ports['FRONTEND_PORT']}\n",
    )

    assert result.returncode == 1
    assert f"Another program listens on port {ports[taken]}" in result.stderr
    assert taken in result.stderr
    assert other.poll() is None


@pytest.mark.skipif(shutil.which("lsof") is None, reason="the launcher finds processes with lsof")
def test_stop_ends_what_an_earlier_start_left_on_the_ports(launcher, listen):
    api, web = free_port(), free_port()
    control = listen(api, launcher.repository / "backend" / "controlplane")
    frontend = listen(web, launcher.repository / "frontend")

    result = launcher.run("stop", f"ULTRA_CONTROL_HTTP_ADDR=127.0.0.1:{api}\nFRONTEND_PORT={web}\n")

    assert result.returncode == 0, result.stderr
    assert control.wait(timeout=5) == 0
    assert frontend.wait(timeout=5) == 0


@pytest.mark.parametrize(("stops_after", "end"), [(2, 0), (600, -signal.SIGKILL)])
def test_stop_waits_for_a_worker_but_not_for_ever(launcher, listen, stops_after, end):
    worker = listen(free_port(), launcher.repository, stops_after)
    (launcher.state / "deepagents-worker.pid").write_text(f"{worker.pid}\n", encoding="utf-8")
    if stops_after > 30:
        launcher.replace("sleep", "exit 0")  # the 30 seconds pass at once

    result = launcher.run(
        "stop", f"ULTRA_CONTROL_HTTP_ADDR=127.0.0.1:{free_port()}\nFRONTEND_PORT={free_port()}\n"
    )

    assert result.returncode == 0, result.stderr
    assert worker.wait(timeout=5) == end


def test_stop_believes_a_pid_file_only_about_a_process_of_this_checkout(launcher, listen, tmp_path):
    worktree = launcher.repository / ".worktrees" / "another"
    subprocess.run(["git", "init", "--quiet", str(worktree)], check=True)
    worker = listen(free_port(), launcher.repository / "backend" / "deepagents_runtime")
    others = [
        listen(free_port(), tmp_path / "another program"),
        listen(free_port(), worktree / "backend" / "controlplane"),
    ]
    pid_files = [
        launcher.state / f"{name}.pid" for name in ("deepagents-worker", "frontend", "control")
    ]
    for file, process in zip(pid_files, [worker, *others], strict=True):
        file.write_text(f"{process.pid}\n", encoding="utf-8")

    result = launcher.run(
        "stop", f"ULTRA_CONTROL_HTTP_ADDR=127.0.0.1:{free_port()}\nFRONTEND_PORT={free_port()}\n"
    )

    assert result.returncode == 0, result.stderr
    assert worker.wait(timeout=5) == 0
    assert [process.poll() for process in others] == [None, None]
    assert not any(file.exists() for file in pid_files)


def test_stop_goes_on_when_a_process_ends_while_it_looks(launcher):
    gone = 2**22 + 1  # above every process ID of Linux and macOS
    launcher.replace("ps", f"echo '{gone} python -m ultra_deepagents.nats_worker'")

    result = launcher.run(
        "stop", f"ULTRA_CONTROL_HTTP_ADDR=127.0.0.1:{free_port()}\nFRONTEND_PORT={free_port()}\n"
    )

    assert result.returncode == 0, result.stdout


def test_control_stack_launcher_runs_durable_go_nats_postgres_path():
    script = ROOT / "scripts" / "restart_control_stack.sh"

    assert script.exists(), "production-like Go/NATS/Postgres launcher is missing"
    assert os.access(script, os.X_OK), "launcher must be executable"

    text = script.read_text(encoding="utf-8")
    for required in [
        "ULTRA_CONTROL_DATABASE_URL",
        "ULTRA_CONTROL_NATS_URL",
        "go run ./cmd/ultra-control migrate",
        "go run ./cmd/ultra-control",
        "python -m ultra_deepagents.nats_worker",
        "pnpm exec vite",
        "store_backend",
        "postgres",
    ]:
        assert required in text


def test_control_stack_launcher_tolerates_existing_named_postgres_container():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "docker inspect bisque-ultra-postgres" in text
    assert "docker start bisque-ultra-postgres" in text
    assert "CREATE DATABASE" in text


def test_control_stack_launcher_keeps_background_services_alive_after_exit():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "screen -dmS" in text
    assert "nohup" in text


def test_control_stack_launcher_does_not_serialize_secrets_into_executable_runner():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert 'env_file="$STATE_DIR/run-$session_name.env"' in text
    assert "umask 077" in text
    assert "printf 'export %s=%q\\n'" in text
    assert "printf 'source %q\\n' \"$env_file\"" in text
    assert "printf 'rm -f %q\\n' \"$env_file\"" in text
    assert 'chmod 0600 "$env_file"' in text
    assert 'chmod 0700 "$runner"' in text
    assert 'chmod +x "$runner"' not in text


def test_control_stack_launcher_uses_long_model_idle_watchdog():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS:-3600" in text
    assert "ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS:-240" not in text


def test_control_stack_launcher_defaults_deepagents_worker_to_vllm_capacity():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY:-64" in text
    assert "ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY:-2" not in text


def test_control_stack_launcher_has_finite_local_sandbox_defaults():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert 'ULTRA_DEEPAGENTS_SANDBOX_CPUS="${ULTRA_DEEPAGENTS_SANDBOX_CPUS:-2}"' in text
    assert 'ULTRA_DEEPAGENTS_SANDBOX_MEMORY="${ULTRA_DEEPAGENTS_SANDBOX_MEMORY:-4g}"' in text
    assert (
        'ULTRA_DEEPAGENTS_SANDBOX_PIDS_LIMIT="${ULTRA_DEEPAGENTS_SANDBOX_PIDS_LIMIT:-512}"' in text
    )
    assert (
        'ULTRA_DEEPAGENTS_SANDBOX_OUTPUT_LIMIT_BYTES="${ULTRA_DEEPAGENTS_SANDBOX_OUTPUT_LIMIT_BYTES:-52428800}"'
        in text
    )


def test_control_stack_launcher_reports_model_endpoint_health():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "check_model_endpoint" in text
    assert "Model endpoint responding" in text
    assert "WARNING: model endpoint not responding" in text


def test_control_stack_launcher_stops_legacy_screen_sessions_by_full_id():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "awk '{print $1}'" in text
    assert 'screen -S "$screen_session" -X quit' in text


def test_control_stack_launcher_stops_stale_repo_worker_processes():
    script = ROOT / "scripts" / "restart_control_stack.sh"
    text = script.read_text(encoding="utf-8")

    assert "kill_repo_python_module" in text
    assert '"ultra_deepagents.nats_worker"' in text
    assert 'lsof -a -p "$1" -d cwd' in text


def test_makefile_exposes_control_stack_operations():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "restart-control-stack:" in makefile
    assert "status-control-stack:" in makefile
    assert "stop-control-stack:" in makefile
