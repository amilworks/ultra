from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def start_with_stand_ins(tmp_path: Path, settings: str) -> tuple[list[str], dict[str, str]]:
    """Run the launcher in a copy of the repository's layout, with programs that do nothing.

    Returns the addresses it asked, and the environment it wrote for each process."""
    script = tmp_path / "ultra" / "scripts" / "restart_control_stack.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "restart_control_stack.sh", script)
    (tmp_path / "ultra" / ".env").write_text(settings, encoding="utf-8")
    programs = tmp_path / "bin"
    programs.mkdir()
    requests = tmp_path / "requests"
    for name, body in {
        "curl": f'echo "$2" >>"{requests}"; echo "{{}}"',
        **dict.fromkeys(("go", "pnpm", "screen"), "exit 0"),
    }.items():
        (programs / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (programs / name).chmod(0o755)

    subprocess.run(
        ["bash", str(script), "start"],
        env={
            "HOME": str(tmp_path),
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "ULTRA_STACK_START_NATS": "0",
            "ULTRA_STACK_USE_POSTGRES": "0",
        },
        check=True,
        capture_output=True,
        timeout=30,
    )
    state = tmp_path / "ultra" / ".tmp" / "control-stack"
    return requests.read_text(encoding="utf-8").splitlines(), {
        name: (state / f"run-ultra-main-{name}.env").read_text(encoding="utf-8")
        for name in ("control", "worker", "frontend")
    }


@pytest.mark.parametrize(
    ("settings", "listens_on", "reached_at"),
    [
        ((ROOT / ".env.example").read_text(encoding="utf-8"), "127.0.0.1:8000", "127.0.0.1:8000"),
        ("ULTRA_CONTROL_HTTP_ADDR=0.0.0.0:9123", "0.0.0.0:9123", "127.0.0.1:9123"),
        ("ULTRA_CONTROL_HTTP_ADDR=:9123", ":9123", "127.0.0.1:9123"),
        ("", "127.0.0.1:8000", "127.0.0.1:8000"),
    ],
    ids=[".env.example", "every address", "port only", "no .env"],
)
def test_every_part_uses_the_control_planes_address(tmp_path, settings, listens_on, reached_at):
    requests, environments = start_with_stand_ins(tmp_path, settings)

    assert f"export ULTRA_CONTROL_HTTP_ADDR={listens_on}\n" in environments["control"]
    assert f"http://{reached_at}/v1/health" in requests
    assert f"export ULTRA_CONTROL_BASE_URL=http://{reached_at}\n" in environments["worker"]
    assert f"export VITE_PROXY_API_TARGET=http://{reached_at}\n" in environments["frontend"]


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
    assert 'lsof -a -p "$pid" -d cwd' in text


def test_makefile_exposes_control_stack_operations():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "restart-control-stack:" in makefile
    assert "status-control-stack:" in makefile
    assert "stop-control-stack:" in makefile
