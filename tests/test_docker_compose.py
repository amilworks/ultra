"""The Docker stack of `make up`, and the targets that control it."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LISTENS_HERE = ("127.0.0.1:", "${ULTRA_BIND_ADDRESS:-127.0.0.1}:")


def services(name: str) -> dict[str, dict]:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("name", ["docker-compose.yml", "docker-compose.postgres.yml"])
def test_the_stack_listens_on_this_machine_unless_told_otherwise(name):
    ports = [port for service in services(name).values() for port in service.get("ports", [])]

    assert ports
    assert [port for port in ports if not port.startswith(LISTENS_HERE)] == []


@pytest.mark.parametrize("name", ["restart_control_stack.sh", "run_image_service.sh"])
def test_containers_of_the_scripts_listen_on_this_machine_unless_told_otherwise(name):
    script = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    ports = re.findall(r"""\s-p\s*["']?([^\s"']+:\d+)["'\s]""", script)

    assert ports
    assert [port for port in ports if not port.startswith(LISTENS_HERE)] == []


def test_every_service_starts_again_when_it_ends():
    policies = {
        name: service.get("restart") for name, service in services("docker-compose.yml").items()
    }

    # Only built here; the workers run the image.
    assert policies.pop("codeexec-sandbox") == "no"
    assert set(policies.values()) == {"unless-stopped"}, policies


def test_every_setting_of_the_stack_is_in_its_example():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    example = (ROOT / ".env.docker.example").read_text(encoding="utf-8")

    used = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", compose))
    assert used - set(re.findall(r"[A-Z][A-Z0-9_]+", example)) == set()


@pytest.mark.parametrize("settings", [".env.docker", ".env.docker.example"])
def test_every_target_of_the_stack_reads_the_same_settings(tmp_path, settings):
    shutil.copy(ROOT / "Makefile", tmp_path)
    (tmp_path / settings).touch()
    # The file of a stack that runs from source must not decide which stack `down` stops.
    (tmp_path / ".env").touch()
    targets = [
        "up",
        "up-detached",
        "down",
        "down-clean",
        "logs",
        "ps",
        "scale-workers",
        "roll-workers",
    ]

    commands = subprocess.run(
        ["make", "--no-print-directory", "--dry-run", *targets],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert len(commands) == len(targets)
    for command in commands:
        assert command.startswith(f"docker compose --env-file {settings} "), command


def test_the_stack_builds_the_sandbox_image_that_its_workers_run():
    stack = services("docker-compose.yml")

    built = stack["codeexec-sandbox"]["image"]
    assert stack["worker"]["environment"]["ULTRA_DEEPAGENTS_SANDBOX_IMAGE"] == built
    assert built == "${ULTRA_DEEPAGENTS_SANDBOX_IMAGE:-bisque-ultra-codeexec:py311}"
