"""The systemd units, their example settings and the scripts that install them."""

import os
import re
import shlex
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
UNIT_DIR = ROOT / "deploy/systemd"
UNITS = sorted(path.name for path in UNIT_DIR.glob("*.service"))
CONTAINER_UNITS = [unit for unit in UNITS if "docker run" in (UNIT_DIR / unit).read_text()]
DEPLOY_SCRIPT = (ROOT / "scripts/deploy_ultra_control_stack.sh").read_text()


def unit_values(unit: str, key: str) -> list[str]:
    text = (UNIT_DIR / unit).read_text().replace("\\\n", " ")
    return [line.split("=", 1)[1] for line in text.splitlines() if line.startswith(f"{key}=")]


def example_settings(name: str) -> dict[str, str]:
    """The settings of an example file, as systemd hands them to a unit."""
    lines = (ROOT / "deploy/env" / f"{name}.example").read_text().splitlines()
    pairs = [line.split("=", 1) for line in lines if line and not line.startswith("#")]
    return {key: value.strip('"') for key, value in pairs}


def docker_arguments(unit: str, settings: dict[str, str], tmp_path: Path) -> list[str]:
    """Run a unit's start command with a stand-in for docker and return what it was given."""
    shell, flags, command = shlex.split(unit_values(unit, "ExecStart")[0])
    assert (shell, flags) == ("/bin/sh", "-lc")
    stand_in = tmp_path / "docker"
    stand_in.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stand_in.chmod(0o755)
    # systemd turns $$ into $ and leaves ${NAME:-default} to the shell.
    command = command.replace("$$", "$").replace("/usr/bin/docker", str(stand_in))
    result = subprocess.run(
        ["/bin/sh", "-c", command],
        env={"PATH": "/usr/bin:/bin", **settings},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def option_values(arguments: list[str], option: str) -> list[str]:
    return [value for name, value in pairwise(arguments) if name == option]


@pytest.mark.parametrize("unit", UNITS)
def test_every_settings_file_of_a_unit_has_an_example(unit: str) -> None:
    for value in unit_values(unit, "EnvironmentFile"):
        name = Path(value.lstrip("-")).name
        if name == "ultra-sandbox-image.env":
            assert name in DEPLOY_SCRIPT  # which writes it
            continue
        assert (ROOT / "deploy/env" / f"{name}.example").is_file(), name


@pytest.mark.parametrize("unit", UNITS)
def test_units_leave_defaults_to_a_shell(unit: str) -> None:
    # systemd itself does not know ${NAME:-default}: it would pass the text on.
    for key in ("ExecStartPre", "ExecStart", "ExecStop"):
        for value in unit_values(unit, key):
            assert ":-" not in value or value.startswith("/bin/sh -lc '"), value


@pytest.mark.parametrize("unit", CONTAINER_UNITS)
def test_container_units_start_with_their_example_settings(unit: str, tmp_path: Path) -> None:
    name = Path(unit_values(unit, "EnvironmentFile")[0].lstrip("-")).name
    arguments = docker_arguments(unit, example_settings(name), tmp_path)

    assert arguments[0] == "run"
    assert option_values(arguments, "--name") == [unit.removesuffix(".service")]
    assert not [argument for argument in arguments if "$" in argument]


def test_image_service_unit_names_the_program_it_runs(tmp_path: Path) -> None:
    arguments = docker_arguments("ultra-imgsvc.service", {}, tmp_path)

    assert option_values(arguments, "--entrypoint") == ["python"]
    assert arguments[arguments.index("ultra-image-service:current") + 1 :] == [
        *("-m", "ultra_deepagents.image_service"),
        *("--host", "0.0.0.0", "--port", "8090", "--workers", "12"),
    ]


@pytest.mark.parametrize(
    ("unit", "service", "settings_file", "compose_only", "unit_only"),
    [
        (
            "ultra-training-worker.service",
            "training-worker",
            "ultra-worker.env",
            {"ULTRA_TRAINING_NATS_URL"},
            {"ULTRA_CONTROL_NATS_URL", "HOME"},
        ),
        ("ultra-ngff.service", "ngff-service", "ultra-imgsvc.env", set(), set()),
    ],
)
def test_units_give_a_service_the_settings_that_compose_gives_it(
    unit: str,
    service: str,
    settings_file: str,
    compose_only: set[str],
    unit_only: set[str],
    tmp_path: Path,
) -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"][service]
    arguments = docker_arguments(unit, example_settings(settings_file), tmp_path)
    given = {value.split("=", 1)[0] for value in option_values(arguments, "-e")}

    assert given - unit_only == set(compose["environment"]) - compose_only
    assert unit_only <= given


@pytest.mark.parametrize(
    ("service", "unit", "seconds"),
    [
        ("postgres", "ultra-postgres.service", 100),
        ("control-plane", "ultra-control.service", 30),
        ("worker", "ultra-deepagents-worker.service", 30),
        ("worker", "ultra-deepagents-worker-node.service", 30),
        ("image-convert-worker", "ultra-image-convert-worker.service", 30),
        ("training-worker", "ultra-training-worker.service", 600),
    ],
)
def test_a_stop_gives_a_service_the_time_it_needs(
    service: str, unit: str, seconds: int, tmp_path: Path
) -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"][service]
    systemd_waits = int(unit_values(unit, "TimeoutStopSec")[0])

    assert compose["stop_grace_period"] == f"{seconds}s"
    if unit in CONTAINER_UNITS:
        arguments = docker_arguments(unit, {}, tmp_path)
        assert option_values(arguments, "--stop-timeout") == [str(seconds)]
        assert systemd_waits > seconds
    else:
        assert systemd_waits == seconds


def test_training_worker_runs_as_the_service_user(tmp_path: Path) -> None:
    unit = "ultra-training-worker.service"
    settings = example_settings("ultra-worker.env")
    arguments = docker_arguments(unit, settings, tmp_path)
    mounts = option_values(arguments, "-v")

    assert unit_values(unit, "User") == unit_values("ultra-control.service", "User")
    assert option_values(arguments, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    for folder in (settings["ULTRA_CONTROL_UPLOAD_ROOT"], settings["ULTRA_COMPUTE_SHARED_ROOT"]):
        assert f"{folder}:{folder}" in mounts


def test_compute_role_installs_restarts_and_checks_the_same_units() -> None:
    install = re.search(r'compute\)\n +units="(.+)"\n', DEPLOY_SCRIPT)
    restart, check = re.findall(r"for unit in (ultra-.+); do", DEPLOY_SCRIPT)
    assert install
    installed = [unit.removesuffix(".service") for unit in install[1].split()]

    assert installed == restart.split()
    assert ["ultra-imgsvc", *check.split()] == installed
    # Its restart waits for running jobs, and must not hold up the others.
    assert installed[-1] == "ultra-training-worker"


def test_deploy_builds_the_images_its_units_run(tmp_path: Path) -> None:
    builds = re.findall(r"^ +build_service_image (\S+) (\S+)$", DEPLOY_SCRIPT, re.MULTILINE)
    function = re.search(r"^build_service_image\(\) \{\n.*?^\}\n", DEPLOY_SCRIPT, re.M | re.S)
    assert function
    assert [image for image, _ in builds] == [
        "ultra-ngff-service:current",
        "ultra-training:current",
    ]

    calls = tmp_path / "calls"
    stand_in = tmp_path / "docker"
    stand_in.write_text(
        f'#!/bin/sh\n[ "$1" = image ] && echo "$FOUND_REVISION" || echo "$@" >> "{calls}"\n'
    )
    stand_in.chmod(0o755)
    for image, dockerfile in builds:
        assert (ROOT / "backend/deepagents_runtime" / dockerfile).is_file()
        for revision in ("this-release", "", "older-release"):
            subprocess.run(
                [
                    *("bash", "-euo", "pipefail", "-c"),
                    f"{function[0]}\nbuild_service_image {image} {dockerfile}",
                ],
                env={
                    "PATH": f"{tmp_path}:/usr/bin:/bin",
                    "FOUND_REVISION": revision,
                    "RELEASE_SHA": "this-release",
                    "DEEPAGENTS_DIR": "/release/runtime",
                },
                capture_output=True,
                check=True,
            )
        build = (
            "build --label org.opencontainers.image.revision=this-release "
            f"-f /release/runtime/{dockerfile} -t {image} /release/runtime"
        )
        assert calls.read_text().splitlines() == [build, build]
        calls.unlink()


def test_bootstrap_creates_the_layout_and_keeps_what_exists(tmp_path: Path) -> None:
    command = [
        str(ROOT / "scripts/bootstrap_production_host.sh"),
        *("--root", str(tmp_path / "ultra")),
        *("--local-root", str(tmp_path / "local")),
        *("--ultra-env", str(tmp_path / "etc/ultra-backend.env")),
    ]
    subprocess.run(command, check=True, capture_output=True)

    nats_config = tmp_path / "etc/nats-server.conf"
    assert nats_config.read_text() == (ROOT / "deploy/nats/nats-server.conf").read_text()
    for folder in ("ultra/releases", "ultra/shared/uploads", "local/deepagents/workspaces"):
        assert (tmp_path / folder).is_dir()

    nats_config.write_text("changed by the operator\n")
    subprocess.run(command, check=True, capture_output=True)
    assert nats_config.read_text() == "changed by the operator\n"


def test_servers_sign_in_with_workos() -> None:
    assert example_settings("ultra-backend.env")["ULTRA_CONTROL_AUTH_PROVIDER"] == "workos"
    for path in (ROOT / "deploy").rglob("*"):
        if path.is_file():
            text = path.read_text("utf-8", errors="replace")
            assert not re.search(r"DEV_ADMIN|DEV_AUTH|dev[ -]auth", text), path


def test_nats_runs_with_the_same_settings_everywhere(tmp_path: Path) -> None:
    unit = docker_arguments("ultra-nats.service", example_settings("nats.env"), tmp_path)
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["nats"]
    launcher = (ROOT / "scripts/restart_control_stack.sh").read_text()

    mounted = "/etc/nats/nats-server.conf"
    assert unit[-2:] == compose["command"] == ["-c", mounted]
    assert f"/etc/ultra/nats-server.conf:{mounted}:ro" in option_values(unit, "-v")
    assert f"./deploy/nats/nats-server.conf:{mounted}:ro" in compose["volumes"]
    assert f'"$ROOT/deploy/nats/nats-server.conf:{mounted}:ro"' in launcher
    # NATS reads the token as a setting: without the quotation marks, 1234 is a number.
    assert re.fullmatch(r'"\$\{.+\}"', compose["environment"]["ULTRA_NATS_TOKEN"])
