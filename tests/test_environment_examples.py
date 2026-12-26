"""The programs and the example files name the same settings."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = (
    ROOT / ".env.example",
    ROOT / ".env.docker.example",
    *sorted((ROOT / "deploy" / "env").glob("*.example")),
)
SETTING = (
    r"(?:ULTRA|OPENAI|QWEN_VLM|BISQUE|PRAIRIE_FIXED|YOLOV5|RUN_STORE|ARTIFACT|UPLOAD_STORE"
    r"|SESSION_UPLOAD)_[A-Z0-9_]+"
)

# Strings of that shape in the programs that are not settings.
NOT_SETTINGS = {
    "ULTRA_IMAGE",  # a stream in NATS
    "ULTRA_RUNS",  # a stream in NATS
    "ULTRA_RARESPOT_SERVING",  # given to the detector by the worker of a run
    "YOLOV5_CONFIG_DIR",  # given to YOLOv5, not read
}
# Read, but not for anybody to set.
NOT_OFFERED = {
    "ULTRA_CONTROL_ALLOW_DEV_AUTH_IN_PRODUCTION",  # docker-compose.yml has it for the local stack
    "ULTRA_CONTROL_NATS_DATA_AGENT_JOBS_SUBJECT",  # an old name, which the control plane refuses
    "ULTRA_DEEPAGENTS_WORKER_DURABLE",  # an old name, which the chat worker refuses
}
READ_BY_OTHERS = {"CUDA_VISIBLE_DEVICES"}

CONTROL_PLANE = ("backend/controlplane", "*.go")
WORKERS = ("backend/deepagents_runtime/src", "*.py")


def test_every_setting_that_a_program_reads_is_in_an_example():
    settings = {
        name
        for name in constants_in_programs() - NOT_SETTINGS - NOT_OFFERED
        if re.fullmatch(rf"{SETTING}|ENVIRONMENT|TZ", name)
        # The control plane's tests have settings of their own, see its README.
        and not name.startswith("ULTRA_CONTROL_TEST_")
    }

    undocumented = settings - words(EXAMPLES)

    assert not undocumented, (
        "Add these to an example file, under 'Rarely needed' in .env.example when nobody "
        f"has to change them: {sorted(undocumented)}"
    )


def test_every_setting_in_an_example_is_read():
    documented = set()
    for path in EXAMPLES:
        text = path.read_text(encoding="utf-8")
        documented.update(re.findall(rf"\b{SETTING}(?<!_)\b", text))
        documented.update(re.findall(r"^(?:#\s*)?([A-Z][A-Z0-9_]*)=", text, re.MULTILINE))

    unread = documented - constants_in_programs() - words(deployment_files()) - READ_BY_OTHERS

    assert not unread, f"Nothing reads these; remove them or correct the name: {sorted(unread)}"


def test_the_control_plane_and_its_workers_name_subjects_and_queues_alike():
    """They meet in NATS. With two names for one of them, setting only one parts the two sides."""
    control, workers = (
        {
            name
            for name in constants
            if re.fullmatch(r"ULTRA_CONTROL_NATS_\w+_(SUBJECT|DURABLE)", name)
        }
        for constants in (constants_in(CONTROL_PLANE) - NOT_OFFERED, constants_in(WORKERS))
    )

    assert control == workers


def constants_in_programs() -> set[str]:
    return constants_in(
        CONTROL_PLANE,
        WORKERS,
        ("backend/deepagents_runtime/scripts", "*.py"),
        ("backend/deepagents_runtime/tools", "*.py"),
        ("services", "*.py"),
    )


def constants_in(*sources: tuple[str, str]) -> set[str]:
    """Strings in capitals that stand alone in the Go and Python sources."""
    return {
        name
        for folder, pattern in sources
        for path in (ROOT / folder).rglob(pattern)
        if not path.name.endswith("_test.go")
        for name in re.findall(r"""["']([A-Z][A-Z0-9_]*)["']""", path.read_text(encoding="utf-8"))
    }


def deployment_files() -> Iterable[Path]:
    """Scripts, containers, units and templates, which read settings as well."""
    for pattern in (
        "docker-compose*.yml",
        "*/Dockerfile*",
        "*/*/Dockerfile*",
        "Makefile",
        "scripts/*",
        "deploy/**/*",
        "frontend/vite.config.ts",
    ):
        yield from (path for path in ROOT.glob(pattern) if path.is_file() and path not in EXAMPLES)


def words(paths: Iterable[Path]) -> set[str]:
    return {
        word
        for path in paths
        for word in re.findall(r"\b[A-Z][A-Z0-9_]*\b", path.read_text("utf-8", errors="replace"))
    }
