import asyncio
import base64
import concurrent.futures
import errno
import io
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from ultra_deepagents.code_execution import cleanup, docker
from ultra_deepagents.code_execution.cleanup import (
    cleanup_expired_code_workspaces,
    reap_orphaned_sandbox_containers,
    stop_sandbox_container,
)
from ultra_deepagents.code_execution.docker import DockerSandboxBackend, DockerSandboxConfig
from ultra_deepagents.code_execution.paths import resolve_workspace_file
from ultra_deepagents.code_execution.progress import set_execute_progress_sink
from ultra_deepagents.run_folders import PRIVATE_FOLDER, private_run_folder
from worker_stand_ins import Docker, until


@pytest.fixture
def containers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Docker:
    stand_in = Docker(tmp_path)
    monkeypatch.setenv("PATH", f"{stand_in.path}{os.pathsep}{os.environ['PATH']}")
    return stand_in


def _sandbox(tmp_path: Path, timeout_seconds: int = 21600) -> DockerSandboxBackend:
    return DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="sandbox:test", timeout_seconds=timeout_seconds),
    )


def _container_name(containers: Docker) -> str:
    [arguments] = containers.calls("run")
    return arguments.split("--name ")[1].split()[0]


def _rfc3339(epoch: float) -> str:
    """Docker-style RFC3339 UTC timestamp (trailing Z) for a given epoch second."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _fake_docker(stopped, running, inspect_map, removed_calls):
    """A subprocess.run stand-in that emulates docker ps/inspect/rm for the reaper."""

    def fake_run(cmd, *, capture_output, text, timeout, check):
        assert cmd[0] == "docker"
        sub = cmd[1]
        if sub == "ps":
            # The label filter is the multi-tenant safety boundary — assert it is ALWAYS present.
            assert "label=ultra.sandbox=1" in cmd
            if "-a" in cmd:
                assert "status=exited" in cmd and "status=created" in cmd and "status=dead" in cmd
                return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(stopped) + "\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(running) + "\n", stderr="")
        if sub == "inspect":
            cid = cmd[-1]
            started, cap = inspect_map[cid]
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{started}\t{cap}\n", stderr="")
        if sub == "rm":
            removed_calls.append((cmd[-1], "-f" in cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout=cmd[-1] + "\n", stderr="")
        raise AssertionError(f"unexpected docker subcommand: {sub}")

    return fake_run


def test_resolve_workspace_file_rejects_paths_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    assert resolve_workspace_file(workspace, "/workspace/plots/a.png") == workspace / "plots/a.png"
    assert resolve_workspace_file(workspace, "plots/a.png") == workspace / "plots/a.png"
    with pytest.raises(ValueError, match="outside /workspace"):
        resolve_workspace_file(workspace, "/etc/passwd")
    with pytest.raises(ValueError, match="outside /workspace"):
        resolve_workspace_file(workspace, "../secret.txt")


def test_resolve_docker_image_id_returns_and_caches_immutable_id(
    monkeypatch: pytest.MonkeyPatch,
):
    image_id = "sha256:" + "c" * 64
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs == {
            "capture_output": True,
            "text": True,
            "timeout": 15,
            "check": False,
        }
        return subprocess.CompletedProcess(command, 0, stdout=image_id + "\n", stderr="")

    docker._reset_docker_image_id_cache_for_tests()
    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    try:
        assert docker.resolve_docker_image_id("sandbox:release") == image_id
        assert docker.resolve_docker_image_id("sandbox:release") == image_id
    finally:
        docker._reset_docker_image_id_cache_for_tests()

    assert calls == [
        ["docker", "image", "inspect", "--format={{.Id}}", "sandbox:release"]
    ]


def test_resolve_docker_image_id_single_flights_concurrent_cold_tag_resolution(
    monkeypatch: pytest.MonkeyPatch,
):
    first_id = "sha256:" + "1" * 64
    second_id = "sha256:" + "2" * 64
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        _ = kwargs
        calls += 1
        call_id = first_id if calls == 1 else second_id
        time.sleep(0.05)
        return subprocess.CompletedProcess(command, 0, stdout=call_id + "\n", stderr="")

    docker._reset_docker_image_id_cache_for_tests()
    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(docker.resolve_docker_image_id, ["mutable:tag"] * 2))
    finally:
        docker._reset_docker_image_id_cache_for_tests()

    assert results == [first_id, first_id]
    assert calls == 1


def test_docker_sandbox_command_enforces_isolation_and_limits(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="ultra-agent-sandbox:test",
            cpus=1.5,
            memory="2g",
            pids_limit=128,
            shm_size="8g",
            gpus="all",
            timeout_seconds=9,
            output_limit_bytes=4096,
        ),
    )

    command = backend.build_docker_command("python analysis.py")

    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert "--network" in command
    assert command[command.index("--network") + 1] == "none"
    assert "--cpus" in command
    assert command[command.index("--cpus") + 1] == "1.5"
    assert "--memory" in command
    assert command[command.index("--memory") + 1] == "2g"
    assert "--pids-limit" in command
    assert command[command.index("--pids-limit") + 1] == "128"
    assert "--shm-size" in command
    assert command[command.index("--shm-size") + 1] == "8g"
    assert "--gpus" in command
    assert command[command.index("--gpus") + 1] == "all"
    assert "--cap-drop" in command
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in command
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    assert "--read-only" in command
    assert "--tmpfs" in command
    assert command[command.index("--tmpfs") + 1] == "/tmp:rw,nosuid,nodev,size=512m"
    assert "--workdir" in command
    assert command[command.index("--workdir") + 1] == "/workspace"
    # HOME/TMPDIR and library caches redirect writes onto the writable, disk-backed
    # /workspace mount (rootfs is read-only; /tmp is a small RAM-backed tmpfs).
    assert "--env" in command
    assert "HOME=/workspace" in command
    assert "USER=ultra" in command
    assert "TMPDIR=/workspace/.tmp" in command
    assert "NUMBA_CACHE_DIR=/workspace/.cache/numba" in command
    assert (tmp_path / "workspace" / ".tmp").is_dir()
    assert (tmp_path / "workspace" / ".cache" / "numba").is_dir()
    assert "ultra-agent-sandbox:test" in command
    assert command[-3:] == ["bash", "-lc", "python analysis.py"]


def test_docker_sandbox_rejects_numba_cache_symlink_without_chmodding_target(
    tmp_path: Path,
):
    workspace = tmp_path / "workspace"
    cache = workspace / ".cache"
    cache.mkdir(parents=True)
    outside = tmp_path / "outside-numba-cache"
    outside.mkdir(mode=0o700)
    (cache / "numba").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="unsafe workspace cache directory"):
        DockerSandboxBackend(
            workspace_dir=workspace,
            config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
        )

    assert (os.stat(outside).st_mode & 0o777) == 0o700


def test_docker_sandbox_rejects_matplotlibrc_symlink_without_overwriting_target(
    tmp_path: Path,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside-config"
    outside.write_text("keep me", encoding="utf-8")
    (workspace / "matplotlibrc").symlink_to(outside)

    with pytest.raises(ValueError, match="unsafe workspace configuration file"):
        DockerSandboxBackend(
            workspace_dir=workspace,
            config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
        )

    assert outside.read_text(encoding="utf-8") == "keep me"


def test_docker_sandbox_can_disable_no_new_privileges_for_snap_docker(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", no_new_privileges=False),
    )

    command = backend.build_docker_command("python analysis.py")

    assert "--security-opt" not in command
    assert "--cap-drop" in command
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert "--read-only" in command
    assert "--network" in command
    assert command[command.index("--network") + 1] == "none"


def test_docker_sandbox_omits_resource_limits_when_unset(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="ultra-agent-sandbox:test",
            cpus=0,
            memory="",
            pids_limit=0,
            timeout_seconds=0,
            output_limit_bytes=0,
        ),
    )

    command = backend.build_docker_command("python train.py")

    assert "--cpus" not in command
    assert "--memory" not in command
    assert "--pids-limit" not in command
    # shm/gpu are opt-in: a --gpus flag on a non-GPU daemon makes `docker run` fail, so it
    # must never appear unless explicitly configured.
    assert "--shm-size" not in command
    assert "--gpus" not in command
    # HOME/TMPDIR and the Numba cache are always set (rootfs robustness), independent
    # of resource caps.
    assert "HOME=/workspace" in command
    assert "TMPDIR=/workspace/.tmp" in command
    assert "NUMBA_CACHE_DIR=/workspace/.cache/numba" in command
    assert command[-3:] == ["bash", "-lc", "python train.py"]


def test_docker_sandbox_honors_tool_timeout_when_admin_timeout_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A per-call hint bounds the call even with no admin ceiling (floored)."""
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: int | None,
        **_options,
    ) -> subprocess.CompletedProcess[str]:
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", timeout_seconds=0),
    )

    result = backend.execute("python train.py", timeout=7)

    # 7 is below the safety floor, so the floor applies — not None, and not 7.
    assert captured["timeout"] == docker._MIN_REQUESTED_TIMEOUT_SECONDS
    assert result.exit_code == 0
    assert result.output == "ok"


def test_docker_sandbox_tool_timeout_shrinks_admin_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The traced regression (run_10bb3712): a call that declared timeout=120
    ran until the multi-hour admin ceiling because the hint was ignored. The
    hint must SHRINK the bound; extension stays impossible (next test)."""
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: int | None,
        **_options,
    ) -> subprocess.CompletedProcess[str]:
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", timeout_seconds=21600),
    )

    result = backend.execute("python verify.py", timeout=120)

    assert captured["timeout"] == 120
    assert result.exit_code == 0


def test_docker_sandbox_admin_timeout_still_caps_large_tool_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Extension remains impossible: the ceiling is the security boundary."""
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: int | None,
        **_options,
    ) -> subprocess.CompletedProcess[str]:
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", timeout_seconds=1800),
    )

    result = backend.execute("python train.py", timeout=999999)

    assert captured["timeout"] == 1800
    assert result.exit_code == 0


def test_resolve_execute_timeout_contract():
    resolve = docker.resolve_execute_timeout
    floor = docker._MIN_REQUESTED_TIMEOUT_SECONDS
    # shrink-only: a sane hint below the ceiling wins
    assert resolve(120, 21600) == 120
    # extension impossible
    assert resolve(999999, 1800) == 1800
    # tiny/typo'd hints raise to the floor rather than zeroing the call
    assert resolve(1, 21600) == floor
    # absent/zero/garbage hints fall back to the ceiling alone
    assert resolve(None, 1800) == 1800
    assert resolve(0, 1800) == 1800
    assert resolve("soon", 1800) == 1800
    # no ceiling: hint still bounds (floored); no hint means unbounded
    assert resolve(7, 0) == floor
    assert resolve(None, 0) == 0


def test_sandbox_concurrency_cap_returns_busy_when_saturated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    slots = docker.command_slots(1)
    assert slots.acquire(timeout=1)  # occupy the only slot

    def _must_not_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run must not be called when the sandbox is saturated")

    monkeypatch.setattr(docker.subprocess, "run", _must_not_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="ultra-agent-sandbox:test", max_concurrency=1, queue_timeout_seconds=0.05
        ),
    )
    try:
        result = backend.execute("python train.py")
    finally:
        slots.release()

    assert result.exit_code == docker._SANDBOX_BUSY_EXIT_CODE
    assert "capacity" in result.output.lower()


def test_sandbox_concurrency_cap_releases_slot_between_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fake_run(command, **_options):
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="ultra-agent-sandbox:test", max_concurrency=1, queue_timeout_seconds=1
        ),
    )

    # A cap of 1 must still allow back-to-back runs: the slot is released after each.
    first = backend.execute("python a.py")
    second = backend.execute("python b.py")

    assert first.exit_code == 0
    assert second.exit_code == 0


def test_docker_sandbox_streams_throttled_execute_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    progress_events: list[dict[str, object]] = []

    class FakeProcess:
        stdout = io.StringIO("condition 1 ok\ncondition 2 ok\ncondition 3 ok\n")
        stderr = io.StringIO("")
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            raise AssertionError("completed fake process must not be killed")

    def fake_popen(command, *, stdout, stderr, text, bufsize):
        assert stdout is subprocess.PIPE
        assert stderr is subprocess.PIPE
        assert text is True
        assert bufsize == 1
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="ultra-agent-sandbox:test", timeout_seconds=60, progress_interval_seconds=999
        ),
        progress_callback=progress_events.append,
    )

    result = backend.execute("python run_full_experiment.py")

    assert result.exit_code == 0
    assert result.output == "condition 1 ok\ncondition 2 ok\ncondition 3 ok\n"
    assert len(progress_events) == 2
    assert progress_events[0]["text"] == "condition 1 ok"
    assert progress_events[0]["stream"] == "stdout"
    assert progress_events[0]["progress_index"] == 1
    assert progress_events[1]["text"] == "condition 3 ok"
    assert progress_events[1]["suppressed_line_count"] == 1
    assert progress_events[1]["progress_index"] == 2


def test_unlimited_output_limit_does_not_truncate():
    output, truncated = docker._truncate_output("x" * 1_000_000, 0)

    assert output == "x" * 1_000_000
    assert truncated is False


def test_docker_sandbox_rejects_recursive_root_globs_before_launch(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
    )

    unsafe = "python3 -c \"import glob; glob.glob('/**/*wetland*', recursive=True)\""
    violation = docker.validate_sandbox_command(unsafe)
    result = backend.execute(unsafe)

    assert violation is not None
    assert result.exit_code == 126
    assert "Recursive searches must stay under /workspace" in result.output


def test_docker_sandbox_rejects_shell_timeout_wrappers_before_launch(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
    )

    unsafe = "cd /workspace && timeout 200 python3 train.py"
    violation = docker.validate_sandbox_command(unsafe)
    result = backend.execute(unsafe)

    assert violation is not None
    assert result.exit_code == 126
    assert "Do not wrap sandbox commands with shell timeout" in result.output


def test_docker_sandbox_allows_workspace_scoped_recursive_searches():
    assert docker.validate_sandbox_command("find /workspace -name '*.csv'") is None
    assert (
        docker.validate_sandbox_command(
            "python3 -c \"import glob; glob.glob('/workspace/**/*.csv', recursive=True)\""
        )
        is None
    )


def _encoded_glob_command(path: str, pattern: str) -> str:
    """Mirror the deepagents ls/glob backend tool, which base64-encodes its path and
    pattern into the generated python so the literals never appear in the command."""
    enc_path = base64.b64encode(path.encode()).decode()
    enc_pattern = base64.b64encode(pattern.encode()).decode()
    return (
        'python3 -c "'
        "import glob, os, base64; "
        f"path = base64.b64decode('{enc_path}').decode('utf-8'); "
        f"pattern = base64.b64decode('{enc_pattern}').decode('utf-8'); "
        "os.chdir(path); "
        'print(sorted(glob.glob(pattern, recursive=True)))"'
    )


def test_docker_sandbox_rejects_base64_encoded_root_globs_before_launch(tmp_path: Path):
    """The two prod hangs were `glob('**/*', path='/')` issued by the deepagents tool,
    which base64-encodes its args — so the literal `/**` regex never saw it. The guard
    must decode the literals and reject the root-anchored recursive walk before launch."""
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
    )

    for path, pattern in (("/", "**/*"), ("/", "**/detections.csv"), ("/opt", "**/*.pt")):
        unsafe = _encoded_glob_command(path, pattern)
        violation = docker.validate_sandbox_command(unsafe)
        result = backend.execute(unsafe)
        assert violation is not None, (path, pattern)
        assert result.exit_code == 126
        assert "Recursive searches must stay under /workspace" in result.output

    # A root-anchored recursive pattern in a single literal ("/**/*") is caught too.
    rooted = _encoded_glob_command("/workspace", "/**/*.csv")
    assert docker.validate_sandbox_command(rooted) is not None


def test_docker_sandbox_allows_base64_encoded_workspace_globs():
    # The same tool scoped to the run's own mounts must still pass unblocked.
    assert docker.validate_sandbox_command(_encoded_glob_command("/workspace", "**/*.csv")) is None
    assert docker.validate_sandbox_command(_encoded_glob_command("/outputs", "**/*.png")) is None
    assert (
        docker.validate_sandbox_command(_encoded_glob_command("/workspace/run", "**/*.json"))
        is None
    )


def test_docker_sandbox_upload_and_download_use_workspace_paths(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
    )

    upload = backend.upload_files([("/workspace/data/result.csv", b"x,y\n1,2\n")])[0]
    download = backend.download_files(["data/result.csv"])[0]

    assert upload.error is None
    assert download.error is None
    assert download.content == b"x,y\n1,2\n"


def test_the_model_reads_and_writes_through_a_link_that_stays_in_the_workspace(tmp_path: Path):
    backend = _sandbox(tmp_path)
    workspace = tmp_path / "workspace"
    (workspace / "results").mkdir()
    (workspace / "results" / "first.csv").write_bytes(b"old")
    (workspace / "latest.csv").symlink_to("results/first.csv")

    [written] = backend.upload_files([("/workspace/latest.csv", b"new")])
    [read] = backend.download_files(["/workspace/latest.csv"])

    assert (written.error, read.content) == (None, b"new")
    assert (workspace / "latest.csv").is_symlink()
    assert (workspace / "results" / "first.csv").read_bytes() == b"new"


def test_writing_a_file_starts_no_container(tmp_path: Path, containers: Docker):
    backend = _sandbox(tmp_path, timeout_seconds=1)

    answers = [
        backend.write("/workspace/pkg/first.py", "x = 1\n"),
        asyncio.run(backend.awrite("/workspace/pkg/second.py", "x = 2\n")),
        backend.write("/etc/hosts", "no"),
    ]

    assert [answer.path for answer in answers] == [
        "/workspace/pkg/first.py",
        "/workspace/pkg/second.py",
        None,
    ]
    assert answers[2].error == "Failed to write file '/etc/hosts': permission_denied"
    assert (tmp_path / "workspace" / "pkg" / "first.py").read_text() == "x = 1\n"
    assert (tmp_path / "workspace" / "pkg" / "second.py").read_text() == "x = 2\n"
    assert containers.calls("run") == []


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_the_model_replaces_a_long_part_of_a_file(tmp_path: Path, line_end: str):
    backend = _sandbox(tmp_path)
    report = tmp_path / "workspace" / "report.html"
    # The library hands texts of more than 50 KB over in files. The model reads every line end
    # as \n.
    long = "<p>One of many paragraphs of a report</p>\n" * 2000
    first, second = "<p>First</p>\n<p>try</p>\n", "<p>Second</p>\n<p>try</p>\n"
    report.write_text(f"<h1>Title</h1>\n{long}<p>End</p>\n", newline=line_end)

    shorter = backend.edit("/workspace/report.html", long, first)
    longer = asyncio.run(backend.aedit("/workspace/report.html", first, second + long))

    assert (shorter.error, shorter.path, shorter.occurrences) == (None, "/workspace/report.html", 1)
    assert (longer.error, longer.path, longer.occurrences) == (None, "/workspace/report.html", 1)
    written = f"<h1>Title</h1>\n{second}{long}<p>End</p>\n"
    assert report.read_bytes().decode() == written.replace("\n", line_end)


def test_the_model_reads_why_a_long_part_cannot_be_replaced(tmp_path: Path):
    backend = _sandbox(tmp_path)
    workspace = tmp_path / "workspace"
    long = "a line of text\n" * 4000
    (workspace / "twice.txt").write_text(f"{long}between\n{long}")
    (workspace / "picture.png").write_bytes(b"\x89PNG")

    def reason(name: str, old: str = long, **options: bool) -> str:
        answer = backend.edit(f"/workspace/{name}", old, "", **options)
        assert (answer.path is None) == (answer.error is not None)
        return (answer.error or "").replace(old, "<text>")

    assert reason("gone.txt") == "Error editing file '/workspace/gone.txt': file_not_found"
    assert reason("picture.png") == "Error: File '/workspace/picture.png' is not a text file"
    assert reason("twice.txt", long + "x") == "Error: String not found in file: '<text>'"
    assert "appears 2 times in file" in reason("twice.txt")
    assert (workspace / "twice.txt").read_text() == f"{long}between\n{long}"
    assert reason("twice.txt", replace_all=True) == ""
    assert (workspace / "twice.txt").read_text() == "between\n"


def test_a_script_stays_executable_when_the_model_writes_it_again(tmp_path: Path):
    backend = _sandbox(tmp_path)
    script = tmp_path / "workspace" / "run.sh"
    script.write_text("exit 1")
    script.chmod(0o755)

    [answer] = backend.upload_files([("/workspace/run.sh", b"exit 0")])

    assert answer.error is None
    assert (script.read_text(), script.stat().st_mode & 0o777) == ("exit 0", 0o755)


@pytest.mark.parametrize(
    ("path", "read", "written"),
    [
        ("/workspace/gone.csv", "file_not_found", None),
        ("/workspace/folder", "not_a_file", "is_directory"),
        ("/workspace", "not_a_file", "is_directory"),
        ("/workspace/circle", "file_not_found", None),
        ("/workspace/outside.csv", "permission_denied", "permission_denied"),
        ("/etc/hosts", "permission_denied", "permission_denied"),
        (
            "/workspace/file/a.csv",
            "file_not_found",
            f"[Errno {errno.ENOTDIR}] Not a directory: 'file/a.csv'",
        ),
    ],
)
def test_the_model_reads_why_a_file_cannot_be_read_or_written(
    tmp_path: Path, path: str, read: str, written: str | None
):
    backend = _sandbox(tmp_path)
    workspace = tmp_path / "workspace"
    (workspace / "folder").mkdir()
    (workspace / "file").write_bytes(b"")
    (workspace / "circle").symlink_to("circle")
    (workspace / "outside.csv").symlink_to(tmp_path / "outside.csv")

    assert backend.download_files([path])[0].error == read
    assert backend.upload_files([(path, b"new")])[0].error == written


def test_cleanup_expired_code_workspaces_removes_old_run_dirs(tmp_path: Path):
    # Live layout is flat: <workspace_root>/<run_id> per run.
    old_run = tmp_path / "old-run"
    fresh_run = tmp_path / "fresh-run"
    old_run.mkdir(parents=True)
    fresh_run.mkdir(parents=True)
    (old_run / "plot.png").write_bytes(b"old")
    (fresh_run / "plot.png").write_bytes(b"fresh")
    old_mtime = 100.0
    fresh_mtime = 1_000.0
    os.utime(old_run, (old_mtime, old_mtime))
    os.utime(fresh_run, (fresh_mtime, fresh_mtime))

    removed = cleanup_expired_code_workspaces(
        root_dir=tmp_path,
        retention_seconds=100,
        now_seconds=1_000,
    )

    assert old_run in removed
    assert not old_run.exists()
    assert fresh_run.exists()


def test_clean_up_removes_what_a_killed_worker_had_not_finished(tmp_path: Path):
    kept, expired = [], []
    for root in (tmp_path / "workspaces", tmp_path / "artifacts"):
        for name, age, folders in (("old", 200, expired), ("new", 10, kept)):
            folder = root / PRIVATE_FOLDER / name
            folder.mkdir(parents=True)
            (folder / "half.bin").write_bytes(b"half")
            os.utime(folder, (1_000 - age, 1_000 - age))
            folders.append(folder)
        os.utime(root / PRIVATE_FOLDER, (1.0, 1.0))
    outputs = tmp_path / "artifacts" / "old-run"
    outputs.mkdir()
    os.utime(outputs, (1.0, 1.0))

    removed = cleanup_expired_code_workspaces(
        root_dir=tmp_path / "workspaces",
        other_roots=(tmp_path / "artifacts", tmp_path / "missing"),
        retention_seconds=100,
        now_seconds=1_000,
    )

    assert removed == expired
    assert not any(folder.exists() for folder in expired)
    assert all(folder.exists() for folder in (*kept, outputs))


def test_the_clean_up_logs_once_what_it_cannot_remove(tmp_path: Path, monkeypatch, caplog):
    answers = {
        "run-1": PermissionError("results"),
        "run-2": PermissionError("models"),
        "run-3": FileNotFoundError("Another worker removes it too"),
    }
    for name in answers:
        (tmp_path / name).mkdir()
        os.utime(tmp_path / name, (1.0, 1.0))

    def rmtree(folder: Path) -> None:
        raise answers[folder.name]

    monkeypatch.setattr(cleanup.shutil, "rmtree", rmtree)

    assert cleanup_expired_code_workspaces(root_dir=tmp_path, retention_seconds=60) == []

    [record] = caplog.records
    assert (record.count, record.example) == (2, f"{tmp_path / 'run-1'}: results")


def test_the_clean_up_keeps_the_private_folder_of_a_run_that_is_taken_up_again(tmp_path: Path):
    workspace = tmp_path / "run-1"
    workspace.mkdir()
    folder = private_run_folder(workspace)
    os.utime(folder, (1.0, 1.0))

    private_run_folder(workspace)

    assert cleanup_expired_code_workspaces(root_dir=tmp_path, retention_seconds=60) == []
    assert folder.is_dir()


def test_cleanup_expired_code_workspaces_disabled_when_retention_not_positive(tmp_path: Path):
    run_dir = tmp_path / "ancient-run"
    run_dir.mkdir(parents=True)
    os.utime(run_dir, (1.0, 1.0))
    # retention 0 disables the sweep entirely (no accidental "delete everything").
    assert cleanup_expired_code_workspaces(root_dir=tmp_path, retention_seconds=0, now_seconds=1_000) == []
    assert run_dir.exists()


def test_armed_admin_default_bounds_a_hung_execute(monkeypatch, tmp_path: Path, containers: Docker):
    """The execute() hang fix, generation two. Generation one armed the admin
    ceiling so a call that never returns is bounded (exit 124) instead of
    awaiting forever, and IGNORED the model's per-call timeout entirely.
    Ignoring it downward then turned a model-authored infinite loop into a
    ceiling-length 100%-CPU hold (run_10bb3712: declared timeout=120, ran for
    16+ minutes until killed by hand). The hint is now SHRINK-ONLY: it bounds
    the call when below the ceiling (floored), and can never extend past the
    ceiling — admin precedence over extension is still the security boundary."""
    from ultra_deepagents.settings import RuntimeSettings

    # the default admin ceiling is armed (was 0 = unbounded -> a latent infinite hang)
    assert RuntimeSettings(openai_base_url="x", openai_model="m").sandbox_timeout_seconds == 21600

    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "ws",
        config=DockerSandboxConfig(image="x:test", timeout_seconds=1800),
    )
    seen = {}

    def _fake_run(cmd, **kw):
        seen["timeout"] = kw.get("timeout")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kw.get("timeout"), output=b"", stderr=b"")

    monkeypatch.setattr(docker, "_run_command_with_progress", _fake_run)

    # the model passes timeout=7: floored to the minimum and HONORED (shrinks 1800)
    resp = backend.execute("python train.py", timeout=7)
    assert seen["timeout"] == docker._MIN_REQUESTED_TIMEOUT_SECONDS
    assert resp.exit_code == 124     # the hung call is surfaced as a recoverable error
    assert "the timeout this call requested" in resp.output
    assert "raise or omit the timeout parameter" in resp.output
    assert "check for an unterminated loop" in resp.output


def test_a_command_is_stopped_when_its_time_is_up(tmp_path: Path, containers: Docker):
    result = _sandbox(tmp_path, timeout_seconds=1).execute("sleep 3600")

    assert result.exit_code == 124
    assert "Command timed out after 1 seconds. It was stopped." in result.output
    # This limit is the operator's: the timeout parameter cannot extend it.
    assert "raise or omit the timeout parameter" not in result.output
    assert result.output.endswith("the command runs\n")
    assert containers.calls("rm") == [f"rm -f {_container_name(containers)}"]
    assert not containers.running


def test_the_model_learns_that_a_command_may_still_run(tmp_path: Path, containers: Docker):
    containers.refuse_removal()
    # On a busy computer the second can be over before the stand-in has started its container.
    (containers.path / "running").touch()

    result = _sandbox(tmp_path, timeout_seconds=1).execute("sleep 3600")

    assert result.exit_code == 124
    assert "it may still be running and writing to /workspace" in result.output
    assert "It was stopped" not in result.output


@pytest.mark.parametrize("runs", [True, False])
def test_a_container_that_docker_does_not_remove_has_ended_or_not(containers: Docker, runs: bool):
    containers.refuse_removal()
    if runs:
        (containers.path / "running").touch()

    assert stop_sandbox_container("ultra-sandbox-1") is not runs


def test_a_command_is_stopped_when_nobody_waits_for_it_any_more(tmp_path: Path, containers: Docker):
    async def scenario() -> None:
        command = asyncio.create_task(_sandbox(tmp_path).aexecute("sleep 3600"))
        await until(lambda: containers.running)
        command.cancel()
        await asyncio.wait([command])
        assert command.cancelled()
        await until(lambda: not containers.running)

    asyncio.run(scenario())

    assert containers.calls("rm") == [f"rm -f {_container_name(containers)}"]


def test_a_canceled_command_does_not_start_when_its_turn_comes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    started: list[list[str]] = []
    slot = threading.BoundedSemaphore(1)
    threads = concurrent.futures.ThreadPoolExecutor()
    monkeypatch.setattr(docker, "command_slots", lambda _limit: slot)
    monkeypatch.setattr(docker, "_command_threads", threads)
    monkeypatch.setattr(
        docker, "_run_command_with_progress", lambda command, **_options: started.append(command)
    )

    async def scenario() -> None:
        slot.acquire()
        command = asyncio.create_task(_sandbox(tmp_path).aexecute("sleep 3600"))
        await asyncio.sleep(0.05)
        command.cancel()
        await asyncio.wait([command])
        slot.release()

    asyncio.run(scenario())
    threads.shutdown()

    assert started == []


def test_commands_leave_the_threads_of_other_calls_alone(tmp_path: Path, containers: Docker):
    async def scenario() -> None:
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        command = asyncio.create_task(_sandbox(tmp_path).aexecute("sleep 3600"))
        try:
            await until(lambda: containers.running)
            await asyncio.wait_for(asyncio.to_thread(time.time), timeout=1)
        finally:
            command.cancel()
            (containers.path / "running").unlink(missing_ok=True)

    asyncio.run(scenario())


def test_a_command_reports_its_lines_to_the_run_that_started_it(tmp_path: Path, containers: Docker):
    lines: list[str] = []

    async def scenario() -> None:
        set_execute_progress_sink(lambda event: lines.append(event.text))
        command = asyncio.create_task(_sandbox(tmp_path).aexecute("sleep 3600"))
        await until(lambda: lines)
        command.cancel()
        await until(lambda: not containers.running)

    asyncio.run(scenario())

    assert lines == ["the command runs"]


def test_a_container_carries_the_limit_of_its_command(tmp_path: Path, containers: Docker):
    sandbox = _sandbox(tmp_path, timeout_seconds=21600)

    sandbox.execute("true")
    sandbox.execute("true", timeout=120)

    limits = [call.split("ultra.sandbox.cap=")[1].split()[0] for call in containers.calls("run")]
    assert limits == ["21600", "120"]


def test_docker_sandbox_command_stamps_reaper_labels(tmp_path: Path):
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(
            image="img:test", timeout_seconds=21600, worker_id="w@host:1", run_id="run-7"
        ),
    )
    command = backend.build_docker_command("python x.py")

    assert "--rm" in command  # primary cleanup (daemon-side AutoRemove) is preserved
    assert "ultra.sandbox=1" in command  # the reaper's multi-tenant safety filter
    assert "ultra.sandbox.cap=21600" in command  # per-container age threshold
    assert "ultra.sandbox.worker=w@host:1" in command
    assert "ultra.sandbox.run=run-7" in command


def test_docker_sandbox_command_omits_diagnostic_labels_when_unset(tmp_path: Path):
    command = DockerSandboxBackend(
        workspace_dir=tmp_path / "ws2",
        config=DockerSandboxConfig(image="img:test"),
    ).build_docker_command("python x.py")

    # Ownership + cap labels are always present; worker/run diagnostics only when set.
    assert "ultra.sandbox=1" in command
    assert any(str(x).startswith("ultra.sandbox.cap=") for x in command)
    assert not any(str(x).startswith("ultra.sandbox.worker=") for x in command)
    assert not any(str(x).startswith("ultra.sandbox.run=") for x in command)


def test_reap_removes_stopped_and_aged_running_orphans(monkeypatch):
    now = 1_000_000.0
    cap, grace = 3600, 600
    inspect_map = {
        # healthy: started well within the cap → must NOT be touched
        "healthy1": (_rfc3339(now - 100), str(cap)),
        # orphan: older than cap+grace → must be force-removed
        "orphan1": (_rfc3339(now - (cap + grace + 50)), str(cap)),
    }
    removed_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(cleanup.shutil, "which", lambda _exe: "/usr/bin/docker")
    monkeypatch.setattr(
        cleanup.subprocess,
        "run",
        _fake_docker(["stop1", "stop2"], ["healthy1", "orphan1"], inspect_map, removed_calls),
    )

    removed = reap_orphaned_sandbox_containers(
        default_cap_seconds=cap, grace_seconds=grace, max_per_sweep=200, now_seconds=now
    )

    assert ("stop1", False) in removed_calls  # stopped → plain rm
    assert ("stop2", False) in removed_calls
    assert ("orphan1", True) in removed_calls  # aged running → rm -f
    assert all(cid != "healthy1" for cid, _ in removed_calls)  # in-flight job untouched
    assert set(removed) == {"stop1", "stop2", "orphan1"}


def test_reap_skips_running_when_cap_disabled(monkeypatch):
    now = 1_000_000.0
    # very old, but cap label is 0 (disabled) → no defensible orphan threshold → leave it
    inspect_map = {"x1": (_rfc3339(now - 999_999), "0")}
    removed_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(cleanup.shutil, "which", lambda _exe: "/usr/bin/docker")
    monkeypatch.setattr(
        cleanup.subprocess, "run", _fake_docker([], ["x1"], inspect_map, removed_calls)
    )

    removed = reap_orphaned_sandbox_containers(
        default_cap_seconds=0, grace_seconds=600, now_seconds=now
    )

    assert removed_calls == []
    assert removed == []


def test_reap_is_a_noop_without_docker(monkeypatch):
    monkeypatch.setattr(cleanup.shutil, "which", lambda _exe: None)

    def _boom(*_a, **_k):  # docker must never be invoked when the binary is absent
        raise AssertionError("docker should not be called")

    monkeypatch.setattr(cleanup.subprocess, "run", _boom)
    assert reap_orphaned_sandbox_containers(default_cap_seconds=3600) == []


def test_reap_swallows_docker_errors(monkeypatch):
    monkeypatch.setattr(cleanup.shutil, "which", lambda _exe: "/usr/bin/docker")

    def _raise(*_a, **_k):
        raise OSError("daemon down")

    monkeypatch.setattr(cleanup.subprocess, "run", _raise)
    # never raises; a down daemon / missing binary degrades to an empty sweep
    assert reap_orphaned_sandbox_containers(default_cap_seconds=3600) == []


def test_reap_respects_max_per_sweep(monkeypatch):
    stopped = [f"s{i}" for i in range(10)]
    removed_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(cleanup.shutil, "which", lambda _exe: "/usr/bin/docker")
    monkeypatch.setattr(
        cleanup.subprocess, "run", _fake_docker(stopped, [], {}, removed_calls)
    )

    removed = reap_orphaned_sandbox_containers(
        default_cap_seconds=3600, max_per_sweep=3, now_seconds=1.0
    )

    assert len(removed) == 3  # bounded work, even with a backlog of 10


def test_parse_rfc3339_handles_nanoseconds_and_sentinels():
    epoch = cleanup._parse_rfc3339("2026-06-21T00:51:01.204848139Z")
    expected = datetime(2026, 6, 21, 0, 51, 1, 204848, tzinfo=timezone.utc).timestamp()
    assert epoch is not None and abs(epoch - expected) < 1e-3
    # never-started sentinel and blank → None (caller skips, not "infinitely old")
    assert cleanup._parse_rfc3339("0001-01-01T00:00:00Z") is None
    assert cleanup._parse_rfc3339("") is None


def test_execute_translates_leading_shell_timeout_into_tool_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The torus incident: a hung run wrapped its suspect verifier in
    `timeout 60`, was rejected, retried UNBOUNDED, and re-entered a one-hour
    idle hang. The simple prefix form must translate into the tool bound
    instead of being refused."""
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: int | None,
        **_options,
    ) -> subprocess.CompletedProcess[str]:
        captured["timeout"] = timeout
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", timeout_seconds=3600),
    )

    result = backend.execute("timeout 60 python verify.py")

    assert result.exit_code == 0
    assert captured["timeout"] == 60
    # The wrapper itself must not reach the container command line.
    assert not any("timeout 60" in part for part in captured["command"])
    assert "translated into the execute tool's timeout parameter" in result.output
    assert result.output.endswith("ok")


def test_execute_translation_merges_with_explicit_hint_taking_the_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, object] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: int | None,
        **_options,
    ) -> subprocess.CompletedProcess[str]:
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(docker, "_run_command_with_progress", fake_run)
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test", timeout_seconds=3600),
    )

    backend.execute("gtimeout 5m python long.py", timeout=90)

    assert captured["timeout"] == 90  # min(300, 90)


def test_execute_still_rejects_mid_pipeline_shell_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Only the whole-command prefix translates; a wrapper buried in a pipeline
    keeps the conservative rejection (never silently reinterpreted)."""
    monkeypatch.setattr(
        docker,
        "_run_command_with_progress",
        lambda *args, **kwargs: pytest.fail("must not launch"),
    )
    backend = DockerSandboxBackend(
        workspace_dir=tmp_path / "workspace",
        config=DockerSandboxConfig(image="ultra-agent-sandbox:test"),
    )

    result = backend.execute("cd /workspace && timeout 60 python verify.py")

    assert result.exit_code == 126
    assert "Do not wrap sandbox commands with shell timeout" in result.output


def test_translate_shell_timeout_prefix_forms():
    from ultra_deepagents.code_execution.docker import translate_shell_timeout_prefix

    assert translate_shell_timeout_prefix("timeout 60 python v.py") == ("python v.py", 60)
    assert translate_shell_timeout_prefix("gtimeout 1m python v.py") == ("python v.py", 60)
    assert translate_shell_timeout_prefix("timeout 1.5h make all") == ("make all", 5400)
    # timeout 0 disables the bound in GNU timeout: strip wrapper, no hint.
    assert translate_shell_timeout_prefix("timeout 0 python v.py") == ("python v.py", 0)
    # Compound inner command is preserved verbatim.
    assert translate_shell_timeout_prefix('timeout 60 sh -c "a; b"') == ('sh -c "a; b"', 60)
    # Not the prefix form: leave for the validator.
    assert translate_shell_timeout_prefix("cd /w && timeout 5 x") is None
    assert translate_shell_timeout_prefix("timeout 60 timeout 5 x") is None
    assert translate_shell_timeout_prefix("python v.py") is None
