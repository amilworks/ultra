from __future__ import annotations

import logging
import shutil
import subprocess
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from ultra_deepagents.run_folders import PRIVATE_FOLDER

logger = logging.getLogger(__name__)

# Coarse ownership label stamped on every sandbox container (code_execution/docker.py).
# It is the multi-tenant safety boundary: the reaper ONLY ever enumerates and removes
# containers carrying this label, so postgres and other tenants on a shared daemon are
# invisible to it.
SANDBOX_LABEL = "ultra.sandbox=1"
# Short, because a worker that is told to stop has 30 seconds for everything.
_DOCKER_CALL_TIMEOUT_SECONDS = 10
_STOPPED_STATUSES = ("exited", "created", "dead")


def cleanup_expired_code_workspaces(
    *,
    root_dir: str | Path,
    other_roots: Iterable[str | Path] = (),
    retention_seconds: int,
    now_seconds: float | None = None,
) -> list[Path]:
    """Remove per-run scratch workspaces older than the retention window.

    The live layout is flat: each direct child of ``root_dir`` is a per-run
    workspace (``<workspace_root>/<run_id>``) holding scratch files — matplotlib
    output, staged uploads, and staged repos. Durable deliverables live separately
    under the artifact root, so reclaiming an expired run dir never deletes user
    outputs. The same rule holds for what is in the private folders of ``root_dir``
    and ``other_roots``: the worker's own files about a run, and what a worker that
    was killed had not finished. Best-effort and mtime-based: an active run keeps a
    recent mtime and sits far inside any sane retention window.
    What cannot be removed is logged, once for all of it.
    ``retention_seconds <= 0`` disables the sweep.
    """
    if retention_seconds <= 0:
        return []
    now = time.time() if now_seconds is None else now_seconds
    expires_before = now - retention_seconds
    removed: list[Path] = []
    failed: list[str] = []
    root = Path(root_dir)
    for parent in (root, *(Path(each) / PRIVATE_FOLDER for each in (root, *other_roots))):
        if not parent.exists():
            continue
        for folder in sorted(parent.iterdir()):
            try:
                if not folder.is_dir() or folder.name == PRIVATE_FOLDER:
                    continue
                if folder.stat().st_mtime >= expires_before:
                    continue
                shutil.rmtree(folder)
                removed.append(folder)
            except FileNotFoundError:  # Another worker was faster.
                continue
            except OSError as error:
                failed.append(f"{folder}: {error}")
    if failed:
        logger.warning(
            "Expired folders could not be removed.",
            extra={"count": len(failed), "example": failed[0]},
        )
    return removed


def remove_run_folders(run_id: str, *roots: str | Path) -> list[OSError]:
    """Remove everything that the worker has kept about a run. Returns what could not be removed."""
    failed: list[OSError] = []
    for root in roots:
        for folder in (Path(root), Path(root) / PRIVATE_FOLDER):
            try:
                shutil.rmtree(folder.expanduser() / run_id)
            except FileNotFoundError:
                continue
            except OSError as error:
                failed.append(error)
    return failed


def reap_orphaned_sandbox_containers(
    *,
    default_cap_seconds: int,
    grace_seconds: int = 600,
    max_per_sweep: int = 200,
    now_seconds: float | None = None,
) -> list[str]:
    """Best-effort backstop that removes leftover/orphaned Ultra sandbox containers.

    The primary cleanup is ``docker run --rm`` (daemon-side AutoRemove, which fires on exit
    even if our docker CLI is killed). This reaper only handles the two residual leak
    classes, and ONLY ever touches containers carrying the ``ultra.sandbox=1`` label — never
    another tenant's container on a shared daemon (postgres, a sibling worker). The kill set
    is derived solely from label-filtered ``docker ps -q`` IDs; there is no broad ``rm``, no
    ``container prune``, and no name/image/status-only match.

    - STOPPED residue (exited/created/dead): removed unconditionally. A stopped
      ``ultra.sandbox`` container is by definition finished (``--rm`` should already have
      removed it; its presence means AutoRemove failed or the daemon restarted). This is the
      cheap path that directly answers the "hundreds of stopped containers" concern.
    - RUNNING orphans: force-removed only when the container's age exceeds its OWN recorded
      wall-clock cap (the ``ultra.sandbox.cap`` label) plus ``grace_seconds``. Such a
      container is provably abandoned: its worker stops it at the cap, unless the worker has
      died or the daemon did not answer. A legitimate in-flight job is bounded by that same
      cap, so it is never simultaneously running AND older than cap+grace — it is never
      reaped. This age test is worker-independent, so it also catches orphans left by a
      crashed/restarted worker (whose pid-bearing id no longer matches).
      Containers whose effective cap is <= 0 (cap disabled) are left alone — there is then no
      defensible orphan threshold.

    Never raises and never blocks indefinitely: a missing docker binary, a down daemon, or a
    container that vanished mid-sweep are all swallowed. ``max_per_sweep`` bounds total
    removals so a pathological backlog cannot make one sweep run unbounded. Returns the
    container IDs actually removed.
    """
    if max_per_sweep <= 0:
        return []
    if shutil.which("docker") is None:
        return []
    now = time.time() if now_seconds is None else now_seconds
    removed: list[str] = []

    # Step A: stopped residue. Docker ORs repeated --filter status=, so one call lists all.
    status_filters: list[str] = []
    for status in _STOPPED_STATUSES:
        status_filters += ["--filter", f"status={status}"]
    for cid in _docker_ids(
        ["ps", "-a", "--filter", f"label={SANDBOX_LABEL}", *status_filters, "-q"]
    ):
        if len(removed) >= max_per_sweep:
            return removed
        if _docker_rm(cid, force=False):
            removed.append(cid)

    # Step B: running orphans (age > the container's own cap + grace).
    grace = max(0, grace_seconds)
    for cid in _docker_ids(["ps", "--filter", f"label={SANDBOX_LABEL}", "-q"]):
        if len(removed) >= max_per_sweep:
            return removed
        info = _inspect_started_and_cap(cid)
        if info is None:
            continue
        started_at, cap_label = info
        cap = _coerce_int(cap_label, default_cap_seconds)
        if cap <= 0:
            continue
        age = _age_seconds(started_at, now)
        if age is None or age <= cap + grace:
            continue
        if _docker_rm(cid, force=True):
            removed.append(cid)
    return removed


def stop_sandbox_container(name: str) -> bool:
    """Kill one container and remove it. True when it certainly does not run any more.

    ``rm -f`` also takes away a container that was made but not started yet, which
    ``docker kill`` refuses.
    """
    if _docker_rm(name, force=True):
        return True
    # Docker also refuses when the container has just ended and is being removed.
    return _run_docker(["ps", "--filter", f"name={name}", "-q"]) == ""


def kill_sandbox_containers_for_run(run_id: str) -> list[str]:
    """Force-remove any sandbox containers still running for ``run_id`` on THIS host.

    Called when a run's task ends on this worker (completed, cancelled, or redelivered).
    A cancelled command stops its own container, but in a thread that a worker about to
    end does not wait for; and a worker that died has left its containers running. Without
    this they keep grinding to their cap and, on a redelivered run, duplicate the
    computation on a second worker. On a clean completion the container has already exited
    (``--rm``), so this is a no-op.

    Scoped by BOTH the coarse ``ultra.sandbox=1`` tenant boundary AND the per-run
    ``ultra.sandbox.run`` label, and local to this docker daemon — so it can never touch
    a sibling tenant or another worker's copy of the same run.
    """
    run_id = (run_id or "").strip()
    if not run_id or shutil.which("docker") is None:
        return []
    ids = _docker_ids(
        [
            "ps",
            "-q",
            "--filter",
            f"label={SANDBOX_LABEL}",
            "--filter",
            f"label=ultra.sandbox.run={run_id}",
        ]
    )
    removed: list[str] = []
    for cid in ids:
        if _docker_rm(cid, force=True):
            removed.append(cid)
    return removed


def _docker_ids(args: list[str]) -> list[str]:
    out = _run_docker(args)
    if out is None:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _inspect_started_and_cap(cid: str) -> tuple[str, str] | None:
    out = _run_docker(
        ["inspect", "-f", '{{.State.StartedAt}}\t{{index .Config.Labels "ultra.sandbox.cap"}}', cid]
    )
    if out is None:
        return None
    line = out.strip()
    if not line:
        return None
    started, _, cap = line.partition("\t")
    return started.strip(), cap.strip()


def _docker_rm(cid: str, *, force: bool) -> bool:
    return _run_docker(["rm", "-f", cid] if force else ["rm", cid]) is not None


def _run_docker(args: list[str]) -> str | None:
    """Run a docker subcommand best-effort; return stdout on success, else None.

    A short explicit timeout + check=False means a wedged daemon cannot hang the sweep,
    and OSError/SubprocessError (missing binary, fork failure) degrade to None.
    """
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, never shell-interpolated
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=_DOCKER_CALL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _coerce_int(value: str, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _age_seconds(started_at: str, now: float) -> float | None:
    epoch = _parse_rfc3339(started_at)
    if epoch is None:
        return None
    return now - epoch


def _parse_rfc3339(value: str) -> float | None:
    """Parse Docker's ``State.StartedAt`` (RFC3339, up to nanosecond precision) to epoch secs.

    ``datetime`` only supports microseconds, so trim the fractional part to 6 digits and
    normalize a trailing ``Z`` to ``+00:00``. A zero/blank value (a created-but-never-started
    container reports ``0001-01-01T00:00:00Z``) or any unparseable string returns None so the
    caller skips that container rather than treating it as infinitely old.
    """
    raw = str(value or "").strip()
    if not raw or raw.startswith("0001-01-01"):
        return None
    text = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    if "." in text:
        head, frac = text.split(".", 1)
        tz = ""
        for marker in ("+", "-"):
            idx = frac.find(marker)
            if idx != -1:
                tz = frac[idx:]
                frac = frac[:idx]
                break
        text = f"{head}.{frac[:6]}{tz}"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()
