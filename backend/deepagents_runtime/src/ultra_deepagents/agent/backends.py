"""Where the files of a run live: sandbox, memory, policies, skills and outputs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents import FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend

from ultra_deepagents.code_execution.docker import (
    DockerSandboxBackend,
    DockerSandboxConfig,
    resolve_docker_image_id,
)
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.training.serving import RunWeights

MEMORY_PATHS = [
    "/memories/user_profile.md",
    "/memories/preferences.md",
    "/memories/research_context/INDEX.md",
    "/policies/lab_policy.md",
]

# App-owned, org-owned, and developer-owned context the agent may read but must
# never author. Writes are denied at the filesystem-tool layer: user_profile.md is
# re-seeded from Ultra Settings each run, /policies/ is populated only by application
# code (read-only org memory blocks shared-state prompt injection), and /skills/ is
# the developer-defined, version-controlled behavioral protocol — the agent must not
# edit its own shipped skills in place (deep agents docs: enforce read-only skills).
MEMORY_PERMISSIONS = [
    FilesystemPermission(
        operations=["write"],
        paths=["/memories/user_profile.md"],
        mode="deny",
    ),
    FilesystemPermission(
        operations=["write"],
        paths=["/policies/**"],
        mode="deny",
    ),
    FilesystemPermission(
        operations=["write"],
        paths=["/skills/**"],
        mode="deny",
    ),
]


@dataclass(frozen=True, slots=True)
class RunFiles:
    """Where the agent of a run finds its files, and what it may not do with them."""

    backend: Any
    permissions: list[FilesystemPermission]
    # The folders with skills, by their path in the backend.
    skills: Sequence[str]
    # On this machine. The sandbox knows them as /workspace and /outputs.
    workspace_dir: Path | None
    artifact_dir: Path | None


def open_run_files(
    settings: RuntimeSettings,
    context: AgentRunContext,
    *,
    workspace_dir: Path | None,
    artifact_dir: Path | None,
    backend: Any | None = None,
) -> RunFiles:
    """The files of a run. A test can bring a ``backend`` of its own, which then has no skills."""
    skills: Sequence[str] = ()
    if backend is None:
        if workspace_dir is None:
            raise ValueError("An agent needs the folder of its run, or a backend.")
        backend = build_agent_backend(
            settings,
            workspace_dir=workspace_dir,
            artifact_dir=artifact_dir,
            user_id=context.user_id,
            thread_id=context.thread_id,
            org_id=context.org_id,
            run_id=context.run_id,
        )
        if resolve_skills_root(settings) is not None:
            skills = SKILLS_SOURCES
    return RunFiles(
        backend=backend,
        permissions=resolve_memory_permissions(settings),
        skills=skills,
        workspace_dir=workspace_dir,
        artifact_dir=artifact_dir,
    )


def resolve_memory_permissions(settings: RuntimeSettings) -> list[FilesystemPermission]:
    """``MEMORY_PERMISSIONS`` scoped to the backend routes that will actually exist.

    deepagents' ``FilesystemMiddleware`` refuses to construct when a permission
    path is not scoped to a live route AND the backend can execute (our sandbox
    default can) — it raises ``NotImplementedError`` at agent-build time. The
    ``/skills/`` route is only registered when skills are present
    (:func:`resolve_skills_root`), so the ``/skills/**`` deny must drop in
    lockstep when they are absent; otherwise a deployment that trims ``skills/``
    fails to build the agent at all instead of degrading gracefully. The
    ``/memories/`` and ``/policies/`` routes are always registered, so their
    denies are unconditional.
    """
    if resolve_skills_root(settings) is not None:
        return MEMORY_PERMISSIONS
    return [permission for permission in MEMORY_PERMISSIONS if "/skills/**" not in permission.paths]


def build_sandbox_backend(
    settings: RuntimeSettings,
    *,
    workspace_dir: str | Path,
    outputs_dir: str | Path | None = None,
    run_id: str = "",
) -> DockerSandboxBackend:
    immutable_image_id = resolve_docker_image_id(settings.sandbox_image)
    return DockerSandboxBackend(
        workspace_dir=workspace_dir,
        outputs_dir=outputs_dir,
        config=DockerSandboxConfig(
            # When the image is already local, pin execution to the resolved
            # immutable configuration ID. This is also the ID emitted in run
            # traces, so scientific benchmark provenance describes the image
            # Docker actually launches rather than a mutable tag.
            image=immutable_image_id or settings.sandbox_image,
            network=settings.sandbox_network,
            cpus=settings.sandbox_cpus,
            memory=settings.sandbox_memory,
            pids_limit=settings.sandbox_pids_limit,
            shm_size=settings.sandbox_shm_size,
            gpus=settings.sandbox_gpus,
            no_new_privileges=settings.sandbox_no_new_privileges,
            timeout_seconds=settings.sandbox_timeout_seconds,
            output_limit_bytes=settings.sandbox_output_limit_bytes,
            progress_interval_seconds=settings.sandbox_progress_interval_seconds,
            progress_max_line_chars=settings.sandbox_progress_max_line_chars,
            max_concurrency=settings.sandbox_max_concurrency,
            queue_timeout_seconds=settings.sandbox_queue_timeout_seconds,
            worker_id=settings.worker_id,
            run_id=run_id,
        ),
        rarespot=RunWeights.for_run(settings, run_id),
    )


def _memory_user_slug(user_id: str | None) -> str:
    """Filesystem-safe slug for a user id, so per-user memory directories never
    collide or escape the memory root."""
    raw = str(user_id or "").strip()
    if not raw:
        return ""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.")
    return slug[:128]


def resolve_user_memory_root(
    settings: RuntimeSettings,
    user_id: str | None,
    *,
    thread_id: str | None = None,
) -> Path:
    """Per-user durable memory directory under the shared memory root.

    Scoping ``/memories/`` per user keeps one researcher's preferences and
    research context from leaking into another's runs. Falls back to the shared
    memory when no user is attached. The shared ``papers/`` cache lives directly
    under the memory root, so user and anonymous directories are nested to avoid
    collisions.
    """
    base = Path(settings.memory_root)
    slug = _memory_user_slug(user_id)
    if slug:
        return base / "users" / slug
    thread_slug = _memory_user_slug(thread_id)
    if thread_slug:
        return base / "anonymous_threads" / thread_slug
    return base / "anonymous" / "unscoped"


SKILLS_SOURCES = ["/skills/"]
"""Backend-relative skill sources for SkillsMiddleware (progressive disclosure)."""


def resolve_skills_root(settings: RuntimeSettings) -> Path | None:
    """Directory holding repo-shipped agent skills, or None when unavailable.

    An explicit ``settings.skills_root`` wins; otherwise fall back to the
    ``skills/`` directory shipped next to this package so the worker finds the
    protocols regardless of its working directory. Only a directory containing
    at least one ``*/SKILL.md`` counts, so deployments without skills register
    no middleware instead of advertising an empty skill list.
    """
    if settings.skills_root.strip():
        root = Path(settings.skills_root).expanduser()
        if root.is_dir() and any(root.glob("*/SKILL.md")):
            return root
        return None
    candidates = [
        Path(__file__).resolve().parents[1] / "skills",  # shipped inside the wheel (site-packages)
        Path(__file__).resolve().parents[3] / "skills",  # editable / source checkout (src/ layout)
        Path(
            "/app/deepagents_runtime/skills"
        ),  # container build-context copy (belt-and-suspenders)
    ]
    for root in candidates:
        if root.is_dir() and any(root.glob("*/SKILL.md")):
            return root
    return None


def resolve_org_policies_root(settings: RuntimeSettings, org_id: str | None) -> Path:
    """Per-org directory for read-only policy memory.

    Org-scoped so a lab's shared policy is one source of truth across its members,
    and isolated from other orgs. Defaults under the shared memory root so it rides
    the same barrel in production. Writes here are blocked by ``MEMORY_PERMISSIONS``;
    only application code (the seed script / Store) populates it.
    """
    base = (
        Path(settings.policies_root)
        if settings.policies_root.strip()
        else Path(settings.memory_root) / "policies"
    )
    slug = _memory_user_slug(org_id)
    return base / slug if slug else base / "shared"


def build_agent_backend(
    settings: RuntimeSettings,
    *,
    workspace_dir: str | Path,
    artifact_dir: str | Path | None = None,
    user_id: str | None = None,
    thread_id: str | None = None,
    org_id: str | None = None,
    run_id: str | None = None,
) -> CompositeBackend:
    """Route sandbox execution separately from durable agent files."""
    memory_root = resolve_user_memory_root(settings, user_id, thread_id=thread_id)
    artifact_root = Path(artifact_dir) if artifact_dir is not None else Path(settings.artifact_root)
    memory_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)

    # /memories/ and /outputs/ can hold large memory notes and offloaded tool
    # results; raise the grep size cap (default 10 MB only bounds the Python grep
    # fallback skip, not read/write) so search recall covers big files when
    # ripgrep is unavailable.
    routes: dict[str, Any] = {
        "/memories/": FilesystemBackend(memory_root, virtual_mode=True, max_file_size_mb=128),
        "/outputs/": FilesystemBackend(artifact_root, virtual_mode=True, max_file_size_mb=128),
    }
    skills_root = resolve_skills_root(settings)
    if skills_root is not None:
        routes["/skills/"] = FilesystemBackend(skills_root, virtual_mode=True)
    policies_root = resolve_org_policies_root(settings, org_id)
    policies_root.mkdir(parents=True, exist_ok=True)
    routes["/policies/"] = FilesystemBackend(policies_root, virtual_mode=True)

    return CompositeBackend(
        default=build_sandbox_backend(
            settings,
            workspace_dir=workspace_dir,
            outputs_dir=artifact_root,
            run_id=run_id or "",
        ),
        routes=routes,
        artifacts_root="/outputs/.deepagents",
    )
