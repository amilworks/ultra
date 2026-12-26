"""The tool that tells the model what this run has: tools, helpers, folders and the sandbox."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

from langchain.tools import tool

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.deepagents_compat import DEEPAGENTS_WRITE_FILE_DESCRIPTION

# Curated, decision-relevant subset of the sandbox image's preinstalled scientific
# stack (deploy/docker/deepagents-sandbox.Dockerfile). Surfaced to the coordinator so
# it reasons over what is actually importable in an offline container instead of
# guessing or trying to pip install. Keep in rough sync with the Dockerfile.
SANDBOX_KEY_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "scikit-image",
    "matplotlib",
    "seaborn",
    "networkx",
    "torch",
    "torchvision",
    "opencv-python-headless",
    "Pillow",
    "imageio",
    "imagecodecs",
    "tifffile",
    "zarr",
    "ome-zarr",
    "dask",
    "xarray",
    "h5py",
    "pyarrow",
    "SimpleITK",
    "itk",
    "nibabel",
    "nilearn",
    "pydicom",
    "pytesseract",
    "dicom2nifti",
    "highdicom",
    "monai",
    "dipy",
    "torchio",
    "bioio",
    "bioio-ome-tiff",
    "bioio-czi",
    "bioio-nd2",
    "openslide-python",
    "pyvips",
    "connected-components-3d",
    "mrcfile",
    "pynrrd",
    "ome-types",
    "roifile",
]


def sandbox_compute_resources(settings: RuntimeSettings) -> dict[str, Any]:
    """Structured compute envelope of the code sandbox, for tool_capability_manifest.

    Lets the coordinator size work to the host instead of guessing: how many cores it
    may parallelize across, how much memory it has, that the container is offline with a
    fixed package set and ephemeral per call, and where GPU compute actually lives.
    Sourced from the same RuntimeSettings the live sandbox is built from, so the manifest
    can never drift from the actual ``docker run`` flags.
    """
    offline = settings.sandbox_network == "none"
    gpus = settings.sandbox_gpus.strip()
    return {
        "execution_model": (
            "Each execute() runs a FRESH, ephemeral container; only files under "
            "/workspace and /outputs persist between calls. In-memory state and "
            "background processes (cmd &, nohup) do NOT survive a call — there is no "
            "long-lived daemon to poll. Checkpoint long work to durable /outputs files "
            "after each condition or batch; keep scratch/temp files under /workspace."
        ),
        "cpus": (
            "all available host cores" if settings.sandbox_cpus <= 0 else settings.sandbox_cpus
        ),
        "memory_limit": (settings.sandbox_memory.strip() or "host-limited (no per-container cap)"),
        "pids_limit": settings.sandbox_pids_limit or "unbounded",
        "shm_size": (
            settings.sandbox_shm_size.strip()
            or "Docker default (~64MB) — keep /dev/shm and DataLoader-worker use small"
        ),
        "gpu": (
            f"available in-sandbox ({gpus}); torch.cuda is usable"
            if gpus
            else "NONE in-sandbox: torch runs on CPU, so size models and batches for that"
        ),
        "network": (
            "offline (no internet)"
            if offline
            else f"ENABLED ({settings.sandbox_network}) — outbound internet available"
        ),
        "package_installs": (
            "DISABLED — the sandbox is offline; pip/conda install will fail. Use only "
            "the preinstalled stack in preinstalled_packages."
            if offline
            else (
                "ENABLED — network is on. Install with `pip install --user <pkg>` because the "
                "rootfs is read-only (--user writes to /workspace and stays importable). Prefer "
                "preinstalled_packages when they already cover the need."
            )
        ),
        "wall_clock_cap_seconds": settings.sandbox_timeout_seconds or "none",
        "filesystem": (
            "rootfs is read-only; write everything under /workspace (durable deliverables "
            "to /outputs). HOME=/workspace and TMPDIR=/workspace/.tmp; /tmp is a small "
            "RAM-backed tmpfs, so write large temp/intermediate files under /workspace."
        ),
        "preinstalled_packages": list(SANDBOX_KEY_PACKAGES),
    }


def build_tool_capability_manifest(
    registered_tools: Iterable[Any],
    *,
    available_subagents: Iterable[dict[str, Any]] = (),
    map_task_targets: Sequence[str] = (),
    compute_resources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the model-visible manifest for the active Deep Agents tool surface.

    ``available_subagents`` are the helpers that ``task`` starts. ``map_task`` accepts more names,
    and the manifest lists them apart, so that neither tool is called with a name it refuses.
    """
    registered_tool_names = sorted(
        {
            str(getattr(tool_obj, "name", "") or "").strip()
            for tool_obj in registered_tools
            if str(getattr(tool_obj, "name", "") or "").strip()
        }
    )
    subagent_descriptors = _public_subagent_descriptors(available_subagents)
    builtin_tools = [
        {
            "name": "execute",
            "category": "sandbox",
            "purpose": "Run shell or Python commands in the per-run /workspace sandbox.",
        },
        {
            "name": "write_file",
            "category": "filesystem",
            "purpose": DEEPAGENTS_WRITE_FILE_DESCRIPTION,
        },
        {
            "name": "read_file",
            "category": "filesystem",
            "purpose": "Read text files from /workspace, /outputs, /memories, or staged artifacts.",
        },
        {
            "name": "edit_file",
            "category": "filesystem",
            "purpose": "Patch existing text files without rewriting them from scratch.",
        },
        {
            "name": "ls",
            "category": "filesystem",
            "purpose": "Inspect directory contents under the active backend routes.",
        },
        {
            "name": "glob",
            "category": "filesystem",
            "purpose": "Find files by pattern under the active backend routes.",
        },
        {
            "name": "grep",
            "category": "filesystem",
            "purpose": "Search text files under the active backend routes.",
        },
        {
            "name": "write_todos",
            "category": "planning",
            "purpose": "Track multi-step task progress during autonomous work.",
        },
    ]
    if subagent_descriptors:
        builtin_tools.append(
            {
                "name": "task",
                "category": "delegation",
                "purpose": (
                    "Launch one of the available scoped subagents for isolated, "
                    "multi-step work and reconcile its final report."
                ),
            }
        )
    manifest: dict[str, Any] = {
        "deepagents_builtin_tools": builtin_tools,
        "registered_tools": registered_tool_names,
        "available_subagents": subagent_descriptors,
        "map_task_targets": list(map_task_targets),
        "selected_tool_names": (
            "The current run may include selected_tool_names in runtime context. "
            "Use domain tools only when they are relevant to the user goal."
        ),
        "storage": {
            "workspace": "/workspace",
            "outputs": "/outputs",
            "memories": "/memories",
            "staged_uploads": "/workspace/staged_uploads",
            "staged_artifacts": "/workspace/staged_artifacts",
            "staged_repos": "/workspace/staged_repos",
            "staged_resources": "/workspace/staged_resources",
        },
    }
    if compute_resources:
        manifest["compute_resources"] = compute_resources
    return manifest


def _public_subagent_descriptors(
    subagents: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    descriptors: list[dict[str, Any]] = []
    for subagent in subagents:
        name = str(subagent.get("name") or "").strip()
        description = str(subagent.get("description") or "").strip()
        if not name or not description:
            continue
        descriptor = {"name": name, "description": description}
        tool_names = sorted(
            {
                str(getattr(tool_obj, "name", "") or "").strip()
                for tool_obj in subagent.get("tools") or []
                if str(getattr(tool_obj, "name", "") or "").strip()
            }
        )
        if tool_names:
            descriptor["tool_names"] = tool_names
        response_format = _public_response_format_descriptor(subagent.get("response_format"))
        if response_format:
            descriptor["response_format"] = response_format
        descriptors.append(descriptor)
    return descriptors


def _public_response_format_descriptor(response_format: Any) -> dict[str, Any]:
    if not isinstance(response_format, dict):
        return {}
    schema_type = str(response_format.get("type") or "").strip()
    raw_required = response_format.get("required")
    required = [
        str(item).strip()
        for item in (raw_required if isinstance(raw_required, list | tuple) else [])
        if str(item).strip()
    ]
    properties = response_format.get("properties")
    property_names = (
        sorted(str(key).strip() for key in properties if str(key).strip())
        if isinstance(properties, dict)
        else []
    )
    descriptor: dict[str, Any] = {}
    if schema_type:
        descriptor["type"] = schema_type
    if required:
        descriptor["required"] = required
    if property_names:
        descriptor["properties"] = property_names
    return descriptor


def build_tool_capability_manifest_tool(
    registered_tools: Iterable[Any],
    *,
    available_subagents: Iterable[dict[str, Any]] = (),
    map_task_targets: Sequence[str] = (),
    compute_resources: dict[str, Any] | None = None,
) -> Any:
    """Expose a compact, model-visible manifest of the active tool surface."""
    manifest = build_tool_capability_manifest(
        registered_tools,
        available_subagents=available_subagents,
        map_task_targets=map_task_targets,
        compute_resources=compute_resources,
    )

    @tool
    def tool_capability_manifest() -> str:
        """Return the active Deep Agents tool categories, storage paths, and registered app tools."""
        return json.dumps(manifest, indent=2, sort_keys=True)

    return tool_capability_manifest
