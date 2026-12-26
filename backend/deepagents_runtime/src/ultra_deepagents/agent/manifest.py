"""The tool that tells the model what this run has: tools, helpers, folders and the sandbox."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from langchain.tools import tool

from ultra_deepagents.deepagents_compat import DEEPAGENTS_WRITE_FILE_DESCRIPTION
from ultra_deepagents.map_task import GENERAL_PURPOSE_SUBAGENT
from ultra_deepagents.settings import RuntimeSettings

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


_BUILTIN_TOOLS = [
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
# Deep Agents adds it only to a run that has helpers.
_TASK_TOOL = {
    "name": "task",
    "category": "delegation",
    "purpose": (
        "Launch one of the available scoped subagents for isolated, "
        "multi-step work and reconcile its final report."
    ),
}


def build_tool_capability_manifest(
    registered_tools: Iterable[Any],
    *,
    available_subagents: Iterable[Mapping[str, Any]] = (),
    compute_resources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a run has, for its model.

    ``task`` starts one of the helpers. ``map_task`` takes one name more, so its names stand apart:
    neither tool is then called with a name that it refuses.
    """
    helpers = [_describe_helper(subagent) for subagent in available_subagents]
    manifest: dict[str, Any] = {
        "deepagents_builtin_tools": [*_BUILTIN_TOOLS, *([_TASK_TOOL] if helpers else [])],
        "registered_tools": sorted(tool.name for tool in registered_tools if tool.name),
        "available_subagents": helpers,
        "map_task_targets": [*(helper["name"] for helper in helpers), GENERAL_PURPOSE_SUBAGENT],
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


def _describe_helper(subagent: Mapping[str, Any]) -> dict[str, Any]:
    answer = subagent["response_format"]
    return {
        "name": subagent["name"],
        "description": subagent["description"],
        "tool_names": sorted(tool.name for tool in subagent["tools"]),
        "response_format": {
            "type": answer["type"],
            "required": answer["required"],
            "properties": sorted(answer["properties"]),
        },
    }


def build_tool_capability_manifest_tool(
    registered_tools: Iterable[Any],
    available_subagents: Iterable[Mapping[str, Any]],
    settings: RuntimeSettings,
) -> Any:
    """The tool with which the model reads the manifest of its run."""
    manifest = build_tool_capability_manifest(
        registered_tools,
        available_subagents=available_subagents,
        compute_resources=sandbox_compute_resources(settings),
    )

    @tool
    def tool_capability_manifest() -> str:
        """Return the active Deep Agents tool categories, storage paths, and registered app tools."""
        return json.dumps(manifest, indent=2, sort_keys=True)

    return tool_capability_manifest
