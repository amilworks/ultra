"""Persistent viewer-info sidecar cache.

build_viewer_info on a large source is a multi-second cold decode over (often
remote) NFS, and the engine's per-process caches don't share across the image
service's worker processes — so a repeat open lands warm only by luck. Persist
each result to a small JSON sidecar keyed on the source path + stat-stamp, so
every worker (and a process/container restart, and the convert worker that
pre-warms it at derivation) reads it instead of re-decoding. Location:
ULTRA_IMGSVC_VIEWERINFO_CACHE_DIR — point it at a dir both the image service and
convert worker mount (the convert scratch); set it to a barrel path to also
survive a node reboot. Best-effort: any error falls through to a recompute.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

from ultra_deepagents.derivatives.files import write_atomic

__all__ = ["read_viewerinfo_sidecar", "write_viewerinfo_sidecar"]


@cache
def _code_version() -> str:
    """Changes with every release that changes this package. A sidecar is valid only for the
    code that wrote it."""
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _viewerinfo_cache_dir() -> str:
    d = os.environ.get("ULTRA_IMGSVC_VIEWERINFO_CACHE_DIR", "").strip()
    return d or os.path.join(tempfile.gettempdir(), "ultra-viewerinfo-cache")


def _viewerinfo_cache_path(path: str) -> str | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    stamp = f"{st.st_size}:{int(st.st_mtime_ns)}"
    key = hashlib.sha256((str(path) + "|" + stamp).encode("utf-8")).hexdigest()
    return os.path.join(_viewerinfo_cache_dir(), key + ".json")


def read_viewerinfo_sidecar(path: str) -> dict[str, Any] | None:
    cp = _viewerinfo_cache_path(path)
    if not cp:
        return None
    try:
        record = json.loads(Path(cp).read_bytes())
        return record["info"] if record["code"] == _code_version() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_viewerinfo_sidecar(path: str, info: dict[str, Any]) -> None:
    cp = _viewerinfo_cache_path(path)
    if not cp:
        return
    record = json.dumps({"code": _code_version(), "info": info}).encode()
    try:
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        write_atomic(Path(cp), record)
    except OSError:
        pass  # best-effort cache; never block serving
