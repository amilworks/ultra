"""Special-format registry (Python side).

Mirrors ``backend/shared/special_formats.json`` and the Go registry
(``internal/httpapi/special_formats.go``); ``tests/test_special_formats_parity.py``
asserts this matches the shared JSON. Special formats are directory/archive shaped or
need a non-default serving backend (e.g. OME-Zarr → the ngff-service).

TEMPLATE — to add a special format: append a row to the shared JSON, mirror it here and
in the Go registry, and wire its reader/serve hook. The parity test enforces the mirror.
"""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DirMarker",
    "SpecialFormat",
    "SPECIAL_FORMATS",
    "detect_by_name",
    "detect_by_dir",
    "detect",
]


@dataclass(frozen=True)
class DirMarker:
    """A file of a directory format, named from the root. If it has ``needs_list_at``, its name does
    not say enough: it must be JSON of at most ``max_bytes`` with a non-empty list at one of
    these key paths."""

    file: str
    needs_list_at: tuple[str, ...] = ()
    max_bytes: int = 0


@dataclass(frozen=True)
class SpecialFormat:
    id: str
    extensions: tuple[str, ...]  # lowercase, with leading dot
    shape: str  # "file" | "directory" | "archive"
    dir_markers: tuple[tuple[DirMarker, ...], ...]  # all files of any one set must be there
    serve: str  # "ngff" | "libbioimage" | "transcode"
    reader: str
    resource_kind: str


SPECIAL_FORMATS: list[SpecialFormat] = [
    SpecialFormat(
        id="ome-zarr",
        extensions=(".ome.zarr", ".zarr"),
        shape="directory",
        dir_markers=(
            (DirMarker(".zattrs"), DirMarker(".zgroup")),
            # Zarr v3: every group and array has a zarr.json, but only an image lists multiscales,
            # and only a plate wells.
            (
                DirMarker(
                    "zarr.json",
                    needs_list_at=(
                        "attributes.ome.multiscales",
                        "attributes.multiscales",
                        "attributes.ome.plate.wells",
                        "attributes.plate.wells",
                    ),
                    max_bytes=8 * 1024 * 1024,
                ),
            ),
            # A file with several pictures, as bioformats2raw writes it.
            (
                DirMarker("zarr.json"),
                DirMarker(
                    "OME/zarr.json",
                    needs_list_at=("attributes.ome.series", "attributes.series"),
                    max_bytes=8 * 1024 * 1024,
                ),
            ),
        ),
        serve="ngff",
        reader="ngff",
        resource_kind="image",
    ),
]


def detect_by_name(name: str) -> SpecialFormat | None:
    """Match a resource name against the registry extensions (tolerating a series/page
    suffix like ``img.zarr_3``)."""
    lower = (name or "").strip().lower()
    for sf in SPECIAL_FORMATS:
        for ext in sf.extensions:
            if lower.endswith(ext) or (ext + "_") in lower or re.search(re.escape(ext) + r"_\d+$", lower):
                return sf
    return None


def detect_by_dir(path: str) -> SpecialFormat | None:
    """Match a directory against directory-format marker files (e.g. an OME-Zarr group
    has .zattrs + .zgroup at its root, or a zarr.json in Zarr v3)."""
    if not os.path.isdir(path):
        return None
    for sf in SPECIAL_FORMATS:
        if sf.shape != "directory":
            continue
        if any(all(_is_in(path, marker) for marker in markers) for markers in sf.dir_markers):
            return sf
    return None


def _is_in(directory: str, marker: DirMarker) -> bool:
    path = os.path.join(directory, marker.file)
    if not marker.needs_list_at:
        return os.path.exists(path)
    try:
        found = os.lstat(path)
        if not stat.S_ISREG(found.st_mode) or found.st_size > marker.max_bytes:
            return False
        with open(path, "rb") as file:
            document = json.loads(file.read(marker.max_bytes).decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return any(_has_list_at(document, keys.split(".")) for keys in marker.needs_list_at)


def _has_list_at(document: Any, keys: list[str]) -> bool:
    for key in keys:
        if not isinstance(document, dict):
            return False
        document = document.get(key)
    return isinstance(document, list) and bool(document)


def detect(name: str, path: str | None = None) -> SpecialFormat | None:
    """Resolve by name first, then (if a path is given) by on-disk directory markers."""
    sf = detect_by_name(name)
    if sf is not None:
        return sf
    return detect_by_dir(path) if path else None
