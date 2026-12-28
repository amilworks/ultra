"""A scene that arrives as a ZIP file: a COLMAP model, with or without its photos and a PLY."""

from __future__ import annotations

import os
import posixpath
import shutil
import zipfile
from dataclasses import dataclass

from ultra_deepagents.derivatives.errors import DeterministicDerivativeError
from ultra_deepagents.scene3d import colmap

# Bound the model records plus optional primary PLY extracted for derivation. Source
# photographs are not bulk-extracted; at most the separately bounded preview candidates
# are decoded directly from the archive.
_ZIP_MAX_TOTAL_BYTES = 8 << 30
_ZIP_MAX_MEMBERS = 20_000
# Only these are worth extracting. Source images are the bulk of a real archive and
# nothing in the derive looks at them.
_COLMAP_MEMBER_NAMES = frozenset(
    {
        "cameras.bin",
        "cameras.txt",
        "images.bin",
        "images.txt",
        "points3d.bin",
        "points3d.txt",
        "rigs.bin",
        "rigs.txt",
        "frames.bin",
        "frames.txt",
    }
)
_BUNDLE_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})


@dataclass(frozen=True)
class _ExtractedSceneArchive:
    model_dir: str
    model_member_path: str
    ply_path: str | None
    geometry_member: str | None
    image_members: tuple[tuple[str, str], ...]  # (normalized path, actual zip member)


def _looks_like_zip(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(4) in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
    except OSError:
        return False


def _safe_zip_member(name: str) -> str | None:
    if not name or name.startswith("/") or "\\" in name or "\x00" in name:
        return None
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    normalized = posixpath.normpath(name)
    if normalized.startswith("../") or normalized == ".." or normalized.startswith("/"):
        return None
    return normalized


def _extract_scene3d_zip(src_path: str, dest_dir: str) -> _ExtractedSceneArchive | None:
    """Extract one strict COLMAP model and an optional primary PLY geometry.

    Source photographs are catalogued by safe member name but never bulk-extracted.
    Individual bounded previews are decoded later only after their names match registered
    COLMAP images exactly and unambiguously.
    """
    with zipfile.ZipFile(src_path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        if len(entries) > _ZIP_MAX_MEMBERS:
            return None
        safe_members: list[tuple[zipfile.ZipInfo, str, str, str]] = []
        members_by_directory: dict[str, set[str]] = {}
        ply_members: list[tuple[zipfile.ZipInfo, str]] = []
        image_members: list[tuple[str, str]] = []
        normalized_seen: set[str] = set()
        for entry in entries:
            normalized = _safe_zip_member(entry.filename)
            if normalized is None:
                raise DeterministicDerivativeError("unsafe_scene_archive_member")
            if normalized in normalized_seen:
                raise DeterministicDerivativeError("duplicate_scene_archive_member")
            normalized_seen.add(normalized)
            directory, _, basename = normalized.rpartition("/")
            normalized_name = basename.lower()
            suffix = posixpath.splitext(normalized_name)[1]
            if normalized_name in _COLMAP_MEMBER_NAMES:
                safe_members.append((entry, directory, normalized_name, normalized))
                members_by_directory.setdefault(directory, set()).add(normalized_name)
            elif suffix == ".ply":
                ply_members.append((entry, normalized))
            elif suffix in _BUNDLE_IMAGE_SUFFIXES:
                image_members.append((normalized, entry.filename))

        if not safe_members:
            return None

        camera_names = {"cameras.bin", "cameras.txt"}
        image_names = {"images.bin", "images.txt"}
        model_roots = sorted(
            (
                directory
                for directory, names in members_by_directory.items()
                if names & camera_names and names & image_names
            ),
            key=lambda value: (value.count("/"), value),
        )
        if len(model_roots) > 1:
            raise DeterministicDerivativeError("ambiguous_colmap_models")
        if not model_roots:
            return None
        if len(ply_members) > 1:
            raise DeterministicDerivativeError("ambiguous_reconstruction_geometry")

        selected_root = model_roots[0]
        wanted_records = [member for member in safe_members if member[1] == selected_root]
        extracted_bytes = sum(member[0].file_size for member in wanted_records)
        if ply_members:
            extracted_bytes += ply_members[0][0].file_size
        if extracted_bytes > _ZIP_MAX_TOTAL_BYTES:
            return None
        root = os.path.realpath(dest_dir)
        model_dir = root if not selected_root else os.path.join(root, selected_root)
        extracted_names: set[str] = set()
        for entry, _directory, normalized_name, relative in wanted_records:
            if normalized_name in extracted_names:
                continue
            target = os.path.realpath(os.path.join(root, relative))
            if not (target == root or target.startswith(root + os.sep)):
                continue
            os.makedirs(os.path.dirname(target) or root, exist_ok=True)
            with archive.open(entry) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
            extracted_names.add(normalized_name)
        ply_path: str | None = None
        geometry_member: str | None = None
        if ply_members:
            entry, geometry_member = ply_members[0]
            ply_path = os.path.realpath(os.path.join(root, geometry_member))
            if not ply_path.startswith(root + os.sep):
                raise DeterministicDerivativeError("unsafe_scene_archive_member")
            os.makedirs(os.path.dirname(ply_path), exist_ok=True)
            with archive.open(entry) as source, open(ply_path, "wb") as sink:
                shutil.copyfileobj(source, sink)
    if not colmap.model_files(model_dir).is_model:
        return None
    return _ExtractedSceneArchive(
        model_dir=model_dir,
        model_member_path=selected_root or ".",
        ply_path=ply_path,
        geometry_member=geometry_member,
        image_members=tuple(sorted(image_members)),
    )
