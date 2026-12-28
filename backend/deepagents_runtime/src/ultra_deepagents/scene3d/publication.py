"""The job of a scene, and the folder that its files are published in."""

from __future__ import annotations

import json
import os
import re
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.derivatives.errors import (
    DeterministicDerivativeError,
    StaleDerivativeJobError,
)
from ultra_deepagents.derivatives.files import encode_record, is_count, write_atomic
from ultra_deepagents.derivatives.locks import DerivativeTarget
from ultra_deepagents.scene3d import manifest, poster, rad_lod, streaming
from ultra_deepagents.scene3d.chunks import CHUNK_NAME, DEFAULT_MAX_PER_CHUNK, DEFAULT_TIER_COUNT

FAILURE_SCHEMA = "ultra.scene3d-derive-failure.v1"
MANIFEST_NAME = "manifest.json"
POSTER_NAME = "poster.png"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RESOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MIN_CHUNK_ELEMENTS = 256
_MAX_CHUNK_ELEMENTS = 250_000
_MAX_TIER_COUNT = 8
_MAX_POSTER_SAMPLE = 500_000


@dataclass(frozen=True)
class Scene3dDeriveJob:
    """The ``scene.derive`` payload (contract §7)."""

    resource_id: str
    src_path: str
    dst_dir: str
    source_sha256: str
    source_size_bytes: int
    # How the producer expects Gaussian splats to be delivered. Required, so a producer
    # and a worker of different releases refuse each other instead of guessing.
    splat_delivery: str
    max_splats_per_chunk: int = DEFAULT_MAX_PER_CHUNK
    tier_count: int = DEFAULT_TIER_COUNT
    poster_sample: int = poster.DEFAULT_POSTER_SAMPLE
    preview_points: int = streaming.DEFAULT_POINT_PREVIEW

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Scene3dDeriveJob:
        return cls(
            resource_id=str(payload["resource_id"]),
            src_path=str(payload["src_path"]),
            dst_dir=str(payload["dst_dir"]),
            source_sha256=str(payload["source_sha256"]),
            source_size_bytes=int(payload["source_size_bytes"]),
            splat_delivery=str(payload.get("splat_delivery", "")),
            max_splats_per_chunk=int(payload.get("max_splats_per_chunk", DEFAULT_MAX_PER_CHUNK)),
            tier_count=int(payload.get("tier_count", DEFAULT_TIER_COUNT)),
            poster_sample=int(payload.get("poster_sample", poster.DEFAULT_POSTER_SAMPLE)),
            preview_points=int(payload.get("preview_points", streaming.DEFAULT_POINT_PREVIEW)),
        )


def _validate_job_options(job: Scene3dDeriveJob) -> None:
    """Bound every allocation and queue-controlled file-count multiplier.

    These values arrive over NATS. The control plane publishes fixed production values,
    but the worker still owns its safety boundary, so ``tier_count * chunk_capacity`` and
    the number of files stay bounded whatever a producer sends.
    """

    valid = (
        _MIN_CHUNK_ELEMENTS <= job.max_splats_per_chunk <= _MAX_CHUNK_ELEMENTS
        and 1 <= job.tier_count <= _MAX_TIER_COUNT
        and 1 <= job.poster_sample <= _MAX_POSTER_SAMPLE
        and 1 <= job.preview_points <= streaming.DEFAULT_POINT_PREVIEW
        and job.splat_delivery == rad_lod.RAD_FORMAT
    )
    if not valid:
        raise DeterministicDerivativeError("invalid_scene_job")


def failure_marker_path(dst_dir: str) -> str:
    """Sidecar the control plane checks to back off a permanently-failed derive."""
    return dst_dir.rstrip("/") + ".failed"


def _write_failure_marker(job: Scene3dDeriveJob, exc: DeterministicDerivativeError) -> None:
    """Best-effort record that this scene's derive permanently failed, so the control
    plane stops re-enqueuing a doomed conversion on every viewer open. Never raises."""
    payload = {
        "schema": FAILURE_SCHEMA,
        "resource_id": job.resource_id,
        "source_sha256": job.source_sha256,
        "source_size_bytes": job.source_size_bytes,
        "conversion_spec": {
            "max_splats_per_chunk": job.max_splats_per_chunk,
            "tier_count": job.tier_count,
            "preview_points": job.preview_points,
            "splat_delivery": job.splat_delivery,
        },
        "code": exc.code,
    }
    marker = Path(failure_marker_path(job.dst_dir))
    with suppress(OSError):
        marker.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(marker, encode_record(payload))


def _write_manifest(directory: str, document: dict[str, Any]) -> None:
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    write_atomic(Path(directory) / MANIFEST_NAME, text.encode("utf-8"))


def _publication_target(job: Scene3dDeriveJob) -> tuple[DerivativeTarget, Path]:
    """Validate a job's immutable source identity before reading gigabytes."""

    if _SHA256_RE.fullmatch(job.source_sha256) is None or job.source_size_bytes < 0:
        raise StaleDerivativeJobError("scene_source_identity_invalid")
    if _RESOURCE_ID_RE.fullmatch(job.resource_id) is None:
        raise StaleDerivativeJobError("scene_resource_identity_invalid")

    destination = Path(os.path.abspath(job.dst_dir))
    # The derivative revision is part of the immutable filesystem identity. It prevents
    # a worker with new pixel/geometry semantics from reusing a same-shaped generation
    # that an earlier pipeline produced.
    expected_name = (
        f"{job.resource_id}__scene3d.{manifest.DERIVATIVE_REVISION}.sha256-{job.source_sha256}"
    )
    if destination.name != expected_name or destination.parent.name != "derived":
        raise StaleDerivativeJobError("scene_destination_identity_mismatch")
    source = Path(job.src_path)
    return DerivativeTarget(destination.parent.parent, job.resource_id, source), destination


def _published_scene_matches(destination: Path, job: Scene3dDeriveJob) -> bool:
    """A digest-named directory is reusable only when its commit record matches."""

    try:
        info = destination.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            return False
        manifest_path = destination / MANIFEST_NAME
        manifest_info = manifest_path.lstat()
        if not stat.S_ISREG(manifest_info.st_mode) or stat.S_ISLNK(manifest_info.st_mode):
            return False
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = document.get("source")
        layers = document.get("layers")
        if (
            document.get("schema") != manifest.SCHEMA
            or document.get("generator_revision") != manifest.GENERATOR_REVISION
            or not isinstance(source, dict)
            or source.get("sha256") != job.source_sha256
            or source.get("bytes") != job.source_size_bytes
            or not isinstance(layers, list)
        ):
            return False
        poster_info = (destination / POSTER_NAME).lstat()
        if (
            not stat.S_ISREG(poster_info.st_mode)
            or stat.S_ISLNK(poster_info.st_mode)
            or poster_info.st_size < 1
        ):
            return False
        for layer in layers:
            if not isinstance(layer, dict) or not isinstance(layer.get("chunks"), list):
                return False
            for chunk in layer["chunks"]:
                if not isinstance(chunk, dict):
                    return False
                index = chunk.get("index")
                expected_bytes = chunk.get("bytes")
                if not isinstance(index, int) or not isinstance(expected_bytes, int):
                    return False
                chunk_path = destination / CHUNK_NAME.format(index=index)
                chunk_info = chunk_path.lstat()
                if (
                    not stat.S_ISREG(chunk_info.st_mode)
                    or stat.S_ISLNK(chunk_info.st_mode)
                    or chunk_info.st_size != expected_bytes
                ):
                    return False
            lod = layer.get("lod")
            if layer.get("encoding") == rad_lod.RAD_FORMAT:
                if not isinstance(lod, dict) or lod.get("format") != rad_lod.RAD_FORMAT:
                    return False
                lod_chunks = lod.get("chunks")
                if (
                    lod.get("paged") is not True
                    or not isinstance(lod_chunks, list)
                    or not lod_chunks
                ):
                    return False
                artifacts = [lod.get("header"), *lod_chunks]
                if (
                    not isinstance(artifacts[0], dict)
                    or artifacts[0].get("name") != rad_lod.RAD_HEADER_NAME
                ):
                    return False
                for artifact in artifacts:
                    if not isinstance(artifact, dict):
                        return False
                    name = artifact.get("name")
                    expected_bytes = artifact.get("bytes")
                    if (
                        not isinstance(name, str)
                        or not rad_lod.is_rad_artifact_name(name)
                        or not isinstance(expected_bytes, int)
                    ):
                        return False
                    artifact_info = (destination / name).lstat()
                    if (
                        not stat.S_ISREG(artifact_info.st_mode)
                        or stat.S_ISLNK(artifact_info.st_mode)
                        or artifact_info.st_size != expected_bytes
                    ):
                        return False
            elif lod is not None:
                return False
        reconstruction = document.get("reconstruction")
        if document.get("scene_kind") == "reconstruction":
            if not isinstance(reconstruction, dict):
                return False
            preview_images = reconstruction.get("preview_images")
            if not is_count(preview_images) or preview_images > _BUNDLE_MAX_PREVIEWS:
                return False
            for index in range(preview_images):
                image_info = (destination / f"camera-image_{index:05d}.jpg").lstat()
                if (
                    not stat.S_ISREG(image_info.st_mode)
                    or stat.S_ISLNK(image_info.st_mode)
                    or image_info.st_size < 1
                ):
                    return False
        elif reconstruction is not None:
            return False
        return True
    except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _published_scene_result(destination: Path, job: Scene3dDeriveJob) -> dict[str, Any]:
    """Return the normal completion envelope for an already-committed generation."""

    document = json.loads((destination / MANIFEST_NAME).read_text(encoding="utf-8"))
    layers = document.get("layers", [])
    source = document.get("source", {})
    chunk_count = 0
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        chunk_count += len(layer.get("chunks", []))
        lod = layer.get("lod")
        if isinstance(lod, dict) and isinstance(lod.get("chunks"), list):
            chunk_count += 1 + len(lod["chunks"])
    tier_count = max(
        (len(layer.get("tiers", [])) for layer in layers if isinstance(layer, dict)),
        default=0,
    )
    camera_count = sum(
        int(chunk.get("count", 0))
        for layer in layers
        if isinstance(layer, dict) and layer.get("type") == "cameras"
        for chunk in layer.get("chunks", [])
        if isinstance(chunk, dict) and isinstance(chunk.get("count"), int)
    )
    reconstruction = document.get("reconstruction")
    camera_image_count = (
        reconstruction.get("preview_images", 0) if isinstance(reconstruction, dict) else 0
    )
    return {
        "resource_id": job.resource_id,
        "dst_dir": str(destination),
        "status": "succeeded",
        "scene_kind": document.get("scene_kind", "scene"),
        "total": source.get("vertex_count", 0),
        "chunk_count": chunk_count,
        "tier_count": tier_count,
        "declared_sh_degree": source.get("declared_sh_degree", 0),
        "measured_sh_degree": source.get("measured_sh_degree", 0),
        "stride_bytes": source.get("stride_bytes", 0),
        "source_bytes": source.get("bytes", job.source_size_bytes or 0),
        "camera_count": camera_count,
        "camera_image_count": camera_image_count,
        "manifest_path": str(destination / MANIFEST_NAME),
        "poster_path": str(destination / POSTER_NAME),
        "reused": True,
    }


_BUNDLE_MAX_PREVIEWS = 64
