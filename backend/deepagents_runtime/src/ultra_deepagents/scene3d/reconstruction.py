"""The parts of a scene that come from a COLMAP model: its points, its cameras and their photos."""

from __future__ import annotations

import io
import json
import os
import posixpath
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from ultra_deepagents.derivatives.errors import (
    DeterministicDerivativeError,
    TransientDerivativeError,
)
from ultra_deepagents.derivatives.files import write_atomic
from ultra_deepagents.scene3d import colmap, manifest, poster, streaming
from ultra_deepagents.scene3d.chunks import CHUNK_NAME
from ultra_deepagents.scene3d.publication import (
    _BUNDLE_MAX_PREVIEWS,
    MANIFEST_NAME,
    POSTER_NAME,
    Scene3dDeriveJob,
    _write_manifest,
)

_BUNDLE_MAX_IMAGE_BYTES = 256 << 20
_BUNDLE_MAX_IMAGE_PIXELS = 80_000_000


def _robust_bbox(positions: np.ndarray, sample_cap: int = 2_000_000) -> list[float]:
    """The 1st..99th percentile box — what a viewer should frame on.

    Real dense reconstructions routinely carry a handful of far-field outliers: the
    measured COLMAP corridor fixture spans 3453 units end to end while the middle 99% of
    its points occupies 33, i.e. 0.9% of the diagonal. Framing a camera on the full bbox
    renders the actual scene as a speck, so the manifest carries both and the viewer
    frames on this one.

    Sampled on a stride rather than sorting every row: at 14.5M points the percentile is
    a sort, and a deterministic 2M-row stride moves the result by far less than the
    outlier tail this exists to reject.
    """
    step = max(1, int(positions.shape[0]) // max(1, sample_cap))
    sample = np.asarray(positions[::step], dtype=np.float64)
    if sample.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    low = np.percentile(sample, 1.0, axis=0)
    high = np.percentile(sample, 99.0, axis=0)
    return [*(float(v) for v in low), *(float(v) for v in high)]


@dataclass
class _ColmapModel:
    """What one COLMAP model directory yielded, before anything is written."""

    model_dir: str
    files: colmap.ColmapModelFiles
    cameras: dict[int, colmap.ColmapCamera]
    images_total: int  # every registered image, including any we cannot draw
    drawn: list[colmap.ColmapImage]  # images whose camera_id is calibrated
    centers: np.ndarray  # (k, 3) float64 — bounds/poster only, never emitted
    camera_payload: bytes  # the cameras layer chunk, UTF-8 JSON
    distorted: tuple[str, ...]  # model names of drawn cameras with real distortion
    distorted_count: int

    @property
    def camera_count(self) -> int:
        return len(self.drawn)


def _read_colmap_model(model_dir: str) -> _ColmapModel:
    """Read bounded camera metadata and pre-serialize its cameras layer.

    The JSON is built here, inside the *parsing* phase, so a non-finite pose surfaces as
    a deterministic parse failure rather than an ``OSError``-shaped one during the write.
    """
    files = colmap.model_files(model_dir)
    cameras = colmap.read_cameras(model_dir) if files.cameras else {}
    images = colmap.read_images(model_dir) if files.images else []
    drawn = [image for image in images if image.camera_id in cameras]
    payload = colmap.camera_layer_json(cameras, drawn)
    distorted = tuple(
        sorted(
            {
                cameras[image.camera_id].model
                for image in drawn
                if colmap.has_distortion(cameras[image.camera_id])
            }
        )
    )
    distorted_count = sum(1 for image in drawn if colmap.has_distortion(cameras[image.camera_id]))
    return _ColmapModel(
        model_dir=model_dir,
        files=files,
        cameras=cameras,
        images_total=len(images),
        drawn=drawn,
        centers=colmap.camera_centers(drawn),
        # Compact separators: this chunk is fetched over the same route as the binary
        # ones and there is no reason to ship indentation. allow_nan=False turns a NaN
        # pose into a deterministic failure instead of JSON no parser accepts.
        camera_payload=json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8"),
        distorted=distorted,
        distorted_count=distorted_count,
    )


def _bbox_of(points: np.ndarray) -> list[float]:
    """Axis-aligned bounds of a point set, as the manifest's flat six-tuple."""
    if points.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    low = np.asarray(points, dtype=np.float64).min(axis=0)
    high = np.asarray(points, dtype=np.float64).max(axis=0)
    return [*(float(value) for value in low), *(float(value) for value in high)]


def _union_bbox(first: list[float], second: list[float]) -> list[float]:
    return [
        *(min(first[axis], second[axis]) for axis in range(3)),
        *(max(first[axis + 3], second[axis + 3]) for axis in range(3)),
    ]


def _camera_poster_sample(centers: np.ndarray) -> dict[str, Any]:
    """Poster inputs for a scene whose only geometry is its cameras."""
    return {
        "positions": centers,
        "colors": np.full((int(centers.shape[0]), 3), 0.72, dtype=np.float32),
        "opacities": None,
        "radii": None,
    }


def _registered_image_name(value: str) -> str | None:
    if not value or value.startswith("/") or "\\" in value or "\x00" in value:
        return None
    normalized = posixpath.normpath(value)
    if normalized in {"", ".", ".."} or normalized.startswith("../"):
        return None
    return normalized


def _derive_bundle_camera_previews(
    archive_path: str,
    members: tuple[tuple[str, str], ...],
    images: list[colmap.ColmapImage],
    directory: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Publish bounded previews for unique archive/image-name matches."""

    artifacts: dict[str, dict[str, Any]] = {}
    stats = {
        "registered": len(images),
        "matched": 0,
        "published": 0,
        "ambiguous": 0,
        "unreadable": 0,
    }
    name_counts: dict[str, int] = {}
    for image in images:
        normalized = _registered_image_name(image.name)
        if normalized is not None:
            name_counts[normalized] = name_counts.get(normalized, 0) + 1
    wanted = {name for name, count in name_counts.items() if count == 1}
    matches_by_name: dict[str, list[str]] = {name: [] for name in wanted}
    # One archive pass, proportional to path components rather than
    # registered-images × archive-members. A suffix is admitted only at a slash
    # boundary, preserving the prior exact matching contract.
    for normalized, actual in members:
        suffixes = {normalized}
        suffixes.update(
            normalized[offset + 1 :] for offset, char in enumerate(normalized) if char == "/"
        )
        for suffix in suffixes & wanted:
            matches_by_name[suffix].append(actual)
    with zipfile.ZipFile(archive_path) as archive:
        by_actual = {entry.filename: entry for entry in archive.infolist()}
        for image in sorted(images, key=lambda item: (item.name, item.image_id)):
            normalized_name = _registered_image_name(image.name)
            if normalized_name is None or name_counts[normalized_name] != 1:
                stats["ambiguous"] += 1
                continue
            matches = matches_by_name.get(normalized_name, [])
            if len(matches) != 1:
                if len(matches) > 1:
                    stats["ambiguous"] += 1
                continue
            stats["matched"] += 1
            # Match accounting covers the complete registration table. Pixel decode
            # stays deliberately bounded: after the deterministic preview budget is
            # full, remaining exact matches are catalog facts rather than hidden I/O.
            if len(artifacts) >= _BUNDLE_MAX_PREVIEWS:
                continue
            entry = by_actual.get(matches[0])
            if entry is None or entry.file_size < 1 or entry.file_size > _BUNDLE_MAX_IMAGE_BYTES:
                stats["unreadable"] += 1
                continue
            try:
                with archive.open(entry) as source, Image.open(source) as opened:
                    source_width, source_height = opened.size
                    if (
                        source_width < 1
                        or source_height < 1
                        or source_width * source_height > _BUNDLE_MAX_IMAGE_PIXELS
                    ):
                        stats["unreadable"] += 1
                        continue
                    opened.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    display = opened.convert("RGB")
                    buffer = io.BytesIO()
                    display.save(buffer, format="JPEG", quality=88, optimize=True)
                    width, height = display.size
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                stats["unreadable"] += 1
                continue
            index = len(artifacts)
            write_atomic(Path(directory) / f"camera-image_{index:05d}.jpg", buffer.getvalue())
            artifacts[image.name] = {
                "artifact_index": index,
                "width": width,
                "height": height,
                "source_width": source_width,
                "source_height": source_height,
            }
            stats["published"] += 1
    return artifacts, stats


def _next_manifest_chunk_index(document: dict[str, Any]) -> int:
    indices = [
        int(chunk["index"])
        for layer in document.get("layers", [])
        if isinstance(layer, dict)
        for chunk in layer.get("chunks", [])
        if isinstance(chunk, dict) and isinstance(chunk.get("index"), int)
    ]
    return max(indices, default=-1) + 1


def _run_colmap(job: Scene3dDeriveJob, model_dir: str) -> dict[str, Any]:
    """Derive a COLMAP sparse model: points through the normal path, cameras beside it."""
    try:
        model = _read_colmap_model(model_dir)
    except ValueError as exc:  # ColmapFormatError and json's non-finite guard
        raise DeterministicDerivativeError("unsupported_scene_source") from exc
    except MemoryError as exc:
        raise TransientDerivativeError("scene_derive_resources") from exc
    except OSError as exc:
        raise TransientDerivativeError("scene_source_unavailable") from exc
    point_scan = streaming.PointScan(0, 0, 0, [0.0] * 6, [0.0] * 6)
    if model.files.points3d:
        try:
            point_scan = streaming.scan_points(lambda: colmap.iter_points3d(model.model_dir))
        except ValueError as exc:
            raise DeterministicDerivativeError("unsupported_scene_source") from exc
        except MemoryError as exc:
            raise TransientDerivativeError("scene_derive_resources") from exc
        except OSError as exc:
            raise TransientDerivativeError("scene_source_unavailable") from exc
    if point_scan.valid_total < 1 and model.camera_count < 1:
        raise DeterministicDerivativeError("empty_scene_source")

    derived: streaming.StreamedPoints | None = None
    sample = _camera_poster_sample(model.centers)
    if point_scan.valid_total:
        try:
            derived = streaming.derive_points(
                directory=job.dst_dir,
                iter_blocks=lambda: colmap.iter_points3d(model.model_dir),
                scan=point_scan,
                max_per_chunk=job.max_splats_per_chunk,
                tier_count=job.tier_count,
                preview_points=job.preview_points,
                poster_sample=job.poster_sample,
            )
            sample = derived.sample
        except ValueError as exc:
            raise DeterministicDerivativeError("unsupported_scene_source") from exc
        except MemoryError as exc:
            raise TransientDerivativeError("scene_derive_resources") from exc

    try:
        entries = derived.entries if derived is not None else []
        camera_entry: dict[str, Any] | None = None
        if model.camera_count:
            # After every point chunk, so a model's point chunk indices do not move when
            # cameras are present. The renderer fetches this through the same
            # /scene3d/chunk/{n} route and decodes it as UTF-8 JSON.
            index = len(entries)
            write_atomic(Path(job.dst_dir) / CHUNK_NAME.format(index=index), model.camera_payload)
            camera_entry = {
                "index": index,
                "count": model.camera_count,
                "bytes": len(model.camera_payload),
                "origin": [0.0, 0.0, 0.0],
                "bbox": _bbox_of(model.centers),
            }
        rendered = poster.render_poster(
            os.path.join(job.dst_dir, POSTER_NAME),
            positions=sample["positions"],
            colors=sample["colors"],
            opacities=sample["opacities"],
            radii=sample["radii"],
            total=point_scan.valid_total or model.camera_count,
        )
        document = _build_colmap_manifest(
            job, model, derived, point_scan, entries, camera_entry, rendered
        )
        _write_manifest(job.dst_dir, document)
    except ValueError as exc:
        # `allow_nan=False` refusing a non-finite number it was handed. Point coordinates
        # and poses are filtered upstream, so reaching here means this source produced a
        # bound we cannot describe — deterministic either way, and a failure marker beats
        # an unhandled exception the queue would redeliver until `max_deliver`.
        raise DeterministicDerivativeError("unsupported_scene_source") from exc
    except OSError as exc:
        raise TransientDerivativeError("scene_output_unavailable") from exc

    return {
        "resource_id": job.resource_id,
        "dst_dir": job.dst_dir,
        "status": "succeeded",
        "scene_kind": "colmap",
        "total": point_scan.valid_total,
        "camera_count": model.camera_count,
        "chunk_count": len(entries) + (1 if camera_entry else 0),
        "tier_count": len(derived.tiers) if derived is not None else 0,
        "declared_sh_degree": 0,
        "measured_sh_degree": 0,
        "stride_bytes": 0,
        "source_bytes": job.source_size_bytes,
        "manifest_path": os.path.join(job.dst_dir, MANIFEST_NAME),
        "poster_path": rendered.path,
    }


def _build_colmap_manifest(
    job: Scene3dDeriveJob,
    model: _ColmapModel,
    derived: streaming.StreamedPoints | None,
    point_scan: streaming.PointScan,
    entries: list[dict[str, Any]],
    camera_entry: dict[str, Any] | None,
    rendered: poster.PosterResult,
) -> dict[str, Any]:
    """The §6 manifest for a COLMAP model: a point layer, a cameras layer, or both."""
    point_bbox = derived.bbox if derived is not None else None
    camera_bbox = _bbox_of(model.centers) if model.camera_count else None
    if point_bbox is None:
        bbox = camera_bbox or [0.0] * 6
    elif camera_bbox is None:
        bbox = point_bbox
    else:
        # The frusta are part of the scene, so the reported box covers them. Framing
        # still happens on bbox_robust, which stays the geometry's percentile box.
        bbox = _union_bbox(point_bbox, camera_bbox)
    bbox_robust = derived.bbox_robust if derived is not None else _robust_bbox(model.centers)
    up_axis, up_basis = manifest.infer_up_axis(bbox)

    layers: list[dict[str, Any]] = []
    limitations: list[str] = []
    if derived is not None:
        layers.append(
            manifest.build_layer(
                layer_type="points",
                encoding="upc-v1",
                total=derived.total,
                chunks=entries,
                tiers=[list(tier) for tier in derived.tiers],
                activation_domain="post",
                source_frame="source",
                quantization={"center": "f32-exact", "color": "u8-srgb"},
            )
        )
        limitations.append(
            "Point colours are served exactly as the source stores them, in sRGB; the renderer "
            "performs the single conversion to linear light."
        )
        limitations.append(
            "COLMAP point positions are stored as float64 and are served as float32 relative to "
            "each chunk's origin, which is the precision the GPU consumes."
        )
    if point_scan.nonfinite:
        limitations.append(
            f"{point_scan.nonfinite:,} of {point_scan.source_total:,} points carried a non-finite "
            "coordinate (NaN or infinity) and were dropped: they cannot be placed in space. "
            "Every other point was kept."
        )
    if camera_entry is not None:
        layers.append(
            manifest.build_layer(
                layer_type="cameras",
                encoding="json",
                total=model.images_total,
                chunks=[camera_entry],
                tiers=[[int(camera_entry["index"])]],
                activation_domain="post",
                # COLMAP's own convention: world-to-camera, right-down-forward. The
                # renderer owns the inversion and the diag(1, -1, -1) flip (contract §2).
                source_frame="rdf",
                # Keyed to what the provenance panel can actually render. The `center`
                # line is deliberately a denial: the panel labels that field "centre",
                # and a reader must not come away thinking `tvec` is a camera position.
                quantization={
                    "rotation": "f64-exact quaternion, (w, x, y, z), world-to-camera",
                    "center": "not transmitted — tvec is the world-to-camera translation",
                },
            )
        )
        limitations.extend(
            manifest.camera_limitations(
                camera_count=model.images_total,
                drawn_count=model.camera_count,
                distorted_count=model.distorted_count,
                distorted_models=model.distorted,
                has_points=point_scan.valid_total > 0,
                has_rig_metadata=model.files.has_rig_metadata,
            )
        )
    if derived is not None:
        tier_zero = sum(derived.entries[index]["count"] for index in derived.tiers[0])
        limitations.append(
            f"Tier 0 is a deterministic uniform sample of {tier_zero:,} of "
            f"{derived.total:,} finite COLMAP points. Each later tier adds another "
            "deterministic refinement, and the union of every tier contains every finite "
            "source point exactly once."
        )
    limitations.extend(_view_limitations(rendered, up_axis, up_basis))
    return manifest.build_manifest(
        resource_id=job.resource_id,
        scene_kind="colmap",
        source_format="colmap",
        writer=None,
        # What the source declares, not what survived: the layer's `total` carries the
        # kept count, and the difference is spelled out in `limitations`.
        vertex_count=point_scan.source_total,
        source_bytes=job.source_size_bytes,
        declared_sh_degree=0,
        measured_sh_degree=0,
        # COLMAP records are variable-width by construction — a name of arbitrary length
        # and a track of arbitrary length — so there is no stride to report.
        stride_bytes=0,
        bbox=bbox,
        bbox_robust=bbox_robust,
        up_axis=up_axis,
        up_axis_basis=up_basis,
        layers=layers,
        limitations=limitations,
        source_sha256=job.source_sha256,
    )


def _view_limitations(rendered: poster.PosterResult, up_axis: str, up_basis: str) -> list[str]:
    """What the poster and the up-axis hint are, and are not."""
    return [
        f"The poster image is a CPU orthographic approximation along the {'xyz'[rendered.axis]} "
        f"axis, drawn from {rendered.rendered:,} of {rendered.total:,} elements one layer deep, "
        "with no blending between overlapping elements and framed on the middle 98% of the "
        "scene so outliers do not shrink it. It is not the WebGL render.",
        f"'{up_axis}' is a view hint for the camera controls ({up_basis}); the geometry is never "
        "rotated and stays in the source world frame.",
    ]
