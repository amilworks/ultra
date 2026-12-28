"""The ``scene.derive`` batch job: convert a scene file into chunks + manifest + poster.

Mirrors ``image.derive_pyramid`` (:mod:`ultra_deepagents.imaging.job`) on the same worker
node and shares its errors and locks (:mod:`ultra_deepagents.derivatives`). The NATS worker
wraps :func:`run_scene3d_derive_job`.

PLY point conversion makes two sequential passes deliberately and writes bounded additive
density tiers. Gaussian PLY conversion measures the same source independently, then uses
Spark's pinned quality builder to publish a paged, view-adaptive RAD tree. Unlike uniform
subsampling, its coarse nodes merge Gaussian distributions and preserve scene coverage.

A COLMAP sparse model arrives as a ZIP: a regular file gets Range serving, sha dedupe,
retention GC and agent staging for free. It derives through the same bounded two-pass
point stream as PLY and emits ``UPC1`` tiers; its posed cameras become one extra
``cameras`` layer carrying a single JSON chunk. That chunk is written **after** every
point chunk so point chunk indices — and therefore every cached chunk URL — are identical
whether or not the model has cameras.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import zipfile
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ultra_deepagents.derivatives.errors import (
    DeterministicDerivativeError,
    TransientDerivativeError,
)
from ultra_deepagents.derivatives.files import fsync_directory, write_atomic
from ultra_deepagents.derivatives.locks import publication_lock, work_lock
from ultra_deepagents.safe_storage import open_directory_chain_no_follow
from ultra_deepagents.scene3d import colmap, manifest, ply, poster, rad_lod, streaming
from ultra_deepagents.scene3d.archive import (
    _extract_scene3d_zip,
    _ExtractedSceneArchive,
    _looks_like_zip,
)
from ultra_deepagents.scene3d.chunks import CHUNK_NAME
from ultra_deepagents.scene3d.publication import (
    _BUNDLE_MAX_PREVIEWS,
    MANIFEST_NAME,
    POSTER_NAME,
    Scene3dDeriveJob,
    _publication_target,
    _published_scene_matches,
    _published_scene_result,
    _validate_job_options,
    _write_failure_marker,
    _write_manifest,
    failure_marker_path,
)
from ultra_deepagents.scene3d.reconstruction import (
    _bbox_of,
    _derive_bundle_camera_previews,
    _next_manifest_chunk_index,
    _read_colmap_model,
    _run_colmap,
    _union_bbox,
    _view_limitations,
)

__all__ = ["run_scene3d_derive_job"]
_SCALE_NAMES = ("scale_0", "scale_1", "scale_2")
_ROT_NAMES = ("rot_0", "rot_1", "rot_2", "rot_3")
_DC_NAMES = ("f_dc_0", "f_dc_1", "f_dc_2")


def _ply_property_provenance(
    header: ply.PlyHeader,
    scene_kind: str,
    *,
    retained_sh_degree: int = 0,
) -> dict[str, Any]:
    """Describe exactly which declared properties reach the viewer.

    ``retained_sh_degree`` is the highest spherical-harmonic band the splat artifact
    keeps. Point display values that do not exist in the source are named explicitly
    rather than being presented as source colour.
    """

    names = header.names
    preserved_names: set[str]
    synthesized: list[str] = []
    if scene_kind == "splat":
        preserved_names = {
            "x",
            "y",
            "z",
            *_DC_NAMES,
            "opacity",
            *_SCALE_NAMES,
            *_ROT_NAMES,
        }
        rest = ply.f_rest_names(header)
        if retained_sh_degree and rest and len(rest) % 3 == 0:
            per_channel = len(rest) // 3
            for index, name in enumerate(rest):
                band = int(np.floor(np.sqrt((index % per_channel) + 1)))
                if band <= retained_sh_degree:
                    preserved_names.add(name)
    else:
        preserved_names = {"x", "y", "z"}
        has_rgb = header.has("red", "green", "blue")
        if has_rgb:
            preserved_names.update(("red", "green", "blue"))
            if header.has("alpha"):
                preserved_names.add("alpha")
            else:
                synthesized.append("alpha=255")
        else:
            synthesized.extend(("red=255", "green=255", "blue=255", "alpha=255"))

    preserved = [name for name in names if name in preserved_names]
    omitted = [name for name in names if name not in preserved_names]
    omitted_elements = [
        {"name": element.name, "count": int(element.count)}
        for element in header.elements
        if element.name != header.element and element.count > 0
    ]
    return {
        "preserved": preserved,
        "synthesized": synthesized,
        "omitted": omitted,
        "omitted_elements": omitted_elements,
    }


def _ply_provenance_limitations(
    header: ply.PlyHeader, scene_kind: str, provenance: dict[str, Any]
) -> list[str]:
    sentences: list[str] = []
    if scene_kind == "pointcloud":
        if header.has("red", "green", "blue"):
            sentences.append(
                "Source RGB properties are retained in the u8-sRGB display channel; integer "
                "values are clipped to [0,255], normalized floating values are converted to "
                "[0,255], and the renderer performs the single conversion to linear light."
            )
        else:
            sentences.append(
                "The source has no RGB colour triplet. Lens synthesizes opaque white "
                "display colour so the coordinates remain visible; that colour is not source data."
            )
    for element in provenance["omitted_elements"]:
        if element["name"].lower() == "face":
            sentences.append(
                f"The source declares {element['count']:,} face topology record(s); topology is "
                "not transmitted, so Lens renders vertices as points rather than a surface mesh."
            )
        else:
            sentences.append(
                f"The source declares {element['count']:,} {element['name']} element record(s) "
                "that are not transmitted to the viewer."
            )
    return sentences


def _run_reconstruction_bundle(
    job: Scene3dDeriveJob,
    extracted: _ExtractedSceneArchive,
) -> dict[str, Any]:
    if extracted.ply_path is None or extracted.geometry_member is None:
        raise DeterministicDerivativeError("reconstruction_geometry_missing")
    geometry_job = replace(job, src_path=extracted.ply_path)
    result = _run(
        geometry_job,
    )
    manifest_path = os.path.join(job.dst_dir, MANIFEST_NAME)
    with open(manifest_path, encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("scene_kind") != "splat":
        raise DeterministicDerivativeError("reconstruction_geometry_not_splat")

    model = _read_colmap_model(extracted.model_dir)
    if model.camera_count < 1:
        raise DeterministicDerivativeError("reconstruction_cameras_missing")
    image_artifacts, image_stats = _derive_bundle_camera_previews(
        job.src_path,
        extracted.image_members,
        model.drawn,
        job.dst_dir,
    )
    camera_payload = json.dumps(
        colmap.camera_layer_json(model.cameras, model.drawn, image_artifacts),
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    camera_index = _next_manifest_chunk_index(document)
    write_atomic(Path(job.dst_dir) / CHUNK_NAME.format(index=camera_index), camera_payload)
    camera_bbox = _bbox_of(model.centers)
    camera_entry = {
        "index": camera_index,
        "count": model.camera_count,
        "bytes": len(camera_payload),
        "origin": [0.0, 0.0, 0.0],
        "bbox": camera_bbox,
    }
    document["layers"].append(
        manifest.build_layer(
            layer_type="cameras",
            encoding="json",
            total=model.images_total,
            chunks=[camera_entry],
            tiers=[[camera_index]],
            activation_domain="post",
            source_frame="rdf",
            quantization={
                "rotation": "f64-exact quaternion, (w, x, y, z), world-to-camera",
                "center": "not transmitted — tvec is the world-to-camera translation",
            },
        )
    )
    world = document["world"]
    world["bbox"] = _union_bbox(list(world["bbox"]), camera_bbox)
    document["scene_kind"] = "reconstruction"
    source = document["source"]
    source["format"] = "reconstruction_bundle"
    source["geometry_member"] = extracted.geometry_member
    source["colmap_model_path"] = extracted.model_member_path
    source["geometry_bytes"] = source["bytes"]
    source["container_bytes"] = job.source_size_bytes
    source["bytes"] = job.source_size_bytes
    document["reconstruction"] = {
        "registered_images": image_stats["registered"],
        "matched_images": image_stats["matched"],
        "preview_images": image_stats["published"],
        "preview_limit": _BUNDLE_MAX_PREVIEWS,
        "ambiguous_images": image_stats["ambiguous"],
        "unreadable_images": image_stats["unreadable"],
    }
    document["limitations"].extend(
        [
            "The Gaussian geometry and COLMAP cameras remain in their shared source world frame; no alignment transform is inferred or applied.",
            f"{image_stats['published']:,} of {model.images_total:,} registered camera images have bounded previews. A preview is published only for one exact, unique archive-member match.",
            "Camera previews are display references only. They are not resampled into the reconstruction and EXIF orientation is not applied, so camera pixel coordinates remain auditable.",
        ]
    )
    if model.files.points3d:
        document["limitations"].append(
            "The bundle's COLMAP points3D table is not drawn because the Gaussian PLY is the declared primary geometry; camera calibration remains available for alignment checks."
        )
    document["service_urls"]["camera_image"] = (
        f"/v2/uploads/{job.resource_id}/scene3d/image/{{index}}"
    )
    _write_manifest(job.dst_dir, document)
    result.update(
        {
            "scene_kind": "reconstruction",
            "camera_count": model.camera_count,
            "camera_image_count": image_stats["published"],
            "chunk_count": int(result.get("chunk_count", 0)) + 1,
            "source_bytes": job.source_size_bytes,
        }
    )
    return result


def run_scene3d_derive_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Run a ``scene.derive`` job and return a completion-event payload.

    The job names its source by digest, and the complete digest-named directory becomes
    visible with one atomic rename.
    """
    job = Scene3dDeriveJob.from_dict(payload)
    target, destination = _publication_target(job)
    generation = target.verify_source(job.source_sha256, job.source_size_bytes)
    try:
        _validate_job_options(job)
        with work_lock(target, "scene3d"):
            target.require_unchanged(generation)
            if _published_scene_matches(destination, job):
                return _published_scene_result(destination, job)
            try:
                with open_directory_chain_no_follow(target.upload_root, ("derived",), create=True):
                    pass
                temporary = Path(
                    tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
                )
            except (OSError, ValueError) as exc:
                raise TransientDerivativeError("scene_output_unavailable") from exc
            try:
                result = _run(replace(job, dst_dir=str(temporary)))
                target.require_unchanged(generation)
                with publication_lock(target):
                    target.require_unchanged(generation)
                    if destination.exists() or destination.is_symlink():
                        if _published_scene_matches(destination, job):
                            return _published_scene_result(destination, job)
                        existing = destination.lstat()
                        if not stat.S_ISDIR(existing.st_mode) or stat.S_ISLNK(existing.st_mode):
                            raise TransientDerivativeError("scene_destination_invalid")
                        shutil.rmtree(destination)
                    os.replace(temporary, destination)
                    fsync_directory(destination.parent)
                    with suppress(OSError):
                        os.remove(failure_marker_path(str(destination)))
                result["dst_dir"] = str(destination)
                result["manifest_path"] = str(destination / MANIFEST_NAME)
                result["poster_path"] = str(destination / POSTER_NAME)
                return result
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary, ignore_errors=True)
    except DeterministicDerivativeError as exc:
        with publication_lock(target):
            target.require_unchanged(generation)
            _write_failure_marker(job, exc)
        raise


def _run(job: Scene3dDeriveJob) -> dict[str, Any]:
    """Write one complete scene into the job's (private) destination directory."""
    # The control plane recognises a COLMAP model or a reconstruction bundle from the
    # archive's central directory alone.
    if _looks_like_zip(job.src_path):
        with tempfile.TemporaryDirectory(prefix="scene3d-zip-") as staged:
            try:
                extracted = _extract_scene3d_zip(job.src_path, staged)
            except zipfile.BadZipFile as exc:
                raise DeterministicDerivativeError("unsupported_scene_source") from exc
            except OSError as exc:
                raise TransientDerivativeError("scene_source_unavailable") from exc
            if extracted is None:
                raise DeterministicDerivativeError("unsupported_scene_source")
            if extracted.ply_path is not None:
                return _run_reconstruction_bundle(job, extracted)
            return _run_colmap(job, extracted.model_dir)

    try:
        source_bytes = os.path.getsize(job.src_path)
        header = ply.read_header(job.src_path)
    except NotImplementedError as exc:
        raise DeterministicDerivativeError("unsupported_scene_encoding") from exc
    except ply.PlyFormatError as exc:
        if "ASCII PLY" in str(exc):
            raise DeterministicDerivativeError("unsupported_scene_encoding") from exc
        raise DeterministicDerivativeError("unsupported_scene_source") from exc
    except ValueError as exc:  # Encoder shape checks.
        raise DeterministicDerivativeError("unsupported_scene_source") from exc
    except OSError as exc:
        raise TransientDerivativeError("scene_source_unavailable") from exc
    if header.count < 1:
        raise DeterministicDerivativeError("empty_scene_source")

    try:
        scene_kind = ply.detect_scene_kind(header)
        if scene_kind == "splat":
            analysis = streaming.analyze_splats(
                path=job.src_path,
                header=header,
                poster_sample=job.poster_sample,
            )
            if analysis.nonfinite:
                # Spark's native builder reads the original PLY and cannot omit invalid
                # rows while preserving a source-index proof, so publishing that artifact
                # would make its count and spatial tree disagree with the manifest. Fail
                # closed rather than present a plausible but scientifically unaccounted-for
                # scene.
                raise DeterministicDerivativeError("nonfinite_scene_coordinates")
            # The retained degree changes both source semantics and browser residency, so
            # it comes from a scan of every row: one non-zero coefficient anywhere in the
            # source is sufficient to retain its band.
            lod = rad_lod.build_paged_rad(
                job.src_path,
                job.dst_dir,
                retained_sh_degree=analysis.measured_sh_degree,
            )
            rendered = poster.render_poster(
                os.path.join(job.dst_dir, POSTER_NAME),
                positions=analysis.sample["positions"],
                colors=analysis.sample["colors"],
                opacities=analysis.sample["opacities"],
                radii=analysis.sample["radii"],
                total=analysis.total,
            )
            document = _build_rad_manifest(job, header, analysis, lod, rendered, source_bytes)
            _write_manifest(job.dst_dir, document)
            return {
                "resource_id": job.resource_id,
                "dst_dir": job.dst_dir,
                "status": "succeeded",
                "scene_kind": "splat",
                "total": analysis.total,
                "chunk_count": len(lod.chunks) + 1,
                "tier_count": 0,
                "declared_sh_degree": ply.declared_sh_degree(header),
                "measured_sh_degree": analysis.measured_sh_degree,
                "stride_bytes": header.stride,
                "source_bytes": source_bytes,
                "manifest_path": os.path.join(job.dst_dir, MANIFEST_NAME),
                "poster_path": rendered.path,
            }

        derived = streaming.derive_points(
            directory=job.dst_dir,
            iter_blocks=streaming.ply_blocks(job.src_path, header),
            scan=streaming.scan_ply(job.src_path, header),
            max_per_chunk=job.max_splats_per_chunk,
            tier_count=job.tier_count,
            preview_points=job.preview_points,
            poster_sample=job.poster_sample,
            has_alpha=header.has("alpha"),
        )
        rendered = poster.render_poster(
            os.path.join(job.dst_dir, POSTER_NAME),
            positions=derived.sample["positions"],
            colors=derived.sample["colors"],
            opacities=derived.sample["opacities"],
            radii=derived.sample["radii"],
            total=derived.total,
        )
        document = _build_point_manifest(job, header, derived, rendered, source_bytes)
        _write_manifest(job.dst_dir, document)
    except NotImplementedError as exc:
        raise DeterministicDerivativeError("unsupported_scene_encoding") from exc
    except ValueError as exc:
        raise DeterministicDerivativeError("unsupported_scene_source") from exc
    except MemoryError as exc:
        raise TransientDerivativeError("scene_derive_resources") from exc
    except OSError as exc:
        raise TransientDerivativeError("scene_source_or_output_unavailable") from exc

    return {
        "resource_id": job.resource_id,
        "dst_dir": job.dst_dir,
        "status": "succeeded",
        "scene_kind": scene_kind,
        "total": derived.total,
        "chunk_count": len(derived.entries),
        "tier_count": len(derived.tiers),
        "declared_sh_degree": 0,
        "measured_sh_degree": 0,
        "stride_bytes": header.stride,
        "source_bytes": source_bytes,
        "manifest_path": os.path.join(job.dst_dir, MANIFEST_NAME),
        "poster_path": rendered.path,
    }


def _build_rad_manifest(
    job: Scene3dDeriveJob,
    header: ply.PlyHeader,
    analysis: streaming.SplatAnalysis,
    lod: rad_lod.RadLodResult,
    rendered: poster.PosterResult,
    source_bytes: int,
) -> dict[str, Any]:
    """Manifest for the preferred, appearance-preserving Gaussian LoD path."""

    up_axis, up_basis = manifest.infer_up_axis(analysis.bbox)
    declared = ply.declared_sh_degree(header)
    retained = analysis.measured_sh_degree
    layer = manifest.build_layer(
        layer_type="splats",
        encoding=rad_lod.RAD_FORMAT,
        total=analysis.total,
        chunks=[],
        tiers=[],
        activation_domain="post",
        source_frame="source",
        quantization={
            "center": "spark-rad-resolved-per-asset",
            "scale": "spark-rad-resolved-per-asset",
            "rotation": "spark-rad-resolved-per-asset",
            "color": "spark-rad-resolved-per-asset",
            "out_of_range_color_fraction": round(analysis.out_of_range_color_fraction, 6),
        },
    )
    layer["lod"] = {
        "format": rad_lod.RAD_FORMAT,
        "method": lod.method,
        "builder_revision": lod.builder_revision,
        "paged": True,
        "source_elements": analysis.total,
        # `analyze_splats` obtains this from an exact full-source scan. The browser may
        # therefore budget the texture planes Spark actually stores without risking a
        # late, spatially-localized view-dependent coefficient being discarded.
        "max_sh_degree": retained,
        "header": {"name": lod.header.name, "bytes": lod.header.bytes},
        "chunks": [{"name": item.name, "bytes": item.bytes} for item in lod.chunks],
    }
    limitations: list[str] = []
    if retained < declared:
        limitations.append(
            f"The source declares spherical-harmonic degree {declared}, but every f_rest "
            f"coefficient above degree {retained} is exactly zero across all "
            f"{header.count:,} source splats. The RAD artifact retains degree {retained} "
            "and omits only those proven-empty bands."
        )
    limitations.extend(
        [
            "The interactive view uses Spark's quality Bhattacharyya-distance Gaussian LoD "
            "tree. Coarse nodes are merged Gaussian distributions, not a sparse subset of the "
            "source, and the renderer selects nodes for the current camera within the device "
            "budget. All finite source splats inform the tree, but they are not all drawn at "
            "once unless the view and device budget select the finest leaves.",
            "RAD center, colour, scale, rotation, opacity, and retained spherical-harmonic "
            "ranges are resolved per asset by the pinned Spark 2.1.0 quality encoder. The "
            "manifest reports the source gamut measurement independently; display clipping "
            "still occurs only at the final framebuffer.",
        ]
    )
    property_provenance = _ply_property_provenance(header, "splat", retained_sh_degree=retained)
    limitations.extend(_ply_provenance_limitations(header, "splat", property_provenance))
    limitations.extend(_view_limitations(rendered, up_axis, up_basis))
    document = manifest.build_manifest(
        resource_id=job.resource_id,
        scene_kind="splat",
        source_format="ply",
        writer=ply.source_writer(header),
        vertex_count=analysis.source_total,
        source_bytes=source_bytes,
        declared_sh_degree=declared,
        measured_sh_degree=analysis.measured_sh_degree,
        stride_bytes=header.stride,
        bbox=analysis.bbox,
        bbox_robust=analysis.bbox_robust,
        up_axis=up_axis,
        up_axis_basis=up_basis,
        layers=[layer],
        limitations=limitations,
        source_sha256=job.source_sha256,
        property_provenance=property_provenance,
    )
    document["service_urls"]["lod"] = f"/v2/uploads/{job.resource_id}/scene3d/lod/{lod.header.name}"
    return document


def _build_point_manifest(
    job: Scene3dDeriveJob,
    header: ply.PlyHeader,
    derived: streaming.StreamedPoints,
    rendered: poster.PosterResult,
    source_bytes: int,
) -> dict[str, Any]:
    """Manifest for a PLY point map.

    Tiers are additive partitions: every finite source row appears in exactly one tier,
    and their cumulative union is the complete source.
    """

    up_axis, up_basis = manifest.infer_up_axis(derived.bbox)
    centre_quantization = (
        "f32-exact"
        if derived.max_position_error == 0.0
        else f"f32, max absolute source error {derived.max_position_error:.9g}"
    )
    layer = manifest.build_layer(
        layer_type="points",
        encoding="upc-v1",
        total=derived.total,
        chunks=derived.entries,
        tiers=derived.tiers,
        activation_domain="post",
        source_frame="source",
        quantization={"center": centre_quantization, "color": "u8-srgb"},
    )

    property_provenance = _ply_property_provenance(header, "pointcloud")
    limitations = _ply_provenance_limitations(header, "pointcloud", property_provenance)
    tier_zero = sum(derived.entries[index]["count"] for index in derived.tiers[0])
    limitations.append(
        f"Tier 0 is a deterministic uniform sample of {tier_zero:,} of {derived.total:,} "
        "finite source elements. Each later tier adds another deterministic refinement, and "
        "the union of every tier contains every finite source element exactly once. The viewer "
        "reports the exact displayed count whenever its device budget selects less than the "
        "complete source."
    )
    if derived.nonfinite:
        limitations.append(
            f"{derived.nonfinite:,} of {derived.source_total:,} source elements carried a NaN or "
            "infinite coordinate and were not emitted because they cannot be placed in 3D space."
        )
    limitations.extend(_view_limitations(rendered, up_axis, up_basis))
    return manifest.build_manifest(
        resource_id=job.resource_id,
        scene_kind="pointcloud",
        source_format="ply",
        writer=ply.source_writer(header),
        vertex_count=derived.source_total,
        source_bytes=source_bytes,
        declared_sh_degree=0,
        measured_sh_degree=0,
        stride_bytes=header.stride,
        bbox=derived.bbox,
        bbox_robust=derived.bbox_robust,
        up_axis=up_axis,
        up_axis_basis=up_basis,
        layers=[layer],
        limitations=limitations,
        source_sha256=job.source_sha256,
        property_provenance=property_provenance,
    )
