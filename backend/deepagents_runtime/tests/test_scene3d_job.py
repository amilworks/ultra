"""End-to-end derive: manifest schema, chunk bytes, poster, failure taxonomy.

Spark's native builder is not on a developer machine, so splat scenes run against
:func:`stub_rad_builder`. The slow test at the bottom measures the real 14,469,103-splat
file. It is skipped unless ``ULTRA_SCENE3D_REAL_PLY`` names it, because it reads 3.4 GB.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from PIL import Image
from test_scene3d_ply import (
    POSTSHOT_SPLAT_PROPS,
    splat_rows,
    write_colmap_points,
    write_ply,
    write_postshot_splats,
)
from ultra_deepagents.imaging.derivative_manifest import (
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.scene3d import job as scene_job
from ultra_deepagents.scene3d import ply, poster, rad_lod, streaming
from ultra_deepagents.scene3d.job import (
    MANIFEST_NAME,
    POSTER_NAME,
    Scene3dDeriveJob,
    failure_marker_path,
    run_scene3d_derive_job,
)

REAL_SPLAT_PLY = os.environ.get("ULTRA_SCENE3D_REAL_PLY")
REAL_SPLAT_COUNT = 14_469_103
REAL_SPLAT_STRIDE = 236


def scene_payload(tmp_path, src, **options):
    """The job the control plane publishes for ``src``."""
    content = src.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    return {
        "resource_id": "file-1",
        "src_path": str(src),
        "dst_dir": str(tmp_path / "derived" / f"file-1__scene3d.v5.sha256-{digest}"),
        "source_sha256": digest,
        "source_size_bytes": len(content),
        "splat_delivery": "spark-rad-v1",
        **options,
    }


def derive_scene(tmp_path, src, **options):
    payload = scene_payload(tmp_path, src, **options)
    result = run_scene3d_derive_job(payload)
    dst = Path(payload["dst_dir"])
    return result, json.loads((dst / MANIFEST_NAME).read_text()), dst


def stub_rad_builder(monkeypatch):
    """Stand in for Spark's native builder; returns the degrees it was asked to retain."""
    degrees = []

    def build(_source, directory, *, retained_sh_degree):
        degrees.append(retained_sh_degree)
        Path(directory, "scene-lod.rad").write_bytes(b"RAD header")
        Path(directory, "scene-lod-0.radc").write_bytes(b"RAD page")
        return rad_lod.RadLodResult(
            header=rad_lod.RadArtifact("scene-lod.rad", 10),
            chunks=[rad_lod.RadArtifact("scene-lod-0.radc", 8)],
            method="bhatt-lod-quality",
            builder_revision=rad_lod.RAD_BUILDER_REVISION,
        )

    monkeypatch.setattr(rad_lod, "build_paged_rad", build)
    return degrees


def read_failure(payload):
    return json.loads(Path(failure_marker_path(payload["dst_dir"])).read_text())


def _chunk_header(blob):
    magic = blob[0:4]
    version, flags = struct.unpack_from("<HH", blob, 4)
    count, sh_degree = struct.unpack_from("<II", blob, 8)
    bbox_min = np.frombuffer(blob[16:28], "<f4")
    bbox_max = np.frombuffer(blob[28:40], "<f4")
    origin = np.frombuffer(blob[40:52], "<f4")
    return magic, version, flags, count, sh_degree, bbox_min, bbox_max, origin


def test_splat_derive_emits_the_section_6_manifest_around_a_paged_rad_tree(tmp_path, monkeypatch):
    degrees = stub_rad_builder(monkeypatch)
    src = write_postshot_splats(tmp_path / "scene.ply", count=5000)

    result, document, dst = derive_scene(tmp_path, src)

    # The fixture declares degree 3 but every higher band is zero, so the exact scan strips
    # those empty texture planes.
    assert degrees == [0]
    assert result["status"] == "succeeded"
    assert result["chunk_count"] == 2
    assert result["tier_count"] == 0
    assert document["schema"] == "ultra.scene3d.v1"
    assert document["generator_revision"] == "scene3d-rad-v5"
    assert document["scene_kind"] == "splat"
    assert document["source"] == {
        "format": "ply",
        "writer": "postshot",
        "vertex_count": 5000,
        "bytes": os.path.getsize(src),
        "declared_sh_degree": 3,
        "measured_sh_degree": 0,
        "stride_bytes": 236,
        "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "property_provenance": {
            "preserved": [
                "x",
                "y",
                "z",
                "f_dc_0",
                "f_dc_1",
                "f_dc_2",
                "opacity",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
            ],
            "synthesized": [],
            "omitted": [f"f_rest_{index}" for index in range(45)],
            "omitted_elements": [],
        },
    }
    assert document["world"]["frame"] == "source"
    assert document["world"]["units"] == "arbitrary"
    assert len(document["world"]["bbox"]) == 6
    assert document["service_urls"] == {
        "chunk": "/v2/uploads/file-1/scene3d/chunk/{index}",
        "download": "/v2/resources/file-1/download",
        "lod": "/v2/uploads/file-1/scene3d/lod/scene-lod.rad",
    }
    layer = document["layers"][0]
    assert layer["type"] == "splats"
    assert layer["encoding"] == "spark-rad-v1"
    assert layer["total"] == 5000
    assert layer["activation_domain"] == "post"
    assert layer["source_frame"] == "source"
    assert layer["chunks"] == []
    assert layer["tiers"] == []
    assert layer["lod"]["method"] == "bhatt-lod-quality"
    assert layer["lod"]["max_sh_degree"] == 0
    assert layer["lod"]["header"] == {"name": "scene-lod.rad", "bytes": 10}
    assert (dst / "scene-lod-0.radc").read_bytes() == b"RAD page"
    assert (dst / POSTER_NAME).exists()


def test_a_redelivered_splat_job_reuses_the_committed_rad_tree(tmp_path, monkeypatch):
    degrees = stub_rad_builder(monkeypatch)
    src = write_postshot_splats(tmp_path / "scene.ply", count=500)
    derive_scene(tmp_path, src)

    reused, _document, _dst = derive_scene(tmp_path, src)

    assert degrees == [0]  # built once
    assert reused["reused"] is True
    assert reused["chunk_count"] == 2


def test_colmap_zip_with_multiple_models_fails_before_model_selection(tmp_path):
    src = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(src, "w") as archive:
        for model in ("sparse/0", "sparse/1"):
            archive.writestr(f"{model}/cameras.bin", b"")
            archive.writestr(f"{model}/images.bin", b"")

    with pytest.raises(DeterministicDerivativeError, match="ambiguous_colmap_models"):
        derive_scene(tmp_path, src)


def test_colmap_zip_discovery_is_case_insensitive(tmp_path):
    src = tmp_path / "mixed-case.zip"
    with zipfile.ZipFile(src, "w") as archive:
        archive.writestr("Sparse/0/CAMERAS.BIN", b"")
        archive.writestr("Sparse/0/IMAGES.BIN", b"")
        archive.writestr("Sparse/0/POINTS3D.BIN", b"")

    destination = tmp_path / "extracted"
    destination.mkdir()

    extracted = scene_job._extract_scene3d_zip(str(src), str(destination))

    assert extracted.model_dir == str(destination / "Sparse" / "0")


def test_a_band_populated_only_in_the_final_row_is_retained(tmp_path, monkeypatch):
    degrees = stub_rad_builder(monkeypatch)
    count = 512
    f_rest = np.zeros((count, 45), np.float32)
    f_rest[-1, 8] = 0.25  # the first coefficient of degree 3
    src = write_postshot_splats(tmp_path / "late-sh.ply", count=count, f_rest=f_rest)

    result, document, _dst = derive_scene(tmp_path, src)

    assert degrees == [3]
    assert result["measured_sh_degree"] == 3
    assert document["source"]["measured_sh_degree"] == 3
    assert document["source"]["property_provenance"]["omitted"] == []
    assert document["layers"][0]["lod"]["max_sh_degree"] == 3
    assert "declares spherical-harmonic degree" not in " ".join(document["limitations"])


def test_nonfinite_splat_coordinates_are_refused_before_the_build(tmp_path, monkeypatch):
    degrees = stub_rad_builder(monkeypatch)
    rows = splat_rows(32)
    rows["x"][7] = np.nan
    src = write_ply(tmp_path / "invalid-scene.ply", props=POSTSHOT_SPLAT_PROPS, rows=rows)

    with pytest.raises(DeterministicDerivativeError, match="nonfinite_scene_coordinates"):
        derive_scene(tmp_path, src)

    assert degrees == []


def test_chunk_bytes_match_their_manifest_entry_and_reconstruct_world_positions(tmp_path):
    rng = np.random.default_rng(3)
    # Far from the origin, where float32 centres need the chunk-local frame.
    world = rng.uniform([1000, -200, 0], [1449, -87, 1119], (2000, 3)).astype(np.float32)
    rows = {axis: world[:, column] for column, axis in enumerate("xyz")}
    src = write_ply(tmp_path / "scene.ply", props=list(rows), rows=rows)

    _result, document, dst = derive_scene(tmp_path, src, max_splats_per_chunk=300, tier_count=2)

    seen = []
    for entry in document["layers"][0]["chunks"]:
        blob = (dst / f"chunk_{entry['index']:05d}.bin").read_bytes()
        magic, version, _flags, count, sh_degree, bbox_min, bbox_max, origin = _chunk_header(blob)
        assert magic == b"UPC1"
        assert version == 1
        assert sh_degree == 0
        assert count == entry["count"]
        assert len(blob) == entry["bytes"] == 64 + count * 16
        assert np.array_equal(origin, np.asarray(entry["origin"], dtype=np.float32))
        local = np.frombuffer(blob[64 : 64 + count * 12], "<f4").reshape(count, 3)
        assert np.all(local >= bbox_min) and np.all(local <= bbox_max)
        seen.append(local + origin)
    # Every source position comes back, exactly, from chunk-local + origin.
    recovered = np.concatenate(seen)
    assert np.array_equal(recovered[np.lexsort(recovered.T)], world[np.lexsort(world.T)])


def test_point_cloud_derive_emits_upc1_with_source_srgb_colors(tmp_path):
    src = write_colmap_points(tmp_path / "points.ply", count=3000)
    header = ply.read_header(src)
    colors = np.stack(
        [
            np.concatenate([block[name] for block in ply.iter_chunks(src, header, names=(name,))])
            for name in ("red", "green", "blue")
        ],
        axis=1,
    )

    _result, document, dst = derive_scene(tmp_path, src, max_splats_per_chunk=400, tier_count=2)

    assert document["scene_kind"] == "pointcloud"
    layer = document["layers"][0]
    assert layer["type"] == "points"
    assert layer["encoding"] == "upc-v1"
    assert layer["quantization"] == {"center": "f32-exact", "color": "u8-srgb"}
    assert document["source"]["property_provenance"] == {
        "preserved": ["x", "y", "z", "red", "green", "blue"],
        "synthesized": ["alpha=255"],
        "omitted": ["nx", "ny", "nz"],
        "omitted_elements": [],
    }
    seen = []
    for entry in layer["chunks"]:
        blob = (dst / f"chunk_{entry['index']:05d}.bin").read_bytes()
        magic, _version, flags, count, sh_degree, _lo, _hi, _origin = _chunk_header(blob)
        assert magic == b"UPC1"
        assert sh_degree == 0
        assert flags == 0  # no alpha property in the source
        assert len(blob) == entry["bytes"] == 64 + count * 12 + count * 4
        rgba = np.frombuffer(blob[64 + count * 12 :], np.uint8).reshape(count, 4)
        assert np.all(rgba[:, 3] == 255)
        seen.append(rgba[:, 0:3])
    recovered = np.concatenate(seen)
    # Bytes preserved exactly: no linearization on the point path.
    assert np.array_equal(np.sort(recovered, axis=0), np.sort(colors, axis=0))


def test_colorless_point_cloud_reports_synthesized_white_display_color(tmp_path):
    rows = {
        "x": np.asarray([0.0, 1.0], dtype=np.float32),
        "y": np.asarray([0.0, 1.0], dtype=np.float32),
        "z": np.asarray([0.0, 1.0], dtype=np.float32),
        "confidence": np.asarray([0.9, 0.8], dtype=np.float32),
    }
    src = write_ply(tmp_path / "colorless.ply", props=list(rows), rows=rows)

    _result, document, dst = derive_scene(tmp_path, src, max_splats_per_chunk=256)

    assert document["source"]["property_provenance"] == {
        "preserved": ["x", "y", "z"],
        "synthesized": ["red=255", "green=255", "blue=255", "alpha=255"],
        "omitted": ["confidence"],
        "omitted_elements": [],
    }
    layer = document["layers"][0]
    blob = (dst / f"chunk_{layer['chunks'][0]['index']:05d}.bin").read_bytes()
    rgba = np.frombuffer(blob[64 + 2 * 12 :], np.uint8).reshape(2, 4)
    assert np.all(rgba == 255)
    assert "no RGB colour" in " ".join(document["limitations"])


def test_mesh_ply_discloses_omitted_face_topology(tmp_path):
    src = tmp_path / "mesh.ply"
    header = (
        b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        b"property float x\nproperty float y\nproperty float z\n"
        b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    )
    src.write_bytes(
        header
        + struct.pack("<ffffff", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        + b"\x03"
        + struct.pack("<iii", 0, 1, 0)
    )

    _result, document, _dst = derive_scene(tmp_path, src, max_splats_per_chunk=256)

    assert document["scene_kind"] == "pointcloud"
    assert document["source"]["property_provenance"]["omitted_elements"] == [
        {"name": "face", "count": 1}
    ]
    assert "face topology" in " ".join(document["limitations"])


def test_tiers_partition_the_points_and_tier_zero_is_a_reduced_preview(tmp_path):
    src = write_colmap_points(tmp_path / "large-points.ply", count=50_000)

    result, document, _dst = derive_scene(
        tmp_path, src, max_splats_per_chunk=1_000, tier_count=4, preview_points=5_000
    )

    layer = document["layers"][0]
    assert result["total"] == 50_000
    assert sum(chunk["count"] for chunk in layer["chunks"]) == 50_000
    assert sorted(index for tier in layer["tiers"] for index in tier) == list(
        range(len(layer["chunks"]))
    )
    tier_zero_count = sum(layer["chunks"][index]["count"] for index in layer["tiers"][0])
    assert 0.8 * 5_000 < tier_zero_count < 1.2 * 5_000


def test_limitations_state_the_measured_versus_declared_sh_degree(tmp_path, monkeypatch):
    stub_rad_builder(monkeypatch)
    src = write_postshot_splats(tmp_path / "zeros.ply", count=800)

    _result, document, _dst = derive_scene(tmp_path, src)

    joined = " ".join(document["limitations"])
    assert "declares spherical-harmonic degree 3" in joined
    assert "exactly zero across all 800 source splats" in joined
    assert "not the WebGL render" in joined
    assert "view hint" in joined


def test_out_of_range_color_fraction_is_reported(tmp_path, monkeypatch):
    stub_rad_builder(monkeypatch)
    rows = splat_rows(400)
    for i in range(3):
        rows[f"f_dc_{i}"] = np.full(400, 6.0, dtype=np.float32)  # 0.5 + C0*6 = 2.19
    src = write_ply(tmp_path / "hot.ply", props=POSTSHOT_SPLAT_PROPS, rows=rows)

    _result, document, _dst = derive_scene(tmp_path, src)

    assert document["layers"][0]["quantization"]["out_of_range_color_fraction"] == 1.0


def test_splat_base_colour_is_the_value_sparks_ply_reader_encodes():
    """``0.5 + SH_C0 * f_dc``, display-referred, HDR tails kept."""
    f_dc = np.array([[0.0, 1.0, -1.0], [2.5, -0.6, 0.31], [-3.5834, 7.8135, 0.0454]], np.float32)

    base, out_of_range = streaming.dc_to_base_color(f_dc)

    assert np.allclose(base, f_dc.astype(np.float64) * 0.28209479177387814 + 0.5, atol=1e-7)
    assert base[0, 0] == 0.5
    assert out_of_range == 3


def test_poster_is_a_small_deterministic_png(tmp_path, monkeypatch):
    stub_rad_builder(monkeypatch)
    src = write_postshot_splats(tmp_path / "scene.ply", count=2000)

    _result, _document, dst = derive_scene(tmp_path, src)
    first = (dst / POSTER_NAME).read_bytes()
    (dst / POSTER_NAME).unlink()
    derive_scene(tmp_path, src)
    second = (dst / POSTER_NAME).read_bytes()

    with Image.open(dst / POSTER_NAME) as image:
        assert image.mode == "RGBA"
        assert max(image.size) <= 512
        assert np.asarray(image)[:, :, 3].any()  # something was actually drawn
    assert first == second  # byte-identical across runs


def test_manifest_is_written_last_so_a_reader_never_sees_a_partial_derive(tmp_path, monkeypatch):
    src = write_colmap_points(tmp_path / "scene.ply", count=500)
    written_before_the_poster = []
    render_poster = poster.render_poster

    def spy(path, **kwargs):
        written_before_the_poster.extend(sorted(os.listdir(os.path.dirname(path))))
        return render_poster(path, **kwargs)

    monkeypatch.setattr(poster, "render_poster", spy)
    _result, document, dst = derive_scene(tmp_path, src)

    chunks = [f"chunk_{entry['index']:05d}.bin" for entry in document["layers"][0]["chunks"]]
    assert written_before_the_poster == chunks
    assert sorted(os.listdir(dst)) == sorted([*chunks, MANIFEST_NAME, POSTER_NAME])


def test_ascii_source_is_deterministic_and_writes_a_failure_marker(tmp_path):
    src = tmp_path / "ascii.ply"
    src.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
        "property float z\nend_header\n0 0 0\n1 1 1\n"
    )
    payload = scene_payload(tmp_path, src)

    with pytest.raises(DeterministicDerivativeError) as caught:
        run_scene3d_derive_job(payload)

    assert caught.value.code == "unsupported_scene_encoding"
    marker = read_failure(payload)
    assert marker["schema"] == "ultra.scene3d-derive-failure.v1"
    assert marker["code"] == "unsupported_scene_encoding"


def test_strict_job_rejects_a_catalog_digest_mismatch_without_publishing(tmp_path):
    src = write_postshot_splats(tmp_path / "scene.ply", count=64)
    wrong_digest = "0" * 64
    dst = tmp_path / "derived" / f"file-1__scene3d.v5.sha256-{wrong_digest}"

    with pytest.raises(StaleDerivativeJobError) as caught:
        derive_scene(tmp_path, src, dst_dir=str(dst), source_sha256=wrong_digest)

    assert caught.value.code == "catalog_source_digest_mismatch"
    assert not dst.exists()
    assert not os.path.exists(failure_marker_path(str(dst)))


@pytest.mark.parametrize("legacy_revision", ("", ".v2"))
def test_strict_job_rejects_a_legacy_generation_name(tmp_path, legacy_revision):
    src = write_postshot_splats(tmp_path / "scene.ply", count=64)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    legacy_dst = tmp_path / "derived" / f"file-1__scene3d{legacy_revision}.sha256-{digest}"

    with pytest.raises(StaleDerivativeJobError) as caught:
        derive_scene(tmp_path, src, dst_dir=str(legacy_dst))

    assert caught.value.code == "scene_destination_identity_mismatch"
    assert not legacy_dst.exists()


def test_strict_deterministic_failure_is_atomic_and_does_not_leak_source_path(tmp_path):
    src = write_postshot_splats(tmp_path / "private-scene-name.ply", count=80)
    src.write_bytes(src.read_bytes()[:-236])
    payload = scene_payload(tmp_path, src)
    dst = Path(payload["dst_dir"])

    with pytest.raises(DeterministicDerivativeError) as caught:
        run_scene3d_derive_job(payload)

    assert caught.value.code == "truncated_scene_source"
    marker_text = Path(failure_marker_path(str(dst))).read_text()
    marker = json.loads(marker_text)
    assert marker["source_sha256"] == payload["source_sha256"]
    assert marker["code"] == "truncated_scene_source"
    assert "src_path" not in marker_text
    assert str(src) not in marker_text
    assert not dst.exists()
    assert not list(dst.parent.glob(f".{dst.name}.tmp-*"))


def test_strict_redelivery_reuses_the_committed_generation_without_rederiving(
    tmp_path, monkeypatch
):
    src = write_colmap_points(tmp_path / "scene.ply", count=128)
    first, _document, _dst = derive_scene(tmp_path, src)

    def unexpected_rederive(*_args, **_kwargs):
        raise AssertionError("a committed immutable generation was derived twice")

    monkeypatch.setattr(streaming, "derive_points", unexpected_rederive)
    second, _document, _dst = derive_scene(tmp_path, src)

    assert first["status"] == second["status"] == "succeeded"
    assert second["reused"] is True


def test_a_published_scene_with_uniform_splat_chunks_is_still_recognised(tmp_path):
    """Earlier releases delivered splats as ``usx-v1`` chunks; those scenes stay readable."""
    content = b"immutable splat source"
    source = tmp_path / "scene.ply"
    source.write_bytes(content)
    payload = scene_payload(tmp_path, source)
    dst = Path(payload["dst_dir"])
    dst.mkdir(parents=True)
    (dst / POSTER_NAME).write_bytes(b"poster")
    (dst / "chunk_00000.bin").write_bytes(b"USX1")
    (dst / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": "ultra.scene3d.v1",
                "generator_revision": "scene3d-rad-v5",
                "scene_kind": "splat",
                "source": {"sha256": payload["source_sha256"], "bytes": len(content)},
                "layers": [{"encoding": "usx-v1", "chunks": [{"index": 0, "bytes": 4}]}],
            }
        )
    )

    result = run_scene3d_derive_job(payload)

    assert result["reused"] is True
    assert result["chunk_count"] == 1


def test_reconstruction_commit_requires_every_advertised_camera_preview(tmp_path):
    content = b"immutable reconstruction archive"
    source = tmp_path / "scene.zip"
    source.write_bytes(content)
    payload = scene_payload(tmp_path, source)
    destination = Path(payload["dst_dir"])
    destination.mkdir(parents=True)
    (destination / POSTER_NAME).write_bytes(b"poster")
    (destination / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": "ultra.scene3d.v1",
                "generator_revision": "scene3d-rad-v5",
                "scene_kind": "reconstruction",
                "source": {"sha256": payload["source_sha256"], "bytes": len(content)},
                "layers": [],
                "reconstruction": {"preview_images": 1},
            }
        )
    )
    job = Scene3dDeriveJob.from_dict(payload)

    assert scene_job._published_scene_matches(destination, job) is False
    (destination / "camera-image_00000.jpg").write_bytes(b"jpeg")
    assert scene_job._published_scene_matches(destination, job) is True


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("max_splats_per_chunk", 255),
        ("max_splats_per_chunk", 250_001),
        ("tier_count", 9),
        ("poster_sample", 500_001),
        ("preview_points", 280_001),
        ("splat_delivery", "uniform-preview"),
        ("splat_delivery", ""),
    ],
)
def test_a_job_outside_the_supported_options_is_refused(tmp_path, option, value):
    src = write_colmap_points(tmp_path / "scene.ply", count=32)
    payload = scene_payload(tmp_path, src, **{option: value})

    with pytest.raises(DeterministicDerivativeError) as caught:
        run_scene3d_derive_job(payload)

    assert caught.value.code == "invalid_scene_job"
    assert not Path(payload["dst_dir"]).exists()
    assert read_failure(payload)["code"] == "invalid_scene_job"


def test_a_job_must_name_its_splat_delivery(tmp_path):
    src = write_colmap_points(tmp_path / "scene.ply", count=32)
    payload = scene_payload(tmp_path, src)
    del payload["splat_delivery"]

    with pytest.raises(DeterministicDerivativeError, match="invalid_scene_job"):
        run_scene3d_derive_job(payload)


def test_unreadable_source_is_transient(tmp_path, monkeypatch):
    src = write_colmap_points(tmp_path / "scene.ply", count=32)
    payload = scene_payload(tmp_path, src)

    def unavailable(_path):
        raise OSError(5, "device is busy")

    monkeypatch.setattr(ply, "read_header", unavailable)
    with pytest.raises(TransientDerivativeError) as caught:
        run_scene3d_derive_job(payload)

    assert caught.value.code == "scene_source_unavailable"
    assert not os.path.exists(failure_marker_path(payload["dst_dir"]))


def test_a_successful_derive_clears_a_previous_failure_marker(tmp_path):
    src = write_colmap_points(tmp_path / "scene.ply", count=64)
    payload = scene_payload(tmp_path, src)
    marker = Path(failure_marker_path(payload["dst_dir"]))
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")

    run_scene3d_derive_job(payload)

    assert not marker.exists()


@pytest.mark.slow
@pytest.mark.skipif(
    not REAL_SPLAT_PLY or not os.path.exists(REAL_SPLAT_PLY or ""),
    reason="set ULTRA_SCENE3D_REAL_PLY to the 14.5M-splat source to measure the full file",
)
def test_real_splat_file_measures_with_exact_counts():
    """The whole 3.4 GB file: header, measured SH degree, and an exact element count."""
    header = ply.read_header(REAL_SPLAT_PLY)
    assert header.count == REAL_SPLAT_COUNT
    assert header.stride == REAL_SPLAT_STRIDE
    assert header.data_offset == 1512
    assert ply.source_writer(header) == "postshot"
    assert ply.detect_scene_kind(header) == "splat"
    assert ply.declared_sh_degree(header) == 3

    analysis = streaming.analyze_splats(path=REAL_SPLAT_PLY, header=header, poster_sample=1000)

    assert analysis.total == REAL_SPLAT_COUNT
    assert analysis.nonfinite == 0
    assert analysis.measured_sh_degree == 0  # 45 declared, all zero
