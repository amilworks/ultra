"""Which reader opens which file, the pictures of the stub, and what the native engine asks of
``libbioimage``: a stand-in answers for the library, which is not installed with the tests.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from imaging_stand_ins import draw_atlas, native_library, read_volume
from PIL import Image
from ultra_deepagents.imaging import viewerinfo_cache
from ultra_deepagents.imaging.atlas import atlas_cell
from ultra_deepagents.imaging.convert import ConvertResult
from ultra_deepagents.imaging.engine import RoutingEngine
from ultra_deepagents.imaging.engine_api import EngineUnavailable, View
from ultra_deepagents.imaging.errors import (
    EmptyRegionError,
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
)
from ultra_deepagents.imaging.job import run_derive_pyramid_job
from ultra_deepagents.imaging.native_engine import LibBioImageEngine
from ultra_deepagents.imaging.pixels import robust_window, window_to_uint8
from ultra_deepagents.imaging.stub_engine import StubEngine

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# What libbioimage gives for a tile beyond the edge, and for some reads that failed.
_NOTHING = np.empty((0, 0, 0), dtype="uint8")
_PHOTO = {
    "image_num_c": 3,
    "image_pixel_depth": 8,
    "image_pixel_format": "unsigned integer",
    "image_mode": "RGB",
}


def _pixels(png):
    return np.asarray(Image.open(io.BytesIO(png)))


@pytest.fixture()
def stub():
    return StubEngine()


@pytest.fixture
def native(monkeypatch):
    """Builds a native engine for an image with this metadata. ``read(pipeline)`` gives its
    pixels. Returns the engine and the list of the pipelines it asks for."""

    def build(meta, read=lambda _pipeline: np.zeros((1, 4, 4), dtype="uint8")):
        pipelines = native_library(
            monkeypatch,
            meta=lambda _path: meta,
            read=lambda _path, pipeline: read(pipeline),
        )
        return LibBioImageEngine(), pipelines

    return build


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """A native engine with a cache folder for viewer info, one source, and its decodes."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("ULTRA_IMGSVC_VIEWERINFO_CACHE_DIR", str(cache))
    source = tmp_path / "scan.czi"
    source.write_bytes(b"pixels")
    decodes = []

    def meta(path):
        decodes.append(path)
        return {"image_num_x": 512, "image_num_y": 256, "format": "CZI"}

    native_library(monkeypatch, meta=meta, read=None)
    engine = LibBioImageEngine()
    return types.SimpleNamespace(
        open=lambda: engine.viewer_info(str(source)), decodes=decodes, cache=cache
    )


def test_viewer_info_is_decoded_once_per_release(scan, monkeypatch):
    info = scan.open()
    assert info["axis_sizes"]["X"] == 512
    assert scan.open() == info
    assert len(scan.decodes) == 1

    monkeypatch.setattr(viewerinfo_cache, "_code_version", lambda: "the next release")
    assert scan.open() == info
    assert scan.open() == info
    assert len(scan.decodes) == 2
    assert len(list(scan.cache.iterdir())) == 1  # replaced, not one more file per release


@pytest.mark.parametrize("content", [b"", b"{", b"null", b'{"axis_sizes": {"X": 1}}'])
def test_an_unusable_viewer_info_sidecar_is_written_again(scan, content):
    info = scan.open()
    [sidecar] = scan.cache.iterdir()
    sidecar.write_bytes(content)

    assert scan.open() == info
    assert scan.open() == info
    assert len(scan.decodes) == 2


def test_stub_tile_is_png(stub):
    out = stub.tile("a.czi", View(), col=1, row=2, size=64)
    assert out.startswith(_PNG_MAGIC)


def test_stub_is_deterministic(stub):
    a = stub.tile("a.czi", View(), col=1, row=2, size=64)
    b = stub.tile("a.czi", View(), col=1, row=2, size=64)
    assert a == b


def test_stub_varies_by_request(stub):
    a = stub.tile("a.czi", View(), col=1, row=2, size=64)
    b = stub.tile("a.czi", View(), col=3, row=2, size=64)
    c = stub.tile("b.czi", View(), col=1, row=2, size=64)
    d = stub.tile("a.czi", View(channels=[0], colors=[(1.0, 0.0, 0.0)]), col=1, row=2, size=64)
    assert len({a, b, c, d}) == 4


def test_stub_answers_every_operation(stub):
    assert stub.slice_plane("a.czi", View(z=3)).startswith(_PNG_MAGIC)
    assert stub.thumbnail("a.czi", View(z=1), max_size=32).startswith(_PNG_MAGIC)
    assert draw_atlas(stub, "a.czi").startswith(_PNG_MAGIC)
    volume = read_volume(stub, "a.czi")
    assert len(volume.data) == volume.plan.byte_count
    sizes = stub.viewer_info("a.czi")["axis_sizes"]
    assert sizes["Z"] >= 1 and sizes["C"] >= 1


def test_stub_histogram_shape(stub):
    for histogram in (
        stub.display_histogram("a.czi", channels=[0], t=0, bins=16),
        stub.volume_histogram("a.czi", channel=0, t=0, bins=16),
    ):
        assert histogram["bins"] == 16
        assert len(histogram["channels"][0]["counts"]) == 16


def test_libbioimage_engine_unavailable_without_native_lib():
    try:
        import libbioimage.libbioimage  # noqa: F401
    except Exception:
        pass
    else:
        pytest.skip("libbioimage is installed; the unavailable path does not apply")
    with pytest.raises(EngineUnavailable):
        LibBioImageEngine()


def test_libbioimage_scalar_plan_rejects_unbounded_native_source_before_plane_decode(native):
    engine, pipelines = native({"image_num_x": 16_384, "image_num_y": 16_384})
    with pytest.raises(SourceTooLargeError, match="a plane has 1073741824 bytes"):
        engine.scalar_plan("oversize.nii", channel=0, t=0, sampling="box")
    assert pipelines == []


def test_libbioimage_scalar_plan_keeps_bounded_nonintegral_source_eligible(native):
    engine, _pipelines = native(
        {
            "image_num_x": 924,
            "image_num_y": 624,
            "image_num_z": 80,
            "image_num_t": 2,
            "image_num_c": 2,
        }
    )
    plan = engine.scalar_plan("bounded.czi", channel=1, t=1, sampling="box")
    assert plan.size == (462, 312, 80)
    assert (plan.channel, plan.t) == (1, 1)


def _reader_for_planes(path):
    return RoutingEngine("native", "tifffile")._for_planes(path)


def test_localized_owned_pyramid_retains_native_libbioimage_routing(tmp_path, monkeypatch):
    from ultra_deepagents.imaging import pyramid_cache

    derived = tmp_path / "uploads" / "derived"
    derived.mkdir(parents=True)
    source = derived / "sample__pyramid.tif"
    source.write_bytes(b"owned pyramid")
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_ENABLED", True)
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_DIR", str(tmp_path / "local-cache"))
    localized = pyramid_cache.localize_pyramid(str(source))

    assert localized != str(source)
    assert _reader_for_planes(localized) == "native"


def test_strict_digest_pyramid_localizes_and_retains_native_libbioimage_routing(
    tmp_path,
    monkeypatch,
):
    from ultra_deepagents.imaging import pyramid_cache

    source = tmp_path / "source.ome.tif"
    source_bytes = b"strict source generation"
    source.write_bytes(source_bytes)
    destination = tmp_path / "derived" / "sample__pyramid.tif"
    viewer_info = {
        "dims_order": "TCZYX",
        "axis_sizes": {"T": 1, "C": 1, "Z": 1, "Y": 8, "X": 16},
        "dtype": "uint16",
        "channel_names": ["Intensity"],
        "physical_spacing": {"x": 1.0, "y": 1.0, "z": 1.0},
        "metadata": {"spacing_units": {"x": "pixel", "y": "pixel", "z": "voxel"}},
        "viewer": {"tile_scheme": {"levels": [{"level": 0, "width": 16, "height": 8}]}},
        "tile_scheme": {"levels": [{"level": 0, "width": 16, "height": 8}]},
    }

    def write_artifact(src, dst, *, spec):
        with open(dst, "wb") as artifact:
            artifact.write(b"digest pyramid")
        return ConvertResult(src, dst, 0, "", "")

    result = run_derive_pyramid_job(
        {
            "resource_id": "sample",
            "src_path": str(source),
            "dst_path": str(destination),
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_size_bytes": len(source_bytes),
        },
        convert_fn=write_artifact,
        meta_fn=lambda _path: {"image_num_x": 16, "image_num_y": 8},
        viewer_info_fn=lambda _path: viewer_info,
    )
    artifact_path = result["derived_path"]
    assert "__pyramid.sha256-" in artifact_path

    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_ENABLED", True)
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_DIR", str(tmp_path / "local-cache"))
    localized = pyramid_cache.localize_pyramid(artifact_path)

    assert localized != artifact_path
    assert _reader_for_planes(localized) == "native"


@pytest.mark.parametrize(
    ("path", "for_planes"),
    [
        ("/cache/derived/sample__pyramid.tif", "native"),
        ("/data/sample.czi", "native"),
        ("/data/3f1c9a", "native"),
        ("/cache/source/sample.ome.tiff", "tifffile"),
        ("/cache/not-derived/sample__pyramid.tif", "tifffile"),
        ("/cache/derived/sample.tif", "tifffile"),
        ("/cache/derived/nested/sample__pyramid.tif", "tifffile"),
        ("/data/slide.SVS", "tifffile"),
    ],
)
def test_planes_of_an_original_tiff_are_read_with_tifffile(path, for_planes):
    assert _reader_for_planes(path) == for_planes
    # Its tiles and atlases come from the reader that also reads its pyramid.
    assert RoutingEngine("native", "tifffile")._for_grid(path) == "native"


def test_libbioimage_scalar_plan_rejects_nearest_before_meta_or_read(monkeypatch):
    asked = []
    pipelines = native_library(monkeypatch, meta=asked.append, read=None)
    with pytest.raises(ImageRequestError, match="nearest.*exact Mask"):
        LibBioImageEngine().scalar_plan("float.nii", channel=0, t=0, sampling="nearest")
    assert asked == pipelines == []


def test_libbioimage_z_downsample_is_iterative_without_retaining_factor_planes(native, monkeypatch):
    def read(pipeline):
        z = int(pipeline.split("-slice z:", 1)[1].split()[0])
        return np.full((8, 8), z, dtype="float32")

    engine, _pipelines = native({"image_num_x": 8, "image_num_y": 8, "image_num_z": 513}, read)
    monkeypatch.setattr(
        np,
        "mean",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("z reduction must not retain a list of source planes")
        ),
    )

    plan = engine.scalar_plan("deep.czi", channel=0, t=0, sampling="box")
    assert (plan.source_size.z, plan.size.z, plan.downsample.z) == (513, 257, 2)
    planes = engine.scalar_planes("deep.czi", plan, [0, 256])
    assert float(planes[0][0, 0]) == pytest.approx(0.5)
    assert float(planes[1][0, 0]) == pytest.approx(512.0)


_HUGE_META = {
    "image_num_x": 95174,
    "image_num_y": 91416,
    "image_num_resolution_levels": 11,
    "image_resolution_level_scales": (
        "1.000000,0.500000,0.249995,0.124992,0.062496,0.031248,"
        "0.015624,0.007807,0.003898,0.001944,0.000967"
    ),
}


def test_libbioimage_thumbnail_auto_selects_bounded_level_for_large_pyramid(native):
    engine, pipelines = native(_HUGE_META)
    assert engine.thumbnail("/huge.tif", View(), max_size=512).startswith(_PNG_MAGIC)
    assert pipelines == ["-res-level 7 -resize 512,512,BC,MX -depth 8,D,U"]


def test_thumbnail_prefers_actual_czi_pyramid_level_count(native):
    engine, pipelines = native(
        {
            "image_num_x": 5913,
            "image_num_y": 5679,
            "image_pixel_depth": 16,
            "image_pixel_format": "unsigned integer",
            "image_num_c": 1,
            "image_num_resolution_levels": 10,
            "image_resolution_level_scales": "1.0,0.5,0.25,0.125,0.0625,0.03125,0.015625,0.007812",
            "image_num_resolution_levels_actual": 4,
            "image_resolution_level_scales_actual": "1.0,0.5,0.25,0.125",
        }
    )
    engine.thumbnail("/scene.czi", View(), max_size=256)
    assert pipelines == ["-res-level 3 -resize 256,256,BC,MX -depth 8,D,U"]


# A thumbnail of a valid image always has content, so an empty (0,0,0) region from the
# engine is a transient hiccup under concurrent mixed load (reproduced live on the 95k-px
# EnrNE orthomosaic), never a real edge tile. thumbnail() must retry instead of 500ing and
# leaving a broken thumbnail in the Resources grid.
@pytest.mark.parametrize(
    ("empty_reads", "levels"),
    [(1, ["-res-level 7", "-res-level 7"]), (2, ["-res-level 7", "-res-level 7", None])],
)
def test_thumbnail_asks_again_after_an_empty_read(native, empty_reads, levels):
    answers = iter([_NOTHING] * empty_reads + [np.zeros((1, 4, 4), dtype="uint8")])
    engine, pipelines = native(_HUGE_META, lambda _pipeline: next(answers))

    assert engine.thumbnail("/huge.tif", View(), max_size=512).startswith(_PNG_MAGIC)
    # The last attempt leaves the level out.
    assert [(re.findall(r"-res-level \d+", p) or [None])[0] for p in pipelines] == levels


def test_thumbnail_raises_when_region_stays_empty(native):
    engine, pipelines = native(_HUGE_META, lambda _pipeline: _NOTHING)
    with pytest.raises(EmptyRegionError):
        engine.thumbnail("/huge.tif", View(), max_size=512)
    assert len(pipelines) == 3


def test_thumbnail_does_not_retry_unrelated_error(native):
    def broken(_pipeline):
        raise ValueError("bad strip offsets")

    engine, pipelines = native(_HUGE_META, broken)
    with pytest.raises(SourceDecodeError, match="bad strip offsets"):
        engine.thumbnail("/huge.tif", View(), max_size=512)
    assert len(pipelines) == 1  # a real error surfaces immediately, never retried


def test_slice_plane_scrub_caps_long_edge_without_pyramid(native):
    # A flat (non-pyramidal) 2048-px plane: a transient z-scrub frame
    # (full_resolution=False) can't drop a -res-level (there is no pyramid), so the
    # long-edge cap is what keeps scrub fast (measured 0.47s/4.2MB -> 0.13s/0.8MB).
    # The settled view (full_resolution=True) stays native for pixel-accurate readouts.
    engine, pipelines = native({"image_num_x": 2048, "image_num_y": 2048, "image_num_z": 20})
    engine.slice_plane("/big.tif", View(z=10), full_resolution=False)
    engine.slice_plane("/big.tif", View(z=10), full_resolution=True)
    scrubbed, settled = pipelines
    assert "-resize 1024,1024,BC,MX" in scrubbed
    assert "resize" not in settled


@pytest.mark.parametrize(
    ("edge", "view", "full_resolution", "level"),
    [
        (4096, View(z=5), False, "-res-level 2"),  # 1024 pixels
        (4096, View(z=5), True, None),  # pixel measurements stay exact
        (4096, View(z=5, level=1), False, "-res-level 1"),  # an explicit level always wins
        (800, View(z=5), False, None),  # small anyway, so nothing is lost while scrubbing
    ],
)
def test_libbioimage_slice_scrub_reads_bounded_level_but_settled_reads_native(
    native, edge, view, full_resolution, level
):
    engine, pipelines = native(
        {
            "image_num_x": edge,
            "image_num_y": edge,
            "image_num_z": 40,
            "image_num_resolution_levels": 4,
            "image_resolution_level_scales": "1.000000,0.500000,0.250000,0.125000",
        }
    )
    engine.slice_plane("/big.tif", view, full_resolution=full_resolution)
    [pipeline] = pipelines
    assert re.findall(r"-res-level \d+", pipeline) == ([level] if level else [])


@pytest.mark.parametrize(
    ("depth", "asked"),
    [({}, []), ({"image_num_z": 5}, ["-slice z:2"]), ({"image_num_p": 5}, ["-page 2"])],
)
def test_without_a_plane_the_middle_one_is_read(native, depth, asked):
    engine, pipelines = native({"image_num_x": 64, "image_num_y": 48, **depth})
    engine.slice_plane("/stack.czi", View())
    engine.thumbnail("/stack.czi", View(), max_size=32)
    assert [re.findall(r"-(?:slice|page) \S+", pipeline) for pipeline in pipelines] == [asked] * 2


def test_a_tile_of_a_stack_is_refused_unless_it_shows_the_first_plane(native):
    engine, pipelines = native({"image_num_x": 64, "image_num_y": 48, "image_num_z": 5})
    for view in (View(), View(z=2)):
        with pytest.raises(ImageRequestError, match="nonzero time/z"):
            engine.tile("/stack.czi", view, col=0, row=0, size=64)
    assert pipelines == []
    assert engine.tile("/stack.czi", View(z=0), col=0, row=0, size=64).startswith(_PNG_MAGIC)


def test_atlas_plan_keeps_the_chosen_channels_and_colours(native):
    engine, _pipelines = native(
        {"image_num_x": 100, "image_num_y": 80, "image_num_z": 10, "image_num_c": 6}
    )
    colors = [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]
    plan = engine.atlas_plan("/v.czi", View(channels=[0, 2, 4], colors=colors))
    assert (plan.channels, plan.colors) == ([0, 2, 4], colors)
    assert plan.depth == 10 and plan.columns * plan.rows >= 10


def test_without_colours_an_atlas_shows_one_channel_in_grey(native):
    engine, _pipelines = native({"image_num_x": 100, "image_num_y": 80, "image_num_c": 6})
    for channels, shown in ((None, [0]), ([3], [3]), ([4, 5], [4])):
        plan = engine.atlas_plan("/v.czi", View(channels=channels))
        assert (plan.channels, plan.colors) == (shown, None)
        picture = atlas_cell(np.ones((1, 80, 100), "float32"), plan, [(0.0, 2.0)])
        assert picture.shape == (80, 100, 3) and (picture == 128).all()


def test_a_multichannel_image_shows_its_first_channel_unless_it_is_a_photo(native):
    for meta, channels in (
        ({"image_num_c": 260, "image_pixel_depth": 16}, "-remap 1 "),
        ({"image_num_c": 1, "image_pixel_depth": 16}, ""),
        (_PHOTO, ""),
    ):
        engine, pipelines = native({"image_num_x": 64, "image_num_y": 64, **meta})
        engine.thumbnail("/x.czi", View(), max_size=512)
        assert (re.findall(r"-remap [\d,]+ ", pipelines[0]) or [""])[0] == channels


def test_an_image_with_more_channels_than_a_photo_can_be_shown_as_an_overlay(native):
    engine, pipelines = native(
        {"image_num_x": 4, "image_num_y": 4, "image_num_c": 9},
        lambda _pipeline: np.ones((2, 4, 4), dtype="float32"),
    )
    view = View(channels=[0, 8], colors=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    assert _pixels(engine.slice_plane("/x.czi", view)).shape == (4, 4, 3)
    assert "-remap 1,9 " in pipelines[0]


def test_libbioimage_histogram_preserves_exact_non_tiff_channel_and_time_identity(native):
    def read(pipeline):
        z_index = int(pipeline.split("-slice z:", 1)[1].split(",", 1)[0])
        time_index = int(pipeline.split(",t:", 1)[1].split()[0])
        one_based_channel = int(pipeline.split("-remap ", 1)[1].split()[0])
        value = time_index * 100 + one_based_channel * 10 + z_index
        return np.full((3, 4), value, dtype="float32")

    engine, pipelines = native(
        {
            "image_num_x": 4,
            "image_num_y": 3,
            "image_num_z": 2,
            "image_num_t": 3,
            "image_num_c": 3,
            "image_num_scenes": 1,
        },
        read,
    )

    hist = engine.volume_histogram("/exact.czi", channel=1, t=2, bins=4)

    assert hist["bins"] == 4
    assert hist["channel"] == 1
    assert hist["t"] == 2
    assert hist["scope"] == "volume"
    assert [entry["index"] for entry in hist["channels"]] == [1]
    assert hist["channels"][0]["min"] == pytest.approx(220)
    assert hist["channels"][0]["max"] == pytest.approx(221)
    assert sum(hist["channels"][0]["counts"]) == 24
    assert hist["sample_count"] == 24
    assert hist["threshold"]["channel"] == 1
    assert hist["threshold"]["t"] == 2
    assert hist["data_semantics"]["kind"] == "intensity"
    assert hist["data_semantics"]["strength"] == "unknown"
    assert hist["data_semantics"]["recommended_view"] == "intensity"
    assert len(pipelines) == 4
    assert all("-remap 2" in pipeline and ",t:2" in pipeline for pipeline in pipelines)

    pipelines.clear()
    display = engine.display_histogram("/exact.czi", channels=[0, 1], t=2, bins=4)
    assert display["scope"] == "display"
    assert [entry["index"] for entry in display["channels"]] == [0, 1]
    assert display["channels"][0]["edges"] == display["channels"][1]["edges"]
    assert len(pipelines) == 2
    assert all(",t:2" in pipeline for pipeline in pipelines)


@pytest.mark.parametrize(
    ("meta", "depth"),
    [
        # An 8-bit RGBA orthomosaic/slide is a display photo: full-range ("8,F,U") so true
        # colors show AND the (constant) alpha survives — data-range would zero a fully-
        # opaque alpha and render native tiles blank.
        (_PHOTO | {"image_num_c": 4, "image_mode": "RGBA"}, "8,F,U"),
        # RGB photo recognized by channel names too (no explicit mode).
        (
            {
                "image_pixel_format": "unsigned integer",
                "image_pixel_depth": 8,
                "image_num_c": 3,
                "channels/channel:0/name": "Red",
                "channels/channel:1/name": "Green",
                "channels/channel:2/name": "Blue",
            },
            "8,F,U",
        ),
        # 16-bit microscopy, float, and single-channel 8-bit keep data-range ("8,D,U") so
        # their values map into the 8-bit display (full-range would render them near-black).
        (
            {"image_pixel_format": "unsigned integer", "image_pixel_depth": 16, "image_num_c": 2},
            "8,D,U",
        ),
        ({"image_pixel_format": "float", "image_pixel_depth": 32, "image_num_c": 1}, "8,D,U"),
        (
            {"image_pixel_format": "unsigned integer", "image_pixel_depth": 8, "image_num_c": 1},
            "8,D,U",
        ),
    ],
)
def test_only_a_photo_is_shown_over_the_full_range(native, meta, depth):
    engine, pipelines = native({"image_num_x": 64, "image_num_y": 64, **meta})
    engine.slice_plane("/x.czi", View())
    assert pipelines[0].endswith(f"-depth {depth}")


def test_tile_uses_full_range_depth_for_photo(native):
    # The deep-zoom fix: a photo's tile read carries the full-range depth into the pipeline.
    photo = _HUGE_META | _PHOTO | {"image_num_c": 4, "image_mode": "RGBA"}
    engine, pipelines = native(photo, lambda _pipeline: np.zeros((4, 512, 512), dtype="uint8"))
    engine.tile("/x.tif", View(level=0), col=93, row=89, size=512)
    assert pipelines == ["-tile 512,93,89,0 -depth 8,F,U"]


# --- Level-0 base fallback for planar multi-page SubIFD pyramids --------------------
# On that layout (LIF -> bioio -> OME-TIFF -> imgcnv) the engine's embedded -tile AND
# -tile-roi readers return an empty (0,0,0) region for the BASE level while sub-levels
# and native full-plane reads work (verified on the real engine against the affected
# prod pyramids). tile() must serve level 0 by decoding the native plane and cropping —
# and must NOT engage for genuine out-of-grid tiles, other levels, or huge planes.


@pytest.fixture
def without_tiles(native):
    """An image whose embedded tiles are all empty; only its whole plane can be read."""

    def build(plane, **meta):
        channels, height, width = plane.shape
        size = {"image_num_x": width, "image_num_y": height, "image_num_c": channels}
        return native(size | meta, lambda pipeline: _NOTHING if "-tile" in pipeline else plane)

    return build


def test_tile_level0_empty_falls_back_to_native_plane_crop(without_tiles):
    # 1000x1200 picture; tile (col=1,row=1) -> crop x 512:1000, y 512:1024
    plane = (np.arange(3 * 1200 * 1000, dtype="uint32").reshape(3, 1200, 1000) % 251).astype(
        "uint8"
    )
    engine, _pipelines = without_tiles(plane, **_PHOTO)

    tile = _pixels(engine.tile("/planar.tif", View(), col=1, row=1, size=512))

    assert tile.shape == (512, 488, 3)  # x-edge tile is partial
    assert (tile == np.moveaxis(plane[:, 512:1024, 512:1000], 0, -1)).all()


def test_tile_level0_fallback_keeps_the_window_of_the_whole_image(without_tiles):
    plane = np.linspace(0.0, 1000.0, 600 * 600, dtype="float32").reshape(1, 600, 600)
    engine, _pipelines = without_tiles(plane)

    tile = _pixels(engine.tile("/scalar.tif", View(), col=0, row=0, size=512))

    whole = window_to_uint8(plane, [robust_window(plane[0])])[0]
    assert (tile == whole[:512, :512]).all()


def test_tile_level0_fallback_fused_branch_composites_crop(without_tiles):
    ramp = np.arange(600, dtype="float32")
    plane = np.stack([np.tile(ramp, (600, 1)), np.tile(ramp[:, np.newaxis], (1, 600))])
    engine, pipelines = without_tiles(plane)
    view = View(channels=[0, 1], colors=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])

    tile = _pixels(engine.tile("/planar.tif", view, col=0, row=0, size=512))

    assert tile.shape == (512, 512, 3)
    assert tile[0, -1].tolist() == [255, 0, 0]
    assert tile[-1, 0].tolist() == [0, 255, 0]
    assert all("-remap 1,2 " in pipeline for pipeline in pipelines)


@pytest.mark.parametrize(
    ("view", "tile"),
    [(View(), {"col": 2, "row": 0}), (View(level=1), {"col": 0, "row": 0})],
)
def test_an_empty_tile_outside_the_grid_or_of_another_level_stays_empty(without_tiles, view, tile):
    engine, pipelines = without_tiles(np.zeros((3, 600, 600), dtype="uint8"), **_PHOTO)
    with pytest.raises(EmptyRegionError):
        engine.tile("/planar.tif", view, size=512, **tile)
    assert len(pipelines) == 1


def test_tile_level0_fallback_respects_pixel_budget(without_tiles):
    # The plane that is read would "work", but the image claims gigapixels.
    huge = {"image_num_x": 100_000, "image_num_y": 100_000}
    engine, pipelines = without_tiles(np.zeros((3, 4, 4), dtype="uint8"), **_PHOTO, **huge)
    with pytest.raises(EmptyRegionError):
        engine.tile("/giga.tif", View(), col=0, row=0, size=512)
    assert len(pipelines) == 1
