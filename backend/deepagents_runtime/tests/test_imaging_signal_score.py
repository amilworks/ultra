"""Which channels an image opens with: those that show something, not those with noise."""

from __future__ import annotations

import re

import pytest

np = pytest.importorskip("numpy")
tifffile = pytest.importorskip("tifffile")

from imaging_stand_ins import native_library  # noqa: E402
from ultra_deepagents.imaging.bioio_engine import BioioEngine  # noqa: E402
from ultra_deepagents.imaging.native_engine import LibBioImageEngine  # noqa: E402
from ultra_deepagents.imaging.pixels import signal_score  # noqa: E402

HEIGHT, WIDTH = 600, 800
ROWS, COLUMNS = np.mgrid[0:HEIGHT, 0:WIDTH]
PICTURE = (2000 + 1500 * np.sin(ROWS / 30) * np.cos(COLUMNS / 40)).astype("uint16")
NOISE = np.random.default_rng(4).integers(0, 4000, PICTURE.shape, dtype="uint16")
EMPTY = np.full_like(PICTURE, 7)


@pytest.mark.parametrize(
    ("plane", "low", "high"),
    [(PICTURE, 0.99, 1.0), (NOISE, 0.0, 0.05), (EMPTY, 0.0, 0.0), (NOISE[:3], 1.0, 1.0)],
)
def test_score(plane, low, high):
    assert low <= signal_score(plane) <= high


def test_random_lines_are_less_of_a_signal_than_a_picture():
    """In one direction, the pixels of a camera that reads line by line always look alike."""
    lines = np.broadcast_to(NOISE[:, :1], PICTURE.shape)
    assert (
        signal_score(lines) == pytest.approx(signal_score(lines.T)) == pytest.approx(0.5, abs=0.1)
    )


@pytest.mark.parametrize(
    ("channels", "shown"),
    [
        ([PICTURE, PICTURE], [0, 1]),
        ([NOISE, PICTURE, NOISE, PICTURE], [1, 3]),
        ([EMPTY, PICTURE], [1]),
        ([NOISE, NOISE], [0, 1]),
    ],
)
def test_a_tiff_and_its_pyramid_open_with_the_same_channels(tmp_path, monkeypatch, channels, shown):
    pixels = np.stack(channels)
    original = tmp_path / "scan.ome.tif"
    tifffile.imwrite(original, pixels, ome=True, photometric="minisblack", metadata={"axes": "CYX"})
    pyramid = tmp_path / "derived" / "scan__pyramid.tif"
    pyramid.parent.mkdir()
    pyramid.write_bytes(b"read by the stand-in")
    monkeypatch.setenv("ULTRA_IMGSVC_VIEWERINFO_CACHE_DIR", str(tmp_path / "cache"))

    def read(_path, pipeline):
        step = 2 ** int(re.search(r"-res-level (\d+)", pipeline)[1])
        chosen = [int(c) - 1 for c in re.search(r"-remap ([\d,]+)", pipeline)[1].split(",")]
        return pixels[chosen, ::step, ::step].astype("float32")

    pipelines = native_library(
        monkeypatch,
        meta=lambda _path: {
            "image_num_x": WIDTH,
            "image_num_y": HEIGHT,
            "image_num_c": len(channels),
            "image_pixel_depth": 16,
            "image_num_resolution_levels": 3,
            "image_resolution_level_scales": "1,0.5,0.25",
        },
        read=read,
    )

    for info in (
        BioioEngine().viewer_info(str(original)),
        LibBioImageEngine().viewer_info(str(pyramid)),
    ):
        assert info["display_defaults"]["channels"] == shown
    # One small read for all channels.
    assert len(pipelines) == 1 and "-res-level 1 " in pipelines[0]


@pytest.mark.parametrize(
    ("meta", "reads"),
    [
        ({"image_num_x": 3000, "image_num_y": 2000, "image_num_c": 2}, 1),
        # Without a pyramid the whole plane would have to be decoded.
        ({"image_num_x": 3001, "image_num_y": 2000, "image_num_c": 2}, 0),
        ({"image_num_x": 64, "image_num_y": 64, "image_num_c": 1}, 0),
        ({"image_num_x": 64, "image_num_y": 64, "image_num_c": 9}, 0),
    ],
)
def test_the_viewer_does_not_wait_long_for_a_hint(tmp_path, monkeypatch, meta, reads):
    monkeypatch.setenv("ULTRA_IMGSVC_VIEWERINFO_CACHE_DIR", str(tmp_path))

    def fail(_path, _pipeline):
        raise RuntimeError("decoder failed")

    pipelines = native_library(monkeypatch, meta=lambda _path: meta, read=fail)
    info = LibBioImageEngine().viewer_info("/scan.czi")
    assert info["display_defaults"]["channels"][0] == 0
    assert len(pipelines) == reads
