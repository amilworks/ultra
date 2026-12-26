"""Data with missing (NaN) and infinite values: the other values keep their contrast and range."""

from __future__ import annotations

import io
import sys
import types

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from ultra_deepagents.imaging.bioio_engine import BioioEngine  # noqa: E402
from ultra_deepagents.imaging.native_engine import LibBioImageEngine  # noqa: E402
from ultra_deepagents.imaging.pixels import value_range  # noqa: E402
from ultra_deepagents.imaging.pool import InlineRunner  # noqa: E402
from ultra_deepagents.imaging.service import create_app  # noqa: E402

DEPTH, HEIGHT, WIDTH = 3, 40, 48
COMPLETE = np.linspace(-2, 5, DEPTH * HEIGHT * WIDTH, dtype="float32").reshape(DEPTH, HEIGHT, WIDTH)
MISSING = (slice(None), slice(4, 9), slice(6, 12))
VOLUME = COMPLETE.copy()
VOLUME[MISSING] = np.nan
VOLUME[1, 20, 30], VOLUME[1, 20, 31] = np.inf, -np.inf


def _native_library(monkeypatch):
    """A stand-in that answers every read with the plane that the request names."""

    def read(_path, pipeline, _cache):
        plane = pipeline.partition("z:")[2][:1] or "1"
        return VOLUME[int(plane)][np.newaxis]

    binding = types.ModuleType("libbioimage.libbioimage")
    binding.Cache = lambda size: None
    binding.meta = lambda _path, _cache: {
        "image_num_x": WIDTH,
        "image_num_y": HEIGHT,
        "image_num_z": DEPTH,
        "image_pixel_depth": 32,
        "image_pixel_format": "floating point",
    }
    binding.read = read
    package = types.ModuleType("libbioimage")
    package.libbioimage = binding
    monkeypatch.setitem(sys.modules, "libbioimage", package)
    monkeypatch.setitem(sys.modules, "libbioimage.libbioimage", binding)


@pytest.fixture
def ask(tmp_path, monkeypatch):
    _native_library(monkeypatch)
    tifffile.imwrite(tmp_path / "volume.ome.tif", VOLUME, ome=True, metadata={"axes": "ZYX"})
    tifffile.imwrite(
        tmp_path / "nothing.tif", np.full((3, 8, 8), np.nan, "float32"), photometric="minisblack"
    )
    (tmp_path / "volume.czi").write_bytes(b"read by the stand-in")
    with h5py.File(tmp_path / "volume.h5", "w") as file:
        file["volume"] = VOLUME
        file["nothing"] = np.full((3, 8, 8), np.nan, "float32")

    def get(name, route, **params):
        engine = LibBioImageEngine() if name.endswith(".czi") else BioioEngine()
        with TestClient(create_app(InlineRunner(engine=engine))) as client:
            response = client.get(route, params={"path": str(tmp_path / name), **params})
        assert response.status_code == 200, response.text
        return response

    return get


@pytest.mark.parametrize("colour", [{}, {"channels": "0", "channel_colors": "FFFFFF"}])
@pytest.mark.parametrize(
    ("name", "route", "params"),
    [
        ("volume.ome.tif", "/slice", {"z": 1}),
        ("volume.ome.tif", "/thumbnail", {"z": 1}),
        ("volume.ome.tif", "/tile", {"z": 1}),
        ("volume.ome.tif", "/atlas", {}),
        ("volume.czi", "/tile", {}),
        ("volume.czi", "/atlas", {}),
        ("volume.h5", "/slice", {"z": 1}),
    ],
)
def test_a_picture_keeps_its_contrast(ask, name, route, params, colour):
    if name.endswith(".h5"):
        colour = {}
    picture = np.asarray(Image.open(io.BytesIO(ask(name, route, **params, **colour).content)))
    if picture.ndim == 3:
        assert (picture == picture[..., :1]).all()
        picture = picture[..., 0]
    if route == "/atlas":
        picture = picture[:HEIGHT, WIDTH : 2 * WIDTH]
    known = np.isfinite(VOLUME[1])
    # Brighter from left to right in every row, black where a value is missing.
    assert (np.diff(picture[0].astype(int)) >= 0).all()
    assert (picture[MISSING[1:]] == 0).all()
    assert (picture[20, 30], picture[20, 31]) == (255, 0)
    assert np.unique(picture[known]).size > 50


@pytest.mark.parametrize(
    ("name", "route"),
    [
        ("volume.ome.tif", "/scalar-volume"),
        ("volume.czi", "/scalar-volume"),
        ("volume.h5", "/hdf5/preview/scalar-volume"),
    ],
)
def test_a_volume_names_the_range_of_the_values_it_has(ask, name, route):
    response = ask(name, route, dataset_path="/volume")
    assert response.content == VOLUME.tobytes()
    low, high = (float(response.headers[f"x-volume-raw-{end}"]) for end in ("min", "max"))
    assert (low, high) == (-2.0, 5.0)


@pytest.mark.parametrize(
    ("name", "route"),
    [("nothing.tif", "/scalar-volume"), ("volume.h5", "/hdf5/preview/scalar-volume")],
)
def test_a_volume_without_any_value_still_opens(ask, name, route):
    headers = ask(name, route, dataset_path="/nothing").headers
    assert (headers["x-volume-raw-min"], headers["x-volume-raw-max"]) == ("0.0", "1.0")


@pytest.mark.parametrize("name", ["volume.ome.tif", "volume.czi"])
def test_a_volume_histogram_counts_the_values_it_has(ask, name):
    answer = ask(name, "/histogram", scope="volume").json()
    known = int(np.isfinite(VOLUME).sum())
    assert (answer["channels"][0]["min"], answer["channels"][0]["max"]) == (-2.0, 5.0)
    assert sum(answer["channels"][0]["counts"]) == answer["sample_count"] == known


def test_value_range():
    assert value_range(np.array([3, 1, 2], "uint8")) == (1.0, 3.0)
    assert value_range(np.array([np.nan, 4.0, np.inf, -1.0])) == (-1.0, 4.0)
    assert value_range(np.array([np.nan, np.inf])) == (0.0, 1.0)
    assert value_range(np.zeros(0)) == (0.0, 1.0)
