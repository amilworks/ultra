"""What the image service answers through the native engine, over a stand-in for its library."""

from __future__ import annotations

import io
import re

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from imaging_stand_ins import native_library  # noqa: E402
from PIL import Image  # noqa: E402
from ultra_deepagents.imaging.engine import RoutingEngine  # noqa: E402
from ultra_deepagents.imaging.native_engine import LibBioImageEngine  # noqa: E402
from ultra_deepagents.imaging.pool import InlineRunner  # noqa: E402
from ultra_deepagents.imaging.service import create_app  # noqa: E402

PAGES = {"image_num_x": 30, "image_num_y": 20, "image_num_p": 5, "image_pixel_depth": 8}


def _page(_path, pipeline):
    """Page N is a picture of the value 50 N. Whatever does not name a page gives the first one."""
    page = re.search(r"-page (\d+)", pipeline)
    return np.full((1, 20, 30), 50 * int(page[1]) if page else 0, "uint8")


@pytest.fixture
def ask(monkeypatch):
    def get(route, *, meta=PAGES, read=_page, **params):
        native_library(monkeypatch, meta=lambda _path: meta, read=read)
        app = create_app(InlineRunner(engine=RoutingEngine(LibBioImageEngine(), None)))
        with TestClient(app, raise_server_exceptions=False) as client:
            return client.get(route, params={"path": "/scan.czi", **params})

    return get


@pytest.mark.parametrize("page", [0, 3, 4])
@pytest.mark.parametrize(
    ("route", "params"), [("/slice", {}), ("/slice", {"t": 0}), ("/thumbnail", {})]
)
def test_every_page_of_a_paged_stack_can_be_shown(ask, route, params, page):
    picture = np.asarray(Image.open(io.BytesIO(ask(route, z=page, **params).content)))
    assert (picture == 50 * page).all()


@pytest.mark.parametrize(
    ("route", "params"), [("/slice", {"z": 5}), ("/slice", {"t": 1}), ("/thumbnail", {"z": 5})]
)
def test_a_plane_that_the_image_does_not_have_is_refused(ask, route, params):
    response = ask(route, **params)
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the request does not fit this image"


@pytest.mark.parametrize(
    ("route", "params"),
    [
        ("/tile", {"z": 0}),
        ("/slice", {}),
        ("/thumbnail", {}),
        ("/atlas", {}),
        ("/histogram", {}),
        ("/histogram", {"scope": "volume"}),
        ("/scalar-volume", {}),
    ],
)
def test_a_read_that_gives_no_pixels_is_not_shown_as_an_empty_picture(ask, route, params):
    response = ask(route, read=lambda _path, _pipeline: np.zeros((0, 0, 0), "uint8"), **params)
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the image could not be decoded"


def test_an_image_without_a_size_has_no_volume(ask):
    response = ask("/scalar-volume", meta={"image_num_x": 0, "image_num_y": 0})
    assert response.status_code == 422, response.text


def test_a_volume_histogram_names_the_planes_it_covers(ask):
    """The control plane refuses a histogram whose sampling and threshold do not agree."""
    answer = ask("/histogram", scope="volume", bins=16).json()
    assert answer["sampling"]["z_samples"] == [0, 1, 2, 3, 4]
    for key in ("sample_count", "z_samples"):
        assert answer["threshold"][key] == answer["sampling"][key]
    assert answer["threshold"]["sampling_algorithm"] == answer["sampling"]["algorithm"]
