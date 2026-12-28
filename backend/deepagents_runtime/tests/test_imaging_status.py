"""What each route of both image services answers: the input on the left, the status on the right."""

from __future__ import annotations

import errno

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
tifffile = pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from imaging_stand_ins import native_library  # noqa: E402
from ultra_deepagents.imaging import (  # noqa: E402
    atlas,
    bioio_engine,
    hdf5,
    scalar_semantics,
)
from ultra_deepagents.imaging.engine import RoutingEngine  # noqa: E402
from ultra_deepagents.imaging.limits import MAX_COMPOSITE_CHANNELS, MAX_TILE_EDGE  # noqa: E402
from ultra_deepagents.imaging.native_engine import LibBioImageEngine  # noqa: E402
from ultra_deepagents.imaging.pool import InlineRunner  # noqa: E402
from ultra_deepagents.imaging.service import create_app  # noqa: E402
from ultra_deepagents.ngff import (  # noqa: E402
    chunks,
    reader,
    render,
)
from ultra_deepagents.ngff import service as ngff_service  # noqa: E402

PICTURES = ["/tile", "/slice", "/thumbnail", "/atlas"]
IMAGE_ROUTES = [*PICTURES, "/histogram", "/scalar-volume", "/viewerinfo"]
HDF5_VIEWS = ["slice", "atlas", "scalar-volume", "histogram", "table"]
HDF5_ROUTES = ["/hdf5/dataset", *(f"/hdf5/preview/{view}" for view in HDF5_VIEWS)]
NGFF_ROUTES = ["/tile", "/slice", "/thumbnail", "/viewerinfo"]

# The fixtures have two channels, four planes in z and one time point.
TOO_MANY_CHANNELS = ",".join(str(index) for index in range(MAX_COMPOSITE_CHANNELS + 1))
BAD_CHANNELS = ["", ",", "a", "0,", "0,,1", "-1", "0.5", "²", "0,0", "2", TOO_MANY_CHANNELS]
BAD_COLORS = ["", "red", "ff000", "ff000g", "ff0000,00ff00"]
WRONG_REQUESTS = [
    *(("image", route, {"channels": text}) for route in PICTURES for text in BAD_CHANNELS),
    *(("image", "/histogram", {"channels": text}) for text in BAD_CHANNELS),
    *(("ngff", route, {"channels": text}) for route in NGFF_ROUTES[:2] for text in BAD_CHANNELS),
    *(
        ("image", route, {"channels": "0", "channel_colors": text})
        for route in PICTURES
        for text in BAD_COLORS
    ),
    *(
        ("ngff", route, {"channels": "0", "channel_colors": text})
        for route in NGFF_ROUTES[:2]
        for text in BAD_COLORS
    ),
    *(("image", route, {"channel_colors": "ff0000"}) for route in PICTURES),
    *(("ngff", route, {"channel_colors": "ff0000"}) for route in NGFF_ROUTES[:2]),
    *(
        (service, route, {name: -1})
        for service, route, names in [
            ("image", "/tile", ["level", "col", "row", "t", "z"]),
            ("image", "/slice", ["level", "t", "z"]),
            ("image", "/thumbnail", ["level", "z"]),
            ("image", "/atlas", ["level", "t"]),
            ("image", "/histogram", ["channel", "t"]),
            ("image", "/scalar-volume", ["channel", "t"]),
            ("ngff", "/tile", ["level", "col", "row", "t", "z"]),
            ("ngff", "/slice", ["level", "t", "z"]),
            ("ngff", "/thumbnail", ["t", "z"]),
        ]
        for name in names
    ),
    *(
        (service, route, {name: 9})
        for service, route, names in [
            ("image", "/tile", ["col", "row", "t", "z"]),
            ("image", "/slice", ["t", "z"]),
            ("image", "/thumbnail", ["z"]),
            ("image", "/atlas", ["t"]),
            ("image", "/histogram", ["channel", "t"]),
            ("image", "/scalar-volume", ["channel", "t"]),
            ("ngff", "/tile", ["level", "t", "z"]),
            ("ngff", "/slice", ["level", "t", "z"]),
            ("ngff", "/thumbnail", ["t", "z"]),
        ]
        for name in names
    ),
    *(
        (service, "/tile", {"size": size})
        for service in ("image", "ngff")
        for size in (0, -1, MAX_TILE_EDGE + 1)
    ),
    *((service, "/thumbnail", {"max_size": 0}) for service in ("image", "ngff")),
    ("image", "/video-poster", {"max_size": 0}),
    ("image", "/histogram", {"bins": 0}),
    ("image", "/histogram", {"scope": "everything"}),
    ("image", "/histogram", {"scope": "volume", "channels": "0,1"}),
    ("image", "/histogram", {"channel": 0, "channels": "0"}),
    ("image", "/scalar-volume", {"sampling": "cubic"}),
    ("image", "/slice", {"scalar_render_mode": "mask"}),
    ("image", "/slice", {"scalar_render_mode": "mask", "channels": "0"}),
]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("status")
    pixels = (np.random.default_rng(5).random((2, 4, 48, 56)) * 4000).astype("uint16")
    tifffile.imwrite(root / "stack.ome.tif", pixels, ome=True, metadata={"axes": "CZYX"})
    (root / "damaged.tif").write_bytes(b"II*\0" + bytes(range(256)))
    (root / "damaged.h5").write_bytes(b"not HDF5")
    (root / "damaged.mp4").write_bytes(b"not a video")
    (root / "notes.xyz").write_bytes(b"no image format")
    with h5py.File(root / "data.h5", "w") as file:
        file["volume"] = pixels[0]
        file["table"] = np.zeros(4, dtype=[("id", "i4"), ("size", "f4")])
        file.create_group("group")
    for name in ("stack", "damaged"):
        group = zarr.open_group(root / f"{name}.ome.zarr", mode="w", zarr_format=2)
        level = group.create_array("0", shape=pixels.shape, chunks=(1, 1, 24, 28), dtype="uint16")
        level[:] = pixels
        group.attrs["multiscales"] = [
            {
                "version": "0.4",
                "axes": [
                    {"name": "c", "type": "channel"},
                    *({"name": axis, "type": "space"} for axis in "zyx"),
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, 1]}],
                    }
                ],
            }
        ]
    for chunk in (root / "damaged.ome.zarr" / "0").glob("[0-9]*"):
        chunk.write_bytes(b"not a compressed chunk")
    zarr.open_group(root / "plain.zarr", mode="w", zarr_format=2)
    return root


def _image_service():
    engine = bioio_engine.BioioEngine()
    return create_app(InlineRunner(engine=RoutingEngine(engine, engine)))


@pytest.fixture(scope="module")
def services():
    image = _image_service()
    with (
        TestClient(image, raise_server_exceptions=False) as image_client,
        TestClient(ngff_service.create_app(), raise_server_exceptions=False) as ngff_client,
    ):
        yield {"image": image_client, "ngff": ngff_client}


@pytest.fixture
def ask(services, files):
    def get(service, route, name, **params):
        return services[service].get(route, params={"path": str(files / name), **params})

    return get


STACKS = {"image": "stack.ome.tif", "ngff": "stack.ome.zarr"}


@pytest.mark.parametrize(
    ("service", "route"),
    [("image", route) for route in IMAGE_ROUTES] + [("ngff", route) for route in NGFF_ROUTES],
)
def test_a_good_request_is_answered(ask, service, route):
    assert ask(service, route, STACKS[service]).status_code == 200


@pytest.mark.parametrize("route", ["/slice", "/tile", "/thumbnail"])
@pytest.mark.parametrize("service", STACKS)
def test_without_a_plane_a_picture_shows_the_one_that_the_viewer_opens_with(ask, service, route):
    opened = ask(service, "/viewerinfo", STACKS[service]).json()["selected_indices"]["Z"]
    planes = [ask(service, route, STACKS[service], z=z).content for z in range(4)]

    assert ask(service, route, STACKS[service]).content == planes[opened]
    assert opened == 2 and len(set(planes)) == 4


@pytest.mark.parametrize(("service", "route", "params"), WRONG_REQUESTS)
def test_a_request_that_does_not_fit_the_image_is_422(ask, service, route, params):
    response = ask(service, route, STACKS[service], **params)
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the request does not fit this image"


@pytest.mark.parametrize(
    ("route", "params"),
    [(route, {}) for route in ("/tile", "/atlas", "/histogram", "/scalar-volume")]
    + [(route, {"channels": "0"}) for route in ("/slice", "/thumbnail")]
    + [("/slice", {"scalar_render_mode": "mask", "scalar_threshold_value": 3})],
)
def test_an_hdf5_file_is_not_shown_as_an_image(ask, route, params):
    response = ask("image", route, "data.h5", **params)
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the request does not fit this image"


@pytest.mark.parametrize(
    ("service", "route"),
    [("image", route) for route in [*IMAGE_ROUTES, *HDF5_ROUTES]]
    + [("ngff", route) for route in NGFF_ROUTES],
)
def test_a_repeated_selector_is_422(services, service, route):
    response = services[service].get(f"{route}?path=/a&dataset_path=/a&path=/b")
    assert response.status_code == 422
    assert response.json()["detail"] == "repeated path selector is not allowed"


@pytest.mark.parametrize(
    ("service", "route", "name"),
    [("image", route, name) for route in IMAGE_ROUTES for name in ("damaged.tif", "notes.xyz")]
    + [("image", route, "damaged.h5") for route in ["/slice", "/thumbnail", *HDF5_ROUTES]]
    + [("image", "/hdf5/materials/dashboard", "damaged.h5")]
    + [("ngff", route, "plain.zarr") for route in NGFF_ROUTES]
    + [("ngff", route, "damaged.ome.zarr") for route in NGFF_ROUTES[:3]],
)
def test_a_file_that_cannot_be_decoded_is_422(ask, service, route, name):
    response = ask(service, route, name, dataset_path="/volume")
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the image could not be decoded"


@pytest.mark.parametrize(
    ("route", "dataset_path"),
    [(route, path) for route in HDF5_ROUTES for path in ("/missing", "/group", "")]
    + [("/hdf5/materials/dashboard", "/volume")],
)
def test_an_unknown_dataset_is_404(ask, route, dataset_path):
    response = ask("image", route, "data.h5", dataset_path=dataset_path)
    assert response.status_code == 404, response.text
    assert response.json()["error"] == "dataset not found"


@pytest.mark.parametrize(
    ("view", "dataset_path"),
    [("table", "/volume")] + [(view, "/table") for view in HDF5_VIEWS if view != "table"],
)
def test_a_view_that_the_dataset_cannot_give_is_422(ask, view, dataset_path):
    response = ask("image", f"/hdf5/preview/{view}", "data.h5", dataset_path=dataset_path)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize(
    ("service", "route", "params", "module", "limit", "status"),
    [
        ("image", "/atlas", {}, bioio_engine, "_ATLAS_PLANE_MAX_BYTES", 413),
        ("image", "/scalar-volume", {}, bioio_engine, "SCALAR_DECODE_WORK_MAX_BYTES", 413),
        ("image", "/scalar-volume", {}, bioio_engine, "_VOLUME_CHUNK_MAX_BYTES", 413),
        ("image", "/scalar-volume", {"sampling": "nearest"}, atlas, "SCALAR_MASK_MAX_BYTES", 413),
        ("image", "/histogram", {"scope": "volume"}, scalar_semantics, "MAX_ADMITTED_READS", 413),
        (
            "image",
            "/slice",
            {"scalar_render_mode": "mask", "scalar_threshold_value": 3, "channels": "0"},
            bioio_engine,
            "SCALAR_DECODE_WORK_MAX_BYTES",
            413,
        ),
        ("ngff", "/slice", {}, render, "_MAX_FULL_RENDER_WORKING_BYTES", 413),
        ("ngff", "/slice", {}, reader, "_MAX_PLANE_READ_ELEMENTS", 413),
        ("ngff", "/tile", {}, chunks, "_MAX_CHUNK_FILES_PER_READ", 413),
        # The control plane takes only 415 and 422 as final for these two.
        ("ngff", "/thumbnail", {}, reader, "_MAX_PLANE_READ_ELEMENTS", 422),
        ("ngff", "/viewerinfo", {}, chunks, "_MAX_CHUNK_DECODED_BYTES", 422),
    ],
)
def test_a_valid_file_over_a_limit_is_too_large(
    ask, monkeypatch, service, route, params, module, limit, status
):
    monkeypatch.setattr(module, limit, 1)
    ngff_service._open_cache.clear()
    response = ask(service, route, STACKS[service], **params)
    assert response.status_code == status, response.text
    assert response.json()["error"] == "the image is too large for this request"


@pytest.mark.parametrize(
    ("route", "status"),
    [
        ("/hdf5/preview/slice", 413),
        ("/hdf5/preview/atlas", 413),
        ("/hdf5/preview/scalar-volume", 413),
        ("/hdf5/preview/table", 413),
        ("/thumbnail", 422),
        ("/hdf5/dataset", 200),
        ("/viewerinfo", 200),
    ],
)
def test_an_hdf5_view_over_a_limit_is_too_large(ask, monkeypatch, route, status):
    monkeypatch.setattr(hdf5.reading, "READ_MAX_BYTES", 1)
    dataset_path = "/table" if route.endswith("table") else "/volume"
    assert ask("image", route, "data.h5", dataset_path=dataset_path).status_code == status


def test_a_volume_that_can_never_fit_the_memory_budget_is_not_called_busy(files, monkeypatch):
    monkeypatch.setenv("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "1000")
    with TestClient(_image_service()) as client:
        response = client.get("/scalar-volume", params={"path": str(files / "stack.ome.tif")})
    assert response.status_code == 413


@pytest.mark.parametrize(
    "error",
    [
        ValueError("a broken invariant"),
        MemoryError(),
        OSError(errno.EIO, "Input/output error"),
    ],
)
@pytest.mark.parametrize("route", [*IMAGE_ROUTES, *HDF5_ROUTES])
def test_a_fault_of_the_service_stays_500(route, error):
    class FailingRunner:
        workers = 1

        async def call(self, *_args, **_kwargs):
            raise error

    with TestClient(create_app(FailingRunner()), raise_server_exceptions=False) as client:
        response = client.get(route, params={"path": "/a.tif", "dataset_path": "/volume"})
    assert response.status_code == 500


@pytest.mark.parametrize(
    ("service", "route"),
    [("image", route) for route in [*IMAGE_ROUTES, *HDF5_ROUTES]]
    + [("ngff", route) for route in NGFF_ROUTES],
)
def test_a_file_that_storage_does_not_have_is_not_called_damaged(ask, service, route):
    name = {"image": "gone.tif", "ngff": "gone.ome.zarr"}[service]
    assert ask(service, route, name, dataset_path="/volume").status_code == 500


@pytest.mark.parametrize("route", IMAGE_ROUTES)
def test_what_the_native_decoder_raises_is_a_damaged_file(monkeypatch, route):
    def fail(*_args):
        raise RuntimeError("imgcnv: decoder failed")

    native_library(monkeypatch, meta=fail, read=fail)
    app = create_app(InlineRunner(engine=RoutingEngine(LibBioImageEngine(), None)))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(route, params={"path": "/scan.czi"})
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "the image could not be decoded"
