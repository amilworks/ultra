"""Service tests using the in-process stub engine (no native lib, no subprocesses)."""

from __future__ import annotations

import asyncio
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("PIL")
np = pytest.importorskip("numpy")
from fastapi.testclient import TestClient  # noqa: E402
from imaging_stand_ins import native_library  # noqa: E402
from ultra_deepagents.imaging.engine_api import (  # noqa: E402
    XYZ,
    ScalarPlan,
    ScalarVolume,
    View,
)
from ultra_deepagents.imaging.errors import SourceDecodeError  # noqa: E402
from ultra_deepagents.imaging.native_engine import LibBioImageEngine  # noqa: E402
from ultra_deepagents.imaging.pool import InlineRunner, bulk_slots  # noqa: E402
from ultra_deepagents.imaging.routes import raster  # noqa: E402
from ultra_deepagents.imaging.service import create_app  # noqa: E402


@pytest.fixture()
def client():
    runner = InlineRunner(prefer_real=False)  # deterministic stub
    app = create_app(runner=runner)
    with TestClient(app) as c:
        yield c
    runner.shutdown()


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_tile_returns_png(client):
    r = client.get("/tile", params={"path": "a.czi", "level": 0, "col": 1, "row": 2, "size": 64})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.fixture
def localized(monkeypatch):
    """The paths for which a route asked the pyramid cache."""
    paths = []

    async def localize(path):
        paths.append(path)
        return path

    monkeypatch.setattr(raster, "localize_pyramid_async", localize)
    return paths


@pytest.mark.parametrize(
    ("route", "params"),
    [
        *(
            (route, {"channels": channels})
            for route in ("/slice", "/tile")
            for channels in ("", ",", "-1", "0,0", "bad", "0,1,2,3,4,5,6,7,8", ["0", "1"])
        ),
        *(
            ("/slice", {"channels": "0,1", "channel_colors": colors})
            for colors in ("", "nope,#00ff00", "#fff,#00ff00", "#ff0000,", "#ff0000")
        ),
        ("/tile", {"channel_colors": ["#ff0000", "#00ff00"]}),
        *(("/tile", {name: -1}) for name in ("level", "col", "row", "t", "z")),
        *(("/tile", {"size": size}) for size in (0, -1, 1025)),
        ("/tile", {"z": [0, 1]}),
        *(("/slice", {name: -1}) for name in ("level", "t", "z")),
        ("/slice", {"t": [0, 1]}),
        *(("/atlas", {name: -1}) for name in ("level", "t")),
        ("/atlas", {"t": [0, 1]}),
        ("/histogram", {"bins": 4097}),
    ],
)
def test_a_wrong_request_costs_neither_a_copy_nor_a_read(client, localized, route, params):
    response = client.get(route, params={"path": "/cache/derived/a__pyramid.tif", **params})
    assert response.status_code == 422
    assert localized == []


def test_slice_full_resolution_param_is_threaded_through(client):
    # full_resolution selects native vs a bounded scrub level; the stub seeds its
    # output by it, so the two responses differ — proving the param reaches the engine.
    r = client.get("/slice", params={"path": "a.czi", "z": 2, "full_resolution": "true"})
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG\r\n\x1a\n")
    settled = client.get(
        "/slice", params={"path": "a.czi", "z": 2, "full_resolution": "true"}
    ).content
    scrub = client.get(
        "/slice", params={"path": "a.czi", "z": 2, "full_resolution": "false"}
    ).content
    assert settled != scrub


def test_thumbnail_zscrub_frames_differ_by_z(client):
    a = client.get("/thumbnail", params={"path": "a.czi", "max_size": 48, "z": 1}).content
    b = client.get("/thumbnail", params={"path": "a.czi", "max_size": 48, "z": 2}).content
    assert a != b  # scrubbing z yields distinct frames


def test_histogram(client):
    r = client.get(
        "/histogram",
        params={"path": "a.czi", "bins": 16, "channel": 0, "t": 0, "scope": "volume"},
    )
    assert r.json()["bins"] == 16


def test_display_histogram_preserves_composite_channels_with_common_edges(client):
    r = client.get(
        "/histogram",
        params={"path": "a.czi", "bins": 16, "channels": "0,2", "t": 1},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["scope"] == "display"
    assert payload["t"] == 1
    assert [entry["index"] for entry in payload["channels"]] == [0, 2]
    assert payload["channels"][0]["edges"] == payload["channels"][1]["edges"]
    assert all(sum(entry["counts"]) == entry["sample_count"] for entry in payload["channels"])


def test_viewerinfo_has_tile_scheme(client):
    r = client.get("/viewerinfo", params={"path": "a.czi"})
    assert r.status_code == 200
    vi = r.json()
    assert vi["axis_sizes"]["X"] == 2048
    assert vi["reader"] == "libbioimage"
    assert vi["tile_scheme"] is not None and len(vi["tile_scheme"]["levels"]) == 4


class _RecordingRunner(InlineRunner):
    """The stub engine, and what it was asked for."""

    def __init__(self):
        super().__init__(prefer_real=False)
        self.calls = {}

    async def call(self, operation, *args, **options):
        self.calls[operation] = args
        return await super().call(operation, *args, **options)


@pytest.mark.parametrize(
    ("route", "operation", "selection"),
    [
        ("/atlas", "atlas_plan", {"t": 3}),
        ("/tile", "tile", {"t": 2, "z": 4, "level": 1}),
        ("/slice", "slice_plane", {"t": 2, "z": 4}),
    ],
)
def test_service_threads_the_whole_selection_to_the_engine(route, operation, selection):
    runner = _RecordingRunner()
    response = TestClient(create_app(runner)).get(
        route,
        params={
            "path": "stub://multichannel-2",
            "channels": "2,0",
            "channel_colors": "#00ff00,0000FF",
            **selection,
        },
    )

    assert response.status_code == 200, response.text
    path, view, *_rest = runner.calls[operation]
    assert path == "stub://multichannel-2"
    colors = [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    assert view == View(channels=[2, 0], colors=colors, **selection)


def test_libbio_service_range_checks_explicit_channels_before_pixel_operation(
    monkeypatch, localized
):
    pipelines = native_library(monkeypatch, meta=lambda _path: {"image_num_c": 2}, read=None)
    runner = InlineRunner(engine=LibBioImageEngine())
    client = TestClient(create_app(runner))

    response = client.get("/slice", params={"path": "/source.czi", "channels": "259"})

    assert response.status_code == 422
    assert "out of range" in response.json()["detail"]
    assert localized == ["/source.czi"]
    assert pipelines == []


def test_scalar_volume_octet_stream_and_headers(client):
    r = client.get(
        "/scalar-volume",
        params={"path": "a.nii", "channel": 0, "sampling": "box"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.headers["x-volume-dtype"] == "float32"
    assert int(r.headers["x-volume-bytes-per-voxel"]) == 4
    assert float(r.headers["x-volume-scl-slope"]) == 1.0
    assert float(r.headers["x-volume-scl-inter"]) == 0.0
    assert int(r.headers["x-volume-time"]) == 0
    assert r.headers["x-volume-sampling"] == "box"
    w = int(r.headers["x-volume-width"])
    h = int(r.headers["x-volume-height"])
    d = int(r.headers["x-volume-depth"])
    assert d >= 1
    assert len(r.content) == w * h * d * 4


def _volume_plan(size, dtype="uint8", **options):
    return ScalarPlan(
        **{
            "channel": 0,
            "t": 0,
            "source_size": XYZ(*size),
            "downsample": XYZ(1, 1, 1),
            "dtype": dtype,
            "sampling": "box",
            "preview_policy": "native-exact-v1",
        }
        | options
    )


class _VolumeRunner:
    """Answers every plan request with ``plan``, and reads with ``read``."""

    def __init__(self, plan, read, *, workers=1):
        self.workers = workers
        self.bulk = bulk_slots(workers)
        self.plan = plan
        self.read = read
        self.reads = 0

    async def call(self, method, _path, *args, **_options):
        if method == "scalar_plan":
            return self.plan
        assert method == "scalar_planes"
        self.reads += 1
        return await self.read(self.reads)


def test_scalar_volume_local_weighted_budget_rejects_before_second_decode_and_releases(
    monkeypatch,
):
    first_started, release_first = threading.Event(), threading.Event()

    async def read(count):
        if count == 1:
            first_started.set()
            assert await asyncio.to_thread(release_first.wait, 5)
        return [np.array([[1, 2]], dtype="uint16")]

    # One response requires 4 body bytes + one 4-byte plane array + one 4-byte
    # contiguous stack. The second request must fail before any scalar-plane work.
    monkeypatch.setenv("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "12")
    runner = _VolumeRunner(_volume_plan((2, 1, 1), "uint16"), read)
    app = create_app(runner=runner)
    first_result: list[object] = []
    with TestClient(app) as local_client:
        first = threading.Thread(
            target=lambda: first_result.append(
                local_client.get(
                    "/scalar-volume",
                    params={"path": "mask.tif", "sampling": "box"},
                )
            )
        )
        first.start()
        assert first_started.wait(timeout=5)

        rejected = local_client.get(
            "/scalar-volume",
            params={"path": "mask.tif", "sampling": "box"},
        )
        assert rejected.status_code == 503
        assert runner.reads == 1

        release_first.set()
        first.join(timeout=5)
        assert not first.is_alive()
        assert first_result[0].status_code == 200
        assert first_result[0].content == b"\x01\x00\x02\x00"

        admitted_after_release = local_client.get(
            "/scalar-volume",
            params={"path": "mask.tif", "sampling": "box"},
        )
        assert admitted_after_release.status_code == 200
        assert runner.reads == 2


def test_scalar_volume_local_weighted_budget_releases_after_decode_error(monkeypatch):
    async def read(count):
        if count == 1:
            raise RuntimeError("synthetic decode failure")
        return [np.array([[7]], dtype="uint8")]

    monkeypatch.setenv("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "3")
    app = create_app(runner=_VolumeRunner(_volume_plan((1, 1, 1)), read))
    with TestClient(app) as local_client:
        with pytest.raises(RuntimeError, match="synthetic decode failure"):
            local_client.get(
                "/scalar-volume",
                params={"path": "mask.tif", "sampling": "box"},
            )
        recovered = local_client.get(
            "/scalar-volume",
            params={"path": "mask.tif", "sampling": "box"},
        )
    assert recovered.status_code == 200
    assert recovered.content == b"\x07"


def test_a_refused_exact_mask_read_is_422_and_releases_the_budget(monkeypatch):
    async def read(count):
        if count == 1:
            raise SourceDecodeError("the source file changed while it was read")
        return [np.array([[7]], dtype="uint8")]

    monkeypatch.setenv("ULTRA_IMGSVC_SCALAR_VOLUME_INFLIGHT_BYTES", "3")
    plan = _volume_plan((1, 1, 1), sampling="nearest", preview_policy="mask-native-integer-v1")
    runner = _VolumeRunner(plan, read, workers=2)
    app = create_app(runner=runner)
    with TestClient(app) as local_client:
        refused = local_client.get(
            "/scalar-volume",
            params={"path": "mask.tif", "sampling": "nearest"},
        )
        recovered = local_client.get(
            "/scalar-volume",
            params={"path": "mask.tif", "sampling": "nearest"},
        )

    assert refused.status_code == 422
    assert recovered.status_code == 200
    assert recovered.content == b"\x07"
    assert runner.reads == 2


def test_scalar_volume_headers_name_the_source_and_the_steps_of_a_preview():
    plan = _volume_plan(
        (4, 1, 1),
        "uint16",
        channel=3,
        t=2,
        downsample=XYZ(2, 1, 1),
        preview_policy="auto-v1",
    )
    headers = ScalarVolume(plan, b"\x01\x00\x02\x00", 1.0, 2.0).headers()

    assert headers["x-volume-width"] == "2"
    assert headers["x-volume-channel"] == "3"
    assert headers["x-volume-time"] == "2"
    assert headers["x-volume-source-width"] == "4"
    assert headers["x-volume-downsample-x"] == "2"
    assert headers["x-volume-preview-policy"] == "auto-v1"
    assert headers["x-volume-sampling"] == "box"
    assert (headers["x-volume-raw-min"], headers["x-volume-raw-max"]) == ("1.0", "2.0")


def test_scalar_volume_has_exactly_the_planned_number_of_bytes():
    for data in (b"\x00", b"\x00\x00\x00"):
        with pytest.raises(ValueError, match="bytes"):
            ScalarVolume(_volume_plan((2, 1, 1)), data, 0.0, 0.0)


# --- HDF5 data viewer routes -------------------------------------------------
# Driven end-to-end through the StubEngine, whose hdf5_* ops read a REAL synthetic
# file with h5py (the reader is engine-independent). Gated on h5py.

h5py = pytest.importorskip("h5py")


@pytest.fixture()
def hdf5_path(tmp_path):
    import numpy as np

    path = str(tmp_path / "sample.h5")
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        vol = f.create_group("volume")
        vol.create_dataset("ct", data=(rng.random((12, 24, 30)) * 4000).astype("int16"))
        vol.create_dataset("labels", data=rng.integers(0, 4, (12, 24, 30)).astype("uint8"))
        zz, yy, xx = np.indices((12, 24, 30))
        vol.create_dataset(
            "euler",
            data=np.stack([xx + zz, yy * 2 + zz, ((xx + yy + zz) % 5) * 10], axis=-1).astype(
                "float32"
            ),
        )
        f.create_dataset("series", data=rng.random(120).astype("float64"))
    return path


@pytest.fixture()
def hdf5_feature_path(tmp_path):
    import numpy as np

    path = str(tmp_path / "feature-filter.dream3d")
    with h5py.File(path, "w") as file:
        image = file.create_group("DataContainers").create_group("Image")
        geometry = image.create_group("_SIMPL_GEOMETRY")
        geometry.create_dataset("DIMENSIONS", data=np.array([2, 2, 1], dtype="u8"))
        geometry.create_dataset("SPACING", data=np.ones(3, dtype="f4"))
        geometry.create_dataset("ORIGIN", data=np.zeros(3, dtype="f4"))
        cell = image.create_group("CellData")
        cell.create_dataset(
            "FeatureIds",
            data=np.array([[[[25], [7]], [[7], [7]]]], dtype="u4"),
        )
        cell.create_dataset(
            "IPFColor",
            data=np.array(
                [[[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]]],
                dtype="u1",
            ),
        )
    return path


def test_plain_viewerinfo_detects_hdf5_by_path_extension(client, hdf5_path):
    # The generic /viewerinfo endpoint forks to the hdf5 payload when the path (or the
    # optional name hint) is an HDF5-data file, so no image pipeline touches it.
    r = client.get("/viewerinfo", params={"path": hdf5_path})
    assert r.status_code == 200
    assert r.json()["kind"] == "hdf5"


def test_hdf5_dataset_route(client, hdf5_path):
    r = client.get(
        "/hdf5/dataset", params={"path": hdf5_path, "dataset_path": "/volume/ct", "file_id": "fid"}
    )
    assert r.status_code == 200
    s = r.json()
    assert s["preview_kind"] == "scalar_volume"
    assert s["dimension_summary"] == {"z": 12, "y": 24, "x": 30}


def test_hdf5_slice_png(client, hdf5_path):
    r = client.get(
        "/hdf5/preview/slice",
        params={"path": hdf5_path, "dataset_path": "/volume/ct", "axis": "z", "index": 3},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_hdf5_slice_bad_index_type_is_422(client, hdf5_path):
    # FastAPI query validation: a non-int index → 422 automatically.
    r = client.get(
        "/hdf5/preview/slice",
        params={"path": hdf5_path, "dataset_path": "/volume/ct", "index": "abc"},
    )
    assert r.status_code == 422


def test_hdf5_atlas_png(client, hdf5_path):
    r = client.get(
        "/hdf5/preview/atlas", params={"path": hdf5_path, "dataset_path": "/volume/labels"}
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_hdf5_atlas_threads_vector_component_to_reader(client, hdf5_path):
    responses = [
        client.get(
            "/hdf5/preview/atlas",
            params={
                "path": hdf5_path,
                "dataset_path": "/volume/euler",
                "component": component,
            },
        )
        for component in range(3)
    ]
    assert all(response.status_code == 200 for response in responses)
    assert len({response.content for response in responses}) == 3


def test_hdf5_atlas_rejects_out_of_range_vector_component(client, hdf5_path):
    response = client.get(
        "/hdf5/preview/atlas",
        params={"path": hdf5_path, "dataset_path": "/volume/euler", "component": 3},
    )
    assert response.status_code == 422
    assert "component" in response.json()["detail"].lower()


def test_hdf5_service_threads_feature_ids_to_slice_and_atlas(client, hdf5_feature_path):
    import io

    import numpy as np
    from PIL import Image

    params = {
        "path": hdf5_feature_path,
        "dataset_path": "/DataContainers/Image/CellData/IPFColor",
        "feature_ids": "25",
    }
    atlas = client.get("/hdf5/preview/atlas", params=params)
    slice_response = client.get("/hdf5/preview/slice", params={**params, "axis": "z", "index": 0})
    assert atlas.status_code == 200
    assert slice_response.status_code == 200
    for response in (atlas, slice_response):
        rgba = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGBA"))
        assert int(np.count_nonzero(rgba[..., 3] == 255)) == 1
        assert np.all(rgba[rgba[..., 3] == 0] == 0)


def test_hdf5_scalar_volume_headers(client, hdf5_path):
    r = client.get(
        "/hdf5/preview/scalar-volume", params={"path": hdf5_path, "dataset_path": "/volume/ct"}
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.headers["x-volume-dtype"] == "float32"
    assert float(r.headers["x-volume-scl-slope"]) == 1.0
    assert float(r.headers["x-volume-scl-inter"]) == 0.0
    w = int(r.headers["x-volume-width"])
    h = int(r.headers["x-volume-height"])
    d = int(r.headers["x-volume-depth"])
    assert (w, h, d) == (30, 24, 12)
    assert len(r.content) == w * h * d * 4
    assert float(r.headers["x-volume-raw-max"]) > float(r.headers["x-volume-raw-min"])
    for header, expected in {
        "x-volume-time": "0",
        "x-volume-source-width": "30",
        "x-volume-source-height": "24",
        "x-volume-source-depth": "12",
        "x-volume-downsample-x": "1",
        "x-volume-downsample-y": "1",
        "x-volume-downsample-z": "1",
        "x-volume-preview-policy": "stride-v1",
    }.items():
        assert r.headers[header] == expected


def test_hdf5_histogram_route(client, hdf5_path):
    r = client.get(
        "/hdf5/preview/histogram",
        params={"path": hdf5_path, "dataset_path": "/volume/ct", "bins": 24},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["discrete"] is False
    assert len(body["bins"]) == 24


def test_hdf5_table_route(client, hdf5_path):
    r = client.get(
        "/hdf5/preview/table",
        params={"path": hdf5_path, "dataset_path": "/series", "offset": 0, "limit": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["preview_kind"] == "series"
    assert body["offset"] == 0 and body["limit"] == 5
    assert len(body["rows"]) == 5
