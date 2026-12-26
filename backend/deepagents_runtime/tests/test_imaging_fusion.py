from __future__ import annotations

import numpy as np
import pytest
from imaging_stand_ins import native_library
from ultra_deepagents.imaging import fusion
from ultra_deepagents.imaging.engine_api import View
from ultra_deepagents.imaging.native_engine import LibBioImageEngine
from ultra_deepagents.imaging.pool import InlineRunner


def test_hex_to_rgb():
    assert fusion.hex_to_rgb("#1e90ff") == pytest.approx((30 / 255, 144 / 255, 255 / 255))
    assert fusion.hex_to_rgb("00FF66") == pytest.approx((0.0, 1.0, 102 / 255))


@pytest.mark.parametrize("color", ["", "nope", "#0f0", "#1e90ff80", "1e90fg", "#+1+2+3", " 1e90f"])
def test_hex_to_rgb_rejects_everything_else(color):
    with pytest.raises(ValueError):
        fusion.hex_to_rgb(color)


def test_composite_channels_additive_blend():
    # Channel 0 bright on the left half, channel 1 bright on the right half;
    # they overlap in the middle column.
    arr = np.zeros((2, 1, 3), dtype="float32")
    arr[0, 0, 0] = 100.0  # ch0 only -> blue
    arr[0, 0, 1] = 100.0  # both     -> blue + green = cyan
    arr[1, 0, 1] = 100.0  # both
    arr[1, 0, 2] = 100.0  # ch1 only -> green
    blue = fusion.hex_to_rgb("#0000ff")
    green = fusion.hex_to_rgb("#00ff00")
    rgb = fusion.composite_channels(arr, [blue, green])
    assert rgb.shape == (1, 3, 3)
    assert rgb.dtype == np.uint8
    # left pixel: ch0 max only -> pure blue
    assert tuple(rgb[0, 0]) == (0, 0, 255)
    # middle pixel: ch0 and ch1 both max -> additive cyan
    assert tuple(rgb[0, 1]) == (0, 255, 255)
    # right pixel: ch1 max only -> pure green
    assert tuple(rgb[0, 2]) == (0, 255, 0)


def test_composite_channels_windows_each_channel_independently():
    # A dim channel (values ~10) and a bright channel (values ~1000). Per-channel
    # percentile windowing must make the dim channel visible, not crushed by the
    # bright channel's range.
    dim = np.linspace(0, 10, 100, dtype="float32").reshape(1, 10, 10)
    bright = np.linspace(0, 1000, 100, dtype="float32").reshape(1, 10, 10)
    arr = np.concatenate([dim, bright], axis=0)
    red = fusion.hex_to_rgb("#ff0000")
    green = fusion.hex_to_rgb("#00ff00")
    rgb = fusion.composite_channels(arr, [red, green])
    # The dim channel's brightest voxel should light its red channel strongly
    # (per-channel window), not stay near-black.
    assert rgb[..., 0].max() > 200
    assert rgb[..., 1].max() > 200


def test_composite_channels_explicit_window_overrides_percentile():
    arr = np.ones((1, 2, 2), dtype="float32") * 50.0
    white = (1.0, 1.0, 1.0)
    # Window [0,100]: value 50 -> 0.5 -> ~128.
    rgb = fusion.composite_channels(arr, [white], windows=[(0.0, 100.0)])
    assert abs(int(rgb[0, 0, 0]) - 128) <= 1


def test_convention_channel_colors_distinct():
    colors = [fusion.convention_channel_color(i) for i in range(3)]
    assert len(set(colors)) == 3
    # First channel (DAPI-like) leans blue.
    assert colors[0][2] > colors[0][0]


def test_parse_fusion_gates_and_aligns():
    from ultra_deepagents.imaging.selectors import parse_fusion

    # An explicit single-channel LUT is scientific identity and must not be discarded.
    selected, colors = parse_fusion("0", "#ff0000")
    assert selected == [0]
    assert colors == [fusion.hex_to_rgb("#ff0000")]

    # Colors already arrive in selected-channel order; sparse absolute channel
    # indices must not index into the compact color list a second time.
    selected, colors = parse_fusion(
        "1,3,5",
        "#ff0000,#00ff00,#0000ff",
    )
    assert selected == [1, 3, 5]
    assert colors == [
        fusion.hex_to_rgb("#ff0000"),
        fusion.hex_to_rgb("#00ff00"),
        fusion.hex_to_rgb("#0000ff"),
    ]

    # Colors absent -> no fusion even with multiple channels.
    selected, colors = parse_fusion("0,1", None)
    assert selected == [0, 1]
    assert colors is None


def test_parse_fusion_bounds_composite_channel_count():
    from ultra_deepagents.imaging.constants import MAX_COMPOSITE_CHANNELS
    from ultra_deepagents.imaging.selectors import parse_fusion

    sparse_indices = [0, 7, 42, 63, 128, 191, 258, 259]
    channels = ",".join(str(index) for index in sparse_indices)
    colors = ",".join("#ffffff" for _index in range(MAX_COMPOSITE_CHANNELS))
    selected, selected_colors = parse_fusion(channels, colors)
    assert selected == sparse_indices
    assert selected_colors is not None
    assert len(selected_colors) == MAX_COMPOSITE_CHANNELS

    too_many_channels = f"{channels},200"
    too_many_colors = f"{colors},#ffffff"
    for requested_colors in (None, too_many_colors):
        with pytest.raises(
            ValueError,
            match=rf"channel selection supports at most {MAX_COMPOSITE_CHANNELS}",
        ):
            parse_fusion(too_many_channels, requested_colors)


@pytest.mark.parametrize("channels", ["", ",", "0,", ",0", "-1", "0,0", "abc", "0,1.5"])
def test_parse_fusion_rejects_malformed_explicit_selection(channels):
    from ultra_deepagents.imaging.selectors import parse_fusion

    with pytest.raises(ValueError, match="channel selection"):
        parse_fusion(channels, None)


@pytest.mark.parametrize(
    "channel_colors",
    [
        "#ff0000,#00ff00",
        "#ff0000,#00ff00,#0000ff,#ffffff",
    ],
)
def test_parse_fusion_rejects_mismatched_selected_color_count(channel_colors):
    from ultra_deepagents.imaging.selectors import parse_fusion

    with pytest.raises(ValueError, match="channel colors.*selected channel count"):
        parse_fusion("1,3,5", channel_colors)


@pytest.mark.parametrize(
    "channel_colors",
    ["", "nope,#00ff00", "#fff,#00ff00", "#ff0000,", "#ff0000"],
)
def test_service_rejects_invalid_channel_colors_before_localization(monkeypatch, channel_colors):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    localization_calls: list[str] = []

    async def record_localization(path: str) -> str:
        localization_calls.append(path)
        return path

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    client = TestClient(imaging_service.create_app(InlineRunner(prefer_real=False)))

    response = client.get(
        "/slice",
        params={
            "path": "stub://multichannel-2",
            "channels": "0,1",
            "channel_colors": channel_colors,
        },
    )

    assert response.status_code == 422
    assert localization_calls == []


def test_service_threads_channels_and_colors():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging.service import create_app

    app = create_app(InlineRunner(prefer_real=False))
    client = TestClient(app)
    resp = client.get(
        "/slice",
        params={
            "path": "stub://multichannel-2",
            "z": 0,
            "channels": "0,1",
            "channel_colors": "#0000ff,#00ff00",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    mismatch = client.get(
        "/slice",
        params={
            "path": "stub://multichannel-2",
            "z": 0,
            "channels": "0,1",
            "channel_colors": "#0000ff",
        },
    )
    assert mismatch.status_code == 422


@pytest.mark.parametrize("route", ["/slice", "/tile"])
@pytest.mark.parametrize("include_colors", [False, True])
def test_service_rejects_over_limit_before_localization(monkeypatch, route, include_colors):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    localization_calls: list[str] = []

    async def record_localization(path: str) -> str:
        localization_calls.append(path)
        return path

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    app = imaging_service.create_app(InlineRunner(prefer_real=False))
    client = TestClient(app)
    params = {
        "path": "stub://multichannel-2",
        "z": 0,
        "channels": ",".join(str(index) for index in range(9)),
    }
    if include_colors:
        params["channel_colors"] = ",".join("#ffffff" for _index in range(9))

    over_limit = client.get(route, params=params)
    assert over_limit.status_code == 422
    assert "at most 8 channels" in over_limit.json()["detail"]
    assert localization_calls == []


@pytest.mark.parametrize("route", ["/slice", "/tile"])
@pytest.mark.parametrize("channels", ["", ",", "-1", "0,0", "bad"])
def test_service_rejects_invalid_selection_before_localization_or_runner(
    monkeypatch, route, channels
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    calls: list[tuple[str, tuple, dict]] = []

    class RecordingRunner:
        workers = 1

        async def call(self, operation, *args, **kwargs):
            calls.append((operation, args, kwargs))
            raise AssertionError("runner must not be called for an invalid channel selection")

    localization_calls: list[str] = []

    async def record_localization(path: str) -> str:
        localization_calls.append(path)
        return path

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    client = TestClient(imaging_service.create_app(RecordingRunner()))

    response = client.get(route, params={"path": "stub://multichannel-2", "channels": channels})

    assert response.status_code == 422
    assert localization_calls == []
    assert calls == []


@pytest.mark.parametrize(
    ("route", "selector"),
    [
        ("/slice", "channels"),
        ("/slice", "t"),
        ("/tile", "z"),
        ("/tile", "channel_colors"),
        ("/atlas", "t"),
    ],
)
def test_service_rejects_repeated_scientific_selectors_before_localization(
    monkeypatch, route, selector
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    localized: list[str] = []

    async def record_localization(path: str) -> str:
        localized.append(path)
        return path

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    client = TestClient(imaging_service.create_app(InlineRunner(prefer_real=False)))
    params = [("path", "stub://multichannel-2"), (selector, "0"), (selector, "1")]

    response = client.get(route, params=params)

    assert response.status_code == 422
    assert localized == []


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
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging.service import create_app

    runner = _RecordingRunner()
    response = TestClient(create_app(runner)).get(
        route,
        params={
            "path": "stub://multichannel-2",
            "channels": "2",
            "channel_colors": "#00ff00",
            **selection,
        },
    )

    assert response.status_code == 200, response.text
    path, view, *_rest = runner.calls[operation]
    assert path == "stub://multichannel-2"
    assert view == View(channels=[2], colors=[(0.0, 1.0, 0.0)], **selection)


@pytest.mark.parametrize("size", [0, -1, 1025])
def test_libbio_service_rejects_unbounded_tile_size_before_localization(monkeypatch, size):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    localization_calls: list[str] = []

    async def record_localization(path: str) -> str:
        localization_calls.append(path)
        return path

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    client = TestClient(imaging_service.create_app(InlineRunner(prefer_real=False)))

    response = client.get("/tile", params={"path": "stub://image", "size": size})

    assert response.status_code == 422
    assert localization_calls == []


def test_libbio_service_range_checks_explicit_channels_before_pixel_operation(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ultra_deepagents.imaging import service as imaging_service

    pipelines = native_library(monkeypatch, meta=lambda _path: {"image_num_c": 2}, read=None)
    localized: list[str] = []

    async def record_localization(path: str) -> str:
        localized.append(path)
        return "/localized/source.czi"

    monkeypatch.setattr(imaging_service, "_localize_pyramid_async", record_localization)
    runner = InlineRunner(engine=LibBioImageEngine())
    client = TestClient(imaging_service.create_app(runner))

    response = client.get("/slice", params={"path": "/source.czi", "channels": "259"})

    assert response.status_code == 422
    assert "out of range" in response.json()["detail"]
    assert localized == ["/source.czi"]
    assert pipelines == []
