from __future__ import annotations

import numpy as np
import pytest
from ultra_deepagents.imaging import fusion
from ultra_deepagents.imaging.selectors import parse_fusion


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
    colors = [fusion.hex_to_rgb(fusion.convention_channel_color(i)) for i in range(3)]
    assert len(set(colors)) == 3
    # First channel (DAPI-like) leans blue.
    assert colors[0][2] > colors[0][0]


def test_parse_fusion_gates_and_aligns():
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
    with pytest.raises(ValueError, match="channel colors.*selected channel count"):
        parse_fusion("1,3,5", channel_colors)
