"""A TIFF file says what its numbers look like: brightness, brightness with white as zero, or
colours in a table. Pictures follow that. What is measured are the stored numbers."""

from __future__ import annotations

import io

import pytest

np = pytest.importorskip("numpy")
tifffile = pytest.importorskip("tifffile")
Image = pytest.importorskip("PIL.Image")

from imaging_stand_ins import draw_atlas, read_volume  # noqa: E402
from ultra_deepagents.imaging.bioio_engine import BioioEngine  # noqa: E402
from ultra_deepagents.imaging.engine_api import View  # noqa: E402

NUMBERS = np.random.default_rng(5).integers(0, 256, (48, 64), "uint8")
COLORS = np.random.default_rng(6).integers(0, 256, (256, 3), "uint8")
RED = (1.0, 0.0, 0.0)


@pytest.fixture()
def engine():
    return BioioEngine()


def table(colors, bits=16):
    """The colours as the format stores them: all reds, all greens, then all blues."""
    return colors.T.astype("uint16") * (257 if bits == 16 else 1)


def write(path, pixels, *, colors=None, **options):
    if colors is not None:
        options |= {"photometric": "palette", "colormap": table(colors)}
    tifffile.imwrite(path, pixels, **options)
    return str(path)


def change_tag(path, name, value):
    with tifffile.TiffFile(path, mode="r+b") as tiff:
        tiff.pages[0].tags[name].overwrite(value)


def pixels_of(png):
    return np.asarray(Image.open(io.BytesIO(png)))


def pictures(engine, path, **view):
    """Every kind of picture that shows a small image in its full size."""
    view = View(**view)
    return {
        "thumbnail": pixels_of(engine.thumbnail(path, view, max_size=512)),
        "slice": pixels_of(engine.slice_plane(path, view)),
        "tile": pixels_of(engine.tile(path, view, col=0, row=0, size=512)),
        "atlas": pixels_of(draw_atlas(engine, path, view)),
    }


def assert_all_show(pictures, expected):
    """``expected`` is one picture, or a dictionary with one of every kind."""
    for kind, picture in pictures.items():
        wanted = expected[kind] if isinstance(expected, dict) else expected
        np.testing.assert_array_equal(picture, wanted, kind)


def test_a_picture_has_the_colours_of_its_table(engine, tmp_path):
    plain = write(tmp_path / "plain.tif", NUMBERS, colors=COLORS, metadata=None)
    ome = write(tmp_path / "page.ome.tif", NUMBERS, colors=COLORS, ome=True)
    with_opacity = Image.fromarray(np.stack([NUMBERS, 255 - NUMBERS], axis=-1), "LA")
    with_opacity.putpalette(COLORS.tobytes())
    with_opacity.save(tmp_path / "opacity.tif")

    for path in (plain, ome, str(tmp_path / "opacity.tif")):
        assert_all_show(pictures(engine, path), COLORS[NUMBERS])


def test_a_table_can_be_written_in_8_bits(engine, tmp_path):
    path = write(
        tmp_path / "page.tif", NUMBERS, photometric="palette", colormap=table(COLORS, bits=8)
    )

    assert_all_show(pictures(engine, path), COLORS[NUMBERS])


def test_a_table_can_have_two_colours_or_65536(engine, tmp_path):
    many = np.random.default_rng(7).integers(0, 256, (65536, 3), "uint8")
    numbers = np.random.default_rng(8).integers(0, 65536, NUMBERS.shape, "uint16")
    path = write(tmp_path / "many.tif", numbers, colors=many)
    assert_all_show(pictures(engine, path), many[numbers])

    two = COLORS[:2]
    tag = (320, "H", 6, table(two).ravel(), True)
    path = write(tmp_path / "two.tif", NUMBERS > 99, extratags=[tag])
    change_tag(path, "PhotometricInterpretation", 3)
    assert_all_show(pictures(engine, path), two[(NUMBERS > 99).astype(int)])


def test_every_page_of_a_plain_stack_has_its_own_table(engine, tmp_path):
    path = tmp_path / "pages.tif"
    tables = [COLORS, COLORS[::-1], 255 - COLORS]
    with tifffile.TiffWriter(path) as tiff:
        for colors in tables:
            tiff.write(NUMBERS, photometric="palette", colormap=table(colors), metadata=None)

    for z, colors in enumerate(tables):
        shown = pixels_of(engine.slice_plane(str(path), View(z=z)))
        np.testing.assert_array_equal(shown, colors[NUMBERS])
    atlas = pixels_of(draw_atlas(engine, str(path)))
    for z, colors in enumerate(tables):
        row, column = divmod(z, atlas.shape[1] // 64)
        cell = atlas[row * 48 : row * 48 + 48, column * 64 : column * 64 + 64]
        np.testing.assert_array_equal(cell, colors[NUMBERS])


def test_the_planes_of_a_hyperstack_share_a_table(engine, tmp_path):
    planes = np.stack(
        [NUMBERS, NUMBERS // 2, NUMBERS // 3, NUMBERS // 4, NUMBERS // 5, NUMBERS // 6]
    )
    path = write(
        tmp_path / "imagej.tif",
        planes.reshape(2, 3, 48, 64),
        imagej=True,
        colormap=table(COLORS),
        metadata={"axes": "TZYX"},
    )

    shown = pixels_of(engine.slice_plane(path, View(t=1, z=2)))

    np.testing.assert_array_equal(shown, COLORS[planes[5]])


def test_a_level_of_a_pyramid_has_the_colours_of_the_table(engine, tmp_path):
    path = tmp_path / "pyramid.tif"
    whole = np.kron(NUMBERS, np.ones((8, 8), "uint8"))
    options = {"photometric": "palette", "colormap": table(COLORS), "tile": (64, 64)}
    with tifffile.TiffWriter(path) as tiff:
        tiff.write(whole, subifds=1, metadata=None, **options)
        tiff.write(whole[::2, ::2], subfiletype=1, metadata=None, **options)

    tile = pixels_of(engine.tile(str(path), View(level=1), col=1, row=2, size=64))
    thumbnail = pixels_of(engine.thumbnail(str(path), View(), max_size=256))

    np.testing.assert_array_equal(tile, COLORS[whole[::2, ::2][128:192, 64:128]])
    np.testing.assert_array_equal(thumbnail, COLORS[whole[::2, ::2]])


def test_a_chosen_colour_shows_the_numbers_themselves(engine, tmp_path):
    coloured = write(tmp_path / "coloured.tif", NUMBERS, colors=COLORS)
    grey = write(tmp_path / "grey.tif", NUMBERS)

    chosen = {"channels": [0], "colors": [RED]}

    assert_all_show(pictures(engine, coloured, **chosen), pictures(engine, grey, **chosen))


def test_the_table_of_one_of_several_channels_is_not_used(engine, tmp_path):
    channels = np.stack([NUMBERS, 255 - NUMBERS])
    options = {"imagej": True, "metadata": {"axes": "CYX"}}
    coloured = write(tmp_path / "coloured.tif", channels, colormap=table(COLORS), **options)
    grey = write(tmp_path / "grey.tif", channels, **options)

    assert_all_show(pictures(engine, coloured), pictures(engine, grey))


@pytest.mark.parametrize("damage", [list(range(100)), None])
def test_without_a_usable_table_the_numbers_are_shown_in_grey(engine, tmp_path, damage):
    grey = write(tmp_path / "grey.tif", NUMBERS)
    damaged = write(tmp_path / "damaged.tif", NUMBERS, colors=COLORS if damage else None)
    if damage:
        change_tag(damaged, "ColorMap", damage)
    else:
        change_tag(damaged, "PhotometricInterpretation", 3)

    assert_all_show(pictures(engine, damaged), pictures(engine, grey))


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float32", "bool"])
def test_a_file_with_white_as_zero_is_not_a_negative(engine, tmp_path, dtype):
    values = NUMBERS > 99 if dtype == "bool" else NUMBERS.astype(dtype)
    white_is_zero = write(tmp_path / "white.tif", values, photometric="miniswhite")
    black_is_zero = write(tmp_path / "black.tif", values, photometric="minisblack")

    for view in ({}, {"channels": [0], "colors": [(1.0, 1.0, 1.0)]}):
        shown = pictures(engine, white_is_zero, **view)
        negative = pictures(engine, black_is_zero, **view)
        for kind, picture in shown.items():
            total = picture.astype(int) + negative[kind]
            assert picture.max() == 255 and abs(total - 255).max() <= 1, kind


def test_a_page_with_little_ink_stays_white(engine, tmp_path):
    ink = np.zeros((100, 100), bool)
    ink[50, 20:60] = True
    path = write(tmp_path / "page.tif", ink, photometric="miniswhite")

    for kind, picture in pictures(engine, path).items():
        picture = picture.reshape(100, 100, -1)
        assert picture[ink].max() == 0 and picture[~ink].min() == 255, kind


def test_a_missing_value_is_black_where_white_is_zero(engine, tmp_path):
    values = NUMBERS.astype("float32")
    values[10:20] = np.nan
    path = write(tmp_path / "page.tif", values, photometric="miniswhite")

    for kind, picture in pictures(engine, path).items():
        assert picture[10:20].max() == 0 and picture.max() == 255, kind


def test_measurements_are_the_stored_numbers(engine, tmp_path):
    stack = np.stack([NUMBERS, NUMBERS // 2, NUMBERS // 3])
    grey, white_is_zero, coloured = (
        write(tmp_path / f"{name}.tif", stack, **options)
        for name, options in {
            "grey": {"photometric": "minisblack"},
            "white": {"photometric": "miniswhite"},
            "coloured": {"colors": COLORS},
        }.items()
    )

    def measured(path):
        mask = engine.slice_plane(path, View(z=1), mask_above=60)
        return (
            engine.display_histogram(path, channels=[0], t=0, bins=16),
            engine.volume_histogram(path, channel=0, t=0, bins=16),
            read_volume(engine, path, sampling="nearest").data,
            read_volume(engine, path).data,
            pixels_of(mask).tobytes(),
        )

    assert measured(white_is_zero) == measured(coloured) == measured(grey)
    assert read_volume(engine, grey).data == stack.tobytes()
