"""What the numbers and texts in the metadata of libbioimage mean."""

from __future__ import annotations

import pytest
from ultra_deepagents.imaging.metadata import (
    dtype_name,
    is_photo,
    level_scales,
    paged_depth,
    plane_count,
    whole_number,
)


@pytest.mark.parametrize(
    ("written", "number"),
    [
        *((3, 3), ("3", 3), ("3.0", 3), (2.7, 2), (-1, -1)),
        *((other, 5) for other in (None, "", 0, "0", "many", "nan", float("inf"))),
    ],
)
def test_a_number_can_be_a_text_and_can_be_missing(written, number):
    assert whole_number({"size": written}, "size", 5) == number


@pytest.mark.parametrize(
    ("meta", "pages", "planes"),
    [
        ({"image_num_p": 8}, 8, 8),
        ({"image_num_p": 8, "image_num_z": 1, "image_num_c": 1, "image_num_t": 1}, 8, 8),
        ({"image_num_p": 1}, 0, 1),
        ({"image_num_p": 70, "image_num_z": 70}, 0, 70),  # the planes are known already
        ({"image_num_p": 8, "image_num_c": 2}, 0, 1),  # not only planes
        ({"image_num_p": 8, "image_num_t": 4}, 0, 1),
        ({}, 0, 1),
    ],
)
def test_the_pages_of_a_plain_document_are_planes(meta, pages, planes):
    assert (paged_depth(meta), plane_count(meta)) == (pages, planes)


@pytest.mark.parametrize(
    ("kind", "bits", "name"),
    [
        ("unsigned integer", 16, "uint16"),
        ("signed integer", 32, "int32"),
        ("floating point", 64, "float64"),
        ("floating point", 16, "float32"),
        ("unsigned integer", 12, "uint16"),
        (None, None, "uint8"),
    ],
)
def test_the_type_of_the_numbers(kind, bits, name):
    assert dtype_name({"image_pixel_format": kind, "image_pixel_depth": bits}) == name


NAMED = {
    f"channels/channel:{index}/name": name for index, name in enumerate(("Red", "GREEN", "blue"))
}


@pytest.mark.parametrize(
    ("meta", "photo"),
    [
        ({"image_num_c": 3, "image_mode": "RGB"}, True),
        ({"image_num_c": 4, "ColorProfile/color_space": "RGBA"}, True),
        ({"image_num_c": 3, **NAMED}, True),
        ({"image_num_c": 3, "image_mode": "RGB", "image_pixel_format": "unknown"}, True),
        ({"image_num_c": 3}, False),  # a microscope
        ({"image_num_c": 5, "image_mode": "RGB"}, False),
        ({"image_num_c": 3, "image_mode": "RGB", "image_pixel_depth": 16}, False),
        ({"image_num_c": 3, "image_mode": "RGB", "image_pixel_format": "signed integer"}, False),
    ],
)
def test_a_photo_says_that_its_channels_are_colors(meta, photo):
    assert is_photo(meta) is photo


@pytest.mark.parametrize(
    ("meta", "scales"),
    [
        ({}, []),
        ({"image_resolution_level_scales": "1.0, 0.5,0.25,"}, [1.0, 0.5, 0.25]),
        ({"image_resolution_level_scales": [1.0, 0.5]}, [1.0, 0.5]),
        ({"image_resolution_level_scales": 1.0}, [1.0]),
        # The level after one that cannot be read keeps its number.
        ({"image_res_l_scales": "1,?,0.25,-1"}, [1.0, 0.0, 0.25, 0.0]),
        # A file with fewer levels than libbioimage can make of it.
        (
            {
                "image_num_resolution_levels": 4,
                "image_num_resolution_levels_actual": 2,
                "image_resolution_level_scales": "1,0.5,0.25,0.125",
            },
            [1.0, 0.5],
        ),
    ],
)
def test_the_size_of_the_levels(meta, scales):
    assert level_scales(meta) == scales
