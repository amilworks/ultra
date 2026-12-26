"""The viewer is told the same about the same pixels, whatever file they are in."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
tifffile = pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")

from ultra_deepagents.imaging.bioio_engine import BioioEngine  # noqa: E402
from ultra_deepagents.ngff.reader import open_ngff  # noqa: E402
from ultra_deepagents.ngff.viewerinfo import build_ngff_viewer_info  # noqa: E402

# The colors are those that a TIFF without any gets.
CHANNELS = [("DAPI", "1e90ff"), ("FITC", "00ff66")]
SPACING = {"z": 2.0, "y": 0.5, "x": 0.5}
AXES = "tczyx"


def tiff_info(path, levels):
    names = [name for name, _ in CHANNELS[: levels[0].shape[1]]]
    size = {f"PhysicalSize{axis.upper()}": step for axis, step in SPACING.items()}
    options = {"photometric": "minisblack", "tile": (256, 256)}
    metadata = {"axes": AXES.upper(), "Channel": {"Name": names}, **size}
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(levels[0], subifds=len(levels) - 1, metadata=metadata, **options)
        for level in levels[1:]:
            writer.write(level, subfiletype=1, **options)
    return BioioEngine().viewer_info(str(path))


def ngff_info(path, levels):
    group = zarr.open_group(path, mode="w", zarr_format=2)
    datasets = []
    for index, values in enumerate(levels):
        name = str(index)
        array = group.create_array(name, shape=values.shape, chunks=values.shape, dtype="uint16")
        array[...] = values
        scale = [SPACING.get(axis, 1.0) * (2**index if axis in "yx" else 1) for axis in AXES]
        transforms = [{"type": "scale", "scale": scale}]
        datasets.append({"path": name, "coordinateTransformations": transforms})
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}]
    axes += [{"name": axis, "type": "space", "unit": "micrometer"} for axis in SPACING]
    group.attrs["multiscales"] = [{"version": "0.4", "axes": axes, "datasets": datasets}]
    channels = CHANNELS[: levels[0].shape[1]]
    group.attrs["omero"] = {"channels": [{"label": name, "color": hex_} for name, hex_ in channels]}
    return build_ngff_viewer_info(open_ngff(str(path)))


def fields(info):
    """The fields of the answer and those of its parts."""
    parts = ("phys", "display_defaults", "viewer", "metadata")
    found = {key: value for key, value in info.items() if key not in parts}
    return found | {f"{part}.{key}": info[part][key] for part in parts for key in info[part]}


# What only one of them has: the tags and the scene of a TIFF, the store of an OME-Zarr.
ONLY_ONE = {
    "metadata.acquisition",
    "metadata.array_max",
    "metadata.array_min",
    "metadata.array_shape",
    "metadata.header",
    "metadata.intensity_range",
    "metadata.multiscale_levels",
    "metadata.ngff_coordinate_transforms",
    "metadata.selected_scene_index",
    "selected_scene_index",
}
# How the file and its reader are called, and how they spell a unit ("um" and "micrometer") or a
# color ("#1e90ff" and "#1E90FF").
OWN_WORDS = {
    "channel_colors",
    "format",
    "metadata.format",
    "metadata.reader",
    "metadata.source_dims_order",
    "metadata.spacing_units",
    "metadata.warnings",
    "phys.channel_colors",
    "phys.pixel_units",
    "reader",
    "source_dims_order",
}
# Only the TIFF reader puts planes together to a volume, and looks whether it is a mask.
OF_A_VOLUME = {
    "data_semantics",
    "display_defaults.scalar_threshold_value",
    "scalar_mask_capability",
    "viewer.atlas_scheme",
    "viewer.available_surfaces",
}


@pytest.mark.parametrize(
    "shape",
    [(1, 1, 1, 40, 60), (1, 1, 5, 40, 60), (3, 2, 5, 40, 60), (1, 2, 1, 40, 3000)],
    ids=["plane", "volume", "channels and times", "pyramid"],
)
def test_the_same_pixels_are_described_alike_as_a_tiff_and_as_an_ome_zarr(tmp_path, shape):
    values = np.random.default_rng(3).integers(0, 4000, shape, "uint16")
    levels = [values, values[..., ::2, ::2]] if shape[-1] > 2048 else [values]

    tiff = fields(tiff_info(tmp_path / "image.ome.tif", levels))
    ngff = fields(ngff_info(tmp_path / "image.ome.zarr", levels))

    times, _, planes, _, _ = shape
    volume = OF_A_VOLUME if planes > 1 else set()
    pace = {"metadata.microscopy"} if times > 1 else set()  # of the time-lapse
    assert tiff.keys() ^ ngff.keys() <= ONLY_ONE | volume
    different = {key for key in tiff.keys() & ngff.keys() if tiff[key] != ngff[key]}
    assert different <= OWN_WORDS | volume | pace
