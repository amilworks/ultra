"""The viewer info of an OME-Zarr image.

The viewer reads single planes of it (``/slice``) and, if it is large, the tiles of its levels.
There is no route for a whole volume, so it offers no 3D view.
"""

from __future__ import annotations

import os
from typing import Any

from ultra_deepagents.imaging.constants import MAX_COMPOSITE_CHANNELS, MAX_TILE_EDGE
from ultra_deepagents.imaging.view_facts import (
    ViewFacts,
    assemble_viewer_info,
    channel_color,
    tile_scheme,
)
from ultra_deepagents.ngff.reader import NgffImage

__all__ = ["build_ngff_viewer_info", "build_ngff_tile_scheme"]

# Above this long-edge (level 0), advertise a multiscale tile_scheme so Lens uses the bounded
# DeepZoom /tile path instead of reading a whole (gigapixel) plane via /slice. Smaller images
# (e.g. a 1848 px time-lapse) stay on the simpler, proven direct/slice path.
_TILE_THRESHOLD = int(os.environ.get("ULTRA_NGFF_TILE_THRESHOLD", "2048"))
try:
    _CONFIGURED_TILE_SIZE = int(os.environ.get("ULTRA_NGFF_TILE_SIZE", "256"))
except ValueError:
    _CONFIGURED_TILE_SIZE = 256
_TILE_SIZE = max(1, min(MAX_TILE_EDGE, _CONFIGURED_TILE_SIZE))


def build_ngff_viewer_info(img: NgffImage) -> dict[str, Any]:
    dims_order = "".join(img.axes).upper()
    return assemble_viewer_info(
        ViewFacts(
            reader="ngff",
            format=f"OME-Zarr (NGFF {img.version})" if img.version else "OME-Zarr",
            modality="microscopy",
            dims_order=dims_order,
            source_dims_order=dims_order,
            axis_sizes={axis.upper(): img.sizes[axis] for axis in "tczyx"},
            dtype=img.dtype.name,
            pixel_depth=img.dtype.itemsize * 8,
            spacing={axis: img.physical.get(axis) or 1.0 for axis in "xyz"},
            spacing_units={axis: img.units.get(axis) or "voxel" for axis in "xyz"},
            pixel_units=[
                *(img.units.get(axis) or "pixel" for axis in "xyz"),
                img.units.get("t") or "frame",
            ],
            channel_names=[channel.label for channel in img.channels],
            channel_colors=[
                channel_color(index, f"#{channel.color.upper()}")
                for index, channel in enumerate(img.channels)
            ],
            channel_mode="composite" if img.num_c > 1 else "single",
            shown_channels=_visible_channels(img),
            tile_scheme=build_ngff_tile_scheme(img),
            metadata=_metadata(img),
            microscopy=_timelapse(img),
        )
    )


def build_ngff_tile_scheme(img: NgffImage) -> dict[str, Any] | None:
    """The tiles of all levels, with the number that ``/tile`` has for each. A large image has
    them even with a single level; a small one is sent whole."""
    base_height, base_width = img.level_yx(0)
    if max(base_height, base_width) <= _TILE_THRESHOLD:
        return None
    sizes = enumerate(img.level_yx(level) for level in range(len(img.levels)))
    return tile_scheme(
        _TILE_SIZE,
        [(level, width, height, base_width / width) for level, (height, width) in sizes],
    )


def _visible_channels(img: NgffImage) -> list[int]:
    active = [index for index, channel in enumerate(img.channels) if channel.active]
    return (active or list(range(img.num_c)))[:MAX_COMPOSITE_CHANNELS]


def _metadata(img: NgffImage) -> dict[str, Any]:
    """What only an OME-Zarr store has."""
    last = len(img.levels) - 1
    acquisition: dict[str, Any] = {"pyramid_levels": len(img.levels)}
    if img.name:
        acquisition["source_name"] = img.name  # e.g. the well or the sample
    metadata: dict[str, Any] = {
        "array_shape": [int(size) for size in img.levels[0].shape],
        "multiscale_levels": len(img.levels),
        "acquisition": acquisition,
        # Effective diagonal array-to-physical transforms. Dataset transforms are
        # composed first, followed by multiscale-level transforms, exactly as NGFF
        # v0.4/v0.5 define. Units align positionally with every scale/translation.
        "ngff_coordinate_transforms": {
            "semantics": "effective-array-to-physical",
            "selected_multiscale_index": img.multiscale_index,
            "selected_multiscale_name": img.multiscale_name,
            "axes": [
                {"name": axis, "unit": unit}
                for axis, unit in zip(img.axes, img.levels[0].axis_units, strict=True)
            ],
            "levels": [
                {
                    "path": level.path,
                    "scale": list(level.scale),
                    "translation": list(level.translation),
                }
                for level in img.levels
            ],
        },
    }
    # Exact over the complete smallest level or explicitly unknown.  Never label a sampled
    # plane as the store's true range; array_min/array_max are omitted when the scan budget
    # prevents an exact result.
    found = img.intensity_range()
    intensity: dict[str, Any] = {
        "status": img.intensity_range_status,
        "scope": "complete_array" if last == 0 else "complete_smallest_multiscale_level",
        "level": last,
    }
    metadata["intensity_range"] = intensity
    if found is None:
        metadata["warnings"] = [f"intensity range omitted: {img.intensity_range_status}"]
        return metadata
    intensity["minimum"], intensity["maximum"] = found
    if last == 0:
        # Only the single-level case is also an exact range over the complete image
        # array, so the generic viewer's unqualified "Value range" label is truthful.
        metadata["array_min"], metadata["array_max"] = found
    else:
        metadata["warnings"] = [
            "unqualified value range omitted: exact statistics cover only the "
            "complete smallest multiscale level"
        ]
    return metadata


def _timelapse(img: NgffImage) -> dict[str, str]:
    """How long a time-lapse took, e.g. a frame every "1 hour" for "60 hours"."""
    interval = float(img.physical.get("t") or 0.0)
    if img.num_t <= 1 or interval <= 0:
        return {}
    unit = img.units.get("t") or ""
    return {
        "timelapse_interval": _format_quantity(interval, unit),
        "total_time_duration": _format_quantity(interval * (img.num_t - 1), unit),
    }


def _format_quantity(value: float, unit: str) -> str:
    """Human label for a physical quantity, e.g. (1, "hour") -> "1 hour", (60, "hour") ->
    "60 hours". Pluralizes the unit naively (good enough for hour/second/minute/micrometer)."""
    num = f"{value:g}"
    if not unit:
        return num
    label = unit if value == 1 else (unit if unit.endswith("s") else f"{unit}s")
    return f"{num} {label}"
