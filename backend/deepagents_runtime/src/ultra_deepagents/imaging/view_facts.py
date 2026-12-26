"""What the viewer is told about an image, whatever file it comes from.

Each reader puts what it knows into :class:`ViewFacts`. :func:`assemble_viewer_info` makes the
answer of ``/viewerinfo`` out of it: how the viewer gets the pixels, which views it offers and
what it shows first. So the same pixels are described alike as a TIFF and as an OME-Zarr.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ultra_deepagents.imaging.engine_api import shown_plane

# Without evidence of a mask, the values of a volume are intensities.
_INTENSITY = {
    "kind": "intensity",
    "basis": "authoritative",
    "strength": "unknown",
    "supported_modes": ["intensity"],
    "recommended_view": "intensity",
}


@dataclass(frozen=True)
class ViewFacts:
    """What a reader knows about an image."""

    reader: str
    format: str  # the real one of the file, which is not the reader
    modality: str  # "medical", "microscopy", or "image" for everything else
    dims_order: str
    source_dims_order: str
    axis_sizes: dict[str, int]
    dtype: str  # the name that numpy has for it
    pixel_depth: int
    spacing: dict[str, float]
    spacing_units: dict[str, str]
    pixel_units: list[str]
    channel_names: list[str]
    channel_colors: list[dict[str, Any]]
    channel_mode: str  # "composite" if every channel is a measurement with a color of its own
    shown_channels: list[int]  # what the viewer opens with
    is_photo: bool = False  # the channels are the colors of one picture
    tile_scheme: dict[str, Any] | None = None
    atlas_scheme: dict[str, Any] | None = None  # None if the reader gives single planes only
    data_semantics: dict[str, Any] | None = None
    scalar_mask_capability: dict[str, Any] | None = None
    objective: str | None = None
    scene_count: int = 1
    selected_scene: dict[str, Any] = field(default_factory=dict)
    limitation: str = ""  # why the pixels cannot be shown, if they cannot
    metadata: dict[str, Any] = field(default_factory=dict)  # what only such files have
    microscopy: dict[str, Any] = field(default_factory=dict)  # and of that, about the microscope


def channel_color(index: int, hex_color: str) -> dict[str, Any]:
    """The color ``#rrggbb`` of a channel, in both forms that the viewer reads."""
    return {"index": index, "hex": hex_color, "rgb": list(bytes.fromhex(hex_color[1:]))}


def tile_scheme(tile_size: int, levels: Iterable[tuple[int, int, int, float]]) -> dict[str, Any]:
    """The tiles of the levels, each of them given as its number, width, height and downsampling."""
    return {
        "tile_size": tile_size,
        "format": "png",
        "levels": [
            {
                "level": level,
                "width": width,
                "height": height,
                "columns": (width + tile_size - 1) // tile_size,
                "rows": (height + tile_size - 1) // tile_size,
                "downsample": max(1, round(downsample)),
            }
            for level, width, height, downsample in levels
        ],
    }


def units_mode(units: Iterable[str]) -> str:
    """ "physical" if all axes share a length unit, "voxel" if none has one, else "mixed"."""
    distinct = set(units)
    if distinct <= {"voxel", "pixel"}:
        return "voxel"
    return "physical" if len(distinct) == 1 else "mixed"


def assemble_viewer_info(facts: ViewFacts) -> dict[str, Any]:
    """The answer of ``/viewerinfo``."""
    axes = facts.axis_sizes
    readable = not facts.limitation
    viewer = _image_viewer(facts) if readable else _metadata_viewer()
    z_index = shown_plane(None, axes["Z"])
    pixel_format = {"f": "f", "i": "s"}.get(facts.dtype[0], "u")
    display_defaults: dict[str, Any] = {
        "enhancement": "d",
        "negative": False,
        "rotate": 0,
        "fusion_method": "m",
        "channel_mode": facts.channel_mode,
        "channels": facts.shown_channels,
        "time_index": 0,
        "z_index": z_index,
        "volume_channel": facts.shown_channels[0],
    }
    metadata: dict[str, Any] = {
        "reader": facts.reader,
        "dims_order": facts.dims_order,
        "array_dtype": facts.dtype,
        "format": facts.format,
        "physical_spacing": facts.spacing,
        "spacing_units": facts.spacing_units,
        "scene_count": facts.scene_count,
        "source_dims_order": facts.source_dims_order,
        "warnings": [],
        **facts.selected_scene,
        **facts.metadata,
    }
    if not readable:
        metadata["limitation"] = facts.limitation
    if facts.modality == "microscopy" and facts.channel_names:
        metadata["microscopy"] = {
            "channel_names": facts.channel_names,
            "objective": facts.objective,
            "dimensions_present": facts.dims_order,
            **facts.microscopy,
        }
    info: dict[str, Any] = {
        "kind": "image" if readable else "unsupported",
        "decodable": readable,
        "preview_supported": readable,
        "modality": facts.modality,
        "backend_mode": viewer["backend_mode"],
        "dims_order": facts.dims_order,
        "axis_sizes": axes,
        "selected_indices": {"T": 0, "C": 0, "Z": z_index},
        "is_volume": readable and axes["Z"] > 1,
        "is_timeseries": readable and axes["T"] > 1,
        "is_multichannel": readable and axes["C"] > 1,
        "phys": {
            "x": axes["X"],
            "y": axes["Y"],
            "z": axes["Z"],
            "t": axes["T"],
            "ch": axes["C"],
            "pixel_depth": facts.pixel_depth,
            "pixel_format": pixel_format,
            "pixel_size": [*(facts.spacing[axis] for axis in "xyz"), 1.0],
            "pixel_units": facts.pixel_units,
            "channel_names": facts.channel_names,
            "display_channels": facts.shown_channels,
            "channel_colors": facts.channel_colors,
            "units": units_mode(facts.spacing_units.values()),
        },
        "display_defaults": display_defaults,
        "metadata": metadata,
        "viewer": viewer,
        # The control plane reads these without looking into the parts above.
        "dtype": facts.dtype,
        "pixel_depth": facts.pixel_depth,
        "pixel_format": pixel_format,
        "physical_spacing": facts.spacing,
        "channel_names": facts.channel_names,
        "channel_colors": facts.channel_colors,
        "objective": facts.objective,
        "format": facts.format,
        "reader": facts.reader,
        "tile_scheme": viewer.get("tile_scheme"),
        "scene_count": facts.scene_count,
        "source_dims_order": facts.source_dims_order,
        **facts.selected_scene,
    }
    if viewer["render_policy"] != "scalar":
        return info
    if axes["C"] == 1 and axes["Z"] > 1:
        info["data_semantics"] = facts.data_semantics or _INTENSITY
        threshold = info["data_semantics"].get("threshold") or {}
        display_defaults["scalar_render_mode"] = "auto"
        display_defaults["scalar_threshold_method"] = "otsu-256-v1"
        display_defaults["scalar_threshold_value"] = threshold.get("value")
        display_defaults["scalar_threshold_foreground"] = "above"
    if facts.scalar_mask_capability is not None:
        info["scalar_mask_capability"] = {
            **facts.scalar_mask_capability,
            "surfaces": [name for name in viewer["available_surfaces"] if name != "metadata"],
        }
    return info


def _image_viewer(facts: ViewFacts) -> dict[str, Any]:
    is_volume = facts.axis_sizes["Z"] > 1
    medical = facts.modality == "medical"
    # A medical volume is a grid of values. Any other stack is looked at plane by plane.
    volume_mode = "none" if not is_volume else "scalar" if medical else "slice_stack"
    surfaces = ["2d", "metadata"]
    if is_volume and facts.atlas_scheme is not None:
        if medical or facts.scalar_mask_capability is not None:
            surfaces.append("mpr")
        surfaces.append("volume")
    capabilities = ["slice_navigation", "intensity_window"]
    if facts.axis_sizes["C"] > 1:
        capabilities += ["channel_visibility", "channel_color", "channel_lut_transport"]
    tiled = facts.tile_scheme is not None
    viewer: dict[str, Any] = {
        "status": "ready",
        "warmup_mode": "lazy",
        "backend_mode": "pyramid" if tiled else "direct",
        "default_surface": "2d",
        "available_surfaces": surfaces,
        "default_axis": "z",
        "slice_axes": ["z"],
        "channel_mode": facts.channel_mode,
        "volume_mode": volume_mode,
        # A photo has its colors already. Values have to be windowed and tinted to be seen.
        "render_policy": "display" if facts.is_photo else "scalar",
        "delivery_mode": "deferred_multiscale" if tiled else "direct",
        "first_paint_mode": "webgl",
        "texture_policy": "linear",
        "display_capabilities": capabilities,
        "asset_preparation": {
            "status": "ready",
            "native_supported": True,
            "tile_pyramid": "ready" if tiled else "none",
            "volume_representation": volume_mode,
        },
    }
    if tiled:
        viewer["tile_scheme"] = facts.tile_scheme
    if volume_mode == "slice_stack" and facts.atlas_scheme is not None:
        viewer["atlas_scheme"] = facts.atlas_scheme
    return viewer


def _metadata_viewer() -> dict[str, Any]:
    """For a file of which only the metadata can be shown."""
    return {
        "status": "ready",
        "warmup_mode": "lazy",
        "backend_mode": "none",
        "default_surface": "metadata",
        "available_surfaces": ["metadata"],
        "channel_mode": "single",
        "volume_mode": "none",
        "render_policy": "metadata",
        "delivery_mode": "none",
        "first_paint_mode": "webgl",
        "texture_policy": "linear",
        "display_capabilities": ["slice_navigation", "intensity_window"],
        "asset_preparation": {
            "status": "unsupported",
            "native_supported": False,
            "tile_pyramid": "none",
            "volume_representation": "none",
        },
    }
