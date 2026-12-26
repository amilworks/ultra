"""The viewer info of a file from its metadata.

libbioimage gives the metadata as one flat dictionary, and the TIFF reader writes the same one.
Here it becomes what the viewer needs to choose how it shows the file: the size of the axes, the
channels and their colors, the distances between pixels, and the tiles of a pyramid.
"""

from __future__ import annotations

import math
from typing import Any

from ultra_deepagents.imaging.constants import MAX_TILE_EDGE
from ultra_deepagents.imaging.errors import SourceDecodeError
from ultra_deepagents.imaging.fusion import convention_channel_color
from ultra_deepagents.imaging.view_facts import (
    ViewFacts,
    assemble_viewer_info,
    channel_color,
    tile_scheme,
)

__all__ = [
    "build_viewer_info",
    "build_tile_scheme",
    "build_channels",
    "paged_depth",
    "atlas_layout",
    "build_atlas_scheme",
    "ATLAS_CELL_CAP",
]

# Cap on a single atlas cell's largest dimension. The slice_stack 3D volume is
# assembled from a texture atlas (one cell per z-plane); capping the cell bounds
# the atlas image and the resulting Data3DTexture (cell_w*cols x cell_h*rows x z).
# 256 keeps a 100-plane volume well under GPU/canvas limits while staying crisp.
ATLAS_CELL_CAP = 256


def _int(meta: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(meta.get(key, default) or default)
    except (TypeError, ValueError):
        return default


def _float(meta: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(meta.get(key, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


def _dtype_name(pixel_format: str, depth: int) -> str:
    fmt = (pixel_format or "").lower()
    bits = depth if depth in (8, 16, 32, 64) else 16
    if "float" in fmt:
        return "float64" if bits >= 64 else "float32"
    signed = "signed" in fmt and "unsigned" not in fmt
    return f"{'int' if signed else 'uint'}{bits}"


def _parse_scales(raw: str) -> list[float]:
    out: list[float] = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            continue
    return out


def _resolution_level_count(meta: dict[str, Any]) -> int:
    """Return the number of real pyramid levels, preferring format-reported actuals.

    CZI/libbioimage can report a synthetic power-of-two level count alongside the
    levels that are truly present in the file. Viewer tiles must follow the actual
    file levels, matching Fiji/Bio-Formats, so we prefer the ``*_actual`` fields.
    """
    return _int(meta, "image_num_resolution_levels_actual") or _int(
        meta, "image_num_resolution_levels"
    )


def _resolution_scales(meta: dict[str, Any], levels_n: int) -> list[float]:
    raw = (
        meta.get("image_resolution_level_scales_actual")
        or meta.get("image_res_l_scales_actual")
        or meta.get("image_resolution_level_scales")
        or meta.get("image_res_l_scales", "")
    )
    scales = _parse_scales(raw)
    if levels_n > 0 and len(scales) > levels_n:
        return scales[:levels_n]
    return scales


def _first_int(raw: Any, default: int) -> int:
    for part in str(raw or "").split(","):
        part = part.strip()
        if part:
            try:
                return int(float(part))
            except ValueError:
                continue
    return default


def _parse_color(raw: Any) -> str | None:
    """A color that libbioimage gives as "red,green,blue", from 0 to 1 or to 255, in hex digits."""
    parts = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    try:
        values = [float(part) for part in parts[:3]]
        if not values:
            return None
        scale = 255.0 if max(values) <= 1.0 else 1.0
        rgb = [max(0, min(255, round(value * scale))) for value in values]
    except (ValueError, OverflowError):
        return None
    return "#" + bytes((rgb + [0, 0])[:3]).hex()


def paged_depth(meta: dict[str, Any]) -> int:
    """Number of scrubbable planes stored as document *pages*, or 0 if not paged.

    Plain multi-page documents (e.g. a z-stack saved as a paged TIFF, or a PIL/
    ImageJ multipage write) report their planes as ``image_num_p`` while leaving
    ``image_num_z == 1``. We treat those pages as the z depth — but only when no
    other dimension is multi-valued, so a paged file that actually interleaves
    channels/time (pages = z*c, etc.) is left to the engine's N-D ``-slice``.
    """
    z = _int(meta, "image_num_z", 1)
    t = _int(meta, "image_num_t", 1)
    c = _int(meta, "image_num_c", 1)
    pages = _int(meta, "image_num_p", 1)
    if pages > 1 and z <= 1 and t <= 1 and c <= 1:
        return pages
    return 0


def build_tile_scheme(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The tiles of the levels of a pyramid. Without levels there are none, and the viewer reads
    whole planes."""
    width, height = _int(meta, "image_num_x"), _int(meta, "image_num_y")
    levels_n = _resolution_level_count(meta)
    if width <= 0 or height <= 0 or levels_n <= 1:
        return None
    levels = [
        (level, max(1, round(width * scale)), max(1, round(height * scale)), 1.0 / scale)
        for level, scale in enumerate(_resolution_scales(meta, levels_n))
        if scale > 0
    ]
    if len(levels) <= 1:
        return None
    tile_size = max(1, min(MAX_TILE_EDGE, _first_int(meta.get("tile_size_x"), 256)))
    return tile_scheme(tile_size, levels)


def atlas_layout(
    width: int, height: int, depth: int, *, cell_cap: int = ATLAS_CELL_CAP
) -> dict[str, int]:
    """Compute the texture-atlas grid layout for a z-stack volume.

    The atlas packs ``depth`` z-planes into a ``columns x rows`` grid of
    ``cell_w x cell_h`` cells. ``columns = ceil(sqrt(depth))`` (a near-square grid)
    and the cell is downsampled so its largest side is <= ``cell_cap`` (bounding
    the atlas image and the GPU volume texture). The engine and the viewer-info
    ``atlas_scheme`` MUST agree on this layout, so both call this one function —
    the frontend decodes the atlas using exactly these cell/grid dimensions.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    d = max(1, int(depth))
    downsample = max(1, math.ceil(max(w, h) / max(1, cell_cap)))
    cell_w = max(1, round(w / downsample))
    cell_h = max(1, round(h / downsample))
    columns = max(1, math.ceil(math.sqrt(d)))
    rows = max(1, math.ceil(d / columns))
    return {
        "downsample": downsample,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "columns": columns,
        "rows": rows,
        "slice_count": d,
    }


def build_atlas_scheme(
    meta: dict[str, Any], *, depth: int | None = None, cell_cap: int = ATLAS_CELL_CAP
) -> dict[str, Any] | None:
    """Build the viewer ``atlas_scheme`` for a slice-stack (z-stack) volume.

    Returns ``None`` for non-volumes (z<=1). ``depth`` overrides the z count
    (callers pass the already-resolved depth, which folds paged z-stacks). The
    returned dict is the contract the frontend's ``atlasToVolumeTexture`` reads:
    cell size, grid columns/rows, and the full atlas image dimensions.
    """
    x = _int(meta, "image_num_x")
    y = _int(meta, "image_num_y")
    z = int(depth) if depth is not None else (paged_depth(meta) or _int(meta, "image_num_z", 1))
    if x <= 0 or y <= 0 or z <= 1:
        return None
    lay = atlas_layout(x, y, z, cell_cap=cell_cap)
    return {
        "slice_count": lay["slice_count"],
        "columns": lay["columns"],
        "rows": lay["rows"],
        "slice_width": lay["cell_w"],
        "slice_height": lay["cell_h"],
        "atlas_width": lay["cell_w"] * lay["columns"],
        "atlas_height": lay["cell_h"] * lay["rows"],
        "downsample": lay["downsample"],
        "format": "png",
    }


def build_channels(
    meta: dict[str, Any], channel_count: int
) -> tuple[list[str], list[dict[str, Any]]]:
    """The names and the colors of the channels.

    Several channels without colors are fluorescence. They get the usual ones (DAPI is blue, then
    green, red, magenta, ...), because an overlay of white channels shows nothing. A single
    channel stays gray.
    """
    names: list[str] = []
    colors: list[dict[str, Any]] = []
    for index in range(channel_count):
        names.append(str(meta.get(f"channels/channel:{index}/name") or f"Channel {index}"))
        usual = convention_channel_color(index) if channel_count > 1 else "#ffffff"
        color = _parse_color(meta.get(f"channels/channel:{index}/color")) or usual
        colors.append(channel_color(index, color))
    return names, colors


def build_acquisition(meta: dict[str, Any]) -> dict[str, Any]:
    """Curated provenance + instrument facts pulled from the raw libbioimage meta.

    libbioimage already parses the container's embedded metadata — OME-XML for
    OME-TIFF (acquisition mode, objective, detector, experimenter), and TIFF/XMP
    tags for everything else (software, capture date) — but ``build_viewer_info``
    only forwarded a thin slice. This surfaces the scientifically meaningful,
    single-valued fields (per-channel detail like names/colors comes from ``phys``;
    the flat meta dict collapses per-channel/per-plane keys). Only present fields are
    emitted, so a sparse file yields a short dict (the UI hides empty groups).
    """

    def first(*keys: str) -> str | None:
        for k in keys:
            value = meta.get(k)
            if value is None:
                continue
            text = str(value).strip()
            if text and text.lower() not in ("-1", "unknown", "none", "nan"):
                return text
        return None

    acq: dict[str, Any] = {}
    software = first("TIFF/Software", "document/application", "OME/Creator")
    if software:
        acq["software"] = software
    acquired = first(
        "OME/Image/AcquisitionDate", "Xmp/pix4d/AcquisitionDateTimeUTC", "TIFF/DateTime"
    )
    if acquired:
        acq["acquired"] = acquired
    color_space = first("ColorProfile/color_space", "image_mode")
    if color_space:
        acq["color_space"] = color_space
    objective = first("objectives/objective:0/name", "objectives/objective:0/magnification")
    if objective:
        acq["objective"] = objective
    levels = _resolution_level_count(meta)
    if levels > 1:
        acq["pyramid_levels"] = levels
    # OME-XML instrument context (microscopy). Single-valued in the flat dict.
    for key, src in (
        ("acquisition_mode", "OME/Image/Pixels/Channel/AcquisitionMode"),
        ("objective_medium", "OME/Image/ObjectiveSettings/Medium"),
        ("refractive_index", "OME/Image/ObjectiveSettings/RefractiveIndex"),
        ("detector_binning", "OME/Image/Pixels/Channel/DetectorSettings/Binning"),
        ("experimenter", "OME/Experimenter/UserName"),
        ("source_name", "OME/Image/Name"),
    ):
        value = first(src)
        if value:
            acq[key] = value
    return acq


def build_mosaic(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Detect a tiled-mosaic acquisition (a stage scan of overlapping fields-of-view).

    When such a scan is saved WITHOUT stitching, the reader assembles the fields by
    stage position with no blending or flat-field correction, so the displayed image
    shows per-field illumination seams (a checkerboard) — which looks like a rendering
    bug but is the raw data. We surface it (tile count + stitch/overlap context) so the
    viewer can label it instead of silently showing the artifact. Returns ``None`` for a
    normal single-field image. Format-general: matches the metadata-key SUFFIX (the full
    key path is container-specific) — e.g. CZI's ``.../Information/Image/SizeM``,
    ``.../SampleHolder/IsOnlineStitchingEnabled``, ``.../SampleHolder/Overlap``.
    """

    def find_suffix(*suffixes: str) -> Any:
        for key, value in meta.items():
            ks = str(key)
            for suf in suffixes:
                if ks == suf or ks.endswith("/" + suf):
                    return value
        return None

    tiles_raw = find_suffix("SizeM")  # CZI mosaic ("M") dimension = number of fields
    try:
        tiles = int(float(tiles_raw)) if tiles_raw is not None else 0
    except (TypeError, ValueError):
        tiles = 0
    if tiles <= 1:
        return None  # single field, not a mosaic

    mosaic: dict[str, Any] = {"tiles": tiles}
    stitch_raw = find_suffix("IsOnlineStitchingEnabled")
    if stitch_raw is not None:
        mosaic["stitched"] = str(stitch_raw).strip().lower() in ("true", "1")
    overlap_raw = find_suffix("SampleHolder/Overlap")
    try:
        if overlap_raw is not None:
            mosaic["overlap"] = round(float(overlap_raw), 4)
    except (TypeError, ValueError):
        pass
    return mosaic


def build_raw_header(meta: dict[str, Any]) -> dict[str, str]:
    """A bounded, de-noised view of the container's raw tags (TIFF/XMP/OME/...) for
    the collapsible 'Technical details' drawer — so nothing parsed is silently lost,
    while the calm curated groups still lead. Excludes the pixel-grid/tile/per-channel
    keys already shown elsewhere and the bulky per-plane OME entries, trims long
    values, and caps the count so the drawer stays scannable.
    """
    skip_prefix = ("image_num", "image_pixel", "image_res", "tile_", "channels/")
    skip_exact = {"image_dimensions", "image_mode", "format", "raw_endian", "metadata_version"}
    header: dict[str, str] = {}
    for key in sorted(meta.keys()):
        if key in skip_exact or any(key.startswith(p) for p in skip_prefix):
            continue
        if "/Plane" in key or "/TiffData" in key or "/BinData" in key:
            continue  # per-plane OME entries explode the dict
        text = str(meta[key]).strip()
        if not text or len(text) > 160:
            continue
        header[key] = text
        if len(header) >= 80:
            break
    return header


# Spatial-structure score (lag-1 autocorrelation, see pixels.signal_score)
# below which a channel is treated as noise / dead / segmentation-mask and excluded
# from the default. Real imagery scores ~0.9+; pure noise ~0. The gap is enormous
# (measured 0.01-0.03 noise vs 0.93-0.98 signal on real AICS data) so the threshold
# is not delicate.
SIGNAL_NOISE_THRESHOLD = 0.30


def default_visible_channels(
    names: list[str],
    colors: list[dict[str, Any]],
    channel_count: int,
    channel_mode: str,
    signal_scores: list[float] | None = None,
) -> list[int]:
    """Default channels shown for a composite multichannel view.

    A multichannel fluorescence stack should open as a multichannel composite (so
    cells/nuclei are visible), not a single channel that renders as one diffuse
    blob in 3D. Pick ONE channel per distinct LUT color (so duplicate-color
    channels like CMDRP/CMDRP_1 don't pile on), skip brightfield/transmitted-light
    channels (near-white, or named bright/trans/bf/dic/phase), and cap the count to
    keep the render + GPU bounded. Single-channel / non-composite stays [0].

    ``signal_scores`` (per-channel spatial-structure, 0=noise..1=real imagery) lets
    us pick the REAL channel within a color group and drop dead/noise channels:
    files like the AICS OME-TIFFs carry paired channels (CMDRP/CMDRP_1, EGFP/EGFP_1)
    where the ``_1`` variant is pure noise — defaulting to it renders a noise blob in
    both 2D and 3D. With scores we keep the channel that actually contains structure
    instead of just the first index. Without scores, fall back to first-per-color.
    """
    if channel_count <= 1 or channel_mode != "composite":
        return [0]
    max_default = 4
    brightfield_markers = ("bright", "trans", "bf", "dic", "phase", "white")

    def score(i: int) -> float:
        if signal_scores is not None and i < len(signal_scores):
            return float(signal_scores[i])
        return 1.0  # no score available -> assume real

    def is_noise(i: int) -> bool:
        return signal_scores is not None and score(i) < SIGNAL_NOISE_THRESHOLD

    def dominant_color_key(rgb: Any) -> str | None:
        # Group channels by their DOMINANT primary (R/G/B) so near-duplicate LUT
        # colors (e.g. #ff0000 vs #ff0014, both red) collapse to one, while distinct
        # fluorophore colors stay separate. Achromatic (white/gray, hi-lo small) ->
        # None (treated as brightfield-like and skipped).
        if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
            return None
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        if max(r, g, b) - min(r, g, b) < 38:  # ~15% of 255 -> achromatic
            return None
        if r >= g and r >= b:
            return "r"
        return "g" if g >= b else "b"

    def select(skip_noise: bool) -> list[int]:
        # Best channel per color: highest structure score, then lowest index. When
        # skip_noise, noise channels are excluded outright (so a color with only
        # noise channels is dropped rather than rendered as a noise blob).
        best_by_key: dict[str, int] = {}
        for i in range(channel_count):
            name = str(names[i]).lower() if i < len(names) else ""
            key = dominant_color_key(colors[i].get("rgb") if i < len(colors) else None)
            if key is None or any(k in name for k in brightfield_markers):
                continue
            if skip_noise and is_noise(i):
                continue
            cur = best_by_key.get(key)
            if cur is None or (score(i), -i) > (score(cur), -cur):
                best_by_key[key] = i
        chosen = sorted(best_by_key.values())
        return chosen[:max_default]

    chosen = select(skip_noise=True)
    if not chosen:  # every color was noise-only -> ignore scores rather than show nothing
        chosen = select(skip_noise=False)
    return chosen if chosen else [0]


# What the names of the formats of microscopes and slide scanners contain.
_MICROSCOPES = ("czi", "fluoview", "lsm", "nd2", "ome", "lif", "oib", "scn", "svs", "ndpi", "vsi")


def _is_photo(meta: dict[str, Any], dtype: str, channel_names: list[str]) -> bool:
    """Whether the channels are the colors of one picture: a photo, an orthomosaic, a slide.

    The color space or the names of the channels tell, not their number: three or four channels
    of a microscope are measurements. The fourth one of a photo is its transparency.
    """
    color_space = str(meta.get("image_mode") or meta.get("ColorProfile/color_space") or "")
    named = [name.strip().lower() for name in channel_names[:3]] == ["red", "green", "blue"]
    return (
        dtype.startswith("uint")
        and _int(meta, "image_pixel_depth", 8) <= 8
        and len(channel_names) in (3, 4)
        and (color_space.strip().lower().startswith("rgb") or named)
    )


def build_viewer_info(
    meta: dict[str, Any],
    signal_scores: list[float] | None = None,
    reader: str = "libbioimage",
    data_semantics: dict[str, Any] | None = None,
    scalar_mask_capability: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The viewer info of a file from its metadata, which has the names that libbioimage uses.

    ``signal_scores`` (per channel, from 0 to 1) let the viewer open with real imagery instead of
    noise or segmentation channels, see :func:`default_visible_channels`.

    ``reader`` names the library that decoded the file. The viewer shows it in the metadata
    panel, so it must not claim a decoder that did not do the work.
    """
    x, y = _int(meta, "image_num_x"), _int(meta, "image_num_y")
    # libbioimage opens some damaged files and then reports no pixels. The viewer would show an
    # empty canvas without an error.
    if x <= 0 or y <= 0:
        raise SourceDecodeError(f"image reports no pixel geometry ({x}x{y}); cannot decode")
    z = paged_depth(meta) or _int(meta, "image_num_z", 1)
    c = _int(meta, "image_num_c", 1)
    t = _int(meta, "image_num_t", 1)
    pixel_depth = _int(meta, "image_pixel_depth", 8)
    dtype = _dtype_name(str(meta.get("image_pixel_format", "unsigned integer")), pixel_depth)
    file_format = str(meta.get("format", ""))
    names, colors = build_channels(meta, c)
    scene_count = max(1, _int(meta, "image_num_scenes", 1))
    # A stack of photos keeps the viewer that can move along z and t.
    is_photo = z <= 1 and t <= 1 and _is_photo(meta, dtype, names)
    if any(name in file_format.lower() for name in ("dicom", "nifti")):
        modality = "medical"
    elif is_photo:
        modality = "image"
    elif z > 1 or c > 1 or any(name in file_format.lower() for name in _MICROSCOPES):
        modality = "microscopy"
    else:
        modality = "image"
    channel_mode = "composite" if c > 1 and not is_photo and scene_count == 1 else "single"

    def _axis_unit(axis: str) -> str:
        raw = str(meta.get(f"pixel_resolution_unit_{axis}", "") or "").strip()
        if raw:
            return "um" if raw in {"µm", "μm"} else raw
        return "um" if f"pixel_resolution_{axis}" in meta else "voxel"

    spacing_units = {axis: _axis_unit(axis) for axis in ("x", "y", "z")}
    objective = meta.get("objectives/objective:0/name") or meta.get(
        "objectives/objective:0/magnification"
    )
    selected_scene = {
        key: meta[key]
        for key in ("selected_scene_index", "selected_scene_id")
        if meta.get(key) is not None
    }
    details = {
        "acquisition": build_acquisition(meta),
        "header": build_raw_header(meta),
        "mosaic": build_mosaic(meta),
    }
    limitation = "Multiple scenes require an explicit scene identity; pixel preview is unavailable."
    return assemble_viewer_info(
        ViewFacts(
            reader=reader,
            format=file_format,
            modality=modality,
            dims_order="TCZYX",
            source_dims_order=str(
                meta.get("source_dimension_order", meta.get("image_dimensions", "XYCZT"))
            ),
            axis_sizes={"T": t, "C": c, "Z": z, "Y": y, "X": x},
            dtype=dtype,
            pixel_depth=pixel_depth,
            spacing={axis: _float(meta, f"pixel_resolution_{axis}", 1.0) for axis in "xyz"},
            spacing_units=spacing_units,
            pixel_units=[*spacing_units.values(), "frame"],
            channel_names=names,
            channel_colors=colors,
            channel_mode=channel_mode,
            shown_channels=default_visible_channels(names, colors, c, channel_mode, signal_scores),
            is_photo=is_photo,
            tile_scheme=build_tile_scheme(meta),
            atlas_scheme=build_atlas_scheme(meta, depth=z),
            data_semantics=data_semantics,
            scalar_mask_capability=scalar_mask_capability,
            objective=None if objective is None else str(objective),
            scene_count=scene_count,
            selected_scene=selected_scene,
            limitation=limitation if scene_count > 1 else "",
            metadata={name: found for name, found in details.items() if found},
        )
    )
