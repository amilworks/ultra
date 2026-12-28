"""Reads TIFF files with tifffile, and the files of microscopes (CZI, ND2, LIF, DeltaVision) with
bioio.

An image is a (T, C, Z, Y, X) array here, in whatever order the file stores it. A read unpacks
only the chunks that it touches, and the engine adds up how much a whole volume will take before
it reads the first one.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from contextlib import suppress
from typing import Any

import numpy as np
from PIL import Image

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging import scalar_semantics, viewerinfo
from ultra_deepagents.imaging.atlas import (
    SCALAR_DECODE_WORK_MAX_BYTES,
    atlas_cell,
    atlas_layout,
    fit_cell,
    plan_atlas,
    plan_scalar_mask_native,
    plan_scalar_preview,
)
from ultra_deepagents.imaging.bioio_sources import _identity, _open, _Plane, _TiffPlane
from ultra_deepagents.imaging.engine_api import (
    XYZ,
    AtlasPlan,
    Engine,
    EngineUnavailable,
    ScalarPlan,
    View,
    _BoundedDict,
    check_view,
    shown_plane,
    wire_dtype,
)
from ultra_deepagents.imaging.errors import (
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
)
from ultra_deepagents.imaging.fusion import composite_channels
from ultra_deepagents.imaging.limits import MAX_VIEWERINFO_SIGNAL_CHANNELS, SCRUB_MAX_DIMENSION
from ultra_deepagents.imaging.pixels import (
    SIGNAL_SCORE_EDGE,
    Box,
    Window,
    centre_box,
    encode_png,
    robust_window,
    shrink,
    signal_score,
    window_to_uint8,
)
from ultra_deepagents.imaging.scalar_semantics import admit_reads

__all__ = ["BioioEngine"]
# The display windows and the display histogram look only at the middle of a plane. This is its
# long edge.
_SAMPLE_EDGE = 1024
# A plane is read in parts of this size where only a sum or a mask of it stays in memory.
_REGION_MAX_BYTES = 4 * 1024 * 1024
_ATLAS_PLANE_MAX_BYTES = 64 * 1024 * 1024
_VOLUME_CHUNK_MAX_BYTES = 64 * 1024 * 1024


def _require_one_scene(source: _Plane) -> None:
    if source.scene_count != 1:
        raise ImageRequestError(
            "multiple scenes require an explicit scene identity for pixel preview"
        )


def _require_volume_source(source: _Plane) -> None:
    _require_one_scene(source)
    if source.max_decoded_chunk_bytes > _VOLUME_CHUNK_MAX_BYTES:
        raise SourceTooLargeError(
            f"a decoded chunk has {source.max_decoded_chunk_bytes} bytes; "
            f"a volume may use at most {_VOLUME_CHUNK_MAX_BYTES}"
        )
    size = source.x * source.y * source.z * source.dtype.itemsize
    if size > SCALAR_DECODE_WORK_MAX_BYTES:
        raise SourceTooLargeError(
            f"source work of {size} bytes; a volume may use at most {SCALAR_DECODE_WORK_MAX_BYTES}"
        )


def _check_view(source: _Plane, view: View) -> None:
    check_view(view, z=source.z, t=source.t, channels=source.c)


def _level(source: _Plane, view: View, default: int) -> int:
    return default if view.level is None else min(view.level, len(source.level_shapes) - 1)


def _regions(source: _Plane) -> list[Box]:
    """The parts in which a plane is read."""
    values = _REGION_MAX_BYTES // source.dtype.itemsize
    width = min(source.x, values)
    height = max(1, min(source.y, values // width))
    return [
        (top, min(source.y, top + height), left, min(source.x, left + width))
        for top in range(0, source.y, height)
        for left in range(0, source.x, width)
    ]


def _read_regions(source: _Plane, *, t: int, c: int, z: int) -> Iterator[tuple[Box, Any]]:
    for box in _regions(source):
        top, bottom, left, right = box
        values = source.read(t=t, c=c, z=z, level=0, box=box)
        if values.shape != (bottom - top, right - left):
            raise SourceDecodeError("the image has other pixels than it announces")
        yield box, values


def _admit_planes(source: _Plane, *, t: int, channel: int, zs: Iterable[int], label: str) -> None:
    boxes = _regions(source)
    reads = ({"t": t, "c": channel, "z": z, "level": 0, "box": box} for z in zs for box in boxes)
    admit_reads(source, reads, label=label, limit=SCALAR_DECODE_WORK_MAX_BYTES)


def _plan_volume(source: _Plane, *, channel: int, t: int, sampling: str) -> ScalarPlan:
    _require_volume_source(source)
    _check_view(source, View(t=t, channels=[channel]))
    size, dtype = XYZ(source.x, source.y, source.z), wire_dtype(source.dtype)
    if sampling == "box":
        z, y, x = source.spacing_zyx
        return plan_scalar_preview(size, spacing=(x, y, z), channel=channel, t=t, dtype=dtype)
    if scalar_semantics.mask_membership_dtype(source.dtype) is None:
        raise ImageRequestError(
            "unsupported nearest scalar sampling: exact Mask integer source required"
        )
    plan = plan_scalar_mask_native(size, channel=channel, t=t, dtype=dtype, source=source.identity)
    _admit_planes(source, t=t, channel=channel, zs=range(source.z), label="exact Mask volume")
    return plan


def _exact_plane(source: _Plane, plan: ScalarPlan, z: int) -> Any:
    plane = np.empty((plan.size.y, plan.size.x), dtype=plan.wire_dtype)
    for (top, bottom, left, right), values in _read_regions(source, t=plan.t, c=plan.channel, z=z):
        plane[top:bottom, left:right] = values
    return plane


def _mean_plane(source: _Plane, plan: ScalarPlan, zs: range) -> Any:
    """The mean of the source values behind every value of a plane, which is made from the source
    planes ``zs``."""
    totals = np.zeros((plan.size.y, plan.size.x), dtype="float64")
    counts = np.zeros(totals.shape, dtype="uint32")
    for z in zs:
        for (top, bottom, left, right), values in _read_regions(
            source, t=plan.t, c=plan.channel, z=z
        ):
            rows = np.arange(top, bottom) // plan.downsample.y
            columns = np.arange(left, right) // plan.downsample.x
            for row in np.unique(rows):
                merged = values[rows == row].astype("float64")
                np.add.at(totals[row], columns, merged.sum(axis=0))
                np.add.at(counts[row], columns, len(merged))
    mean = totals / counts
    return (np.rint(mean) if plan.wire_dtype.kind in "ui" else mean).astype(plan.wire_dtype)


def _mask_capability(source: _Plane) -> dict[str, Any] | None:
    """How the viewer can compare the stored values with a threshold, or None if the volume or the
    histogram that it needs for this would be refused."""
    dtype = scalar_semantics.mask_membership_dtype(source.dtype)
    if dtype is None or not isinstance(source, _TiffPlane) or source.is_photo or source.z == 1:
        return None
    try:
        _admit_mask_surfaces(source)
    except ValueError:
        return None
    return {
        "version": 1,
        "source_authority": "original",
        "source_format": source.format.lower(),
        "dtype": dtype,
        "threshold_domain": "raw",
        "threshold_foreground": "above",
        "slice_delivery": "thresholded_png",
        "volume_delivery": "raw_scalar",
        "volume_sampling": "nearest",
        "channel_selection": "single",
        "time_selection": "single",
    }


def _admit_mask_surfaces(source: _Plane) -> None:
    _plan_volume(source, channel=0, t=0, sampling="nearest")
    scalar_semantics.plan_profile(source, channel=0, t=0)


def _mask_channel(source: _Plane, view: View) -> int:
    if not isinstance(source, _TiffPlane):
        raise ImageRequestError("unsupported mask slice for this source decoder")
    channels = view.channels or list(range(source.c))
    if len(channels) != 1:
        raise ImageRequestError("mask slice requires exactly one selected channel")
    return channels[0]


def _mask_plane(source: _Plane, *, t: int, channel: int, z: int, above: float) -> Any:
    if scalar_semantics.mask_membership_dtype(source.dtype) is None:
        raise ImageRequestError("source dtype cannot preserve exact mask membership")
    if source.x * source.y * (source.dtype.itemsize + 1) > SCALAR_DECODE_WORK_MAX_BYTES:
        raise SourceTooLargeError("the plane and its mask are too large")
    threshold = scalar_semantics.canonical_mask_threshold(above, source.dtype)
    _admit_planes(source, t=t, channel=channel, zs=[z], label="mask plane")
    mask = np.empty((source.y, source.x), dtype="uint8")
    for (top, bottom, left, right), values in _read_regions(source, t=t, c=channel, z=z):
        mask[top:bottom, left:right] = np.where(values > threshold, 255, 0)
    return mask


def _type_range(dtype: np.dtype[Any]) -> Window:
    """The window of a photo. Any other would change its colours."""
    if dtype.kind not in "ui":
        return 0.0, 1.0
    limits = np.iinfo(dtype)
    return float(limits.min), float(limits.max)


class BioioEngine(Engine):
    """Reads through tifffile and bioio."""

    def __init__(self, *, cache_size: int = 4) -> None:
        try:
            import tifffile  # noqa: F401
        except Exception as exc:  # one that is broken is as good as none
            raise EngineUnavailable("tifffile is not installed") from exc
        # Files stay open, because parsing a large pyramid takes longer than reading a tile of it.
        # Only a few, because each holds a descriptor and up to hundreds of MB of page tables.
        self._max_sources = max(1, min(cache_size, 8))
        self._sources: dict[tuple[str, FileIdentity], _Plane] = {}
        self._windows = _BoundedDict()
        self._signal_scores = _BoundedDict()
        self._profiles = _BoundedDict()

    def _source(self, path: str) -> _Plane:
        identity = _identity(path)
        known = self._sources.get((path, identity))
        if known is not None:
            return known
        source = _open(path, identity)
        while len(self._sources) >= self._max_sources:
            with suppress(Exception):
                self._sources.pop(next(iter(self._sources))).close()
        self._sources[path, identity] = source
        return source

    def meta(self, path: str) -> dict[str, Any]:
        """The metadata under the names that libbioimage uses, for the shared viewer info."""
        source = self._source(path)
        kinds = {"f": "floating point", "i": "signed integer"}
        widths = [width for _height, width in source.level_shapes]
        meta: dict[str, Any] = {
            "format": source.format,
            "image_dimensions": "TCZYX",
            "source_dimension_order": source.source_order,
            "image_num_scenes": source.scene_count,
            "image_num_x": source.x,
            "image_num_y": source.y,
            "image_num_z": source.z,
            "image_num_c": source.c,
            "image_num_t": source.t,
            "image_pixel_depth": source.dtype.itemsize * 8,
            "image_pixel_format": kinds.get(source.dtype.kind, "unsigned integer"),
            "image_num_resolution_levels": len(widths),
            "image_res_l_scales": ",".join(
                str(round(width / max(widths[0], 1), 6)) for width in widths
            ),
        }
        axes = zip("zyx", source.spacing_zyx, source.spacing_units_zyx, strict=True)
        for axis, spacing, unit in axes:
            meta[f"pixel_resolution_{axis}"] = spacing
            meta[f"pixel_resolution_unit_{axis}"] = unit
        if source.scene_count == 1 or source.selected_scene_id is not None:
            meta["selected_scene_index"] = 0
        if source.selected_scene_id is not None:
            meta["selected_scene_id"] = source.selected_scene_id
        if source.tile_size:
            meta["tile_size_x"] = str(source.tile_size)
        for index, name in enumerate(source.channel_names[: source.c]):
            meta[f"channels/channel:{index}/name"] = name
        return meta

    def viewer_info(self, path: str) -> dict[str, Any]:
        source = self._source(path)
        one_scene = source.scene_count == 1
        semantics = None
        if one_scene and source.c == 1 and source.z > 1:
            with suppress(Exception):  # it is only a hint for the first view
                semantics = self._profile(source, channel=0, t=0, bins=256)["data_semantics"]
        return viewerinfo.build_viewer_info(
            self.meta(path),
            signal_scores=self._channel_signal_scores(source) if one_scene else None,
            reader=source.reader,
            data_semantics=semantics,
            scalar_mask_capability=_mask_capability(source),
        )

    def strict_publication_viewer_info(self, path: str) -> dict[str, Any]:
        """The viewer info of the scene that a pyramid is made from, which is the first one. For a
        file with several, :meth:`viewer_info` only tells what is in it."""
        source = self._source(path)
        info = viewerinfo.build_viewer_info(
            {**self.meta(path), "image_num_scenes": 1}, reader=source.reader
        )
        scene: dict[str, Any] = {"scene_count": source.scene_count, "selected_scene_index": 0}
        if source.selected_scene_id is not None:
            scene["selected_scene_id"] = source.selected_scene_id
        info.update(scene)
        info["metadata"].update(scene)
        return info

    def _channel_signal_scores(self, source: _Plane) -> list[float] | None:
        """How much neighbouring pixels are alike in each channel, from 0 for noise to 1."""
        if not 1 < source.c <= MAX_VIEWERINFO_SIGNAL_CHANNELS:
            return None
        key = (source.path, source.identity)
        scores: list[float] | None = self._signal_scores.get(key)
        if scores is not None:
            return scores
        level = source.level_for(SIGNAL_SCORE_EDGE)
        box = centre_box(source.level_shapes[level], SIGNAL_SCORE_EDGE)
        try:
            scores = [
                signal_score(source.read(t=0, c=channel, z=source.z // 2, level=level, box=box))
                for channel in range(source.c)
            ]
        except Exception:  # it is only a hint for the first view
            return None
        self._signal_scores[key] = scores
        return scores

    def _window(self, source: _Plane, *, t: int, channel: int, level: int) -> Window:
        """One window for all tiles and planes of a level, so that they fit together."""
        key = (source.path, source.identity, level, channel, t)
        window: Window | None = self._windows.get(key)
        if window is None:
            box = centre_box(source.level_shapes[level], _SAMPLE_EDGE)
            values = source.read(t=t, c=channel, z=source.z // 2, level=level, box=box)
            low, high = robust_window(values.astype("float32"))
            window = self._windows[key] = (high, low) if source.white_is_zero else (low, high)
        return window

    def _draw(
        self, source: _Plane, view: View, *, z: int, level: int, box: Box | None = None
    ) -> Any:
        """The channels in their colours on top of each other, a photo or a picture with a colour
        table as it is, or else the first channel in grey."""
        t, channels = view.t or 0, view.channels
        if view.colors is None:
            picture = source.read_colors(t=t, z=z, level=level, box=box)
            if picture is not None:
                return picture
        if channels is None:
            channels = [0, 1, 2] if source.is_photo else [0]
        photo = source.is_photo and view.colors is None and len(channels) >= 3
        if view.colors is None:
            channels = channels[:3] if photo else channels[:1]
        planes = np.stack(
            [source.read(t=t, c=channel, z=z, level=level, box=box) for channel in channels]
        )
        if photo:
            window = _type_range(source.dtype)
            return np.moveaxis(window_to_uint8(planes, [window] * 3), 0, -1)
        windows = [self._window(source, t=t, channel=channel, level=level) for channel in channels]
        if view.colors is None:
            return window_to_uint8(planes, windows)[0]
        return composite_channels(planes, view.colors, windows=windows)

    def tile(self, path: str, view: View, *, col: int, row: int, size: int) -> bytes:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, view)
        level = _level(source, view, 0)
        height, width = source.level_shapes[level]
        top, left = row * size, col * size
        if top >= height or left >= width:
            raise ImageRequestError(
                f"engine returned an empty region (tile {col},{row} past level {level})"
            )
        box = (top, min(top + size, height), left, min(left + size, width))
        z = shown_plane(view.z, source.z)
        return encode_png(self._draw(source, view, z=z, level=level, box=box))

    def slice_plane(
        self,
        path: str,
        view: View,
        *,
        full_resolution: bool = True,
        mask_above: float | None = None,
    ) -> bytes:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, view)
        z = shown_plane(view.z, source.z)
        if mask_above is not None:
            channel = _mask_channel(source, view)
            pixels = _mask_plane(source, t=view.t or 0, channel=channel, z=z, above=mask_above)
            resampling = Image.Resampling.NEAREST
        else:
            default = 0 if full_resolution else source.level_for(SCRUB_MAX_DIMENSION)
            pixels = self._draw(source, view, z=z, level=_level(source, view, default))
            resampling = Image.Resampling.BILINEAR
        if not full_resolution:
            pixels = shrink(pixels, SCRUB_MAX_DIMENSION, resampling)
        return encode_png(pixels)

    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, view)
        z = shown_plane(view.z, source.z)
        level = _level(source, view, source.level_for(max_size))
        pixels = self._draw(source, view, z=z, level=level)
        return encode_png(shrink(pixels, max_size))

    def atlas_plan(self, path: str, view: View) -> AtlasPlan:
        source = self._source(path)
        _require_volume_source(source)
        _check_view(source, view)
        layout = atlas_layout(source.x, source.y, source.z)
        cell_edge = max(layout["slice_width"], layout["slice_height"])
        plan = plan_atlas(layout, view, _level(source, view, source.level_for(cell_edge)))
        plane_bytes = (
            math.prod(source.level_shapes[plan.level]) * source.dtype.itemsize * len(plan.channels)
        )
        if plane_bytes > _ATLAS_PLANE_MAX_BYTES:
            raise SourceTooLargeError(
                f"the atlas reads {plane_bytes} bytes for one picture; "
                f"the limit is {_ATLAS_PLANE_MAX_BYTES}"
            )
        return plan

    def atlas_windows(self, path: str, plan: AtlasPlan) -> list[Window]:
        source = self._source(path)
        return [
            self._window(source, t=plan.t, channel=channel, level=plan.level)
            for channel in plan.channels
        ]

    def atlas_cells(
        self, path: str, plan: AtlasPlan, windows: Sequence[Window], zs: Sequence[int]
    ) -> list[Any]:
        source = self._source(path)
        cells = []
        for z in zs:
            if plan.colors is None:
                picture = source.read_colors(t=plan.t, z=z, level=plan.level)
                if picture is not None:
                    cells.append(fit_cell(picture, plan.cell_width, plan.cell_height))
                    continue
            planes = [
                source.read(t=plan.t, c=channel, z=z, level=plan.level) for channel in plan.channels
            ]
            cells.append(atlas_cell(np.stack(planes), plan, windows))
        return cells

    def scalar_plan(self, path: str, *, channel: int, t: int, sampling: str) -> ScalarPlan:
        return _plan_volume(self._source(path), channel=channel, t=t, sampling=sampling)

    def scalar_planes(self, path: str, plan: ScalarPlan, zs: Sequence[int]) -> list[Any]:
        source = self._source(path)
        if plan != _plan_volume(source, channel=plan.channel, t=plan.t, sampling=plan.sampling):
            raise SourceDecodeError("the source file changed after its volume was planned")
        step = plan.downsample.z
        parts = [range(z * step, min((z + 1) * step, source.z)) for z in zs]
        _admit_planes(
            source,
            t=plan.t,
            channel=plan.channel,
            zs=itertools.chain(*parts),
            label=f"{plan.sampling} scalar volume",
        )
        if plan.sampling == "nearest":  # every stored value: one source plane for each plane
            planes = [_exact_plane(source, plan, part[0]) for part in parts]
        else:
            planes = [_mean_plane(source, plan, part) for part in parts]
        if plan.source is not None and _identity(path) != plan.source:
            raise SourceDecodeError("the source file changed while it was read")
        return planes

    def display_histogram(
        self, path: str, *, channels: list[int], t: int, bins: int
    ) -> dict[str, Any]:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, View(t=t, channels=channels))
        level = source.level_for(_SAMPLE_EDGE)
        box = centre_box(source.level_shapes[level], _SAMPLE_EDGE)
        reads: list[dict[str, Any]] = [
            {"t": t, "c": channel, "z": source.z // 2, "level": level, "box": box}
            for channel in channels
        ]
        admit_reads(
            source,
            reads,
            label="display histogram",
            limit=scalar_semantics.MAX_PROFILE_DECODE_WORK_BYTES,
        )
        samples = [(read["c"], source.read(**read)) for read in reads]
        return scalar_semantics.display_histogram(
            samples, dtype=source.dtype, bins=bins, t=t, algorithm="bounded-center-plane-v1"
        )

    def volume_histogram(self, path: str, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, View(t=t, channels=[channel]))
        return self._profile(source, channel=channel, t=t, bins=bins)

    def _profile(self, source: _Plane, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        key = (source.path, source.identity, channel, t, bins)
        profile: dict[str, Any] | None = self._profiles.get(key)
        if profile is None:
            profile = self._profiles[key] = scalar_semantics.profile_scalar_volume(
                source, channel=channel, t=t, bins=bins
            )
        return profile
