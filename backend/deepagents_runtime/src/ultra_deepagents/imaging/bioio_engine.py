"""Reads TIFF files with tifffile, and the files of microscopes (CZI, ND2, LIF, DeltaVision) with
bioio.

An image is a (T, C, Z, Y, X) array here, in whatever order the file stores it. A read unpacks
only the chunks that it touches, and the engine adds up how much a whole volume will take before
it reads the first one.
"""

from __future__ import annotations

import bisect
import itertools
import math
import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging import scalar_semantics, viewerinfo
from ultra_deepagents.imaging.atlas import (
    SCALAR_DECODE_WORK_MAX_BYTES,
    atlas_cell,
    fit_cell,
    plan_atlas,
    plan_scalar_mask_native,
    plan_scalar_preview,
)
from ultra_deepagents.imaging.constants import MAX_VIEWERINFO_SIGNAL_CHANNELS
from ultra_deepagents.imaging.engine_api import (
    SCRUB_MAX_DIMENSION,
    XYZ,
    AtlasPlan,
    Engine,
    EngineUnavailable,
    ScalarPlan,
    View,
    _BoundedDict,
    _engine_cache_entries,
    check_index,
    check_view,
    shown_plane,
    wire_dtype,
)
from ultra_deepagents.imaging.errors import (
    ImageRequestError,
    SourceDecodeError,
    SourceTooLargeError,
    decoding,
)
from ultra_deepagents.imaging.fusion import composite_channels
from ultra_deepagents.imaging.pixels import (
    SIGNAL_SCORE_EDGE,
    Box,
    Window,
    centre_box,
    encode_png,
    robust_window,
    signal_score,
    window_to_uint8,
)
from ultra_deepagents.imaging.scalar_semantics import admit_reads

__all__ = ["BioioEngine", "is_tiff"]

# The slide formats among them are TIFF files as well, and tifffile knows their pyramids.
_TIFF_EXTENSIONS = (
    ".tif",
    ".tiff",
    ".btf",
    ".ome.tif",
    ".ome.tiff",
    ".svs",
    ".ndpi",
    ".qptiff",
    ".scn",
)
_BIOIO_EXTENSIONS = (".czi", ".nd2", ".lif", ".dv", ".r3d")

# The display windows and the display histogram look only at the middle of a plane. This is its
# long edge.
_SAMPLE_EDGE = 1024
# A plane is read in parts of this size where only a sum or a mask of it stays in memory.
_REGION_MAX_BYTES = 4 * 1024 * 1024
_ATLAS_PLANE_MAX_BYTES = 64 * 1024 * 1024
_VOLUME_CHUNK_MAX_BYTES = 64 * 1024 * 1024

# The axes that make up the depth of a stack. tifffile calls them I or Q if the file names none.
_PAGE_AXES = "ZIQ"


def _lower_ext(path: str) -> str:
    name = os.path.basename(str(path)).strip().lower()
    # Longest match first so ".ome.tiff" wins over ".tiff".
    for ext in sorted((*_TIFF_EXTENSIONS, *_BIOIO_EXTENSIONS), key=len, reverse=True):
        if name.endswith(ext):
            return ext
        # Tolerate a numeric series/page suffix ("scan.czi_3"), as the convert lane does.
        marker = ext + "_"
        index = name.rfind(marker)
        if index >= 0 and name[index + len(marker) :].isdigit():
            return ext
    _, dot_ext = os.path.splitext(name)
    return dot_ext


def is_tiff(path: str) -> bool:
    return _lower_ext(path) in _TIFF_EXTENSIONS


def _length(value: Any) -> int:
    """A length along an axis. Dask gives NaN where it does not know one."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise SourceDecodeError("decoded chunk geometry is invalid")
    return int(value)


def _max_chunk_bytes(chunks: Sequence[Any], dtype: Any) -> int:
    """The largest chunk, unpacked. TIFF and Zarr give one length for all chunks along an axis,
    Dask gives the length of each."""
    longest = [
        max(map(_length, lengths)) if isinstance(lengths, tuple) else _length(lengths)
        for lengths in chunks
    ]
    return math.prod(longest) * _length(np.dtype(dtype).itemsize)


def _page_chunk_bytes(page: Any) -> int:
    if page is None:
        raise SourceDecodeError("a plane of the image is missing")
    return _max_chunk_bytes(page.chunks, page.dtype)


@dataclass(frozen=True)
class _ChunkGeometry:
    """How an array is divided into chunks: for every axis, where each of them ends."""

    ends: tuple[Sequence[int], ...]
    itemsize: int

    @classmethod
    def of(cls, shape: Sequence[Any], chunks: Sequence[Any], dtype: Any) -> _ChunkGeometry:
        if len(shape) != len(chunks):
            raise SourceDecodeError("decoded chunk geometry is invalid")
        ends: list[Sequence[int]] = []
        for size, lengths in zip(map(_length, shape), chunks, strict=True):
            if isinstance(lengths, tuple):
                ends.append(tuple(itertools.accumulate(map(_length, lengths))))
                if not ends[-1] or ends[-1][-1] != size:
                    raise SourceDecodeError("decoded chunk geometry is invalid")
            else:  # a range, because an axis can have a billion chunks
                length = _length(lengths)
                ends.append(range(length, size + length, length))
        return cls(tuple(ends), _length(np.dtype(dtype).itemsize))

    def estimate(self, selection: Sequence[int | slice]) -> int:
        """The bytes of all chunks that a selection touches. Each is unpacked as a whole, even for
        one pixel of it."""
        work = self.itemsize
        for ends, part in zip(self.ends, selection, strict=True):
            start, stop = (part.start, part.stop) if isinstance(part, slice) else (part, part + 1)
            first, last = bisect.bisect_right(ends, start), bisect.bisect_left(ends, stop)
            work *= ends[last] - (ends[first - 1] if first else 0)
        return work


class _Plane:
    """An open file, of which a plane or a box in it can be read."""

    # The axes of the stored array.
    _axes = "TCZYX"
    _samples_as_channels = False
    reader: str
    # Whether small values are bright.
    white_is_zero = False

    def __init__(
        self,
        path: str,
        identity: FileIdentity,
        *,
        shape: tuple[int, int, int, int, int],
        dtype: Any,
        level_shapes: list[tuple[int, int]],
        channel_names: list[str],
        spacing_zyx: tuple[float, ...],
        spacing_units_zyx: tuple[str, ...],
        file_format: str,
        scene_count: int,
        source_order: str,
        max_decoded_chunk_bytes: int,
        tile_size: int | None = None,
        is_photo: bool = False,
        selected_scene_id: str | None = None,
        page_counts: Sequence[int] = (),
    ) -> None:
        self.path = path
        self.identity = identity
        self.t, self.c, self.z, self.y, self.x = shape
        self.dtype = np.dtype(dtype)
        self.level_shapes = level_shapes
        self.channel_names = channel_names
        self.spacing_zyx = spacing_zyx
        self.spacing_units_zyx = spacing_units_zyx
        self.format = file_format
        self.scene_count = scene_count
        self.selected_scene_id = selected_scene_id
        self.source_order = source_order
        self.max_decoded_chunk_bytes = max_decoded_chunk_bytes
        self.tile_size = tile_size
        self.is_photo = is_photo
        self._page_counts = page_counts or (self.z,)
        self._geometries: dict[int, _ChunkGeometry] = {}

    def level_for(self, edge: int) -> int:
        """The smallest pyramid level with ``edge`` pixels or more along its long edge."""
        large_enough = [i for i, size in enumerate(self.level_shapes) if max(size) >= edge]
        return large_enough[-1] if large_enough else 0

    def read(self, *, t: int, c: int, z: int, level: int, box: Box | None = None) -> Any:
        """The stored values as (H, W)."""
        selection = self._selection(t=t, c=c, z=z, level=level, box=box)
        with decoding(self.path):
            return np.asarray(self._level_array(level)[selection])

    def read_colors(self, *, t: int, z: int, level: int, box: Box | None = None) -> Any:
        """The plane as (H, W, 3) in 8 bits if its stored values are numbers of colours in a
        table. None if they are brightness, as in most files."""
        return None

    def estimate_read_work(
        self, *, t: int, c: int, z: int, level: int, box: Box | None = None
    ) -> int:
        """How many bytes the decoder has to unpack for this read."""
        selection = self._selection(t=t, c=c, z=z, level=level, box=box)
        geometry = self._geometries.get(level)
        if geometry is None:
            with decoding(self.path):
                array = self._level_array(level)
            geometry = _ChunkGeometry.of(array.shape, array.chunks, array.dtype)
            self._geometries[level] = geometry
        return geometry.estimate(selection)

    def _selection(
        self, *, t: int, c: int, z: int, level: int, box: Box | None
    ) -> tuple[int | slice, ...]:
        """The place of a read in the stored array. It takes one index of every axis but Y and X,
        so that the answer is a plane in any order of the axes."""
        check_index(t, "time", self.t)
        check_index(c, "channel", self.c)
        check_index(z, "z", self.z)
        check_index(level, "level", len(self.level_shapes))
        height, width = self.level_shapes[level]
        top, bottom, left, right = box or (0, height, 0, width)
        if not (0 <= top < bottom <= height and 0 <= left < right <= width):
            raise ValueError(f"box {box} lies outside of level {level}")
        places: dict[str, int | slice] = {
            "T": t,
            "C": c,
            "S": c if self._samples_as_channels else 0,
            "Y": slice(top, bottom),
            "X": slice(left, right),
        }
        pages = map(int, np.unravel_index(z, self._page_counts))
        return tuple(
            next(pages) if axis in _PAGE_AXES else places.get(axis, 0) for axis in self._axes
        )

    def _level_array(self, level: int) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _TiffPlane(_Plane):
    """tifffile shows every pyramid level as a Zarr array, whose chunks are the tiles or strips."""

    reader = "tifffile"

    def __init__(self, path: str, identity: FileIdentity) -> None:
        import tifffile

        self._tiff = tifffile.TiffFile(path)
        # Which of several scenes is meant cannot be guessed: the first one describes the file,
        # and the engine shows pixels of none.
        series = self._series = self._tiff.series[0]
        scene_count = len(self._tiff.series)
        self._axes = series.axes
        counts = dict(zip(series.axes, series.shape, strict=True))
        # A plain stack can have several page axes: an array of 3 x 4 pictures is 12 planes.
        page_counts = [
            count
            for axis, count in zip(series.axes, series.shape, strict=True)
            if axis in _PAGE_AXES
        ]
        # Colour samples without a channel axis are a photo. Its alpha is not shown.
        samples = counts.get("S", 0)
        self._samples_as_channels = samples >= 3 and "C" not in counts
        channel_count = min(samples, 3) if self._samples_as_channels else counts.get("C", 1)
        levels = [dict(zip(level.axes, level.shape, strict=True)) for level in series.levels]
        pages = [page for level in series.levels for page in level.pages]
        channel_names: list[str] = []
        spacing, units = (1.0, 1.0, 1.0), ("voxel", "voxel", "voxel")
        source_order = series.axes
        if scene_count == 1:
            channel_names = _tiff_channel_names(
                self._tiff, channel_count, self._samples_as_channels
            )
            spacing, units = _tiff_spacing_with_units(self._tiff, series)
            source_order = _tiff_source_dimension_order(self._tiff, series.axes)
        super().__init__(
            path,
            identity,
            shape=(
                counts.get("T", 1),
                channel_count,
                math.prod(page_counts),
                counts.get("Y", 0),
                counts.get("X", 0),
            ),
            dtype=series.dtype,
            level_shapes=[(level.get("Y", 0), level.get("X", 0)) for level in levels],
            channel_names=channel_names,
            spacing_zyx=spacing,
            spacing_units_zyx=units,
            file_format="OME-TIFF" if self._tiff.is_ome else "TIFF",
            scene_count=scene_count,
            source_order=source_order,
            max_decoded_chunk_bytes=max(map(_page_chunk_bytes, pages)),
            tile_size=series.keyframe.tilewidth or None,
            is_photo=self._samples_as_channels,
            page_counts=page_counts,
        )
        photometric = series.keyframe.photometric
        self.white_is_zero = photometric == tifffile.PHOTOMETRIC.MINISWHITE
        # The table in a file with several channels can only be that of one of them.
        self._has_color_table = (
            photometric == tifffile.PHOTOMETRIC.PALETTE and self.c == 1 and self.dtype.kind in "bui"
        )
        self._arrays: dict[int, Any] = {}

    def read_colors(self, *, t: int, z: int, level: int, box: Box | None = None) -> Any:
        if not self._has_color_table:
            return None
        # Only the pages of a plain stack can have a table each.
        generic = self._series.kind == "generic"
        page: Any = self._series.pages[z] if generic else self._series.keyframe
        table = page.colormap
        if table is None or table.ndim != 2 or not table.size:  # missing or damaged
            return None
        if table.max() > 255:  # the format wants 16 bits, but some programs write 8
            table = table >> 8
        numbers = self.read(t=t, c=0, z=z, level=level, box=box)
        return np.take(table.astype("uint8").T, numbers, axis=0, mode="clip")

    def _level_array(self, level: int) -> Any:
        array = self._arrays.get(level)
        if array is None:
            import zarr

            array = self._arrays[level] = zarr.open(self._series.aszarr(level=level), mode="r")
        return array

    def close(self) -> None:
        self._arrays.clear()
        self._tiff.close()


class _BioioPlane(_Plane):
    """bioio shows the file as a Dask array, without a pyramid."""

    reader = "bioio"

    def __init__(self, path: str, identity: FileIdentity) -> None:
        from bioio import BioImage

        image = BioImage(path)
        # What a plugin cannot tell is left out below; the pixels do not depend on it.
        scenes: list[Any] = []
        with suppress(Exception):
            scenes = list(image.scenes)
        # A plugin can start at the scene that somebody had open last. The pyramid of a file is
        # made from its first one, so this has to describe that one, too.
        if scenes:
            image.set_scene(0)
        try:
            scene_id = str(image.current_scene)
        except Exception:  # noqa: BLE001
            scene_id = str(scenes[0]) if scenes else ""
        source_order = ""
        with suppress(Exception):
            source_order = str(image.dims.order or "")
        channel_names: list[str] = []
        with suppress(Exception):
            channel_names = [str(name) for name in image.channel_names or []]
        spacing: tuple[float, ...] = (1.0, 1.0, 1.0)
        units: tuple[str, ...] = ("voxel", "voxel", "voxel")
        with suppress(Exception):
            sizes = [getattr(image.physical_pixel_sizes, axis, None) for axis in "ZYX"]
            spacing = tuple(1.0 if size is None else float(size) for size in sizes)
            units = tuple("voxel" if size is None else "um" for size in sizes)
        array = image.get_image_dask_data("TCZYX")
        # A plugin may read through the open image, so the array does not outlive it.
        self._image: Any = image
        self._array: Any = array
        super().__init__(
            path,
            identity,
            shape=array.shape,
            dtype=array.dtype,
            level_shapes=[array.shape[3:]],
            channel_names=channel_names,
            spacing_zyx=spacing,
            spacing_units_zyx=units,
            file_format=_lower_ext(path).lstrip(".").upper(),
            scene_count=max(1, len(scenes)),
            selected_scene_id=scene_id,
            source_order=source_order,
            max_decoded_chunk_bytes=_max_chunk_bytes(array.chunks, array.dtype),
        )

    def _level_array(self, level: int) -> Any:
        return self._array

    def close(self) -> None:
        self._array = self._image = None


def _tiff_channel_names(tf: Any, channel_count: int, samples_as_channels: bool) -> list[str]:
    if samples_as_channels:
        # Naming them red/green/blue is load-bearing: viewerinfo keys its photo
        # (full-colour) render path on exactly these names.
        return ["red", "green", "blue"][:channel_count]
    try:
        meta = getattr(tf, "ome_metadata", None)
        if meta:
            import re

            return re.findall(r'<Channel[^>]*\bName="([^"]+)"', str(meta))[:channel_count]
    except Exception:  # noqa: BLE001 - channel names are best-effort
        pass
    return []


def _tiff_source_dimension_order(tf: Any, fallback: str) -> str:
    try:
        meta = getattr(tf, "ome_metadata", None)
        if meta:
            import re

            match = re.search(r'\bDimensionOrder="([A-Z]+)"', str(meta))
            if match:
                return match.group(1)
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return str(fallback or "")


# OME UnitsLength physical values -> microns. Pixel and reference-frame values
# are deliberately absent: they are valid metadata units, but not physical length.
_UNIT_TO_MICRON = {
    "Ym": 1e30,
    "Zm": 1e27,
    "Em": 1e24,
    "Pm": 1e21,
    "Tm": 1e18,
    "Gm": 1e15,
    "Mm": 1e12,
    "km": 1e9,
    "hm": 1e8,
    "dam": 1e7,
    "m": 1e6,
    "dm": 1e5,
    "cm": 1e4,
    "mm": 1e3,
    "µm": 1.0,
    "um": 1.0,
    "nm": 1e-3,
    "pm": 1e-6,
    "fm": 1e-9,
    "am": 1e-12,
    "zm": 1e-15,
    "ym": 1e-18,
    "Å": 1e-4,
    "thou": 25.4,
    "li": 25_400.0 / 12.0,
    "in": 25_400.0,
    "ft": 304_800.0,
    "yd": 914_400.0,
    "mi": 1_609_344_000.0,
    "ua": 1.495978707e17,
    "ly": 9.4607304725808e21,
    "pc": 3.085677581491367e22,
    "pt": 25_400.0 / 72.0,
    "micron": 1.0,
    "microns": 1.0,
    "angstrom": 1e-4,
}

# TIFF ResolutionUnit tag values (2 = inch, 3 = centimetre).
_RESOLUTION_UNIT_TO_MICRON = {2: 25_400.0, 3: 10_000.0}


def _tiff_spacing_with_units(
    tf: Any, series: Any
) -> tuple[tuple[float, float, float], tuple[str, str, str]]:
    """Return (z, y, x) spacing and honest per-axis units."""
    try:
        meta = getattr(tf, "ome_metadata", None)
        if meta:
            import re

            text = str(meta)

            def _axis(key: str) -> tuple[float, str, bool]:
                match = re.search(rf'\bPhysicalSize{key}="([0-9.eE+-]+)"', text)
                if not match:
                    return 1.0, "voxel", False
                value = float(match.group(1))
                unit_match = re.search(rf'\bPhysicalSize{key}Unit="([^"]+)"', text)
                unit = unit_match.group(1).strip() if unit_match else "µm"
                factor = _UNIT_TO_MICRON.get(unit)
                if factor is None:
                    factor = _UNIT_TO_MICRON.get(unit.lower())
                scaled = value * factor if factor is not None else value
                if not math.isfinite(scaled) or scaled <= 0:
                    return 1.0, "voxel", False
                if factor is not None:
                    return scaled, "um", True
                preserved = unit or "unknown"
                return scaled, preserved, True

            parsed = (_axis("Z"), _axis("Y"), _axis("X"))
            if any(present for _value, _unit, present in parsed):
                return (
                    tuple(value for value, _unit, _present in parsed),
                    tuple(unit for _value, unit, _present in parsed),
                )
    except Exception:  # noqa: BLE001
        pass
    try:
        page = series.pages[0]
        tags = getattr(page, "tags", {})

        unit_tag = tags.get("ResolutionUnit")
        unit_value = int(getattr(unit_tag, "value", 0) or 0)
        per_unit = _RESOLUTION_UNIT_TO_MICRON.get(unit_value)
        if per_unit is None:
            return (1.0, 1.0, 1.0), ("voxel", "voxel", "voxel")

        def _resolution(tag_name: str) -> float:
            tag = tags.get(tag_name)
            value = getattr(tag, "value", None)
            if not value or len(value) != 2:
                return 1.0
            numerator, denominator = float(value[0]), float(value[1])
            if (
                not math.isfinite(numerator)
                or not math.isfinite(denominator)
                or numerator <= 0
                or denominator <= 0
            ):
                return 1.0
            spacing = (denominator / numerator) * per_unit
            return spacing if math.isfinite(spacing) and spacing > 0 else 1.0

        return (
            (1.0, _resolution("YResolution"), _resolution("XResolution")),
            ("voxel", "um", "um"),
        )
    except Exception:  # noqa: BLE001
        pass
    return (1.0, 1.0, 1.0), ("voxel", "voxel", "voxel")


def _identity(path: str) -> FileIdentity:
    return FileIdentity.of(os.stat(path))


def _open(path: str, identity: FileIdentity) -> _Plane:
    """Open the file that has this identity."""
    extension = _lower_ext(path)
    with decoding(path):
        if extension in _TIFF_EXTENSIONS:
            source: _Plane = _TiffPlane(path, identity)
        elif extension in _BIOIO_EXTENSIONS:
            source = _BioioPlane(path, identity)
        else:
            raise SourceDecodeError(f"unsupported format: {extension or 'unknown'}")
    if _identity(path) != identity:
        source.close()
        raise SourceDecodeError("the source file changed while it was opened")
    if source.x <= 0 or source.y <= 0:
        source.close()
        raise SourceDecodeError(f"the image has no pixels ({source.x} x {source.y})")
    return source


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


def _shrink(pixels: Any, max_dim: int, resampling: Image.Resampling) -> Any:
    height, width = pixels.shape[:2]
    scale = max_dim / max(height, width)
    if scale >= 1:
        return pixels
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(pixels).resize(size, resampling))


class BioioEngine(Engine):
    """Reads through tifffile and bioio."""

    def __init__(self, *, cache_size: int = 4) -> None:
        try:
            import tifffile  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - one that is broken is as good as none
            raise EngineUnavailable("tifffile is not installed") from exc
        # Files stay open, because parsing a large pyramid takes longer than reading a tile of it.
        # Only a few, because each holds a descriptor and up to hundreds of MB of page tables.
        self._max_sources = max(1, min(cache_size, 8))
        self._sources: dict[tuple[str, FileIdentity], _Plane] = {}
        self._windows = _BoundedDict(_engine_cache_entries())
        self._signal_scores = _BoundedDict(_engine_cache_entries())
        self._profiles = _BoundedDict(_engine_cache_entries())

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
            "volume_preview_supported": source.scene_count == 1,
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
            {**self.meta(path), "image_num_scenes": 1, "volume_preview_supported": True},
            reader=source.reader,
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
        except Exception:  # noqa: BLE001 - it is only a hint for the first view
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
            pixels = _shrink(pixels, SCRUB_MAX_DIMENSION, resampling)
        return encode_png(pixels)

    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        source = self._source(path)
        _require_one_scene(source)
        _check_view(source, view)
        z = shown_plane(view.z, source.z)
        level = _level(source, view, source.level_for(max_size))
        pixels = self._draw(source, view, z=z, level=level)
        return encode_png(_shrink(pixels, max_size, Image.Resampling.BILINEAR))

    def atlas_plan(self, path: str, view: View) -> AtlasPlan:
        source = self._source(path)
        _require_volume_source(source)
        _check_view(source, view)
        layout = viewerinfo.atlas_layout(source.x, source.y, source.z)
        level = _level(source, view, source.level_for(max(layout["cell_w"], layout["cell_h"])))
        plan = plan_atlas(layout, view, depth=source.z, level=level)
        plane_bytes = (
            math.prod(source.level_shapes[level]) * source.dtype.itemsize * len(plan.channels)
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
                    cells.append(fit_cell(picture, plan))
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
