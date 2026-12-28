"""The files that tifffile and bioio open: their size, spacing and channels, and a read of any plane of them."""

from __future__ import annotations

import bisect
import itertools
import math
import os
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging.engine_api import check_index
from ultra_deepagents.imaging.errors import SourceDecodeError, decoding
from ultra_deepagents.imaging.pixels import Box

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
        except Exception:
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
    except Exception:  # channel names are best-effort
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
    except Exception:  # provenance is best effort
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

            (z, z_unit, has_z), (y, y_unit, has_y), (x, x_unit, has_x) = map(_axis, "ZYX")
            if has_z or has_y or has_x:
                return (z, y, x), (z_unit, y_unit, x_unit)
    except Exception:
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
    except Exception:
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
