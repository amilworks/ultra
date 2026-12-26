"""What the image service asks of a decoder: the operations, and the requests and answers that
cross the worker pool with them. Planes, times, levels and channels count from zero.
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging.errors import ImageRequestError
from ultra_deepagents.imaging.pixels import RGB, Window

__all__ = [
    "SCRUB_MAX_DIMENSION",
    "XYZ",
    "AtlasPlan",
    "Engine",
    "EngineUnavailable",
    "ScalarPlan",
    "ScalarVolume",
    "View",
    "check_index",
    "check_view",
    "shown_plane",
    "wire_dtype",
]

# Long edge in pixels of a picture that is shown only while somebody moves through a stack: still
# sharp in a usual window, and far less to decode and send than a whole plane.
SCRUB_MAX_DIMENSION = 1024

# The number types that the browser reads; everything else is sent as float32.
_WIRE_DTYPES = {"uint8": "u1", "uint16": "<u2", "int16": "<i2", "float32": "<f4"}


class EngineUnavailable(RuntimeError):  # noqa: N818 - stable public exception name
    """The libraries of this decoder are not installed."""


class XYZ(NamedTuple):
    x: int
    y: int
    z: int

    def __str__(self) -> str:
        return f"{self.x} x {self.y} x {self.z}"


@dataclass(frozen=True)
class View:
    """What to show of an image. None leaves the choice to the engine."""

    z: int | None = None
    t: int | None = None
    level: int | None = None
    channels: list[int] | None = None
    colors: list[RGB] | None = None  # one for each channel, to overlay them


@dataclass(frozen=True)
class AtlasPlan:
    """A stack as a grid of small pictures, plane after plane from left to right."""

    t: int
    level: int
    channels: list[int]
    colors: list[RGB] | None  # None for a single channel as the file shows it
    depth: int
    columns: int
    rows: int
    cell_width: int
    cell_height: int


@dataclass(frozen=True)
class ScalarPlan:
    """The numbers of one channel at one time, with one value for every ``downsample`` source
    values along each axis."""

    channel: int
    t: int
    source_size: XYZ
    downsample: XYZ
    dtype: str
    sampling: str  # "nearest" gives stored values, "box" may give the means of several
    preview_policy: str
    source: FileIdentity | None = None  # the file must still be this one when it is read

    @property
    def size(self) -> XYZ:
        steps = zip(self.source_size, self.downsample, strict=True)
        return XYZ(*((count + step - 1) // step for count, step in steps))

    @property
    def wire_dtype(self) -> np.dtype[Any]:
        return np.dtype(_WIRE_DTYPES[self.dtype])

    @property
    def byte_count(self) -> int:
        return math.prod(self.size) * self.wire_dtype.itemsize


@dataclass(frozen=True)
class ScalarVolume:
    """The numbers of a plan as the browser gets them: little-endian, x fastest."""

    plan: ScalarPlan
    data: bytes
    raw_min: float
    raw_max: float

    def __post_init__(self) -> None:
        if len(self.data) != self.plan.byte_count:
            raise ValueError(
                f"the volume has {len(self.data)} bytes, its plan {self.plan.byte_count}"
            )

    def headers(self) -> dict[str, str]:
        plan = self.plan
        values = {
            "width": plan.size.x,
            "height": plan.size.y,
            "depth": plan.size.z,
            "dtype": plan.dtype,
            "bytes-per-voxel": plan.wire_dtype.itemsize,
            "raw-min": self.raw_min,
            "raw-max": self.raw_max,
            "scl-slope": 1.0,
            "scl-inter": 0.0,
            "channel": plan.channel,
            "time": plan.t,
            "source-width": plan.source_size.x,
            "source-height": plan.source_size.y,
            "source-depth": plan.source_size.z,
            "downsample-x": plan.downsample.x,
            "downsample-y": plan.downsample.y,
            "downsample-z": plan.downsample.z,
            "preview-policy": plan.preview_policy,
            "sampling": plan.sampling,
        }
        return {f"x-volume-{name}": str(value) for name, value in values.items()}


class Engine(ABC):
    """Reads the pixels of image files."""

    @abstractmethod
    def viewer_info(self, path: str) -> dict[str, Any]:
        """What the viewer has to know before it asks for pixels."""

    @abstractmethod
    def tile(self, path: str, view: View, *, col: int, row: int, size: int) -> bytes:
        """One square of a pyramid level as PNG."""

    @abstractmethod
    def slice_plane(
        self,
        path: str,
        view: View,
        *,
        full_resolution: bool = True,
        mask_above: float | None = None,
    ) -> bytes:
        """One plane as PNG. Without ``full_resolution`` it may be smaller, for a picture that is
        shown only while somebody moves through the stack. ``mask_above`` draws the stored values
        above it white and all others black."""

    @abstractmethod
    def thumbnail(self, path: str, view: View, *, max_size: int) -> bytes:
        """One plane as PNG, with ``max_size`` pixels along its long edge at most."""

    @abstractmethod
    def display_histogram(
        self, path: str, *, channels: list[int], t: int, bins: int
    ) -> dict[str, Any]:
        """Counts over one representative plane, with the same edges for every channel."""

    @abstractmethod
    def volume_histogram(self, path: str, *, channel: int, t: int, bins: int) -> dict[str, Any]:
        """Counts over the stored values of a stack, and the threshold that they suggest."""

    @abstractmethod
    def atlas_plan(self, path: str, view: View) -> AtlasPlan: ...

    @abstractmethod
    def atlas_windows(self, path: str, plan: AtlasPlan) -> list[Window]:
        """One window per channel for the whole stack, so that the brightness does not jump from
        plane to plane."""

    @abstractmethod
    def atlas_cells(
        self, path: str, plan: AtlasPlan, windows: Sequence[Window], zs: Sequence[int]
    ) -> list[Any]:
        """The pictures of these planes, (cell height, cell width, 3) in 8 bits."""

    @abstractmethod
    def scalar_plan(self, path: str, *, channel: int, t: int, sampling: str) -> ScalarPlan: ...

    @abstractmethod
    def scalar_planes(self, path: str, plan: ScalarPlan, zs: Sequence[int]) -> list[Any]:
        """These planes of the plan, (height, width) in its number type."""


def check_index(index: int, field: str, count: int) -> None:
    if not 0 <= index < count:
        raise ImageRequestError(
            f"{field} index {index} is out of range for {field.upper()}={count}"
        )


def check_view(view: View, *, z: int, t: int, channels: int) -> None:
    """Refuse a plane, a time or a channel that an image with so many of them does not have."""
    if view.z is not None:
        check_index(view.z, "z", z)
    if view.t is not None:
        check_index(view.t, "time", t)
    for channel in view.channels or ():
        check_index(channel, "channel", channels)


def shown_plane(z: int | None, depth: int) -> int:
    """The plane to show. Without a choice it is the one in the middle, where the viewer opens."""
    return depth // 2 if z is None else z


def wire_dtype(dtype: Any) -> str:
    """The number type in which stored values of ``dtype`` are sent."""
    name = np.dtype(dtype).name
    return name if name in _WIRE_DTYPES else "float32"


def _engine_cache_entries() -> int:
    """Max entries for the per-worker metadata caches (env-overridable)."""
    try:
        value = int(os.environ.get("ULTRA_IMAGE_ENGINE_CACHE_ENTRIES", "256") or "256")
    except ValueError:
        return 256
    return value if value > 0 else 256


class _BoundedDict(dict):
    """A dict that evicts its oldest entry once it exceeds ``max_size`` (insertion
    order). Keeps a worker's metadata caches from growing without bound across many
    distinct files; the per-file working set is tiny, so eviction never thrashes."""

    def __init__(self, max_size: int) -> None:
        super().__init__()
        self._max = max(1, max_size)

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self:
            super().__delitem__(key)
        super().__setitem__(key, value)
        while len(self) > self._max:
            super().__delitem__(next(iter(self)))
