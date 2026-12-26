"""Read values: only those stored in the file itself, and only a bounded number of them."""

from __future__ import annotations

import math
from typing import Any

from ultra_deepagents.imaging.errors import SourceDecodeError, SourceTooLargeError
from ultra_deepagents.imaging.hdf5.limits import READ_MAX_BYTES, READ_MAX_CHUNKS
from ultra_deepagents.imaging.hdf5.links import _hard_object_at_path, _is_dataset


def _shape(dset: Any) -> tuple[int, ...]:
    """The shape of a dataset; one that was stored without any value has none, like a scalar."""
    return tuple(dset.shape or ())


def _has_own_values(dset: Any) -> bool:
    """Whether the values of a dataset are in its file.

    HDF5 can also keep them in external raw files, or map a virtual dataset onto datasets of
    any file. Of those, only a map onto plain datasets of the same file counts.
    """
    if dset.external:
        return False
    if not dset.is_virtual:
        return True
    sources = {(source.file_name, source.dset_name) for source in dset.virtual_sources()}
    if any(file_name != "." for file_name, _name in sources):
        return False
    datasets = [_hard_object_at_path(dset.file, name) for _file_name, name in sources]
    return all(_is_dataset(own) and not (own.external or own.is_virtual) for own in datasets)


def _fits(dset: Any, selection: tuple[int | slice, ...]) -> bool:
    """Whether one read of a selection stays within the limits above.

    Shape, item size and chunks are what the file declares, whatever its own size is. HDF5
    decodes a compressed chunk as a whole, however little of it is needed.
    """
    axes = [
        range(size)[part] if isinstance(part, slice) else range(part, part + 1)
        for size, part in zip(_shape(dset), selection, strict=True)
    ]
    values = math.prod(len(axis) for axis in axes)
    chunks = 1
    if dset.chunks and values:
        for axis, size in zip(axes, dset.chunks, strict=True):
            chunks *= min(len(axis), axis[-1] // size - axis[0] // size + 1)
        if dset.id.get_create_plist().get_nfilters():
            values = max(values, math.prod(dset.chunks))
    return chunks <= READ_MAX_CHUNKS and values * dset.dtype.itemsize <= READ_MAX_BYTES


def _read(dset: Any, selection: tuple[int | slice, ...] = ()) -> Any:
    """Read part of a dataset; axes that the selection leaves out are read whole."""
    if dset.shape is None:
        raise SourceDecodeError(f"{dset.name} has no values")
    if not _has_own_values(dset):
        raise SourceDecodeError(f"the values of {dset.name} are not in this file")
    selection += (slice(None),) * (len(dset.shape) - len(selection))
    if not _fits(dset, selection):
        raise SourceTooLargeError(f"{dset.name} is too large to be read for a preview")
    return dset[selection]
