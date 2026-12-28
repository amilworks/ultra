"""Reads of a Zarr array, limited by the chunk files that they need."""

from __future__ import annotations

import math
import os
import stat
from itertools import product
from typing import Any

import numpy as np

from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.environment import env_int
from ultra_deepagents.imaging.errors import SourceTooLargeError, decoding
from ultra_deepagents.ngff.metadata import NgffError

# Zarr decodes a complete logical chunk before applying an array slice, so its declared size
# is limited as well.
_MAX_CHUNK_DECODED_BYTES = env_int("ULTRA_NGFF_MAX_CHUNK_DECODED_BYTES", 256 * 1024 * 1024)
# Every read looks at the files it needs first, and is refused if there are too many.
_MAX_CHUNK_FILES_PER_READ = env_int("ULTRA_NGFF_MAX_CHUNK_FILES_PER_READ", 1 << 16)
_Selection = tuple[int | slice, ...]
# One entry per chunk file of a selection; None for a chunk that has no file.
_ChunkStamps = tuple[FileIdentity | None, ...]


def _chunk_files(array: Any, selection: _Selection) -> list[str]:
    """The file of every chunk that a selection touches (of every shard, if there are shards)."""
    touched = []
    for wanted, size, length in zip(
        selection, array.shape, array.shards or array.chunks, strict=True
    ):
        if not isinstance(wanted, slice):
            wanted = slice(wanted, wanted + 1)
        start, stop, _ = wanted.indices(size)
        touched.append(range(start // length, (stop - 1) // length + 1))
    count = math.prod(len(chunks) for chunks in touched)
    if count > _MAX_CHUNK_FILES_PER_READ:
        raise SourceTooLargeError(
            f"pixel read spans {count} chunk files, exceeding the "
            f"{_MAX_CHUNK_FILES_PER_READ}-file chunk-file budget; use a coarser "
            "multiscale level or a larger source chunk layout"
        )
    folder = os.path.join(array.store.root, array.path)
    return [
        os.path.join(folder, array.metadata.encode_chunk_key(chunk)) for chunk in product(*touched)
    ]


def _chunk_stamps(array: Any, selection: _Selection) -> _ChunkStamps:
    """The current state of the files behind a selection: regular files inside this store."""
    files = _chunk_files(array, selection)
    root = array.store.root
    real_root = os.path.realpath(root)
    for folder in {os.path.dirname(path) for path in files}:
        if os.path.realpath(folder) != os.path.join(real_root, os.path.relpath(folder, root)):
            raise NgffError("refusing to decode chunks from a folder that is a symbolic link")
    stamps: list[FileIdentity | None] = []
    for path in files:
        try:
            info = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            stamps.append(None)  # a chunk that was never written reads as the fill value
            continue
        if stat.S_ISLNK(info.st_mode):
            raise NgffError("refusing to decode a chunk file that is a symbolic link")
        if not stat.S_ISREG(info.st_mode):
            raise NgffError("refusing to decode a chunk path that is not a regular file")
        stamps.append(FileIdentity.of(info))
    return tuple(stamps)


def _read_array(array: Any, selection: _Selection) -> tuple[np.ndarray, _ChunkStamps]:
    """The one way to read array values; also returns what the files were like just before."""
    stamps = _chunk_stamps(array, selection)
    with decoding(str(array.store.root)):
        return np.asarray(array[selection]), stamps


def _check_chunk_size(array: Any, *, name: str) -> None:
    """Zarr decodes whole chunks, however small the selection is."""
    decoded_bytes = math.prod(array.chunks) * int(array.dtype.itemsize)
    if decoded_bytes > _MAX_CHUNK_DECODED_BYTES:
        raise SourceTooLargeError(
            f"{name} declares {decoded_bytes} decoded bytes per chunk "
            f"(chunks={array.chunks}, dtype={array.dtype}), exceeding the "
            f"{_MAX_CHUNK_DECODED_BYTES}-byte decoded chunk budget"
        )
