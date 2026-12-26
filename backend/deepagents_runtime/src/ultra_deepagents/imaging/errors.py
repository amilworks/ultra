"""Why an image request cannot be answered.

Readers and renderers raise one of these when the request or the file is the reason, and the
services turn the type into a status (see ``web.py``). Any other exception is a fault of the
service itself and stays a 500. The errors cross the worker pool by pickling, so each takes one
message and nothing else.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = [
    "DatasetNotFoundError",
    "EmptyRegionError",
    "ImageRequestError",
    "SourceDecodeError",
    "SourceTooLargeError",
    "decoding",
]


class ImageRequestError(ValueError):
    """The request does not fit the image: a malformed selector, an index the image does not have,
    or a view that this kind of data cannot give."""


class DatasetNotFoundError(ImageRequestError):
    """The HDF5 file has no such dataset."""


class SourceTooLargeError(ValueError):
    """The file is valid, but the answer needs more reading or memory than one request may use."""


class SourceDecodeError(ValueError):
    """The file cannot be read as an image: damaged, truncated, or a format no reader supports."""


class EmptyRegionError(SourceDecodeError):
    """The decoder reported success and returned no pixels."""


@contextmanager
def decoding(path: str) -> Iterator[None]:
    """Report what a reader library raises about the contents of ``path`` as a
    :class:`SourceDecodeError`.

    The library's own error would end as a 500, which the control plane takes for an outage: the
    same damaged file would be decoded again for every page of thumbnails that shows it. An error
    that already says what is wrong passes unchanged, and so does one that says nothing about the
    contents: no memory, or an error number from the operating system.
    """
    try:
        yield
    except (ImageRequestError, SourceTooLargeError, SourceDecodeError, MemoryError):
        raise
    except Exception as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        raise SourceDecodeError(
            f"cannot decode {os.path.basename(path)} (unsupported or corrupt): {exc}"
        ) from exc
