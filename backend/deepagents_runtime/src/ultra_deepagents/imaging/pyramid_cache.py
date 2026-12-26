"""Local copies of derived pyramids, which the image service reads instead of the originals.

A derived OME-BigTIFF pyramid has many scattered directories (z x channel x level), and
libbioimage finds its way through them with thousands of tiny reads. That is instant on a local
disk, but over the network file system of the archive a single plane took more than three
minutes. A copy is one sequential read. So the first request for a pyramid copies it into a
cache of limited size, where the pyramid that was not used for the longest time makes room for
the next. After any error the original is read, so that serving never fails here.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import stat
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

from ultra_deepagents.derivatives.files import FileIdentity, fsync_directory, same_open_file
from ultra_deepagents.imaging.constants import is_ultra_owned_pyramid

__all__ = ["localize_pyramid", "localize_pyramid_async"]

logger = logging.getLogger("ultra_deepagents.imaging.pyramid_cache")

_PYRAMID_CACHE_ENABLED = os.environ.get(
    "ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE", "1"
).strip().lower() not in ("0", "false", "no")
_PYRAMID_CACHE_DIR = os.environ.get(
    "ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE_DIR", ""
).strip() or os.path.join(tempfile.gettempdir(), "ultra-pyramid-cache")
# One copy per pyramid, however many requests wait for it, and only a few at once: they all
# share one network link.
_PYRAMID_COPIES_AT_ONCE = 4
_pyramid_copiers = ThreadPoolExecutor(_PYRAMID_COPIES_AT_ONCE, thread_name_prefix="pyramid-copy")
_pyramid_copies: dict[str, Future[str]] = {}
_pyramid_copies_lock = threading.Lock()
# Bytes that the running copies will add to the cache.
_pyramid_bytes_arriving = 0
_pyramid_space = threading.Condition()


def _pyramid_cache_budget_bytes() -> int:
    raw = os.environ.get("ULTRA_IMGSVC_LOCAL_PYRAMID_CACHE_BYTES", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return 64 * 1024 * 1024 * 1024  # 64 GiB


def _pyramid_access_marker(path: str) -> str:
    return f"{path}.access"


def _pyramid_cache_slot(path: str) -> tuple[str, FileIdentity] | None:
    """Where the local copy of this generation of a pyramid belongs, and which one it is.

    None for a file that is read where it is: no derived pyramid, not readable, or larger than
    the whole cache.
    """
    if not _PYRAMID_CACHE_ENABLED or not is_ultra_owned_pyramid(path):
        return None
    try:
        info = os.lstat(path)
    except OSError:
        return None
    identity = FileIdentity.of(info)
    if (
        not stat.S_ISREG(info.st_mode)
        or not 0 < identity.size_bytes <= _pyramid_cache_budget_bytes()
    ):
        return None
    key = hashlib.sha256(f"{path}|{identity}".encode()).hexdigest()
    return os.path.join(_PYRAMID_CACHE_DIR, "derived", f"{key}__pyramid.tif"), identity


def _cached_pyramid_ready(path: str, expected_size: int) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == expected_size


@contextmanager
def _pyramid_cache_space(size: int) -> Iterator[None]:
    """Room for one more copy, which waits if the cache cannot hold all that are running."""
    global _pyramid_bytes_arriving
    budget = _pyramid_cache_budget_bytes()
    with _pyramid_space:
        _pyramid_space.wait_for(
            lambda: not _pyramid_bytes_arriving or _pyramid_bytes_arriving + size <= budget
        )
        _pyramid_bytes_arriving += size
        _evict_pyramid_cache(_pyramid_bytes_arriving)
    try:
        yield
    finally:
        with _pyramid_space:
            _pyramid_bytes_arriving -= size
            _pyramid_space.notify_all()


def _copy_stable_pyramid(
    source_path: str,
    local_path: str,
    expected_identity: FileIdentity,
) -> None:
    """Publish a complete copy, or none if the source changed meanwhile."""
    source_descriptor = os.open(source_path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    temp_path: str | None = None
    try:
        if FileIdentity.of(os.fstat(source_descriptor)) != expected_identity:
            return
        temp_descriptor, temp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(local_path)}.tmp-",
            dir=os.path.dirname(local_path),
        )
        with (
            os.fdopen(source_descriptor, "rb", closefd=False) as source_stream,
            os.fdopen(temp_descriptor, "wb") as destination_stream,
        ):
            shutil.copyfileobj(source_stream, destination_stream, length=1024 * 1024)
            destination_stream.flush()
            os.fchmod(destination_stream.fileno(), 0o600)
            os.fsync(destination_stream.fileno())
        if (
            FileIdentity.of(os.fstat(source_descriptor)) != expected_identity
            or not same_open_file(source_descriptor, Path(source_path))
            or os.stat(temp_path).st_size != expected_identity.size_bytes
        ):
            return
        os.replace(temp_path, local_path)
        temp_path = None
        fsync_directory(Path(local_path).parent)
    finally:
        os.close(source_descriptor)
        if temp_path is not None:
            with suppress(OSError):
                os.remove(temp_path)


def _touch_pyramid_access_marker(path: str) -> None:
    """Record cache recency without mutating the scientific source file's stat identity."""
    marker = _pyramid_access_marker(path)
    descriptor = os.open(marker, os.O_CREAT | os.O_WRONLY, 0o600)
    os.close(descriptor)
    os.utime(marker, None)


def _evict_pyramid_cache(incoming: int) -> None:
    """LRU-evict cached pyramids by access time to keep the cache under budget."""
    try:
        budget = _pyramid_cache_budget_bytes()
        entries: list[tuple[float, int, str]] = []
        total = 0
        cache_directories = (
            _PYRAMID_CACHE_DIR,
            os.path.join(_PYRAMID_CACHE_DIR, "derived"),
        )
        for directory in cache_directories:
            try:
                names = os.listdir(directory)
            except OSError:
                continue
            for name in names:
                if not name.endswith(".tif"):
                    continue
                fp = os.path.join(directory, name)
                try:
                    s = os.stat(fp)
                except OSError:
                    continue
                try:
                    recency = os.stat(_pyramid_access_marker(fp)).st_mtime
                except OSError:
                    recency = s.st_atime
                entries.append((recency, s.st_size, fp))
                total += s.st_size
        entries.sort()  # least-recently-accessed first
        while total + incoming > budget and entries:
            _, sz, fp = entries.pop(0)
            try:
                os.remove(fp)
                total -= sz
            except OSError:
                pass
            with suppress(OSError):
                os.remove(_pyramid_access_marker(fp))
    except OSError:
        pass


def _localized_pyramid(path: str) -> str | None:
    """What to read instead of ``path``, or None if a copy has to be made first."""
    slot = _pyramid_cache_slot(path)
    if slot is None:
        return path
    local, source = slot
    if not _cached_pyramid_ready(local, source.size_bytes):
        return None
    with suppress(OSError):
        # Keep LRU recency in a companion marker. Even an atime-only utime changes
        # ctime on the TIFF itself, which invalidates exact Mask plans while
        # another request is decoding the same warm localized source.
        _touch_pyramid_access_marker(local)
    return local


def _copy_pyramid(path: str) -> str:
    slot = _pyramid_cache_slot(path)
    if slot is not None:
        local, source = slot
        try:
            if not _cached_pyramid_ready(local, source.size_bytes):
                os.makedirs(os.path.dirname(local), exist_ok=True)
                with _pyramid_cache_space(source.size_bytes):
                    _copy_stable_pyramid(path, local, source)
        except OSError as exc:
            logger.warning("no local copy of pyramid %s: %s", path, exc)
    return _localized_pyramid(path) or path


def _pyramid_copy(path: str) -> Future[str]:
    """The copy of this pyramid that is running or waiting its turn, or a new one."""
    with _pyramid_copies_lock:
        copy = _pyramid_copies.get(path)
        if copy is None:
            copy = _pyramid_copies[path] = _pyramid_copiers.submit(_copy_pyramid, path)
            copy.add_done_callback(lambda _: _pyramid_copies.pop(path))
        return copy


def localize_pyramid(path: str) -> str:
    """The local copy of a derived pyramid; the path itself for anything else."""
    return _localized_pyramid(path) or _pyramid_copy(path).result()


async def localize_pyramid_async(path: str) -> str:
    """``localize_pyramid`` for a request. A cold multi-GB pyramid takes about a minute over
    NFS; the requests that wait for it hold neither the event loop nor one of the threads
    that all requests share."""
    from starlette.concurrency import run_in_threadpool  # lazy: service-only dep

    localized = await run_in_threadpool(_localized_pyramid, path)
    if localized is not None:
        return localized
    return await asyncio.shield(asyncio.wrap_future(_pyramid_copy(path)))
