"""The locks and tombstones that derivative jobs share with the control plane.

Two locks guard what is derived from a resource. The *work* lock, one per resource and kind,
covers the long part, so that two workers do not derive the same thing. The *publication*
lock, one per resource, covers only the moment a result becomes visible. Deleting a resource
takes the publication lock and leaves a tombstone: it never waits for the long part, and no
job publishes anything afterwards. Whoever needs both takes the work lock first.

The file names are a contract with the package ``internal/resources`` of the control plane.
"""

from __future__ import annotations

import fcntl
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ultra_deepagents.derivatives.errors import (
    StaleDerivativeJobError,
    TransientDerivativeError,
    is_transient_io_error,
)
from ultra_deepagents.derivatives.files import FileIdentity, current_identity, digest_file
from ultra_deepagents.safe_storage import open_directory_chain_no_follow

WorkKind = Literal["pyramid", "scene3d", "video"]


@dataclass(frozen=True)
class DerivativeTarget:
    """The resource a job works for: its id, its source, and the storage root it lives under."""

    upload_root: Path
    resource_id: str
    source: Path

    def verify_source(self, sha256: str, size_bytes: int) -> FileIdentity:
        """Compare the source with its catalog entry; returns the generation that matches."""
        try:
            if current_identity(self.source, label="source").size_bytes != size_bytes:
                raise StaleDerivativeJobError("catalog_source_size_mismatch")
            digest, generation = digest_file(self.source, label="source")
        except (OSError, ValueError) as exc:
            raise _source_failure(exc) from exc
        if digest != sha256:
            raise StaleDerivativeJobError("catalog_source_digest_mismatch")
        return generation

    def require_present(self) -> None:
        """Stop when the resource was deleted or its source is gone."""
        for kind in ("permanent", "deleted"):
            if has_tombstone(self.upload_root, self.resource_id, kind):
                raise StaleDerivativeJobError("resource_deleted")
        try:
            os.lstat(self.source)
        except OSError as exc:
            raise _source_failure(exc) from exc

    def require_unchanged(self, generation: FileIdentity) -> None:
        """Stop when the resource was deleted or its source is not the one that was verified."""
        self.require_present()
        try:
            current = current_identity(self.source, label="source")
        except (OSError, ValueError) as exc:
            raise _source_failure(exc) from exc
        if current != generation:
            raise StaleDerivativeJobError("source_generation_changed")


def has_tombstone(upload_root: Path, resource_id: str, kind: str) -> bool:
    """Whether a resource is deleted: for good ("permanent"), or so that it can be restored
    ("deleted"). A permanent tombstone is there before the files go, and it stays."""
    try:
        with open_directory_chain_no_follow(upload_root, (".tombstones", kind)) as tombstones:
            marker = os.stat(resource_id, dir_fd=tombstones, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise TransientDerivativeError("publication_tombstone_unavailable") from exc
    if not stat.S_ISREG(marker.st_mode):
        raise TransientDerivativeError("publication_tombstone_invalid")
    return True


def _source_failure(exc: Exception) -> StaleDerivativeJobError | TransientDerivativeError:
    if is_transient_io_error(exc):
        return TransientDerivativeError("source_io_unavailable")
    return StaleDerivativeJobError("source_generation_changed")


def work_lock(target: DerivativeTarget, kind: WorkKind) -> AbstractContextManager[None]:
    """Be the only one that derives ``kind`` from this resource, for as long as it takes."""
    name = f".{target.resource_id}__{kind}.work.lock"
    return _locked(target, name, unavailable="derivation_lock_unavailable")


def publication_lock(target: DerivativeTarget) -> AbstractContextManager[None]:
    """Keep the resource from being deleted while a result becomes visible. Hold it briefly."""
    name = f".{target.resource_id}__pyramid.lock"
    return _locked(target, name, unavailable="publication_lock_unavailable")


@contextmanager
def _locked(target: DerivativeTarget, name: str, *, unavailable: str) -> Iterator[None]:
    """Only a lock that cannot be taken is ``unavailable``; errors of the body keep their type."""
    with _one_thread(target.upload_root / ".locks" / name):
        try:
            descriptor = _acquire(target, name)
        except OSError as exc:
            raise TransientDerivativeError(unavailable) from exc
        try:
            yield
        finally:
            _release(descriptor)


def _acquire(target: DerivativeTarget, name: str) -> int:
    while True:
        target.require_present()
        # Refuse a ``derived`` that leads somewhere else, but do not create it here.
        with (
            suppress(FileNotFoundError),
            open_directory_chain_no_follow(target.upload_root, ("derived",)),
        ):
            pass
        with open_directory_chain_no_follow(target.upload_root, (".locks",), create=True) as locks:
            try:
                descriptor = os.open(
                    name, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600, dir_fd=locks
                )
            except FileNotFoundError:
                continue  # macOS says so when another process creates the file at this moment.
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                held = _is_lock_file(descriptor, name, locks)
                if held:
                    target.require_present()
            except BaseException:
                _release(descriptor)
                raise
        if held:
            return descriptor
        # A purge removed the file while this job waited for it: a new one is the lock now.
        _release(descriptor)


def _is_lock_file(descriptor: int, name: str, directory: int) -> bool:
    opened = os.fstat(descriptor)
    if not stat.S_ISREG(opened.st_mode):
        raise OSError(f"{name} is not a regular file")
    try:
        named = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(opened, named)


def _release(descriptor: int) -> None:
    # Unlock before closing: a child process that was just forked may still hold a copy.
    with suppress(OSError):
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    os.close(descriptor)


class _ThreadLock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, _ThreadLock] = {}


@contextmanager
def _one_thread(path: Path) -> Iterator[None]:
    """Keep the threads of this process apart.

    NFS emulates ``flock`` with record locks, and those belong to a process, not to a thread.
    """
    path = path.absolute()
    with _THREAD_LOCKS_GUARD:
        entry = _THREAD_LOCKS.setdefault(path, _ThreadLock())
        entry.users += 1
    try:
        with entry.lock:
            yield
    finally:
        with _THREAD_LOCKS_GUARD:
            entry.users -= 1
            if entry.users == 0:
                del _THREAD_LOCKS[path]
