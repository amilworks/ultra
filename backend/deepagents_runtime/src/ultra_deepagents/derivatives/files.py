"""Reading and writing files that other processes replace at any time.

Nothing here follows a symbolic link. What was read counts only if the path still names the
same generation of the file afterwards, and a file becomes visible complete or not at all.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from contextlib import suppress
from pathlib import Path
from typing import Any, NamedTuple, TypeGuard

_BLOCK_BYTES = 1 << 20


class FileIdentity(NamedTuple):
    """One generation of a file: replacing it or writing to it changes at least one field."""

    device: int
    inode: int
    size_bytes: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def of(cls, info: os.stat_result) -> FileIdentity:
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def open_regular(
    path: str | Path, *, label: str, dir_fd: int | None = None
) -> tuple[int, FileIdentity]:
    """Open a regular file for reading; the caller closes the descriptor."""
    before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} must be a regular file")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=dir_fd)
    try:
        identity = FileIdentity.of(os.fstat(descriptor))
        if identity != FileIdentity.of(before):
            raise ValueError(f"{label} changed while opening")
        return descriptor, identity
    except BaseException:
        os.close(descriptor)
        raise


def current_identity(path: str | Path, *, label: str, dir_fd: int | None = None) -> FileIdentity:
    """The generation of the regular file that ``path`` names and that can be opened."""
    descriptor, identity = open_regular(path, label=label, dir_fd=dir_fd)
    os.close(descriptor)
    return identity


def same_open_file(descriptor: int, path: Path) -> bool:
    """Whether ``path`` still names exactly the generation that ``descriptor`` has open."""
    named = path.lstat()
    return stat.S_ISREG(named.st_mode) and FileIdentity.of(named) == FileIdentity.of(
        os.fstat(descriptor)
    )


def digest_open_file(descriptor: int) -> str:
    """The SHA-256 of an open file from its first byte, whatever its current position is."""
    digest = hashlib.sha256()
    offset = 0
    while block := os.pread(descriptor, _BLOCK_BYTES, offset):
        digest.update(block)
        offset += len(block)
    return digest.hexdigest()


def digest_file(path: Path, *, label: str) -> tuple[str, FileIdentity]:
    """The SHA-256 of a regular file, together with the generation it belongs to."""
    descriptor, identity = open_regular(path, label=label)
    try:
        digest = digest_open_file(descriptor)
    finally:
        os.close(descriptor)
    if current_identity(path, label=label) != identity:
        raise ValueError(f"{label} changed while hashing")
    return digest, identity


def read_regular(
    path: str | Path, *, label: str, max_bytes: int, dir_fd: int | None = None
) -> bytes:
    """All bytes of a small regular file, none of them from another generation."""
    descriptor, identity = open_regular(path, label=label, dir_fd=dir_fd)
    with os.fdopen(descriptor, "rb") as stream:
        if not 0 < identity.size_bytes <= max_bytes:
            raise ValueError(f"{label} size is invalid")
        data = stream.read(max_bytes + 1)
    if (
        len(data) != identity.size_bytes
        or current_identity(path, label=label, dir_fd=dir_fd) != identity
    ):
        raise ValueError(f"{label} changed while reading")
    return data


def _without_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON object repeats a key")
    return result


def parse_strict_json(data: bytes) -> dict[str, Any]:
    """One JSON object and nothing else: no repeated key, no second value."""
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_without_repeats)
    if not isinstance(value, dict):
        raise ValueError("JSON record must be an object")
    return value


def is_count(value: object, minimum: int = 0) -> TypeGuard[int]:
    """Whether a value of a record is a whole number of at least ``minimum``. To Python, True is
    one as well."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def encode_record(value: dict[str, Any]) -> bytes:
    """The one way a JSON record is written: sorted keys, no spaces, no NaN, one line."""
    text = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return text.encode("utf-8") + b"\n"


def write_new(path: str | Path, payload: bytes, *, mode: int, dir_fd: int | None = None) -> None:
    """Write a file that must not exist yet, and flush it to the disk."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600, dir_fd=dir_fd), "wb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def write_atomic(path: Path, payload: bytes, *, mode: int = 0o644, infix: str = "") -> None:
    """Replace ``path`` in one step: a reader sees the old file or the new one, never a part.

    The temporary file is ``.<name>.<infix><token>`` in the same directory. A purge finds what
    a killed process left behind by that name (``derivativeNameMatcher`` in the control plane).
    """
    temporary = path.with_name(f".{path.name}.{infix}{secrets.token_hex(8)}")
    try:
        write_new(temporary, payload, mode=mode)
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            temporary.unlink()
        raise


def fsync_directory(path: Path) -> None:
    """Make the names in a directory durable: created, replaced or removed."""
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
