"""The locks, tombstones and file helpers that pyramids, scenes and videos share."""

from __future__ import annotations

import errno
import hashlib
import os
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import pytest
from ultra_deepagents.derivatives import files
from ultra_deepagents.derivatives.errors import (
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock, work_lock

Lock = Callable[[DerivativeTarget], AbstractContextManager[None]]


def _work_lock(target: DerivativeTarget) -> AbstractContextManager[None]:
    return work_lock(target, "video")


BOTH_LOCKS = pytest.mark.parametrize("lock", [publication_lock, _work_lock])


@pytest.fixture
def target(tmp_path: Path) -> DerivativeTarget:
    source = tmp_path / "file-1__source.tif"
    source.write_bytes(b"source")
    return DerivativeTarget(tmp_path, "file-1", source)


def _tombstone(target: DerivativeTarget, kind: str, resource_id: str = "file-1") -> None:
    marker = target.upload_root / ".tombstones" / kind / resource_id
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("deleted\n", encoding="utf-8")


class _Waiter(threading.Thread):
    """Takes a lock in another thread and remembers how that went."""

    def __init__(self, lock: AbstractContextManager[None]) -> None:
        super().__init__(daemon=True)
        self._lock = lock
        self.entered = threading.Event()
        self.error: Exception | None = None
        self.start()

    def run(self) -> None:
        try:
            with self._lock:
                self.entered.set()
        except Exception as exc:
            self.error = exc


@BOTH_LOCKS
@pytest.mark.parametrize(
    "error", [OSError(errno.ENOSPC, "No space left on device"), ValueError("bad value")]
)
def test_an_error_of_the_protected_code_keeps_its_type(
    target: DerivativeTarget, lock: Lock, error: Exception
) -> None:
    with pytest.raises(type(error)) as raised, lock(target):
        raise error
    assert raised.value is error
    with lock(target):
        pass


@BOTH_LOCKS
@pytest.mark.parametrize("kind", ["permanent", "deleted"])
def test_nothing_is_locked_for_a_deleted_resource(
    target: DerivativeTarget, lock: Lock, kind: str
) -> None:
    _tombstone(target, kind, "file-1.deleted")
    with lock(target):
        pass
    _tombstone(target, kind)
    with pytest.raises(StaleDerivativeJobError, match="resource_deleted"), lock(target):
        pytest.fail("the lock was given out")


@BOTH_LOCKS
def test_a_deletion_during_the_wait_ends_it(target: DerivativeTarget, lock: Lock) -> None:
    with lock(target):
        waiter = _Waiter(lock(target))
        assert not waiter.entered.wait(0.1)
        _tombstone(target, "permanent")
    waiter.join(5)
    assert not waiter.entered.is_set()
    assert isinstance(waiter.error, StaleDerivativeJobError)


@BOTH_LOCKS
def test_a_lock_file_that_was_replaced_during_the_wait_is_taken_anew(
    target: DerivativeTarget, lock: Lock
) -> None:
    with lock(target):
        (held,) = (target.upload_root / ".locks").iterdir()
        waiter = _Waiter(lock(target))
        assert not waiter.entered.wait(0.1)
        held.unlink()
    waiter.join(5)
    assert waiter.entered.is_set(), waiter.error
    assert held.exists()


@BOTH_LOCKS
def test_a_lock_file_that_another_process_creates_right_now_is_no_failure(
    target: DerivativeTarget, monkeypatch: pytest.MonkeyPatch, lock: Lock
) -> None:
    open_file, refused = os.open, []

    def refuse_once(path: str, *args: int, **kwargs: int) -> int:
        if str(path).endswith(".lock") and not refused:
            refused.append(path)
            raise FileNotFoundError(errno.ENOENT, "injected")
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", refuse_once)
    with lock(target):
        assert refused


def test_the_long_lock_leaves_the_short_one_and_other_kinds_free(target: DerivativeTarget) -> None:
    with work_lock(target, "video"):
        for other in (publication_lock(target), work_lock(target, "scene3d")):
            assert _Waiter(other).entered.wait(5)


@BOTH_LOCKS
@pytest.mark.parametrize("directory", [".locks", "derived"])
def test_a_managed_directory_that_leads_elsewhere_is_refused(
    target: DerivativeTarget, tmp_path_factory: pytest.TempPathFactory, lock: Lock, directory: str
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    (target.upload_root / directory).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(TransientDerivativeError, match="lock_unavailable"), lock(target):
        pytest.fail("the lock was given out")
    assert list(elsewhere.iterdir()) == []


def test_the_source_must_be_the_one_in_the_catalog(target: DerivativeTarget) -> None:
    digest = hashlib.sha256(b"source").hexdigest()
    generation = target.verify_source(digest, 6)
    target.require_unchanged(generation)
    with pytest.raises(StaleDerivativeJobError, match="catalog_source_size_mismatch"):
        target.verify_source(digest, 7)
    with pytest.raises(StaleDerivativeJobError, match="catalog_source_digest_mismatch"):
        target.verify_source("0" * 64, 6)

    target.source.write_bytes(b"SOURCE")
    os.utime(target.source, (1, 1))  # Linux can give two writes in a row the same time
    with pytest.raises(StaleDerivativeJobError, match="source_generation_changed"):
        target.require_unchanged(generation)


def test_a_source_that_cannot_be_read_for_the_moment_is_tried_again(
    target: DerivativeTarget, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> bytes:
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(files.os, "pread", fail)
    with pytest.raises(TransientDerivativeError, match="source_io_unavailable"):
        target.verify_source(hashlib.sha256(b"source").hexdigest(), 6)


def test_an_atomic_write_that_fails_leaves_the_old_file_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    files.write_atomic(path, b"old")
    assert path.stat().st_mode & 0o777 == 0o644

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "injected")

    monkeypatch.setattr(files.os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        files.write_atomic(path, b"new", mode=0o600, infix="tmp-")
    assert [entry.name for entry in tmp_path.iterdir()] == ["manifest.json"]
    assert path.read_bytes() == b"old"


def test_a_small_file_is_read_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "record.json"
    link = tmp_path / "link.json"
    link.symlink_to(path)

    def read(name: Path = path) -> bytes:
        return files.read_regular(name, label="record", max_bytes=8)

    with pytest.raises(FileNotFoundError):
        read()
    path.write_bytes(b"12345678")
    assert read() == b"12345678"
    with pytest.raises(ValueError, match="regular file"):
        read(link)
    for size in (0, 9):
        path.write_bytes(b"x" * size)
        with pytest.raises(ValueError, match="size is invalid"):
            read()

    path.write_bytes(b"1234")
    open_regular = files.open_regular

    def replaced_after_opening(name: Path, **kwargs: object) -> object:
        opened = open_regular(name, **kwargs)
        os.replace(_other(tmp_path), path)
        return opened

    monkeypatch.setattr(files, "open_regular", replaced_after_opening)
    with pytest.raises(ValueError, match="changed while reading"):
        read()


def _other(directory: Path) -> Path:
    path = directory / "other"
    path.write_bytes(b"5678")
    return path


@pytest.mark.parametrize(
    "text", ['{"a":1,"a":2}', '{"b":{"a":1,"a":1}}', "{} {}", "[]", "null", "{", "\ufeff{}"]
)
def test_only_one_unambiguous_object_is_a_record(text: str) -> None:
    with pytest.raises(ValueError):
        files.parse_strict_json(text.encode("utf-8"))


@pytest.mark.parametrize("value", [2, 7])
def test_a_whole_number_that_is_large_enough_is_a_count(value: object) -> None:
    assert files.is_count(value, 2)


@pytest.mark.parametrize("value", [1, True, 2.0, "2", None])
def test_nothing_else_is_a_count(value: object) -> None:
    assert not files.is_count(value, 1 if value is True else 2)


def test_a_record_reads_back_as_it_was_written() -> None:
    record = {"b": [1, 0.5], "a": {"µ": None}}
    data = files.encode_record(record)
    assert data == '{"a":{"µ":null},"b":[1,0.5]}\n'.encode()
    assert files.parse_strict_json(data) == record
    with pytest.raises(ValueError):
        files.encode_record({"a": float("nan")})
