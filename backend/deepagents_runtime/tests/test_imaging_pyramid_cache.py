"""Local copies of derived pyramids: when they are made, shared, replaced and refused."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import os
import threading
import time

import pytest
from ultra_deepagents.derivatives.files import FileIdentity
from ultra_deepagents.imaging import pyramid_cache
from ultra_deepagents.imaging.derivative_manifest import is_ultra_owned_pyramid


@pytest.fixture
def pyramids(tmp_path, monkeypatch):
    """Switch the local cache on, with an empty folder; returns a writer of derived pyramids."""
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_ENABLED", True)
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "derived").mkdir()

    def write(name, content=b"stable pyramid bytes"):
        path = tmp_path / "derived" / f"{name}__pyramid.tif"
        path.write_bytes(content)
        return str(path)

    return write


@pytest.fixture
def slow_copies(monkeypatch):
    """Hold every copy back until ``release`` is set, and count them."""

    class Copies:
        release = threading.Event()
        started = threading.Semaphore(0)
        total = running = most_at_once = 0

    lock = threading.Lock()
    copy = pyramid_cache.shutil.copyfileobj

    def copyfileobj(source, destination, length):
        with lock:
            Copies.total += 1
            Copies.running += 1
            Copies.most_at_once = max(Copies.most_at_once, Copies.running)
        Copies.started.release()
        try:
            assert Copies.release.wait(5)
            copy(source, destination, length)
        finally:
            with lock:
                Copies.running -= 1

    monkeypatch.setattr(pyramid_cache.shutil, "copyfileobj", copyfileobj)
    yield Copies
    Copies.release.set()


def _cached_files(tmp_path):
    return [path.name for path in (tmp_path / "cache").rglob("*") if path.is_file()]


def test_warm_localized_pyramid_recency_does_not_mutate_source_generation(pyramids):
    source = pyramids("fixture")

    localized = pyramid_cache.localize_pyramid(source)
    assert os.path.basename(os.path.dirname(localized)) == "derived"
    assert os.path.basename(localized).endswith("__pyramid.tif")
    before = FileIdentity.of(os.stat(localized))
    time.sleep(0.002)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        localized_paths = list(executor.map(pyramid_cache.localize_pyramid, [source] * 8))

    assert localized_paths == [localized] * 8
    assert FileIdentity.of(os.stat(localized)) == before


def test_requests_for_one_cold_pyramid_share_its_copy(pyramids, slow_copies, tmp_path):
    source = pyramids("fixture", b"stable pyramid bytes" * 1024)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        requests = [executor.submit(pyramid_cache.localize_pyramid, source) for _ in range(8)]
        assert slow_copies.started.acquire(timeout=5)
        slow_copies.release.set()
        localized = {request.result(timeout=5) for request in requests}

    assert slow_copies.total == 1
    assert source not in localized and len(localized) == 1
    assert os.path.exists(localized.pop())
    assert not any(".tmp-" in name for name in _cached_files(tmp_path))


def test_a_cold_pyramid_does_not_hold_up_other_images(pyramids, monkeypatch):
    # More requests wait for the slow one than the server has threads for all its requests.
    slow, quick = pyramids("slow", b"slow"), pyramids("quick", b"quick")
    warm = pyramids("warm", b"warm")
    pyramid_cache.localize_pyramid(warm)
    release = threading.Event()
    copy = pyramid_cache._copy_stable_pyramid

    def copy_stable_pyramid(source, local, identity):
        assert source != slow or release.wait(20)
        copy(source, local, identity)

    monkeypatch.setattr(pyramid_cache, "_copy_stable_pyramid", copy_stable_pyramid)

    async def requests():
        localize = pyramid_cache.localize_pyramid_async
        waiting = [asyncio.create_task(localize(slow)) for _ in range(100)]
        try:
            for _ in range(3):
                await asyncio.sleep(0.02)  # every one of them has found that it must wait
            assert await asyncio.wait_for(localize(warm), 5) != warm
            assert await asyncio.wait_for(localize(quick), 5) != quick
            assert not any(request.done() for request in waiting)
        finally:
            release.set()
        assert slow not in await asyncio.gather(*waiting)

    asyncio.run(requests())


def test_an_abandoned_request_leaves_the_copy_to_the_others(pyramids, slow_copies):
    async def requests():
        localize = pyramid_cache.localize_pyramid_async
        ahead = [pyramids(f"ahead-{i}") for i in range(pyramid_cache._PYRAMID_COPIES_AT_ONCE)]
        source = pyramids("in-line")
        waiting = [asyncio.create_task(localize(path)) for path in (*ahead, source, source)]
        await asyncio.sleep(0.05)
        waiting.pop().cancel()
        await asyncio.sleep(0)
        slow_copies.release.set()
        assert not {source, *ahead} & set(await asyncio.wait_for(asyncio.gather(*waiting), 5))

    asyncio.run(requests())


def test_only_a_few_pyramids_are_copied_at_once(pyramids, slow_copies):
    limit = pyramid_cache._PYRAMID_COPIES_AT_ONCE
    sources = [pyramids(f"cold-{index}") for index in range(limit * 2)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sources)) as executor:
        requests = [executor.submit(pyramid_cache.localize_pyramid, path) for path in sources]
        assert all(slow_copies.started.acquire(timeout=5) for _ in range(limit))
        assert not slow_copies.started.acquire(timeout=0.05)
        slow_copies.release.set()
        localized = [request.result(timeout=5) for request in requests]

    assert not set(localized) & set(sources)
    assert slow_copies.most_at_once == limit


def test_copies_that_do_not_fit_together_run_one_after_the_other(
    pyramids, slow_copies, monkeypatch, tmp_path
):
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_BYTES", 15)
    sources = [pyramids(name, name.encode() * 10) for name in ("a", "b")]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        requests = [executor.submit(pyramid_cache.localize_pyramid, path) for path in sources]
        assert slow_copies.started.acquire(timeout=5)
        assert not slow_copies.started.acquire(timeout=0.05)
        slow_copies.release.set()
        localized = [request.result(timeout=5) for request in requests]

    assert (slow_copies.total, slow_copies.most_at_once) == (2, 1)
    # The second copy took the place of the first. The first request reads the original if that
    # happened before it could look for its copy.
    assert set(localized) - set(sources)
    assert len([name for name in _cached_files(tmp_path) if name.endswith(".tif")]) == 1


def test_a_copy_that_fails_leaves_the_original_in_use(pyramids, monkeypatch, tmp_path, caplog):
    source = pyramids("fixture")

    def full_disk(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(pyramid_cache.shutil, "copyfileobj", full_disk)

    assert pyramid_cache.localize_pyramid(source) == source
    assert _cached_files(tmp_path) == []
    assert os.strerror(errno.ENOSPC) in caplog.text


def test_a_copy_that_gets_no_room_does_not_take_it_from_the_next(pyramids, monkeypatch):
    def fail(_incoming):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(pyramid_cache, "_evict_pyramid_cache", fail)

    with pytest.raises(RuntimeError):
        pyramid_cache.localize_pyramid(pyramids("fixture"))
    assert pyramid_cache._pyramid_bytes_arriving == 0


def test_cold_localized_pyramid_rejects_source_replacement_during_copy(
    pyramids, monkeypatch, tmp_path
):
    source = pyramids("fixture", b"source-one")
    original_stat = os.stat(source)
    original_copy = pyramid_cache.shutil.copyfileobj

    def replacing_copy(source_stream, destination_stream, length):
        original_copy(source_stream, destination_stream, length)
        replacement = tmp_path / "replacement.tif"
        replacement.write_bytes(b"source-two")
        os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        os.replace(replacement, source)

    monkeypatch.setattr(pyramid_cache.shutil, "copyfileobj", replacing_copy)

    assert pyramid_cache.localize_pyramid(source) == source
    assert _cached_files(tmp_path) == []


def test_oversize_localized_pyramid_is_rejected_before_cache_eviction(pyramids, monkeypatch):
    source = pyramids("fixture", b"too large")
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_BYTES", 4)
    monkeypatch.setattr(
        pyramid_cache,
        "_evict_pyramid_cache",
        lambda _incoming: pytest.fail("oversize source must reject before eviction"),
    )

    assert pyramid_cache.localize_pyramid(source) == source


def test_pyramid_cache_eviction_covers_owned_subdir_and_legacy_root(
    tmp_path,
    monkeypatch,
):
    cache = tmp_path / "cache"
    derived = cache / "derived"
    derived.mkdir(parents=True)
    legacy = cache / "legacy.tif"
    owned = derived / "owned__pyramid.tif"
    legacy.write_bytes(b"12")
    owned.write_bytes(b"34")
    pyramid_cache._touch_pyramid_access_marker(str(legacy))
    pyramid_cache._touch_pyramid_access_marker(str(owned))
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_DIR", str(cache))
    monkeypatch.setattr(pyramid_cache, "_PYRAMID_CACHE_BYTES", 1)

    pyramid_cache._evict_pyramid_cache(incoming=1)

    assert not legacy.exists()
    assert not owned.exists()
    assert not os.path.exists(pyramid_cache._pyramid_access_marker(str(legacy)))
    assert not os.path.exists(pyramid_cache._pyramid_access_marker(str(owned)))


@pytest.mark.parametrize(
    "path",
    [
        "/cache/not-derived/sample__pyramid.tif",
        "/cache/derived/nested/sample__pyramid.tif",
        "/cache/derived/sample.tif",
        "/cache/derived/sample__pyramid.tiff",
        "/cache/derived/sample__pyramid.sha256-abc.tif",
        "/cache/derived/sample__pyramid.sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA.tif",
    ],
)
def test_localize_pyramid_does_not_promote_ordinary_tiffs_to_owned_identity(path):
    assert is_ultra_owned_pyramid(path) is False
    assert pyramid_cache.localize_pyramid(path) == path


@pytest.mark.parametrize(
    "path",
    [
        "/cache/derived/sample__pyramid.tif",
        "/cache/derived/sample__pyramid.sha256-" + ("a" * 64) + ".tif",
    ],
)
def test_owned_pyramid_classifier_accepts_legacy_and_strict_names(path):
    assert is_ultra_owned_pyramid(path) is True
