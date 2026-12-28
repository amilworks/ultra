"""ImagePool: a file that crashes or hangs a decoder costs only its own request."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import sys
import time
from concurrent.futures import BrokenExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest  # noqa: E402
from ultra_deepagents.imaging.pool import ImagePool  # noqa: E402

pytest.importorskip("PIL")  # the StubEngine worker needs Pillow

FILE = "a.czi"


class _HangingFile:
    """A path that keeps the worker busy for ten minutes."""

    def __reduce__(self):
        return time.sleep, (600,)


class _SlowFile:
    """A path that takes 0.4 seconds."""

    def __reduce__(self):
        return time.sleep, (0.4,)


class _CrashingFile:
    """A path that ends the worker process."""

    def __reduce__(self):
        return os._exit, (1,)


def _processes() -> set[int | None]:
    return {process.pid for process in multiprocessing.active_children()}


@pytest.fixture
def with_pool():
    """Run ``scenario(pool, pids of its processes)`` with stub engines that have started."""

    def run(workers, scenario):
        async def main():
            others = _processes()
            pool = ImagePool(workers=workers, prefer_real=False)
            try:
                await asyncio.gather(*(pool.call("meta", FILE) for _ in range(workers)))
                await scenario(pool, _processes() - others)
                # Every worker is there again and answers.
                assert all(
                    await asyncio.gather(*(pool.call("meta", FILE) for _ in range(workers * 2)))
                )
                assert len(_processes() - others) == workers
            finally:
                pool.shutdown()
            assert _processes() <= others

        asyncio.run(main())

    return run


async def _start(pool, path, *, timeout=None):
    """Give a call to a worker, with its own time limit."""
    usual, pool.call_timeout = pool.call_timeout, timeout
    task = asyncio.create_task(pool.call("meta", path))
    await asyncio.sleep(0)
    pool.call_timeout = usual
    return task


def test_a_worker_that_died_while_idle_is_replaced(with_pool):
    async def scenario(pool, pids):
        for pid in pids:
            os.kill(pid, signal.SIGKILL)
        assert await pool.call("meta", FILE)

    with_pool(2, scenario)


def test_a_file_that_crashes_the_decoder_fails_alone(with_pool):
    async def scenario(pool, pids):
        crashing = await _start(pool, _CrashingFile())
        waiting = [asyncio.create_task(pool.call("meta", FILE)) for _ in range(3)]
        with pytest.raises(BrokenExecutor):
            await crashing
        assert all(await asyncio.gather(*waiting))

    with_pool(1, scenario)


def test_a_call_that_hangs_fails_alone_and_its_process_ends(with_pool):
    async def scenario(pool, pids):
        hanging = await _start(pool, _HangingFile(), timeout=0.3)
        waiting = [asyncio.create_task(pool.call("meta", FILE)) for _ in range(3)]
        with pytest.raises(TimeoutError):
            await hanging
        assert all(await asyncio.gather(*waiting))
        assert not pids & _processes()

    with_pool(1, scenario)


def test_waiting_for_a_worker_does_not_count_as_hanging(with_pool):
    async def scenario(pool, pids):
        pool.call_timeout = 2.0
        assert all(await asyncio.gather(*(pool.call("meta", _SlowFile()) for _ in range(6))))

    with_pool(1, scenario)


def test_a_cancelled_request_gives_its_worker_back(with_pool):
    async def scenario(pool, pids):
        abandoned = await _start(pool, _HangingFile())
        abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned

    with_pool(1, scenario)


def test_an_error_of_the_engine_keeps_its_worker(with_pool):
    async def scenario(pool, pids):
        with pytest.raises(AttributeError):
            await pool.call("no_such_operation", FILE)
        assert pids <= _processes()

    with_pool(1, scenario)
