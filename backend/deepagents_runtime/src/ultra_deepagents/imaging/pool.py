"""Execution runners for the image service.

The ``libbioimage`` binding serializes every call on a global lock, so decode
concurrency must come from *processes*, not threads. :class:`ImagePool` runs a
pool of worker processes, each holding one engine instance (one in-flight decode
per process). :class:`InlineRunner` runs the engine in-process — used by tests
and by deployments that front the service with an external process manager.

Both are a :class:`Runner`, which is all that the web side knows of them.
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from typing import Any, Protocol

__all__ = ["ImagePool", "InlineRunner", "Runner", "bulk_slots", "default_workers"]

logger = logging.getLogger("ultra_deepagents.imaging.pool")

# Module-global engine, initialized once per worker process.
_ENGINE: Any = None


class Runner(Protocol):
    #: How many calls run at the same time.
    workers: int
    #: Held by a call that reads a part of a whole volume.
    bulk: asyncio.Semaphore

    async def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """The answer of the engine's ``method``."""


def default_workers() -> int:
    return max(1, os.cpu_count() or 2)


def bulk_slots(workers: int) -> asyncio.Semaphore:
    """How many workers may read for whole volumes and atlases at once.

    Such a read takes seconds and would like all of them. A few are kept free, so that a slice or
    a tile that is asked for meanwhile does not have to wait for its end.
    """
    try:
        reserve = max(0, int(os.getenv("ULTRA_IMAGE_INTERACTIVE_RESERVE", "") or "1"))
    except ValueError:
        reserve = 1
    return asyncio.Semaphore(max(1, workers - reserve))


def _init_worker(prefer_real: bool, cache_size: int) -> None:
    global _ENGINE
    from ultra_deepagents.imaging.engine import build_engine

    _ENGINE = build_engine(prefer_real=prefer_real, cache_size=cache_size)


def _invoke(method: str, args: tuple, kwargs: dict) -> Any:
    if _ENGINE is None:  # pragma: no cover - defensive
        raise RuntimeError("image engine not initialized in worker process")
    return getattr(_ENGINE, method)(*args, **kwargs)


def _kill(worker: ProcessPoolExecutor) -> None:
    """End a worker in the middle of a call (``kill_workers`` in Python 3.14)."""
    processes = list((worker._processes or {}).values())
    worker.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.kill()


class ImagePool:
    """Engine processes that run one call each, so that a bad file costs only its own request.

    A decoder can crash on a malformed file, or never come back from it. Either way only the
    process that had the call is replaced; the others, and the requests that wait for one, are
    not affected.
    """

    def __init__(
        self,
        *,
        workers: int | None = None,
        prefer_real: bool = True,
        cache_size: int = 4,
        call_timeout: float | None = None,
    ) -> None:
        self.workers = workers or default_workers()
        self.bulk = bulk_slots(self.workers)
        self._prefer_real = prefer_real
        self._cache_size = cache_size
        # Far more than any tile, slice, atlas or volume needs: it only ends a call that hangs.
        # It starts when a worker takes the call, so waiting in line does not count.
        if call_timeout is None:
            raw = os.getenv("ULTRA_IMAGE_CALL_TIMEOUT_S", "").strip()
            try:
                call_timeout = float(raw) if raw else 180.0
            except ValueError:
                call_timeout = 180.0
        self.call_timeout = call_timeout if call_timeout and call_timeout > 0 else None
        # Last in, first out: the worker that was used last has the caches of the open image.
        self._idle: asyncio.LifoQueue[ProcessPoolExecutor] = asyncio.LifoQueue()
        for _ in range(self.workers):
            self._idle.put_nowait(self._start_worker())

    def _start_worker(self) -> ProcessPoolExecutor:
        worker = ProcessPoolExecutor(
            max_workers=1,
            initializer=_init_worker,
            initargs=(self._prefer_real, self._cache_size),
        )
        worker.submit(os.getpid)  # an executor starts its process with the first task
        return worker

    async def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._call(method, args, kwargs)
        except BrokenExecutor:
            # The worker may have died before it got this call, so try once more.
            return await self._call(method, args, kwargs)

    async def _call(self, method: str, args: tuple, kwargs: dict) -> Any:
        worker = await self._idle.get()
        try:
            call = asyncio.wrap_future(worker.submit(_invoke, method, args, kwargs))
            return await asyncio.wait_for(call, self.call_timeout)
        except (BrokenExecutor, TimeoutError, asyncio.CancelledError) as exc:
            # The process is dead, hangs, or works on something nobody waits for any more.
            logger.warning(
                "replacing an image worker: %s in %s %s", type(exc).__name__, method, args
            )
            _kill(worker)
            worker = self._start_worker()
            raise
        finally:
            self._idle.put_nowait(worker)

    def shutdown(self) -> None:
        """Stop the workers; no call may be running any more."""
        while not self._idle.empty():
            self._idle.get_nowait().shutdown(wait=True)


class InlineRunner:
    """Runs the engine in the current process (tests / externally-managed workers)."""

    def __init__(
        self, *, engine: Any = None, prefer_real: bool = True, cache_size: int = 4
    ) -> None:
        if engine is None:
            from ultra_deepagents.imaging.engine import build_engine

            engine = build_engine(prefer_real=prefer_real, cache_size=cache_size)
        self._engine = engine
        self.workers = 1
        self.bulk = bulk_slots(self.workers)

    async def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return getattr(self._engine, method)(*args, **kwargs)

    def shutdown(self) -> None:  # symmetry with ImagePool
        pass
