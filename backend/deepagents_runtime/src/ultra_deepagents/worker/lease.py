"""Keeps the lease on the job that a worker has in hand."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
from collections.abc import Callable

from ultra_deepagents.control_plane import Conflict

logger = logging.getLogger(__name__)

# For the request that takes a lease. When its answer comes too late, nobody can use the lease, and it
# keeps the job from every worker until it runs out. A worker that stops waits for this answer, too.
ACQUIRE_TIMEOUT_SECONDS = 10.0
_STOP_SECONDS = 5.0


def renewal_interval(ttl_seconds: float, longest: float = 60.0) -> float:
    """Short enough that three renewals in a row can fail before the lease runs out."""
    return max(0.1, min(ttl_seconds / 4, longest))


class LeaseKeepalive:
    """Renews a lease from a thread of its own, so that a busy event loop cannot let it run out.

    A ``Conflict`` means that the lease is lost: the job is over, or another worker has it. Then
    ``on_lost`` is called on the event loop and the renewals end. Any other failure is logged, and
    the next renewal follows as usual. ``each_time`` runs after every renewal, also a failed one.
    """

    def __init__(
        self,
        job_id: str,
        renew: Callable[[], object],
        *,
        every: float,
        on_lost: Callable[[], object],
        each_time: Callable[[], object] | None = None,
    ) -> None:
        self.lost = False
        self._job_id = job_id
        self._steps = [renew] if each_time is None else [renew, each_time]
        self._every = every
        self._on_lost = on_lost
        self._loop = asyncio.get_running_loop()
        self._stopped = threading.Event()
        # As with asyncio.to_thread, the thread sees the context of its creator: whose job this is.
        self._thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(self._run,),
            name=f"lease-{job_id}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.wait(self._every):
            for step in self._steps:
                try:
                    step()
                except Conflict:
                    self.lost = True
                    with contextlib.suppress(RuntimeError):  # the loop is closed
                        self._loop.call_soon_threadsafe(self._on_lost)
                    return
                except Exception:
                    logger.warning(
                        "A lease was not renewed. The next try follows.",
                        extra={"job_id": self._job_id},
                        exc_info=True,
                    )

    async def stop(self) -> None:
        """Wait for a renewal under way, so that it does not come after the release of the lease."""
        self._stopped.set()
        await asyncio.to_thread(self._thread.join, _STOP_SECONDS)
