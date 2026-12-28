"""How the process of a worker logs, stops and ends."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from typing import Any, NoReturn

logger = logging.getLogger(__name__)

_RECORD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def run_worker(main: Callable[[], Coroutine[Any, Any, None]]) -> NoReturn:
    """Run ``main`` until it ends or the process is told to stop, and end the process.

    SIGTERM and SIGINT cancel ``main``, so that its ``finally`` blocks give back what it holds. A
    second signal ends the process at once.
    """
    _configure_logging()
    asyncio.run(_run(main))


async def _run(main: Callable[[], Coroutine[Any, Any, None]]) -> NoReturn:
    loop = asyncio.get_running_loop()
    worker = asyncio.create_task(main())
    told_to_stop = False

    def stop(signum: int) -> None:
        logger.info("The worker stops.", extra={"signal": signal.Signals(signum).name})
        worker.cancel()

    def on_signal(signum: int, _frame: object) -> None:
        nonlocal told_to_stop
        if told_to_stop:
            os._exit(128 + signum)
        told_to_stop = True

    for signum in (signal.SIGTERM, signal.SIGINT):
        # The loop learns of a signal through a pipe, which also wakes it when it sleeps.
        loop.add_signal_handler(signum, stop, signum)
        # The second signal must also work while the loop is blocked.
        signal.signal(signum, on_signal)

    await asyncio.wait([worker])
    error = None if worker.cancelled() else worker.exception()
    if error is not None:
        logger.error("The worker has failed.", exc_info=error)
    # Threads that are still busy, with a conversion for example, cannot be stopped, and their jobs
    # have been given back. A normal exit would wait for them.
    logging.shutdown()
    os._exit(0 if error is None else 1)


class _JsonLines(logging.Formatter):
    """One line of JSON per record, with every field that was passed as ``extra``."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        line.update((k, v) for k, v in vars(record).items() if k not in _RECORD_FIELDS)
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonLines())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it reports every request
