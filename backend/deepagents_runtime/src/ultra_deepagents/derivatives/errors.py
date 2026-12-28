"""How a derivative job can fail.

The class tells the worker what to do with the job, the code tells an operator why. A code
can reach a client, so it never carries a path or the message of a library.
"""

from __future__ import annotations

import errno
import logging
import re

logger = logging.getLogger(__name__)

# How much of a failed program's output is worth keeping: the reason is at the end.
PROGRAM_OUTPUT_LIMIT = 2048

_TRANSIENT_IO_ERRNOS = frozenset(
    {
        errno.EAGAIN,
        errno.EBUSY,
        errno.EIO,
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
        errno.ENOSPC,
        errno.ESTALE,
        errno.ETIMEDOUT,
    }
)


class DerivativeJobError(RuntimeError):
    """Sanitized worker-visible failure with a stable, non-sensitive code."""

    def __init__(self, code: str) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            raise ValueError("invalid derivative failure code")
        self.code = code
        super().__init__(code)


class StaleDerivativeJobError(DerivativeJobError):
    """The queued catalog generation is no longer current; retire without a marker."""


class DeterministicDerivativeError(DerivativeJobError):
    """The same immutable source/spec will fail again; terminate and mark it."""


class TransientDerivativeError(DerivativeJobError):
    """A dependency or temporary runtime condition should be retried."""


def log_program_failure(program: str, status: int | None, output: str) -> None:
    """Say why a program that a job runs did not succeed.

    Only the log may know, because the output can name files on this server.
    """
    reason = output.strip()[-PROGRAM_OUTPUT_LIMIT:]
    logger.warning("%s failed (exit status %s): %s", program, status, reason)


def is_transient_io_error(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno in _TRANSIENT_IO_ERRNOS
