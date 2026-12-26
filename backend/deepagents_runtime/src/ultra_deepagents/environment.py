"""Numbers that an operator sets for the image services. A service reads them when it starts."""

from __future__ import annotations

import os

__all__ = ["env_int"]


def env_int(name: str, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    """The number in the variable ``name``, or ``default`` if the variable is missing or blank.

    A value that cannot be right ends the start, and the message names the variable.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum or (maximum is not None and value > maximum):
        limits = f"at least {minimum}" if maximum is None else f"from {minimum} to {maximum}"
        raise ValueError(f"{name} must be a whole number, {limits}")
    return value
