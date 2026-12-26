"""What the loops of the queue workers share."""

from __future__ import annotations

import asyncio
import contextlib

from nats.aio.client import Client


async def hang_up(nc: Client) -> None:
    """Close the connection once the server has read everything, or after about two seconds.

    ``Client.drain`` also waits until every message is read, and a worker that stops reads no more.
    """
    with contextlib.suppress(Exception):
        if nc.is_connected:
            await nc.flush(timeout=1)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(nc.close(), timeout=1)
