"""What the user still sends while the run is about to finish."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from ultra_deepagents.run.setup import Run
from ultra_deepagents.steering import (
    steer_ids_in_messages,
    steer_injection_content,
    steer_message_id,
)


@dataclass(frozen=True)
class LateSteer:
    steer_id: str
    text: str
    # As the agent reads it. It has the ID of the steer, by which the graph knows its copies.
    message: dict[str, Any]


async def take_late_steers(run: Run, messages: list[dict[str, Any]]) -> list[LateSteer]:
    """Accept no more steers for the run, and return those that the agent has not read yet.

    So an accepted steer cannot get lost: the agent read it during the run, or it gets it now.
    """
    if run.steering is None:
        return []
    pending = await run.steering.close_barrier() or []
    # One without an ID counts as read: nothing could keep it from being given twice.
    read = steer_ids_in_messages(messages) | {""}
    new = [steer for steer in pending if steer_message_id(steer) not in read]
    if not new:
        # The agent has read them all, and only the receipts were lost.
        for steer in pending:
            await run.steering.ack(_steer_id(steer))
    # Each can have files to copy.
    return [await asyncio.to_thread(_late_steer, run, steer) for steer in new]


def _late_steer(run: Run, steer: dict[str, Any]) -> LateSteer:
    content = steer_injection_content(
        steer, context=run.context, upload_roots=run.settings.rarespot_upload_roots
    )
    message = {"role": "user", "content": content, "id": steer_message_id(steer)}
    return LateSteer(_steer_id(steer), str(steer.get("content") or ""), message)


def _steer_id(steer: dict[str, Any]) -> str:
    return str(steer.get("steer_id") or "")
