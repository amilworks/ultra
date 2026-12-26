"""Tells the trace what a model call was given: counts and names, never text."""

from __future__ import annotations

import contextlib
from typing import Any

from ultra_deepagents.trace_lens_inputs import (
    TraceLensInputCallback,
    attach_trace_lens_metadata,
)


class InputTrace:
    """Adds the description of a model call's input to its usage event. No failure here counts."""

    def __init__(self, agent_configuration: dict[str, Any], *, enabled: bool) -> None:
        self._agent_configuration = agent_configuration
        self.callbacks: list[TraceLensInputCallback] = []
        if enabled:
            with contextlib.suppress(Exception):
                self.callbacks.append(TraceLensInputCallback())

    def describe(self, usage_event: dict[str, Any], metadata: dict[str, Any], call_id: str) -> None:
        for callback in self.callbacks:
            call = callback.take_exact_match(metadata, logical_call_id=call_id)
            if call is None:
                return
            with contextlib.suppress(Exception):
                if attach_trace_lens_metadata(
                    usage_event,
                    logical_model_input=call,
                    agent_configuration=self._agent_configuration or None,
                ):
                    self._agent_configuration = {}  # one event of the turn has it

    def close(self) -> None:
        for callback in self.callbacks:
            callback.clear()
