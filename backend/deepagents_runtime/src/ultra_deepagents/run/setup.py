"""What a run works with."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.progress_guard import AttemptLedger, ProgressStallDetector
from ultra_deepagents.run.events import RunEmitter
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.steering import SteeringInbox


@dataclass(frozen=True)
class Run:
    """What stays the same from the first turn of a run to its answer."""

    job: RunJobEnvelope
    settings: RuntimeSettings
    context: AgentRunContext
    emit: RunEmitter
    agent: Any
    # The configuration of the agent's graph.
    config: dict[str, Any]
    # The run reads Notes: no text of a tool, a subagent or a thought leaves it.
    reads_notes: bool
    steering: SteeringInbox | None
    # Both look at the whole run, so that a model that goes on in circles in the next turn is found.
    stall_detector: ProgressStallDetector
    ledger: AttemptLedger
    # The image in which the sandbox runs commands.
    image_digest: str
    # What the agent was built with, for the trace; empty when it does not ask for that.
    agent_configuration: dict[str, Any]

    @property
    def workspace_dir(self) -> Path:
        return Path(self.context.workspace_root)

    @property
    def artifact_dir(self) -> Path:
        return Path(self.context.artifact_root)
