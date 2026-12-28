"""The statuses of a run and the kinds of its events, as the control plane and the frontend know them.

backend/shared/run_contract.json is the common list, and a test on each side compares its names with it.
"""

from __future__ import annotations

from enum import StrEnum


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_FOR_INPUT = "waiting_for_input"
    WAITING_FOR_TASK = "waiting_for_task"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"


# A run with one of these is over, and its status never changes again.
FINISHED_STATUSES = frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELED})


class EventKind(StrEnum):
    """What the worker reports about a run. The control plane adds events of its own."""

    RUN_STARTED = "run.started"
    RUN_RESUMED = "run.resumed"
    RUN_HEARTBEAT = "run.heartbeat"
    RUN_TOKEN_USAGE = "run.token_usage"
    RUN_WORKER_SKIPPED = "run.worker_skipped"
    RUN_COMPLETED = "run.completed"
    RUN_FAILED = "run.failed"
    RUN_CANCELED = "run.canceled"
    MESSAGE_DELTA = "message.delta"
    SUBAGENT_MESSAGE_DELTA = "subagent.message.delta"
    TOOL_CALL_STARTED = "tool_call.started"
    TOOL_CALL_PROGRESS = "tool_call.progress"
    TOOL_CALL_COMPLETED = "tool_call.completed"
    TOOL_CALL_FAILED = "tool_call.failed"
    ARTIFACT_CREATED = "artifact.created"
    TRACE_MESSAGE_DELTA = "trace.message.delta"
    TRACE_REASONING_DELTA = "trace.reasoning.delta"
    TRACE_MODEL_PROMPT = "trace.model.prompt"
    TRACE_MODEL_STALLED = "trace.model.stalled"
    TRACE_MODEL_TERMINAL = "trace.model.terminal"
    TRACE_HISTORY_QUARANTINED = "trace.history.quarantined"


# After one of these the control plane stores no further event of the run.
ENDING_EVENTS = frozenset({EventKind.RUN_COMPLETED, EventKind.RUN_FAILED, EventKind.RUN_CANCELED})
