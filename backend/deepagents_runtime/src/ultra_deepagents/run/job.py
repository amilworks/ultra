"""One run, from the job to its last event."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.checkpointing import DurableCheckpointer
from ultra_deepagents.model import (
    arm_thinking_fallback,
    build_chat_model,
    reset_thinking_fallback,
)
from ultra_deepagents.run import events
from ultra_deepagents.run.completion import missing_kinds
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.events import PublishEvent, RunEmitter, RunEventSequencer
from ultra_deepagents.run.finish import complete, deliver_answer
from ultra_deepagents.run.late_steers import take_late_steers
from ultra_deepagents.run.recovery import Fail, Finish, RunState, gives_up, next_step
from ultra_deepagents.run.request import reads_notes, starting_messages
from ultra_deepagents.run.setup import Run, has_begun, make_folders, set_up, write_profile
from ultra_deepagents.run.turn import TurnResult, take_turn
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.run_outputs import collect_output_artifacts
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.title_generation import ConversationTitle

logger = logging.getLogger(__name__)


async def run_job(
    job: RunJobEnvelope,
    settings: RuntimeSettings,
    *,
    publish_event: PublishEvent,
    agent_factory: Callable[..., Any] = build_research_agent,
    title_model_factory: Callable[[RuntimeSettings], Any] = build_chat_model,
    checkpointer: DurableCheckpointer | None = None,
    sequencer: RunEventSequencer | None = None,
    on_event_emission_ready: Callable[[], None] = lambda: None,
    user_profile: dict[str, Any] | None = None,
    prior_usage: dict[str, Any] | None = None,
    run_lease_worker_id: str = "",
    run_lease_token: str = "",
) -> str:
    """Do a run, send its events and return its answer.

    A worker with events of its own numbers them with the same ``sequencer``, and sends none
    before ``on_event_emission_ready``. After an interruption it gives the tokens that the run
    had used as ``prior_usage``.
    """
    workspace_dir, artifact_dir = await make_folders(job, settings)
    context = job.to_context(
        artifact_root=str(artifact_dir),
        workspace_root=str(workspace_dir),
        run_lease_worker_id=run_lease_worker_id,
        run_lease_token=run_lease_token,
    )
    write_profile(settings, context, user_profile)
    emit = RunEmitter(context, sequencer or RunEventSequencer(context.run_id), publish_event)
    messages, quarantined = starting_messages(job)
    title = ConversationTitle(
        context.run_id,
        settings,
        goal=job.goal,
        messages=messages,
        model_factory=title_model_factory,
    )
    private = reads_notes(job)
    if private:
        # A checkpoint would keep the text of the Notes. An interrupted run starts again instead.
        checkpointer = None

    async def announce() -> None:
        on_event_emission_ready()
        if quarantined:
            await emit.send(events.history_quarantined(quarantined))
        await emit.send(events.run_started(context))

    try:
        if checkpointer is None:
            await announce()
        run = await set_up(
            job,
            settings,
            context,
            emit,
            messages=messages,
            agent_factory=agent_factory,
            checkpointer=checkpointer,
        )
        resumes = False
        if checkpointer is not None:
            # No event goes out before this. The last event of a finished run can still be on
            # its way to the control plane, and another one would take its number.
            resumes = await has_begun(run, checkpointer)
            await announce()
        title.start()
        if resumes:
            await emit.send(events.run_resumed())
        state = RunState(messages, from_checkpoint=resumes, usage=TokenUsage.read(prior_usage))
        last_turn = await _take_turns(run, state)
        answer = await deliver_answer(run, state, last_turn)
    except (CheckpointReconciliationPendingError, asyncio.CancelledError):
        # The run is not over, or somebody else ends it.
        title.cancel()
        raise
    except Exception as error:
        title.cancel()
        await emit.send(events.run_failed(error, redacted=private))
        raise
    await complete(run, state, answer, title)
    return answer


async def _take_turns(run: Run, state: RunState) -> TurnResult:
    """Let the agent work until the run has all that was asked for, or may not go on."""
    # Another run may have left it on in this task.
    reset_thinking_fallback()
    while True:
        turn = await take_turn(run, None if state.from_checkpoint else state.messages)
        state.usage += turn.usage
        if not gives_up(state, turn, run.settings):
            await _look_at_outputs(run, state, turn)
        step = next_step(state, turn, run.settings)
        if isinstance(step, Finish):
            state.late_steers = await take_late_steers(run, state.messages)
            step = next_step(state, turn, run.settings)
        for notice in step.notices:
            await run.emit.send(notice)
        if isinstance(step, Fail):
            raise step.error
        if isinstance(step, Finish):
            if state.late_steers:
                logger.error(
                    "Steer barrier rounds exhausted; finishing with steers still pending.",
                    extra={"run_id": run.context.run_id, "count": len(state.late_steers)},
                )
            return turn
        if step.thinking_off:
            arm_thinking_fallback()
        state.go_on(step)


async def _look_at_outputs(run: Run, state: RunState, turn: TurnResult) -> None:
    state.outputs = await asyncio.to_thread(
        collect_output_artifacts,
        run.context,
        run.workspace_dir,
        run.artifact_dir,
        answer_text=turn.written_text,
    )
    state.missing = await asyncio.to_thread(missing_kinds, run, turn, state.outputs)
