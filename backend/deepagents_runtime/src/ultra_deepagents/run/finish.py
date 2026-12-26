"""The end of a run: its answer, the files that belong to it, and the last event."""

from __future__ import annotations

from ultra_deepagents.run import events
from ultra_deepagents.run.answer import choose_answer, link_artifact_paths, stitch_answers
from ultra_deepagents.run.errors import AgentEmptyResponseError
from ultra_deepagents.run.recovery import RunState
from ultra_deepagents.run.request import needs_answer
from ultra_deepagents.run.setup import Run
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.title_generation import ConversationTitle


async def deliver_answer(run: Run, state: RunState, last_turn: TurnResult) -> str:
    """Send the files of the run, and put its answer together."""
    answer = choose_answer(last_turn, state.outputs)
    answer = stitch_answers(state.earlier_answers, answer)
    answer = link_artifact_paths(answer, state.outputs)
    for output in state.outputs:
        await run.emit.send(output)
    if needs_answer(run.job) and not answer.strip():
        raise AgentEmptyResponseError()
    return answer


async def complete(run: Run, state: RunState, answer: str, title: ConversationTitle) -> None:
    """Send the last event of the run."""
    # The title stays when the Notes are gone, so it must not come from what they say.
    found = await (title.result("", []) if run.reads_notes else title.result(answer, state.outputs))
    await run.emit.send(
        events.run_completed(
            answer,
            conversation_title=found.title,
            title_generation=found.to_payload(),
            usage=state.usage,
        )
    )
