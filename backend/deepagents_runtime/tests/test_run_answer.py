"""Regression tests for final-response extraction.

Pins the fix for the truncated-response incident: a turn shaped
``report -> write_todos (bookkeeping) -> short coda`` must persist the report,
not just the coda (previously only the last AIMessage / the post-tool stream
buffer survived, both of which held only the coda).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from fake_agent import (
    AgentCall,
    FakeAgent,
    answer,
    graph_state,
    text_delta,
    tool_finished,
    tool_started,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from ultra_deepagents.run.answer import choose_answer, link_artifact_paths, stitch_answers
from ultra_deepagents.run.job import run_job
from ultra_deepagents.run.stream_events import closing_text_of, new_text
from ultra_deepagents.run.turn import TurnResult
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

REPORT = "## Results\n\nThe full report body with figure links and analysis."
CODA = "The outputs are at the paths listed above."


def test_final_state_joins_report_and_coda_across_write_todos_dicts():
    state = {
        "messages": [
            {"role": "user", "content": "Write the report."},
            {"role": "assistant", "content": "Working on it."},
            {"role": "tool", "name": "execute", "content": "ok"},
            {"role": "assistant", "content": REPORT},
            {"role": "tool", "name": "write_todos", "content": "Updated todo list"},
            {"role": "assistant", "content": CODA},
        ]
    }
    assert closing_text_of(state) == f"{REPORT}\n\n{CODA}"


def test_final_state_joins_report_and_coda_across_write_todos_langchain():
    state = {
        "messages": [
            HumanMessage(content="Write the report."),
            AIMessage(content="Working on it.", tool_calls=[]),
            ToolMessage(content="ok", name="execute", tool_call_id="call-1"),
            AIMessage(content=REPORT),
            ToolMessage(content="Updated todo list", name="write_todos", tool_call_id="call-2"),
            AIMessage(content=CODA),
        ]
    }
    assert closing_text_of(state) == f"{REPORT}\n\n{CODA}"


def test_final_state_stops_at_substantive_tool_boundary():
    state = {
        "messages": [
            {"role": "user", "content": "Do the thing."},
            {"role": "assistant", "content": "Let me run the script first."},
            {"role": "tool", "name": "execute", "content": "script output"},
            {"role": "assistant", "content": CODA},
        ]
    }
    assert closing_text_of(state) == CODA


def test_final_state_single_assistant_message_unchanged():
    state = {
        "messages": [
            {"role": "user", "content": "Hello?"},
            {"role": "assistant", "content": "Hi there."},
        ]
    }
    assert closing_text_of(state) == "Hi there."


def test_final_state_trailing_bookkeeping_without_coda_keeps_report():
    state = {
        "messages": [
            {"role": "user", "content": "Write the report."},
            {"role": "assistant", "content": REPORT},
            {"role": "tool", "name": "write_todos", "content": "Updated todo list"},
        ]
    }
    assert closing_text_of(state) == REPORT


def test_final_state_empty_returns_empty():
    assert closing_text_of(None) == ""
    assert closing_text_of({"messages": []}) == ""


def test_only_whole_assistant_messages_are_published_as_text():
    def published(message) -> str:
        return new_text({"method": "messages", "params": {"namespace": [], "data": (message, {})}})

    assert published(AIMessage("answer")) == "answer"
    for message in (
        HumanMessage("private user request"),
        SystemMessage("private system rules"),
        ToolMessage("tool output", tool_call_id="tool-1"),
    ):
        assert published(message) == ""


def test_choose_response_prefers_fuller_post_tool_when_final_is_short_suffix():
    chosen = choose_answer(
        TurnResult(
            final_text=CODA,
            streamed_text=f"early narration {REPORT} {CODA}",
            text_after_tools=f"{REPORT}\n\n{CODA}",
        ),
        [],
    )
    assert chosen == f"{REPORT}\n\n{CODA}"


def test_choose_response_keeps_final_when_not_a_suffix():
    chosen = choose_answer(
        TurnResult(
            final_text="A distinct final answer.",
            streamed_text="something else entirely that is much longer",
            text_after_tools="something else entirely that is much longer",
        ),
        [],
    )
    assert chosen == "A distinct final answer."


def test_choose_response_keeps_final_when_comparable_length():
    final = f"{REPORT}\n\n{CODA}"
    chosen = choose_answer(
        TurnResult(final_text=final, streamed_text=final, text_after_tools=f"{REPORT} {CODA}"), []
    )
    assert chosen == final


def test_choose_response_empty_final_falls_back_in_priority_order():
    chosen = choose_answer(
        TurnResult(final_text="  ", streamed_text="full stream", text_after_tools="post tool text"),
        [],
    )
    assert chosen == "post tool text"
    chosen = choose_answer(
        TurnResult(final_text="", streamed_text="full stream", text_after_tools=""), []
    )
    assert chosen == "full stream"


def test_the_answers_of_all_turns_are_kept():
    assert stitch_answers([], "The answer.") == "The answer."
    assert stitch_answers(["The answer."], "Done: it has a title.") == (
        "The answer.\n\nDone: it has a title."
    )
    # The last turn often repeats what an earlier one said.
    assert stitch_answers(["The answer.", "A note."], "The answer. It has a title.") == (
        "A note.\n\nThe answer. It has a title."
    )
    assert stitch_answers(["The answer."], "") == "The answer."


def test_the_files_that_an_answer_names_become_links():
    answer_text = (
        "Download `/outputs/results/report.md` and `predictions.jsonl`; "
        "leave `/outputs/results/` as a directory reference and `report.md` ambiguous. "
        "[`predictions.jsonl`](https://example.test) is a link."
    )
    paths = {
        "artifact-run-report": "results/report.md",
        "artifact-run-predictions": "outputs/results/predictions.jsonl",
        "artifact-run-report-2": "other/report.md",
    }
    outputs = [
        {"payload": {"artifact_id": artifact_id, "path": path}}
        for artifact_id, path in paths.items()
    ]

    assert link_artifact_paths(answer_text, outputs) == (
        "Download [`/outputs/results/report.md`](/v2/artifacts/artifact-run-report/download) and "
        "[`predictions.jsonl`](/v2/artifacts/artifact-run-predictions/download); "
        "leave `/outputs/results/` as a directory reference and `report.md` ambiguous. "
        "[`predictions.jsonl`](https://example.test) is a link."
    )


def test_run_job_persists_report_across_trailing_write_todos(tmp_path: Path):
    """The exact turn shape of the truncated-response incident."""
    agent = FakeAgent(
        [
            text_delta(REPORT),
            tool_started("write_todos", "todos-1", {"todos": []}),
            tool_finished("todos-1", "Updated todo list"),
            text_delta(CODA),
            graph_state(
                HumanMessage("Write the report."),
                AIMessage(REPORT),
                ToolMessage("Updated todo list", name="write_todos", tool_call_id="todos-1"),
                AIMessage(CODA),
            ),
        ]
    )
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        title_generation_enabled=False,
    )
    job = RunJobEnvelope(
        run_id="run-1",
        thread_id="thread-1",
        user_id="researcher-1",
        goal="Write the report.",
        messages=[{"role": "user", "content": "Write the report."}],
    )
    published = []

    async def publish(event):
        published.append(event)

    asyncio.run(
        run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
    )

    completed = published[-1]
    assert completed["event_kind"] == "run.completed"
    response_text = completed["payload"]["response_text"]
    assert REPORT in response_text
    assert CODA in response_text
    tool_events = [e for e in published if e.get("event_type") == "tool_call"]
    assert [e["payload"]["tool_name"] for e in tool_events] == ["write_todos", "write_todos"]


ANALYSIS = (
    "## Scientific analysis\n\n"
    "The Lyapunov spectrum indicates chaotic dynamics across the full "
    "parameter sweep, with detailed per-regime interpretation."
)
GUARD_CODA = "Added the requested figure."


def test_run_job_keeps_earlier_attempt_answer_across_completion_guard(tmp_path: Path):
    """The first turn answers with a full analysis but forgets the requested figure;
    the next one saves it and replies with only the delta."""

    async def save_the_figure(call: AgentCall):
        Path(call.context.workspace_root, "lyapunov.png").write_bytes(b"\x89PNG\r\n\x1a\nspectrum")
        yield answer(GUARD_CODA)

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
        completion_max_continuations=1,
        title_generation_enabled=False,
    )
    goal = "Analyze the system dynamics and save a plot of the Lyapunov spectrum."
    job = RunJobEnvelope(
        run_id="run-1",
        thread_id="thread-1",
        user_id="researcher-1",
        goal=goal,
        messages=[{"role": "user", "content": goal}],
    )
    fake_agent = FakeAgent([answer(ANALYSIS)], save_the_figure)
    published = []

    async def publish(event):
        published.append(event)

    result = asyncio.run(
        run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
    )

    assert len(fake_agent.calls) == 2
    completed = published[-1]
    assert completed["event_kind"] == "run.completed"
    response_text = completed["payload"]["response_text"]
    # The UI must receive attempt 1's analysis AND attempt 2's delta, in order.
    assert ANALYSIS in response_text
    assert GUARD_CODA in response_text
    assert response_text.index(ANALYSIS) < response_text.index(GUARD_CODA)
    assert result == response_text
