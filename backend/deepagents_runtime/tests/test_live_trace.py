"""The live trace: what it asks of Ultra, what it tells about a run, and what it finds wrong."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from deepagents import create_deep_agent
from fake_agent import BARE_RUN, Published, ScriptedModel, run_of
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from live_trace import conversation
from live_trace.__main__ import main, parser
from live_trace.checks import (
    autonomy_problems,
    delegation_problems,
    thread_problems,
    turn_problems,
)
from live_trace.client import Record, UltraClient
from live_trace.conversation import Conversation
from live_trace.summary import linked_artifact_ids, summarize_run
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run import events
from ultra_deepagents.run.turn import take_turn

REPOSITORY = Path(__file__).resolve().parents[3]


@dataclass
class FakeRun:
    """Each look at the run shows one step more. It is over with the last one."""

    answer: str = "Done."
    steps: Sequence[Sequence[Record]] = ((),)
    artifacts: Sequence[Record] = ()
    looks: int = 0


class FakeUltra:
    """Answers as the control plane does, with at most two events at a time."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *runs: FakeRun) -> None:
        self.runs = {f"run-{number}": run for number, run in enumerate(runs, start=1)}
        self.contents: dict[str, bytes] = {}
        self.requests: list[httpx.Request] = []
        self._chat: list[Record] = []
        client = httpx.Client(transport=httpx.MockTransport(self._answer))
        monkeypatch.setattr("ultra_deepagents.control_plane._http", lambda: client)

    def sent(self, path: str) -> list[Any]:
        """The JSON bodies that were sent to this address."""
        return [json.loads(r.content) for r in self.requests if r.url.path == path and r.content]

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        match request.method, *request.url.path.split("/")[2:]:
            case "POST", "uploads":
                body: Any = {"uploaded": [{"file_id": "file-1"}]}
            case "POST", "threads":
                body = {"thread_id": "thread-1"}
            case "POST", "threads", _, "runs":
                run_id = f"run-{len(self.sent(request.url.path))}"
                body = {"run_id": run_id}
                question = json.loads(request.content)["goal"]
                self._chat += [
                    {"role": "user", "run_id": run_id, "content": question},
                    {"role": "assistant", "run_id": run_id, "content": self.runs[run_id].answer},
                ]
            case "GET", "threads", _:
                body = {"title": "Leaf", "latest_run_id": self._chat[-1]["run_id"]}
            case "GET", "threads", _, "messages":
                body = {"messages": self._chat}
            case "GET", "runs", run_id:
                run = self.runs[run_id]
                run.looks += 1
                over = run.looks >= len(run.steps)
                body = {"run_id": run_id, "goal": "", "status": "succeeded" if over else "running"}
                body |= {"response_text": run.answer} if over else {}
            case "GET", "runs", run_id, "events":
                run = self.runs[run_id]
                happened = [event for step in run.steps[: run.looks] for event in step]
                after = int(request.url.params["after_sequence"])
                numbered = [{**event, "sequence": n} for n, event in enumerate(happened, start=1)]
                body = {"events": numbered[after : after + 2]}
            case "GET", "runs", run_id, "artifacts":
                body = {"artifacts": self.runs[run_id].artifacts}
            case "GET", "artifacts", artifact_id, "download" if artifact_id in self.contents:
                return httpx.Response(200, content=self.contents[artifact_id])
            case _:
                return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json=body)


class Clock:
    """Time that passes only while somebody waits."""

    now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conversation, "time", Clock())


def _conversation() -> Conversation:
    client = UltraClient("http://control.test", timeout=5, sign_in={})
    return Conversation(client, timeout_seconds=60, poll_seconds=1, check_downloads=True)


def _turn(
    answer: str,
    *tools: str,
    saved: Sequence[str] = (),
    status: str = "succeeded",
    more_events: Sequence[Record] = (),
) -> Record:
    """The summary of a run that used these tools and saved files of these kinds."""
    return summarize_run(
        {"run_id": "run-1", "goal": "", "status": status, "response_text": answer},
        [*(events.tool_call(name, "started", {}) for name in tools), *more_events],
        [{"artifact_id": f"artifact_{kind}", "kind": kind} for kind in saved],
    )


SILENCE = events.notice(
    "model_stream_recovery",
    "Go on.",
    level="warning",
    reason="model_stream_idle",
    recovery_index=1,
    timeout_seconds=240,
)


def test_each_question_goes_out_with_the_chat_so_far(monkeypatch, tmp_path):
    photo = tmp_path / "leaf.png"
    photo.write_bytes(b"pixels")
    ultra = FakeUltra(monkeypatch, FakeRun("It is green."), FakeRun("It has a spot."))

    trace = _conversation().hold(
        ["What colour is it?", "What else?"],
        title="Leaf",
        files=[photo],
        workflow_hint_id="pro_mode",
    )

    upload = ultra.requests[0].content
    assert b'name="files"; filename="leaf.png"' in upload
    assert b"pixels" in upload
    assert ultra.sent("/v2/threads") == [{"title": "Leaf"}]
    question = {"role": "user", "content": "What colour is it?"}
    given = {"file_ids": ["file-1"], "workflow_hint": {"id": "pro_mode", "source": "live_trace"}}
    assert ultra.sent("/v2/threads/thread-1/runs") == [
        {"goal": "What colour is it?", "messages": [question], **given},
        {
            "goal": "What else?",
            "messages": [
                question,
                {"role": "assistant", "content": "It is green."},
                {"role": "user", "content": "What else?"},
            ],
            **given,
        },
    ]
    assert [turn["response_text"] for turn in trace["turns"]] == ["It is green.", "It has a spot."]
    assert trace["thread"] == {
        "thread_id": "thread-1",
        "title": "Leaf",
        "latest_run_id": "run-2",
        "messages": [
            {"role": "user", "run_id": "run-1", "characters": 18},
            {"role": "assistant", "run_id": "run-1", "characters": 12},
            {"role": "user", "run_id": "run-2", "characters": 10},
            {"role": "assistant", "run_id": "run-2", "characters": 14},
        ],
    }
    assert list(thread_problems(trace["turns"], trace["thread"])) == []


def test_a_run_is_followed_to_its_last_event(monkeypatch):
    figure = events.artifact_created(artifact_id="a", path="leaf.png", title="Leaf", payload={})
    run = FakeRun(
        steps=[
            [{"event_kind": "run.accepted", "payload": {}}],
            [events.run_started(BARE_RUN), events.tool_call("execute", "started", {})],
            [SILENCE, events.message_delta("It is ")],
            [events.message_delta("green."), figure, events.run_completed("It is green.")],
        ]
    )
    FakeUltra(monkeypatch, run)

    (turn,) = _conversation().hold(["What colour is it?"], title="Leaf")["turns"]

    assert turn["event_counts"] == {
        "artifact.created": 1,
        "message.delta": 2,
        "run.accepted": 1,
        "run.completed": 1,
        "run.started": 1,
        "tool_call.started": 1,
        "trace.message.delta": 1,
    }
    assert {name: value for name, value in turn.items() if name.endswith("_ms")} == {
        "accepted_ms": 0.0,
        "first_event_ms": 0.0,
        "first_backend_event_ms": 1000.0,
        "first_tool_ms": 1000.0,
        "first_recovery_ms": 2000.0,
        "first_delta_ms": 2000.0,
        "first_artifact_ms": 3000.0,
        "terminal_ms": 3000.0,
    }


def test_the_files_of_a_run_and_those_in_its_answer_are_downloaded(monkeypatch):
    ultra = FakeUltra(
        monkeypatch,
        FakeRun(
            "See [the leaf](/v2/artifacts/a/download) and [the spot](/v2/artifacts/d/download).",
            artifacts=[{"artifact_id": "a"}, {"artifact_id": "b"}, {"artifact_id": "c"}],
        ),
    )
    ultra.contents = {"a": b"pixels", "b": b""}

    (turn,) = _conversation().hold(["Look at the leaf."], title="Leaf")["turns"]

    assert turn["broken_downloads"] == ["b", "c", "d"]


@pytest.mark.parametrize(
    "answer",
    [
        "[`download`](/v2/artifacts/artifact_run_1_leaf/download) or "
        "/v2/artifacts/artifact_run_1_spot/download]",
        "[`/v2/artifacts/artifact_...leaf/download`](/v2/artifacts/artifact_run_1_leaf/download) "
        "[`/v2/artifacts/artifact_…spot/download`](/v2/artifacts/artifact_run_1_spot/download)",
        "[`/v2/artifacts/artifact_run_1_leaf/download`](download) "
        "[`/v2/artifacts/artifact_run_1_spot/download`](download)",
    ],
)
def test_files_that_an_answer_links_to(answer):
    assert linked_artifact_ids(answer) == ["artifact_run_1_leaf", "artifact_run_1_spot"]


def test_summary_tells_what_the_agent_used_and_saved():
    turn = summarize_run(
        {"run_id": "run-1", "goal": "Plot it.", "status": "succeeded", "response_text": "Done."},
        [
            events.tool_call("read_file", "started", {"file_path": "/skills/plots/SKILL.md"}),
            events.tool_call("read_file", "completed", {"output_preview": "Use few colours."}),
            events.tool_call("execute", "started", {"command": "python plot.py"}),
            SILENCE,
        ],
        [
            {
                "artifact_id": "artifact_plot",
                "kind": "figure",
                "path": "plot.png",
                "mime_type": "image/png",
                "size_bytes": 123,
                "storage_uri": "file:///srv/plot.png",
            }
        ],
    )

    assert turn == {
        "run_id": "run-1",
        "goal": "Plot it.",
        "status": "succeeded",
        "response_text": "Done.",
        "tool_names": ["read_file", "execute"],
        "skills_read": ["plots"],
        "helpers": {},
        "host_paths": [],
        "idle_recovery_count": 1,
        "event_counts": {
            "tool_call.completed": 1,
            "tool_call.started": 2,
            "trace.message.delta": 1,
        },
        "artifacts": [
            {
                "artifact_id": "artifact_plot",
                "kind": "figure",
                "path": "plot.png",
                "mime_type": "image/png",
                "size_bytes": 123,
            }
        ],
    }


@pytest.mark.parametrize(
    ("tool_name", "answer", "paths"),
    [
        (
            "artifact_manifest",
            {"workspace_root": "/workspace", "prior_artifacts": [{"path": "outputs/tmp/a.csv"}]},
            [],
        ),
        (
            "stage_uploaded_files_for_analysis",
            {"staged_files": [{"staged_path": "/workspace/staged_uploads/file-1/a.csv"}]},
            [],
        ),
        (
            "stage_artifact_for_analysis",
            {"source_path": "/data/a.csv", "staged_path": "/home/ultra/workspace/a.csv"},
            ['"source_path": "/data/a.csv', "/home/ultra/workspace/a.csv"],
        ),
        ("stage_artifact_for_analysis", {"uri": "file:///srv/a.csv"}, ["file:///srv/a.csv"]),
        ("execute", "Saved /tmp/a.csv", []),
    ],
)
def test_summary_names_the_paths_of_the_server_that_the_agent_was_told(tool_name, answer, paths):
    payload = {"output_preview": json.dumps(answer)}

    turn = _turn("Done.", more_events=[events.tool_call(tool_name, "completed", payload)])

    assert turn["host_paths"] == [f"{tool_name}: {path}" for path in paths]


def test_problems_of_turns():
    short = _turn("Not much.", saved=["figure"]) | {"broken_downloads": ["artifact_figure"]}
    failed = _turn("", status="failed")

    assert list(turn_problems([short, failed], min_artifacts=2, min_response_chars=50)) == [
        "turn 1 (run-1): the answer has only 9 of 50 characters",
        "turn 1 (run-1): the run saved only 1 of 2 files",
        "turn 1 (run-1): artifact_figure cannot be downloaded",
        "turn 2 (run-1): the run ended with the status failed",
        "turn 2 (run-1): the answer has only 0 of 50 characters",
        "turn 2 (run-1): the run saved only 0 of 2 files",
    ]
    assert list(turn_problems([short], min_artifacts=1, min_response_chars=9)) == [
        "turn 1 (run-1): artifact_figure cannot be downloaded"
    ]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "Built a reproducible sklearn pipeline with metrics, ROC curves, a confusion matrix, "
            "and saved artifacts.",
            "This report compares the models. It states their limitations and recommends the "
            "next experiments.",
        ),
        (
            "The figure shows \\(y = x^2\\) at \\(x = 0, 1, 2, 3, 4, 5\\). The code and the plot "
            "are saved.",
            "I changed the prior code to \\(y = x^3\\), which grows from 0 to 125.",
        ),
    ],
)
def test_an_agent_that_works_on_its_own_has_no_problems(first, second):
    turns = [
        _turn(first, "write_file", "execute", saved=["code", "figure"]),
        _turn(second, "stage_artifact_for_analysis", "write_file", saved=["report"]),
    ]

    assert list(autonomy_problems(turns)) == []


def test_problems_of_an_agent_that_only_talks():
    turns = [_turn("I can do this.", more_events=[SILENCE]), _turn("Done.", saved=["code"])]

    assert list(autonomy_problems(turns)) == [
        "the agent ran no code",
        "the agent worked with no file",
        "a later turn did not look at the files of the earlier ones",
        "the agent did not save both its code and a result",
        "the answers do not explain an analysis",
        "the model went silent, and the worker had to ask again",
    ]


def test_the_events_of_a_run_show_what_a_helper_did():
    @tool
    def measure(length: int) -> str:
        """Measure a sample."""
        return f"{length} nm"

    def call(name: str, call_id: str, **args: Any) -> AIMessage:
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])

    analyst = {
        "name": "analyst",
        "description": "Measures samples.",
        "system_prompt": "Measure what you are asked to.",
        "tools": [measure],
        "model": ScriptedModel(
            answers=[
                call("measure", "call-2", length=42),
                AIMessage(
                    "It is 42 nm long.",
                    usage_metadata={"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
                ),
            ]
        ),
    }
    agent = create_deep_agent(
        ScriptedModel(
            answers=[
                call("task", "call-1", subagent_type="analyst", description="Measure it."),
                AIMessage("The sample is 42 nm long."),
            ]
        ),
        subagents=[analyst],
        context_schema=AgentRunContext,
        name="ultra-research-agent",
    )
    published = Published()
    asyncio.run(take_turn(run_of(agent, published), [{"role": "user", "content": "Measure it."}]))

    turn = _turn("The sample is 42 nm long.", more_events=published)

    assert turn["tool_names"] == ["task", "measure"]
    assert turn["helpers"] == {
        "analyst": {"tool_names": ["measure"], "text_count": 1, "model_call_count": 1}
    }
    assert list(delegation_problems([turn])) == []


def test_problems_of_an_agent_that_does_not_delegate():
    path = {"output_preview": "Staged /srv/uploads/a.csv"}
    staged = events.tool_call("stage_artifact_for_analysis", "completed", path)

    assert list(delegation_problems([_turn("Done.", more_events=[staged, SILENCE])])) == [
        "no event shows that a helper wrote a text",
        "no event shows that a helper used a tool",
        "no event shows that a helper asked its model",
        "the agent was told a path of the server: stage_artifact_for_analysis: /srv/uploads/a.csv",
        "the model went silent, and the worker had to ask again",
    ]


def test_problems_of_a_stored_chat():
    chat = {
        "latest_run_id": "run-9",
        "messages": [
            {"role": "user", "run_id": "run-1", "characters": 12},
            {"role": "tool", "run_id": "run-9", "characters": 0},
        ],
    }

    assert list(thread_problems([_turn("Done.")], chat)) == [
        "the stored chat has the messages [('user', 'run-1'), ('tool', 'run-9')], "
        "not [('user', 'run-1'), ('assistant', 'run-1')]",
        "a message of the stored chat is empty",
        "the latest run of the stored chat is run-9",
    ]


def test_the_command_prints_the_trace_and_its_problems(monkeypatch, capsys):
    monkeypatch.setenv("ULTRA_LIVE_TRACE_COOKIE", "session=1")
    monkeypatch.setenv("ULTRA_LIVE_TRACE_AUTHORIZATION", "Bearer 1")
    ultra = FakeUltra(monkeypatch, FakeRun("Fine."), FakeRun("Done."))

    assert main(["--prompt", "Hello?", "--require-thread-quality"]) == 0
    assert json.loads(capsys.readouterr().out)["issues"] == []
    assert {(r.headers["Cookie"], r.headers["Authorization"]) for r in ultra.requests} == {
        ("session=1", "Bearer 1")
    }

    assert main(["--prompt", "Hello?", "--min-artifacts", "1"]) == 2
    trace = json.loads(capsys.readouterr().out)
    assert [turn["response_text"] for turn in trace["turns"]] == ["Done."]
    assert trace["issues"] == ["turn 1 (run-2): the run saved only 0 of 1 files"]


def test_the_command_says_why_there_is_no_trace(monkeypatch, capsys):
    FakeUltra(monkeypatch, FakeRun(steps=[()] * 9))

    assert main(["--prompt", "Hello?", "--timeout", "5"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "error": "run run-1 did not end within 5 s",
        "error_type": "TimeoutError",
    }


def test_the_make_targets_use_options_that_exist():
    makefile = (REPOSITORY / "Makefile").read_text(encoding="utf-8")
    targets = re.findall(r"^([\w-]+-live-smoke):", makefile, re.MULTILINE)
    assert targets
    for target in targets:
        # With -n, make only prints the commands. Within another make it would print its folder too.
        printed = subprocess.run(
            ["make", "-n", "--no-print-directory", target],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        with_defaults = re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", printed.replace("\\\n", " "))
        words = shlex.split(with_defaults)
        parser().parse_args(words[words.index("live_trace") + 1 :])
