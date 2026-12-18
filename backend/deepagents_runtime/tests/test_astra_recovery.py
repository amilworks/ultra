"""Astra commentary must not become the persisted answer when a run recovers.

Stall recovery and completion-guard continuations stitch earlier attempts into
the terminal answer. These tests drive run_job through the real create_agent
graph and the real langchain-openai serializers against mocked HTTP streams,
except the completion-guard case, which uses a scripted agent, and the
progress-stall case, which streams one scripted attempt. No network.
"""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from ultra_deepagents import runner
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.model import build_chat_model
from ultra_deepagents.progress_guard import ProgressStallDetector
from ultra_deepagents.runner import run_job
from ultra_deepagents.schemas import RunJobEnvelope

ASTRA = "gpt-6.3-astra"
QUESTION = "How many rows?"
ANSWER = "There are 17 rows."


def _settings(monkeypatch, tmp_path, *, model=ASTRA, base_url="https://api.openai.com/v1"):
    for name in ("ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID", "ULTRA_DEEPAGENTS_MODEL_MAX_INPUT_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_MODEL", model)
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    return replace(
        RuntimeSettings.from_env(),
        workspace_root=str(tmp_path / "work"),
        artifact_root=str(tmp_path / "artifacts"),
        title_generation_enabled=False,
        model_stream_idle_timeout_seconds=5.0,
        model_output_idle_timeout_seconds=0.5,
        model_stream_idle_max_recoveries=1,
    )


def _response(items, status="completed"):
    return {
        "object": "response",
        "id": "resp_test",
        "created_at": 1,
        "status": status,
        "model": ASTRA,
        "output": items,
        "parallel_tool_calls": True,
        "tools": [],
        "tool_choice": "auto",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _sse(events, *, first_sequence=0):
    return "".join(
        f"event: {event['type']}\n"
        f"data: {json.dumps({**event, 'sequence_number': first_sequence + offset})}\n\n"
        for offset, event in enumerate(events)
    ).encode()


def _created():
    return {"type": "response.created", "response": {**_response([]), "status": "in_progress"}}


def _message(index, phase, text):
    """Stream events for one complete assistant message, plus the finished item."""
    item_id = f"msg_{index}"
    item = {"type": "message", "id": item_id, "role": "assistant", "phase": phase}
    done = {
        **item,
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    location = {"output_index": index, "content_index": 0, "item_id": item_id}
    events = [
        {
            "type": "response.output_item.added",
            "output_index": index,
            "item": {**item, "content": [], "status": "in_progress"},
        },
        {"type": "response.output_text.delta", **location, "delta": text},
        {"type": "response.output_text.done", **location, "text": text},
        {"type": "response.output_item.done", "output_index": index, "item": done},
    ]
    return events, done


def _function_call(index, name, arguments="{}"):
    call = {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": name}
    done = {**call, "arguments": arguments}
    events = [
        {
            "type": "response.output_item.added",
            "output_index": index,
            "item": {**call, "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": index,
            "item_id": call["id"],
            "delta": arguments,
        },
        {"type": "response.output_item.done", "output_index": index, "item": done},
    ]
    return events, done


def _event_stream(content):
    if isinstance(content, bytes):
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=content)
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=content)


def _answer():
    events, item = _message(0, "final_answer", ANSWER)
    return _event_stream(
        _sse([_created(), *events, {"type": "response.completed", "response": _response([item])}])
    )


def _commentary_then_tool_call():
    commentary, commentary_item = _message(0, "commentary", "I'll count the rows first.")
    call, call_item = _function_call(1, "count_rows")
    completed = {"type": "response.completed", "response": _response([commentary_item, call_item])}
    return _event_stream(_sse([_created(), *commentary, *call, completed]))


class _PreambleThenSilence(httpx.AsyncByteStream):
    """A commentary preamble starts streaming, then the provider goes silent."""

    def __init__(self, preamble: str) -> None:
        item = {
            "type": "message",
            "id": "msg_0",
            "role": "assistant",
            "phase": "commentary",
            "content": [],
            "status": "in_progress",
        }
        self.head = _sse(
            [
                _created(),
                {"type": "response.output_item.added", "output_index": 0, "item": item},
                {
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_0",
                    "delta": preamble,
                },
            ]
        )

    async def __aiter__(self):
        yield self.head
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        pass


class _PreambleThenSlowToolArguments(httpx.AsyncByteStream):
    """A healthy stream: commentary, then function_call arguments that trickle in."""

    async def __aiter__(self):
        commentary, commentary_item = _message(0, "commentary", "I'll count the rows.")
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "count_rows",
            "arguments": "",
        }
        head = [
            _created(),
            *commentary,
            {"type": "response.output_item.added", "output_index": 1, "item": call},
        ]
        yield _sse(head)
        sequence = len(head)
        arguments = ""
        for piece in ['{"', "note", '": "', "a", "b", "c", "d", '"}']:
            await asyncio.sleep(0.2)
            arguments += piece
            delta = {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": "fc_1",
                "delta": piece,
            }
            yield _sse([delta], first_sequence=sequence)
            sequence += 1
        done = {**call, "arguments": arguments}
        tail = [
            {"type": "response.output_item.done", "output_index": 1, "item": done},
            {"type": "response.completed", "response": _response([commentary_item, done])},
        ]
        yield _sse(tail, first_sequence=sequence)

    async def aclose(self) -> None:
        pass


@pytest.fixture(scope="module", autouse=True)
def _warm_responses_stream(tmp_path_factory):
    # A process's first Responses stream pays one-time costs: lazy openai
    # imports and pydantic building the Responses event models. Pay them here,
    # outside the 0.5 s model-output watchdog that each attempt's initial
    # values event arms; otherwise, on a loaded machine, the first test can
    # stall before its commentary preamble streams.
    with pytest.MonkeyPatch.context() as patch:
        settings = _settings(patch, tmp_path_factory.mktemp("warm"))

        async def respond(_transport, _request):
            return _answer()

        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)

        async def drain():
            async for _chunk in build_chat_model(settings).astream(QUESTION):
                pass

        asyncio.run(drain())


def _run(settings, monkeypatch, responses, *, tools=()):
    requests = []

    async def respond(_transport, request):
        requests.append(json.loads(request.content))
        return responses[len(requests) - 1]()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    graph = create_agent(model=build_chat_model(settings), tools=list(tools))
    published = []

    async def publish(event):
        published.append(event)

    job = RunJobEnvelope(
        run_id="run-astra-recovery",
        thread_id="thread-astra-recovery",
        user_id="researcher-1",
        goal=QUESTION,
        messages=[{"role": "user", "content": QUESTION}],
    )
    result = asyncio.run(
        asyncio.wait_for(
            run_job(job, settings, publish_event=publish, agent_factory=lambda *_a, **_k: graph),
            timeout=20,
        )
    )
    assert published[-1]["event_kind"] == "run.completed"
    assert published[-1]["payload"]["response_text"] == result
    return result, published, requests


def _stall_scopes(events):
    return [
        event["payload"]["idle_scope"]
        for event in events
        if event["event_kind"] == "trace.model.stalled"
    ]


def _streamed(events):
    return "".join(
        event["payload"]["text"] for event in events if event["event_kind"] == "message.delta"
    )


@tool
def count_rows(note: str = "") -> str:
    """Count the rows in the table."""
    return "rows=17"


def test_stall_in_first_model_call_persists_only_the_answer(monkeypatch, tmp_path):
    # The values snapshot holds no assistant message yet, so only the stream
    # shows that the preamble was commentary.
    settings = _settings(monkeypatch, tmp_path)
    result, events, requests = _run(
        settings,
        monkeypatch,
        [lambda: _event_stream(_PreambleThenSilence("I'll load the table first.")), _answer],
    )
    assert _stall_scopes(events) == ["model_output"]
    assert len(requests) == 2
    assert result == ANSWER
    # Commentary still streams live; it is only kept out of the persisted answer.
    assert _streamed(events) == f"I'll load the table first.{ANSWER}"


def test_stall_after_a_tool_call_persists_only_the_answer(monkeypatch, tmp_path):
    settings = _settings(monkeypatch, tmp_path)
    result, events, requests = _run(
        settings,
        monkeypatch,
        [
            _commentary_then_tool_call,
            lambda: _event_stream(_PreambleThenSilence("Next I will plot the histogram.")),
            _answer,
        ],
        tools=[count_rows],
    )
    assert any(
        event["event_kind"] == "tool_call.completed"
        and event["payload"]["tool_name"] == "count_rows"
        for event in events
    )
    assert _stall_scopes(events) == ["model_output"]
    assert len(requests) == 3
    assert result == ANSWER


def test_stall_while_tool_arguments_stream_persists_only_the_answer(monkeypatch, tmp_path):
    # Streamed function_call arguments do not count as model output, so slow
    # arguments after a commentary preamble trip the model-output watchdog on a
    # healthy stream. If that changes, this scenario no longer stalls.
    settings = _settings(monkeypatch, tmp_path)
    result, events, requests = _run(
        settings,
        monkeypatch,
        [lambda: _event_stream(_PreambleThenSlowToolArguments()), _answer],
        tools=[count_rows],
    )
    assert _stall_scopes(events) == ["model_output"]
    assert len(requests) == 2
    assert result == ANSWER


def test_chat_completions_stream_carries_no_response_phase(monkeypatch, tmp_path):
    # deepseek_v4 on vLLM: no phases, so the partial answer that streamed before
    # the stall is still kept, exactly as before Astra support.
    settings = _settings(
        monkeypatch, tmp_path, model="deepseek_v4", base_url="http://localhost:8001/v1"
    )
    observed = []
    detect = runner._stream_event_has_response_phase

    def spy(event):
        observed.append(detect(event))
        return observed[-1]

    monkeypatch.setattr(runner, "_stream_event_has_response_phase", spy)

    def chunk(delta, finish_reason=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        body = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "deepseek_v4",
            "choices": [choice],
        }
        return f"data: {json.dumps(body)}\n\n".encode()

    class PartialThenSilence(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield chunk({"role": "assistant", "reasoning_content": "Load it."})
            yield chunk({"content": "I'll load the table first."})
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            pass

    def answer():
        body = chunk({"role": "assistant", "content": ANSWER}) + chunk({}, "stop")
        return _event_stream(body + b"data: [DONE]\n\n")

    result, events, requests = _run(
        settings,
        monkeypatch,
        [lambda: _event_stream(PartialThenSilence()), answer],
    )
    assert "messages" in requests[0]  # Chat Completions, not Responses
    assert _stall_scopes(events) == ["model_output"]
    assert observed and not any(observed)
    assert result == f"I'll load the table first.\n\n{ANSWER}"


def test_stream_event_phase_detection_shapes():
    def v3(chunk):
        return {"method": "messages", "params": {"namespace": [], "data": [chunk, {}]}}

    start = {"event": "content-block-start", "index": 0}
    assert runner._stream_event_has_response_phase(
        v3({**start, "content": {"type": "text", "text": "", "phase": "commentary"}})
    )
    assert runner._stream_event_has_response_phase(
        v3({**start, "content": {"type": "text", "text": "", "phase": "final_answer"}})
    )
    phased_chunk = AIMessageChunk(content=[{"type": "text", "text": "", "phase": "commentary"}])
    assert runner._stream_event_has_response_phase(v3(phased_chunk))
    assert runner._stream_event_has_response_phase(
        {"event": "on_chat_model_stream", "data": {"chunk": phased_chunk}}
    )
    # Chat Completions and plain deltas carry no phase.
    for unphased in (
        v3({**start, "content": {"type": "text", "text": ""}}),
        v3({**start, "content": {"type": "reasoning", "reasoning": ""}}),
        v3({"event": "content-block-delta", "delta": {"type": "text-delta", "text": "17"}}),
        v3(AIMessageChunk(content="17")),
        v3(AIMessageChunk(content=[{"type": "text", "text": "17", "index": 0}])),
        {"event": "on_chat_model_stream", "data": {"chunk": SimpleNamespace(content="17")}},
        {"method": "values", "params": {"namespace": [], "data": {"messages": []}}},
    ):
        assert not runner._stream_event_has_response_phase(unphased)


def test_progress_stall_keeps_streamed_commentary_out_of_the_answer(tmp_path):
    # The progress guard ends this attempt before any values snapshot, so only
    # the streamed content-block-start shows that the text was commentary.
    def messages(chunk):
        return {"method": "messages", "params": {"namespace": [], "data": [chunk, {}]}}

    def execute(call_id):
        event = {"name": "execute", "run_id": call_id, "metadata": {}}
        return [
            {**event, "event": "on_tool_start", "data": {"input": {"command": "wc -l t.csv"}}},
            {**event, "event": "on_tool_end", "data": {"output": "17 t.csv"}},
        ]

    class RepeatingAgent:
        def astream_events(self, _payload, **_kwargs):
            async def events():
                block = {"type": "text", "text": "", "phase": "commentary"}
                yield messages({"event": "content-block-start", "index": 0, "content": block})
                delta = {"type": "text-delta", "text": "I'll count the rows again."}
                yield messages({"event": "content-block-delta", "index": 0, "delta": delta})
                for event in (*execute("call_1"), *execute("call_2")):
                    yield event

            return events()

    async def publish(_event):
        pass

    context = AgentRunContext(
        assistant_id="assistant-1",
        org_id="org-1",
        user_id="researcher-1",
        project_id="project-1",
        thread_id="thread-astra-progress",
        run_id="run-astra-progress",
        goal=QUESTION,
        workspace_root=str(tmp_path / "work"),
        artifact_root=str(tmp_path / "artifacts"),
    )
    with pytest.raises(runner.AgentProgressStalledError) as stalled:
        asyncio.run(
            runner._stream_agent_attempt(
                RepeatingAgent(),
                messages=[{"role": "user", "content": QUESTION}],
                context=context,
                sequencer=runner.RunEventSequencer(context.run_id),
                publish_event=publish,
                progress_detector=ProgressStallDetector(threshold=1),
            )
        )
    partial = stalled.value.partial_result
    assert partial.streamed_response_text == "I'll count the rows again."
    # Recovery replays response_text() as the attempt's answer.
    assert partial.response_text([]) == ""


def _values(messages):
    return {
        "type": "event",
        "method": "values",
        "params": {"namespace": [], "data": {"messages": messages}},
    }


class _CommentaryThenAnswerAgent:
    """The first attempt ends with commentary only; the continuation answers."""

    def __init__(self) -> None:
        self.calls = 0

    async def astream_events(self, payload, *, context=None, version=None, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            text, phase = "I'll draw the histogram next.", "commentary"
        else:
            text, phase = "The mean is 4.2.", "final_answer"
        user = payload["messages"][-1]["content"]
        yield {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(content=text)},
            "metadata": {},
        }
        yield _values(
            [
                HumanMessage(user),
                AIMessage(content=[{"type": "text", "text": text, "phase": phase}]),
            ]
        )


def test_completion_guard_continuation_persists_only_the_answer(tmp_path):
    goal = "Plot a histogram of the values and report the mean."
    agent = _CommentaryThenAnswerAgent()
    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model=ASTRA,
        workspace_root=str(tmp_path / "work"),
        artifact_root=str(tmp_path / "artifacts"),
        title_generation_enabled=False,
    )
    job = RunJobEnvelope(
        run_id="run-astra-guard",
        thread_id="thread-astra-guard",
        user_id="researcher-1",
        goal=goal,
        messages=[{"role": "user", "content": goal}],
    )
    published = []

    async def publish(event):
        published.append(event)

    result = asyncio.run(
        asyncio.wait_for(
            run_job(job, settings, publish_event=publish, agent_factory=lambda *_a, **_k: agent),
            timeout=10,
        )
    )
    guards = [event for event in published if event.get("node_name") == "completion_guard"]
    assert len(guards) == 1
    assert agent.calls == 2
    assert result == "The mean is 4.2."
    assert published[-1]["event_kind"] == "run.completed"
    assert published[-1]["payload"]["response_text"] == result
