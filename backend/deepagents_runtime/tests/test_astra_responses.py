"""Exercise Ultra's hosted model through the real LangChain and OpenAI serializers."""

import asyncio
import json
import logging
from dataclasses import replace

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from ultra_deepagents import smoke
from ultra_deepagents.config import RuntimeSettings, is_astra_model
from ultra_deepagents.map_task import _result_text
from ultra_deepagents.model import (
    _model_request_options,
    build_builder_model,
    build_builder_worker_model,
    build_chat_model,
)
from ultra_deepagents.nats_worker import log_startup_model_misconfiguration
from ultra_deepagents.reasoning_stream import _chunk_reasoning_delta
from ultra_deepagents.runner import (
    AgentAttemptResult,
    _chunk_text,
    _finish_reason_from_final_state,
    _response_text_from_final_state,
    run_job,
)
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.title_generation import _build_title_model

ASTRA = "gpt-6.3-astra"


@pytest.fixture
def settings(monkeypatch):
    for name in (
        "ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID",
        "ULTRA_DEEPAGENTS_MODEL_MAX_INPUT_TOKENS",
        "ULTRA_DEEPAGENTS_TITLE_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    # Astra is opt-in: name it explicitly rather than relying on platform defaults.
    monkeypatch.setenv("OPENAI_MODEL", ASTRA)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    return RuntimeSettings.from_env()


def _response(items):
    return {
        "object": "response",
        "id": "resp_test",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": items,
        "parallel_tool_calls": True,
        "tools": [],
        "tool_choice": "auto",
        "usage": {
            "input_tokens": 12,
            "output_tokens": 8,
            "total_tokens": 20,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 3},
        },
    }


def _event_stream(events):
    chunks = []
    for sequence, event in enumerate(events):
        data = json.dumps({**event, "sequence_number": sequence})
        chunks.append(f"event: {event['type']}\ndata: {data}\n\n")
    return httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, content="".join(chunks).encode()
    )


def test_streamed_tool_call_replays_through_responses(settings, monkeypatch):
    calls = []
    reasoning = {"type": "reasoning", "id": "rs_test", "summary": []}
    progress = {
        "type": "message",
        "id": "msg_progress",
        "role": "assistant",
        "phase": "commentary",
        "content": [],
        "status": "in_progress",
    }
    lookup = {
        "type": "function_call",
        "id": "fc_test",
        "call_id": "call_test",
        "name": "lookup_value",
        "arguments": "",
    }
    answer = {
        "type": "message",
        "id": "msg_answer",
        "role": "assistant",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "17", "annotations": []}],
    }

    async def respond(_transport, request):
        assert str(request.url) == "https://api.openai.com/v1/responses"
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 2:
            interim = {
                **progress,
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "I have the result.", "annotations": []}
                ],
            }
            return httpx.Response(200, json=_response([interim, answer]))
        assert len(calls) == 1
        events = []

        def emit(event, **fields):
            events.append({"type": f"response.{event}", **fields})

        emit("created", response={**_response([]), "status": "in_progress"})
        emit("output_item.added", output_index=0, item=reasoning)
        emit(
            "reasoning_summary_part.added",
            output_index=0,
            summary_index=0,
            item_id="rs_test",
            part={"type": "summary_text", "text": ""},
        )
        emit(
            "reasoning_summary_text.delta",
            output_index=0,
            summary_index=0,
            item_id="rs_test",
            delta="Looking up the value.",
        )
        final_reasoning = {
            **reasoning,
            "summary": [{"type": "summary_text", "text": "Looking up the value."}],
        }
        # Like the real API, return replayable reasoning only when it was requested.
        if "reasoning.encrypted_content" in (body.get("include") or []):
            final_reasoning["encrypted_content"] = "opaque-test-state"
        emit("output_item.done", output_index=0, item=final_reasoning)
        emit("output_item.added", output_index=1, item=progress)
        emit(
            "output_text.delta",
            output_index=1,
            content_index=0,
            item_id=progress["id"],
            delta="Checking.",
        )
        emit(
            "output_text.done",
            output_index=1,
            content_index=0,
            item_id=progress["id"],
            text="Checking.",
        )
        final_progress = {
            **progress,
            "status": "completed",
            "content": [{"type": "output_text", "text": "Checking.", "annotations": []}],
        }
        emit("output_item.done", output_index=1, item=final_progress)
        emit("output_item.added", output_index=2, item=lookup)
        emit("function_call_arguments.delta", output_index=2, item_id=lookup["id"], delta="{}")
        final_call = {**lookup, "arguments": "{}"}
        emit("output_item.done", output_index=2, item=final_call)
        emit("completed", response=_response([final_reasoning, final_progress, final_call]))
        return _event_stream(events)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)

    @tool
    def lookup_value(index: int = 0) -> int:
        """Get a value from the selected row."""
        return 17 + index

    async def run():
        model = build_chat_model(settings).bind_tools([lookup_value])
        messages = [SystemMessage("Use the lookup tool."), HumanMessage("What is the value?")]
        chunks = [chunk async for chunk in model.astream(messages)]
        assert "".join(_chunk_text(chunk) for chunk in chunks) == "Checking."
        assert (
            "".join(_chunk_reasoning_delta(ChatGenerationChunk(message=c)) for c in chunks)
            == "Looking up the value."
        )
        assistant = message_chunk_to_message(sum(chunks[1:], chunks[0]))
        assert assistant.usage_metadata["total_tokens"] == 20
        assert assistant.usage_metadata["input_token_details"]["cache_read"] == 2
        assert assistant.usage_metadata["output_token_details"]["reasoning"] == 3
        result = lookup_value.invoke(assistant.tool_calls[0])
        assert isinstance(result, ToolMessage)
        messages.extend([assistant, result])
        final = await model.ainvoke(messages)
        assert _response_text_from_final_state({"messages": [*messages, final]}) == "17"

    asyncio.run(run())
    assert settings.model_provider_id == "openai"
    assert settings.model_max_input_tokens == 922_000
    for body in calls:
        assert body["model"] == "gpt-6.3-astra"
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert body["tools"][0]["strict"] is False
        assert (
            not {
                "messages",
                "extra_body",
                "chat_template_kwargs",
                "temperature",
                "top_p",
                "previous_response_id",
                "stream_options",
            }
            & body.keys()
        )
    history = calls[1]["input"]
    assert [i["type"] for i in history] == [
        "message",
        "message",
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
    ]
    assert history[2]["encrypted_content"] == "opaque-test-state"
    assert history[3]["phase"] == "commentary"
    assert history[4]["call_id"] == history[5]["call_id"] == "call_test"
    assert history[5]["output"] == "17"


@pytest.mark.parametrize(
    ("configured", "sent"),
    [
        # The default title budget is floored: Astra's cap also counts reasoning.
        (96, 256),
        (400, 400),
    ],
)
def test_title_uses_supported_low_effort_and_respects_budget(settings, configured, sent):
    assert settings.title_max_tokens == 96  # the shipped default the floor protects
    model = _build_title_model(replace(settings, title_max_tokens=configured), build_chat_model)
    body = model.bound._get_request_payload([HumanMessage("Title this.")], **model.kwargs)
    assert body["reasoning"] == {"effort": "low"}
    assert body["max_output_tokens"] == sent
    assert "extra_body" not in body


@pytest.mark.parametrize(
    ("name", "astra"),
    [
        (ASTRA, True),
        (f"{ASTRA}-2026-12-01", True),
        (f"{ASTRA}-mini", True),
        ("gpt-6.3-astral", False),
        ("gpt-6.3", False),
        ("deepseek_v4", False),
        ("", False),
        (None, False),
    ],
)
def test_astra_snapshot_names_share_the_transport(name, astra):
    assert is_astra_model(name) is astra
    assert bool(_model_request_options(name or "").get("use_responses_api")) is astra


def test_astra_variant_gets_the_transport_without_the_default_budget(settings, monkeypatch):
    # The 922k default describes gpt-6.3-astra; a variant can have a smaller window.
    monkeypatch.setenv("OPENAI_MODEL", f"{ASTRA}-mini")
    variant = RuntimeSettings.from_env()
    assert variant.model_max_input_tokens == 0
    model = build_chat_model(variant)
    assert model.use_responses_api and model.store is False
    assert model.include == ["reasoning.encrypted_content"]


def test_dated_astra_snapshot_gets_the_full_contract(settings, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", f"{ASTRA}-2026-12-01")
    snapshot = RuntimeSettings.from_env()
    assert snapshot.model_max_input_tokens == 922_000
    model = build_chat_model(snapshot)
    assert model.use_responses_api and model.store is False
    assert model.include == ["reasoning.encrypted_content"]
    title = _build_title_model(snapshot, build_chat_model)
    assert title.kwargs["reasoning"] == {"effort": "low"}


def test_platform_defaults_use_hosted_astra(monkeypatch):
    for name in (
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID",
        "ULTRA_DEEPAGENTS_MODEL_MAX_INPUT_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = RuntimeSettings.from_env()
    assert defaults.openai_base_url == "https://api.openai.com/v1"
    assert defaults.openai_model == ASTRA
    assert defaults.model_provider_id == "openai"
    assert defaults.openai_api_key == ""
    assert defaults.model_max_input_tokens == 922_000
    # No key: building fails before any request leaves the worker.
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_chat_model(defaults)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    model = build_chat_model(RuntimeSettings.from_env())
    assert model.use_responses_api and model.store is False


@pytest.mark.parametrize(
    ("configured", "expected"), [(None, "deepseek_v4"), ("gpt-oss-120b", "gpt-oss-120b")]
)
def test_self_hosted_endpoint_keeps_chat_completions(monkeypatch, configured, expected):
    for name in (
        "OPENAI_MODEL",
        "OPENAI_API_KEY",
        "ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID",
        "ULTRA_DEEPAGENTS_MODEL_MAX_INPUT_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8001/v1")
    if configured:
        monkeypatch.setenv("OPENAI_MODEL", configured)
    local = RuntimeSettings.from_env()
    # Pointing only the endpoint at a local server keeps the local default, so
    # that server is never sent the hosted model over /v1/responses.
    assert local.openai_model == expected
    assert local.model_provider_id == "openai-compatible"
    assert local.openai_api_key == "EMPTY"
    assert local.model_max_input_tokens == 0
    assert not build_chat_model(local).use_responses_api


@pytest.mark.parametrize("factory", [build_builder_model, build_builder_worker_model])
def test_inherited_builder_uses_astra_transport(settings, factory):
    model = factory(settings)
    assert model.model_name == "gpt-6.3-astra"
    assert model.use_responses_api and model.store is False


def test_responses_refusal_and_incomplete_reason_are_visible(settings, monkeypatch):
    def respond(_transport, request):
        body = _response(
            [
                {
                    "type": "message",
                    "id": "msg_refusal",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "Cannot help with that."}],
                }
            ]
        )
        body.update(status="incomplete", incomplete_details={"reason": "content_filter"})
        return httpx.Response(200, json=body)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    state = {"messages": [build_chat_model(settings).invoke("A test request.")]}
    assert _response_text_from_final_state(state) == "Cannot help with that."
    assert _finish_reason_from_final_state(state) == "content_filter"


def test_missing_hosted_credential_fails_before_request(settings):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_chat_model(replace(settings, openai_api_key=""))


def test_worker_startup_reports_missing_hosted_credential(settings, caplog):
    with caplog.at_level(logging.ERROR, logger="ultra_deepagents.nats_worker"):
        assert log_startup_model_misconfiguration(replace(settings, openai_api_key="")) is True
        assert log_startup_model_misconfiguration(settings) is False
        local = replace(
            settings,
            openai_base_url="http://localhost:8001/v1",
            openai_model="deepseek_v4",
            openai_api_key="",
        )
        assert log_startup_model_misconfiguration(local) is False
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "OPENAI_API_KEY" in errors[0].getMessage()
    assert "offline-test-only" not in caplog.text


def test_worker_startup_warns_when_the_hosted_model_targets_another_endpoint(settings, caplog):
    # Compose defaults the model on its own, so overriding only the base URL
    # leaves gpt-6.3-astra aimed at a server that probably does not serve it.
    elsewhere = replace(
        settings, openai_base_url="http://localhost:8001/v1", openai_api_key="local-test-key"
    )
    local_model = replace(elsewhere, openai_model="deepseek_v4")
    with caplog.at_level(logging.WARNING, logger="ultra_deepagents.nats_worker"):
        assert log_startup_model_misconfiguration(elsewhere) is True
        assert log_startup_model_misconfiguration(local_model) is False
        assert log_startup_model_misconfiguration(settings) is False
    records = [r for r in caplog.records if r.name == "ultra_deepagents.nats_worker"]
    assert [r.levelno for r in records] == [logging.WARNING]
    message = records[0].getMessage()
    assert ASTRA in message and "http://localhost:8001/v1" in message
    assert "ULTRA_MODEL_NAME" in message
    assert "local-test-key" not in caplog.text


def test_map_task_result_uses_the_final_answer(settings, monkeypatch):
    def respond(_transport, _request):
        answer = {
            "type": "message",
            "id": "msg_answer",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": "SUBAGENT ANSWER", "annotations": []}],
        }
        progress = {
            **answer,
            "id": "msg_progress",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Working.", "annotations": []}],
        }
        return httpx.Response(200, json=_response([progress, answer]))

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    ai = build_chat_model(settings).invoke("A delegated item.")
    assert isinstance(ai.content, list)
    assert _result_text({"messages": [HumanMessage("the task description"), ai]}) == (
        "SUBAGENT ANSWER"
    )
    with_tool = [HumanMessage("desc"), ToolMessage("raw tool output", tool_call_id="c"), ai]
    assert _result_text({"messages": with_tool}) == "SUBAGENT ANSWER"
    # A tool-call-only turn has no answer text; earlier string content still wins.
    tool_only = AIMessage(content=[{"type": "function_call", "name": "x", "arguments": "{}"}])
    assert _result_text({"messages": [HumanMessage("desc"), tool_only]}) == "desc"
    # Without a final_answer (e.g. an incomplete response) the commentary is the
    # item's last word; the tool output and the task prompt behind it are not.
    commentary_only = AIMessage(
        content=[
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "text", "text": "Still checking.", "phase": "commentary"},
        ]
    )
    with_commentary = [*with_tool[:2], commentary_only]
    assert _result_text({"messages": with_commentary}) == "Still checking."


def test_phased_response_text_falls_back_past_blank_answers():
    artifact = {"payload": {"title": "Plot", "kind": "figure", "path": "out/plot.png"}}
    blank = AgentAttemptResult(
        final_response_text="\n",
        streamed_response_text="Commentary.",
        post_tool_streamed_response_text="Commentary.",
        has_response_phase=True,
    )
    assert blank.response_text([artifact]).startswith("Saved durable outputs:")
    # Commentary never stands in for the answer here: recovery and continuation
    # prompts stitch this text into the persisted answer. Terminal assembly keeps
    # commentary only as a last resort (see the commentary-only graph test below).
    assert blank.response_text([]) == ""
    answered = replace(blank, final_response_text="17")
    assert answered.response_text([artifact]) == "17"


def _run_phased_graph(settings, monkeypatch, tmp_path, phased_items):
    async def respond(_transport, request):
        assert request.url.path == "/v1/responses"
        events = [
            {"type": "response.created", "response": {**_response([]), "status": "in_progress"}}
        ]
        items = []
        for index, (phase, text) in enumerate(phased_items):
            item = {"type": "message", "id": f"msg_{index}", "role": "assistant", "phase": phase}
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "content": [], "status": "in_progress"},
                }
            )
            location = {"output_index": index, "content_index": 0, "item_id": item["id"]}
            events.append({"type": "response.output_text.delta", **location, "delta": text})
            events.append({"type": "response.output_text.done", **location, "text": text})
            item.update(
                status="completed",
                content=[{"type": "output_text", "text": text, "annotations": []}],
            )
            items.append(item)
            events.append(
                {"type": "response.output_item.done", "output_index": index, "item": item}
            )
        if not json.loads(request.content).get("stream"):
            return httpx.Response(200, json=_response(items))
        events.append({"type": "response.completed", "response": _response(items)})
        return _event_stream(events)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    settings = replace(
        settings,
        workspace_root=str(tmp_path / "work"),
        artifact_root=str(tmp_path / "artifacts"),
        title_generation_enabled=False,
    )
    graph = create_agent(model=build_chat_model(settings))
    published = []

    async def publish(event):
        published.append(event)

    job = RunJobEnvelope(
        run_id="run-1",
        thread_id="thread-1",
        user_id="user-1",
        goal="What is the value?",
        messages=[{"role": "user", "content": "What is the value?"}],
    )
    asyncio.run(
        run_job(job, settings, publish_event=publish, agent_factory=lambda *_args, **_kwargs: graph)
    )
    streamed = "".join(
        e["payload"]["text"] for e in published if e["event_kind"] == "message.delta"
    )
    return published[-1], streamed


def test_graph_persists_only_the_final_answer(settings, monkeypatch, tmp_path):
    terminal, streamed = _run_phased_graph(
        settings,
        monkeypatch,
        tmp_path,
        [("commentary", "I have the result."), ("final_answer", "17")],
    )
    assert terminal["event_kind"] == "run.completed"
    assert terminal["payload"]["response_text"] == "17"
    assert streamed == "I have the result.17"


def test_commentary_only_turn_keeps_the_streamed_text(settings, monkeypatch, tmp_path):
    # No final_answer item (e.g. an incomplete response): the user already saw the
    # commentary stream, so the run completes with it instead of failing as empty.
    terminal, streamed = _run_phased_graph(
        settings,
        monkeypatch,
        tmp_path,
        [("commentary", "The value is 17, checking formatting.")],
    )
    assert terminal["event_kind"] == "run.completed"
    assert terminal["payload"]["response_text"] == "The value is 17, checking formatting."
    assert streamed == "The value is 17, checking formatting."


def test_smoke_requires_an_answer_after_commentary(settings, monkeypatch):
    def respond(_transport, _request):
        progress = {
            "type": "message",
            "id": "msg_progress",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Working.", "annotations": []}],
        }
        return httpx.Response(200, json=_response([progress]))

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    with pytest.raises(RuntimeError, match="no visible answer"):
        smoke.main()
