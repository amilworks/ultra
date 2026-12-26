import json
from functools import partial, reduce
from operator import add

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from ultra_deepagents.model import UltraChatOpenAI, build_chat_model
from ultra_deepagents.settings import RuntimeSettings


def test_build_chat_model_uses_openai_compatible_base_url():
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
        openai_api_key="EMPTY",
        request_timeout_seconds=42.0,
        max_retries=0,
    )

    model = build_chat_model(settings)

    assert model.openai_api_base == "http://127.0.0.1:8003/v1"
    assert model.model_name == "deepseek_v4"
    assert model.openai_api_key.get_secret_value() == "EMPTY"
    # timeout is now an httpx.Timeout: connect/write/pool are bounded (fail fast on a
    # degraded resolver / slow connect so max_retries can re-dispatch), while read
    # carries the configured request timeout for the (streamed) response body.
    assert model.request_timeout.read == 42.0
    assert model.request_timeout.connect == 10.0
    assert model.stream_chunk_timeout == 42.0
    assert model.max_retries == 0
    assert model.temperature == 1.0
    assert model.top_p == 0.95


def test_non_deepseek_model_keeps_provider_sampling_defaults():
    model = build_chat_model(
        RuntimeSettings(
            openai_base_url="http://127.0.0.1:8003/v1",
            openai_model="gpt-oss-120b",
        )
    )

    assert model.temperature is None
    assert model.top_p is None


def test_build_chat_model_disables_request_timeout_when_setting_is_zero():
    settings = RuntimeSettings(
        openai_base_url="http://127.0.0.1:8003/v1",
        openai_model="deepseek_v4",
        request_timeout_seconds=0.0,
    )

    model = build_chat_model(settings)

    # read is unbounded (0 = no request cap → long streams), but connect stays bounded
    # so a slow DNS/TCP/TLS setup never silently becomes time-to-first-token.
    assert model.request_timeout.read is None
    assert model.request_timeout.connect == 10.0
    assert model.stream_chunk_timeout is None


def _stream_chunk(delta: dict) -> dict:
    return {
        "id": "chatcmpl-test",
        "choices": [{"delta": delta, "index": 0, "finish_reason": None}],
        "model": "deepseek_v4",
        "object": "chat.completion.chunk",
    }


def test_chunk_conversion_lifts_vllm_reasoning_delta():
    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
    )

    generation_chunk = model._convert_chunk_to_generation_chunk(
        _stream_chunk({"content": "", "reasoning": "Considering the request."}),
        AIMessageChunk,
        None,
    )

    assert generation_chunk is not None
    assert (
        generation_chunk.message.additional_kwargs["reasoning_content"]
        == "Considering the request."
    )
    assert generation_chunk.message.content == ""


def test_chunk_conversion_supports_reasoning_content_field():
    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
    )

    generation_chunk = model._convert_chunk_to_generation_chunk(
        _stream_chunk({"content": "", "reasoning_content": "Thinking."}),
        AIMessageChunk,
        None,
    )

    assert generation_chunk is not None
    assert generation_chunk.message.additional_kwargs["reasoning_content"] == "Thinking."


def test_chunk_conversion_leaves_content_chunks_unchanged():
    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
    )

    generation_chunk = model._convert_chunk_to_generation_chunk(
        _stream_chunk({"content": "Hello"}),
        AIMessageChunk,
        None,
    )

    assert generation_chunk is not None
    assert generation_chunk.message.content == "Hello"
    assert "reasoning_content" not in generation_chunk.message.additional_kwargs


def _answer_as_vllm(fields: tuple[str, ...], request: httpx.Request) -> httpx.Response:
    """An answer of vLLM, with what the model thought in each of ``fields``."""
    answer = {"id": "chatcmpl-1", "created": 1782200000, "model": "Qwen3.6-27B"}
    if not json.loads(request.content).get("stream"):
        message = {
            "role": "assistant",
            "content": '{"cells": 2}',
            "refusal": None,
            "annotations": None,
            "audio": None,
            "function_call": None,
            "tool_calls": [],
            **dict.fromkeys(fields, "I count them twice."),
        }
        choice = {
            "index": 0,
            "message": message,
            "logprobs": None,
            "finish_reason": "stop",
            "stop_reason": None,
            "token_ids": None,
        }
        answer |= {
            "object": "chat.completion",
            "choices": [choice],
            "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
            "prompt_logprobs": None,
            "kv_transfer_params": None,
        }
        return httpx.Response(200, json=answer)
    deltas = [
        {"role": "assistant", "content": ""},
        dict.fromkeys(fields, "I count "),
        dict.fromkeys(fields, "them twice."),
        {"content": '{"cells": 2}'},
        {},
    ]
    lines = []
    for number, delta in enumerate(deltas, start=1):
        finish_reason = "stop" if number == len(deltas) else None
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        chunk = {**answer, "object": "chat.completion.chunk", "choices": [choice]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join([*lines, "data: [DONE]\n\n"]),
    )


@pytest.mark.parametrize(
    "fields",
    [("reasoning",), ("reasoning_content",), ("reasoning", "reasoning_content")],
    ids=["new name", "old name", "both"],
)
@pytest.mark.parametrize(
    "options", [{}, {"response_format": {"type": "json_object"}}], ids=["any", "json"]
)
def test_an_answer_has_its_reasoning_once_whether_it_is_streamed_or_not(fields, options):
    server = httpx.MockTransport(partial(_answer_as_vllm, fields))
    model = UltraChatOpenAI(
        model="Qwen3.6-27B",
        base_url="http://vlm.test/v1",
        api_key="EMPTY",
        http_client=httpx.Client(transport=server),
    ).bind(**options)

    whole = model.invoke("How many cells?")
    streamed = reduce(add, model.stream("How many cells?"))

    for answer in (whole, streamed):
        assert answer.content == '{"cells": 2}'
        assert answer.additional_kwargs["reasoning_content"] == "I count them twice."


def test_deepseek_v4_request_payload_preserves_assistant_reasoning_content():
    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
    )
    messages = [
        HumanMessage(content="Look up the probe value."),
        AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "Need lookup before answering."},
            tool_calls=[
                {
                    "name": "lookup_value",
                    "args": {"key": "probe"},
                    "id": "call_probe",
                }
            ],
        ),
        ToolMessage(content='{"value": 323}', tool_call_id="call_probe"),
    ]

    payload = model._get_request_payload(messages)

    assistant_payload = payload["messages"][1]
    assert assistant_payload["role"] == "assistant"
    assert assistant_payload["reasoning_content"] == "Need lookup before answering."
    assert assistant_payload["tool_calls"][0]["function"]["name"] == "lookup_value"


def test_request_payload_reasoning_content_preservation_is_deepseek_v4_specific():
    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="gpt-oss-120b")
    )
    messages = [
        HumanMessage(content="Continue."),
        AIMessage(
            content="Visible answer.",
            additional_kwargs={"reasoning_content": "Hidden reasoning."},
        ),
    ]

    payload = model._get_request_payload(messages)

    assert "reasoning_content" not in payload["messages"][1]


def test_build_chat_model_publishes_context_window_for_adaptive_summarization():
    """A configured context window must flip deepagents summarization to adaptive
    fraction-based compaction WITHOUT enabling native structured output (which
    would drop the subagent ToolStrategy auto-retry handoff)."""
    from deepagents.middleware.summarization import compute_summarization_defaults
    from langchain.agents.factory import _supports_provider_strategy
    from ultra_deepagents.model import build_chat_model
    from ultra_deepagents.settings import RuntimeSettings

    base = dict(openai_base_url="http://127.0.0.1:9/v1", openai_model="deepseek_v4")

    # Default (0): no profile -> conservative fallback (170k tokens / keep 6 messages).
    unset = build_chat_model(RuntimeSettings(**base))
    assert unset.profile is None
    d_unset = compute_summarization_defaults(unset)
    assert d_unset["trigger"] == ("tokens", 170000)
    assert d_unset["keep"] == ("messages", 6)

    # Configured: profile carries max_input_tokens -> adaptive 85% trigger / 10% keep.
    on = build_chat_model(RuntimeSettings(**base, model_max_input_tokens=786432))
    assert on.profile == {"max_input_tokens": 786432}
    d_on = compute_summarization_defaults(on)
    assert d_on["trigger"] == ("fraction", 0.85)
    assert d_on["keep"] == ("fraction", 0.10)

    # Structured-output strategy must stay ToolStrategy (no "structured_output" key),
    # so SCOPED_DELEGATION_RESPONSE_FORMAT keeps its auto-retry path.
    assert _supports_provider_strategy(on, tools=[object()]) is False
    assert "structured_output" not in on.profile


def test_thinking_fallback_disables_thinking_on_deepseek_payloads():
    from ultra_deepagents.model import (
        arm_thinking_fallback,
        reset_thinking_fallback,
        thinking_fallback_armed,
    )

    model = build_chat_model(
        RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
    )
    messages = [HumanMessage(content="Explain the first plot.")]
    try:
        # Unarmed (the default): the payload must be byte-identical to today's
        # behavior — no extra_body, thinking stays a server-side default.
        reset_thinking_fallback()
        payload = model._get_request_payload(messages)
        assert "extra_body" not in payload

        arm_thinking_fallback()
        assert thinking_fallback_armed()
        payload = model._get_request_payload(messages)
        assert payload["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    finally:
        reset_thinking_fallback()


def test_thinking_fallback_contextvar_survives_child_tasks_and_resets():
    """The run arms the fallback between two turns and the next turn's child
    tasks / to_thread hops must observe it (contextvar propagation), while a
    fresh run's reset must clear it."""
    import asyncio

    from ultra_deepagents.model import (
        arm_thinking_fallback,
        reset_thinking_fallback,
        thinking_fallback_armed,
    )

    async def scenario() -> tuple[bool, bool, bool]:
        reset_thinking_fallback()
        before = thinking_fallback_armed()
        arm_thinking_fallback()

        async def child() -> bool:
            return thinking_fallback_armed()

        in_child_task = await asyncio.create_task(child())
        in_thread = await asyncio.to_thread(thinking_fallback_armed)
        reset_thinking_fallback()
        return before, in_child_task and in_thread, thinking_fallback_armed()

    before, propagated, after_reset = asyncio.run(scenario())
    assert before is False
    assert propagated is True
    assert after_reset is False


def test_thinking_fallback_merges_existing_extra_body_and_skips_other_models():
    from ultra_deepagents.model import arm_thinking_fallback, reset_thinking_fallback

    try:
        arm_thinking_fallback()

        # deepseek_v4: caller-supplied extra_body/chat_template_kwargs survive the merge.
        model = build_chat_model(
            RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="deepseek_v4")
        )
        payload = model._get_request_payload(
            [HumanMessage(content="hi")],
            extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}, "keep": 1},
        )
        template_kwargs = payload["extra_body"]["chat_template_kwargs"]
        assert template_kwargs["enable_thinking"] is False
        assert template_kwargs["reasoning_effort"] == "low"
        assert payload["extra_body"]["keep"] == 1

        # Non-deepseek endpoints are untouched even while armed.
        other = build_chat_model(
            RuntimeSettings(openai_base_url="http://127.0.0.1:8003/v1", openai_model="gpt-oss-120b")
        )
        payload = other._get_request_payload([HumanMessage(content="hi")])
        assert "extra_body" not in payload
    finally:
        reset_thinking_fallback()
