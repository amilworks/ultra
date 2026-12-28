from __future__ import annotations

import contextvars
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from ultra_deepagents.settings import RuntimeSettings

# The repetition-collapse and DSML-leak pathologies of DeepSeek live in the
# served template's thinking path: without thinking the same weights are clean.
# A contextvar (not a bind) because the model is already woven into the compiled
# agent graph mid-run; asyncio propagates it to the tasks and threads of a turn.
_thinking: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ultra_deepagents_thinking", default=True
)


def set_thinking(on: bool) -> None:
    """Whether DeepSeek thinks before it answers, from now on in this context."""
    _thinking.set(on)


# DeepSeek-V4-Flash-0731's published agentic evaluation/serving profile uses
# temperature=1.0 and top_p=0.95.  Leaving these unset delegates to the model's
# generic generation_config.json (top_p=1.0), which is explicitly the
# non-agentic preset and produced rare high-entropy reasoning loops in live
# Ultra runs.  Keep this model-specific: other OpenAI-compatible endpoints own
# their own sampling defaults.
_DEEPSEEK_V4_AGENTIC_SAMPLING = {"temperature": 1.0, "top_p": 0.95}


class UltraChatOpenAI(ChatOpenAI):
    """ChatOpenAI that preserves DeepSeek/vLLM reasoning across streaming and tools.

    vLLM serves hybrid-reasoning models with the thinking stream in
    ``choices[].delta.reasoning`` (older reasoning parsers used
    ``reasoning_content``), a field the upstream chunk converter discards.
    Without it the run produces no events for the entire thinking phase. Lift
    the text into the LangChain-conventional
    ``additional_kwargs["reasoning_content"]`` so that a run can show it.
    """

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        if _is_deepseek_v4_model(getattr(self, "model_name", None)):
            _preserve_deepseek_reasoning_content(payload, messages)
            if not _thinking.get():
                _turn_thinking_off(payload)
        return payload

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> Any:
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation_chunk is None:
            return generation_chunk
        reasoning = _chunk_reasoning_text(chunk)
        if reasoning:
            kwargs = generation_chunk.message.additional_kwargs
            kwargs["reasoning_content"] = str(kwargs.get("reasoning_content") or "") + reasoning
        return generation_chunk

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        # An answer that is not streamed has the field in ``choices[].message``.
        result = super()._create_chat_result(response, generation_info)
        choices = getattr(response, "choices", None)
        if choices and (reasoning := _reasoning_text(choices[0].message.model_extra)):
            result.generations[0].message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _get_generation_chunk_from_completion(self, completion: Any) -> ChatGenerationChunk:
        # This ends a stream with a response format. The chunks before it had the reasoning.
        chunk = super()._get_generation_chunk_from_completion(completion)
        chunk.message.additional_kwargs.pop("reasoning_content", None)
        return chunk


def _is_deepseek_v4_model(model_name: str | None) -> bool:
    normalized = str(model_name or "").lower().replace("-", "_").replace("/", "_")
    return "deepseek_v4" in normalized


def _turn_thinking_off(payload: dict) -> None:
    """Force chat_template_kwargs.enable_thinking=false on this request.

    Merged under ``extra_body`` (the OpenAI SDK's pass-through for
    non-standard body keys — the same wire path title_generation uses at
    bind time), preserving any caller-supplied extra_body/chat_template_kwargs
    rather than clobbering them.
    """
    extra = payload.get("extra_body")
    merged = dict(extra) if isinstance(extra, dict) else {}
    template_kwargs = merged.get("chat_template_kwargs")
    template_kwargs = dict(template_kwargs) if isinstance(template_kwargs, dict) else {}
    template_kwargs["enable_thinking"] = False
    merged["chat_template_kwargs"] = template_kwargs
    payload["extra_body"] = merged


def _preserve_deepseek_reasoning_content(payload: dict, messages: list[Any]) -> None:
    request_messages = payload.get("messages")
    if not isinstance(request_messages, list):
        return
    for source, target in zip(messages, request_messages, strict=False):
        if not isinstance(source, AIMessage) or not isinstance(target, dict):
            continue
        reasoning = source.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            target["reasoning_content"] = reasoning


def _chunk_reasoning_text(chunk: dict) -> str:
    if not isinstance(chunk, dict):
        return ""
    choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    return _reasoning_text(choices[0].get("delta"))


def _reasoning_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    for key in ("reasoning", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def build_chat_model(settings: RuntimeSettings) -> ChatOpenAI:
    """The model that the coordinator works with, and every subagent without one of its own."""
    return _chat_model(
        settings.openai_model,
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
        max_input_tokens=settings.model_max_input_tokens,
    )


def build_vision_chat_model(settings: RuntimeSettings) -> ChatOpenAI:
    """The model that sees pictures. The vision tools choose the sampling of each request."""
    return _chat_model(
        settings.qwen_vlm_model,
        base_url=settings.qwen_vlm_base_url,
        api_key=settings.qwen_vlm_api_key,
        timeout=settings.qwen_vlm_request_timeout_seconds,
        max_retries=settings.max_retries,
        max_input_tokens=settings.qwen_vlm_max_input_tokens,
    )


def _chat_model(
    name: str,
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    max_retries: int,
    max_input_tokens: int,
) -> ChatOpenAI:
    """A model behind an OpenAI-compatible endpoint. A timeout of 0 lets it take any time."""
    read_timeout = timeout if timeout > 0 else None
    sampling: dict[str, Any] = _DEEPSEEK_V4_AGENTIC_SAMPLING if _is_deepseek_v4_model(name) else {}
    model = UltraChatOpenAI(
        model=name,
        base_url=base_url,
        api_key=SecretStr(api_key),
        # A degraded host resolver once held up the first connection of a run for a minute.
        # With a short limit of its own, connecting fails fast and max_retries asks again.
        timeout=httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=30.0),
        stream_chunk_timeout=read_timeout,
        max_retries=max_retries,
        # Ask the endpoint to report token usage on the streamed response, so that a run can
        # count its tokens.
        stream_usage=True,
        **sampling,
    )
    # Publish the served model's context window so deepagents summarization uses
    # adaptive fraction-based compaction (85% trigger / 10% keep) instead of the
    # conservative no-profile fallback (170k tokens / keep 6 messages), which on a
    # large-window model compacts long autonomous/batch runs far too early. We set
    # ONLY max_input_tokens (never "structured_output"), so the subagent
    # ToolStrategy auto-retry handoff is unaffected (langchain factory gates
    # ProviderStrategy on profile["structured_output"], not on max_input_tokens).
    if max_input_tokens > 0:
        model.profile = {"max_input_tokens": max_input_tokens}
    return model
