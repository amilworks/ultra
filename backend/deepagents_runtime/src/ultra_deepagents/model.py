from __future__ import annotations

import contextvars
import logging
from typing import Any

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from ultra_deepagents.config import RuntimeSettings, is_astra_model, is_hosted_openai

logger = logging.getLogger(__name__)

# Degeneration escalation switch. The repetition-collapse and DSML-leak
# pathologies live in the served template's thinking path (thinking-off is
# clean on the same weights), so after the runner's first
# reasoning-degeneration / protocol-leak recovery it arms this run-scoped
# switch and every subsequent deepseek_v4 request carries
# chat_template_kwargs.enable_thinking=false — the retry stops re-rolling the
# same collapsed distribution. A contextvar (not a bind) because the model is
# already woven into the compiled agent graph mid-run; asyncio propagates the
# armed state to the retry attempt's child tasks and to_thread hops.
_thinking_fallback_armed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ultra_deepagents_thinking_fallback_armed", default=False
)


def arm_thinking_fallback() -> None:
    _thinking_fallback_armed.set(True)


def reset_thinking_fallback() -> None:
    _thinking_fallback_armed.set(False)


def thinking_fallback_armed() -> bool:
    return _thinking_fallback_armed.get()

# DeepSeek-V4-Flash-0731's published agentic evaluation/serving profile uses
# temperature=1.0 and top_p=0.95.  Leaving these unset delegates to the model's
# generic generation_config.json (top_p=1.0), which is explicitly the
# non-agentic preset and produced rare high-entropy reasoning loops in live
# Ultra runs.  Keep this model-specific: other OpenAI-compatible endpoints own
# their own sampling defaults.
_DEEPSEEK_V4_AGENTIC_SAMPLING = {"temperature": 1.0, "top_p": 0.95}


class UltraChatOpenAI(ChatOpenAI):
    """OpenAI transport for Ultra's hosted Responses and local Chat Completions models.

    vLLM serves hybrid-reasoning models with the thinking stream in
    ``choices[].delta.reasoning`` (older reasoning parsers used
    ``reasoning_content``), a field the upstream chunk converter discards.
    Without it the run produces no events for the entire thinking phase. Lift
    the text into the LangChain-conventional
    ``additional_kwargs["reasoning_content"]`` so the runner can surface it.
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
        if is_astra_model(self.model_name):
            # Responses defaults to strict schemas. Ultra tools use optional arguments
            # and Pydantic defaults. Preserve the contract of each bound tool.
            for tool in payload.get("tools", []):
                if tool.get("type") == "function":
                    tool.setdefault("strict", False)
        elif _is_deepseek_v4_model(self.model_name):
            _preserve_deepseek_reasoning_content(payload, messages)
            if _thinking_fallback_armed.get():
                _apply_thinking_fallback(payload)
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


def _is_deepseek_v4_model(model_name: str | None) -> bool:
    normalized = str(model_name or "").lower().replace("-", "_").replace("/", "_")
    return "deepseek_v4" in normalized


def content_block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        if block.get("type") == "refusal" and isinstance(block.get("refusal"), str):
            return block["refusal"]
        for key in ("text", "content"):
            if isinstance(block.get(key), str):
                return block[key]
    return ""


# Responses message phases: progress commentary versus the delivered answer.
RESPONSE_PHASES = ("commentary", "final_answer")


def assistant_answer_text(content: Any) -> tuple[str, bool]:
    """Extract visible answer text and identify provider-labeled response phases."""
    if not isinstance(content, list | tuple):
        return content_block_text(content), False
    parts = []
    phased = False
    for block in content:
        phase = block.get("phase") if isinstance(block, dict) else None
        if phase in RESPONSE_PHASES:
            phased = True
        if phase != "commentary":
            parts.append(content_block_text(block))
    return "".join(parts), phased


def missing_hosted_api_key(settings: RuntimeSettings) -> bool:
    """The hosted OpenAI endpoint is configured without a usable key."""
    return is_hosted_openai(settings.openai_base_url) and settings.openai_api_key in ("", "EMPTY")


def _model_request_options(model_name: str) -> dict[str, Any]:
    if is_astra_model(model_name):
        # LangGraph owns the transcript. Replay complete Responses items, including
        # encrypted reasoning and function outputs, from the local checkpoint.
        return {
            "use_responses_api": True,
            "output_version": "responses/v1",
            "store": False,
            # store=False: the API returns replayable encrypted reasoning only when included.
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "auto"},
        }
    if _is_deepseek_v4_model(model_name):
        return dict(_DEEPSEEK_V4_AGENTIC_SAMPLING)
    return {}


def _apply_thinking_fallback(payload: dict) -> None:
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
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return ""
    for key in ("reasoning", "reasoning_content"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


_CONNECT_TIMEOUT_SECONDS = 10.0


def _client_timeout(read_timeout: float | None):
    """Bound connect/write/pool so a slow DNS/TCP/TLS setup FAILS FAST (and lets
    ``max_retries`` re-dispatch) instead of silently becoming time-to-first-token.

    A degraded host resolver (systemd-resolved retry ladder) was measured stalling
    a run's first outbound connection ~60s — and with a bare ``timeout=None`` the
    client had no connect bound, so it waited instead of retrying. ``read`` stays
    unbounded for long token streams: the mid-stream idle watchdog
    (``stream_chunk_timeout``) and the run wall-clock cover stalls after the first
    byte. Returns an ``httpx.Timeout``; the OpenAI client accepts it directly."""
    import httpx  # transitive dep of openai/langchain_openai; worker-only module

    return httpx.Timeout(connect=_CONNECT_TIMEOUT_SECONDS, read=read_timeout, write=30.0, pool=30.0)


def build_chat_model(settings: RuntimeSettings) -> ChatOpenAI:
    request_timeout = (
        settings.request_timeout_seconds if settings.request_timeout_seconds > 0 else None
    )
    stream_chunk_timeout = request_timeout
    if missing_hosted_api_key(settings):
        raise ValueError(
            "Set OPENAI_API_KEY (ULTRA_MODEL_API_KEY under Docker Compose) "
            "to use the hosted OpenAI model."
        )
    model = UltraChatOpenAI(
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        timeout=_client_timeout(request_timeout),
        stream_chunk_timeout=stream_chunk_timeout,
        max_retries=settings.max_retries,
        **_model_request_options(settings.openai_model),
        # Ask the OpenAI-compatible endpoint to report token usage on the
        # streamed response so the runner can account per-run token spend.
        stream_usage=True,
    )
    # Publish the served model's context window so deepagents summarization uses
    # adaptive fraction-based compaction (85% trigger / 10% keep) instead of the
    # conservative no-profile fallback (170k tokens / keep 6 messages), which on a
    # large-window model compacts long autonomous/batch runs far too early. We set
    # ONLY max_input_tokens (never "structured_output"), so the subagent
    # ToolStrategy auto-retry handoff is unaffected (langchain factory gates
    # ProviderStrategy on profile["structured_output"], not on max_input_tokens).
    if settings.model_max_input_tokens > 0:
        model.profile = {"max_input_tokens": settings.model_max_input_tokens}
    return model


def build_vision_chat_model(settings: RuntimeSettings) -> ChatOpenAI:
    """The vision-reasoner's own Qwen3.6-27B VLM (on-prem vLLM, OpenAI-compatible),
    distinct from the text coordinator's ``build_chat_model``.

    Sampling presets (thinking/reasoning vs precise) are applied PER REQUEST by the
    vision tool via ``.bind`` — this returns the bare transport. ``UltraChatOpenAI``
    already lifts the streamed ``reasoning`` delta, and ``stream_usage`` routes the
    VLM's token spend through the existing per-run accounting (deduped by a distinct
    ``checkpoint_ns`` and grouped by ``model_name``). Like ``build_chat_model`` we set
    ONLY ``max_input_tokens`` on the profile (never ``structured_output``), preserving
    the subagent ToolStrategy auto-retry handoff.
    """
    timeout = (
        settings.qwen_vlm_request_timeout_seconds
        if settings.qwen_vlm_request_timeout_seconds > 0
        else None
    )
    model = UltraChatOpenAI(
        model=settings.qwen_vlm_model,
        base_url=settings.qwen_vlm_base_url,
        api_key=settings.qwen_vlm_api_key,
        timeout=_client_timeout(timeout),
        stream_chunk_timeout=timeout,
        max_retries=settings.max_retries,
        **_model_request_options(settings.qwen_vlm_model),
        stream_usage=True,
    )
    if settings.qwen_vlm_max_input_tokens > 0:
        model.profile = {"max_input_tokens": settings.qwen_vlm_max_input_tokens}
    return model


def build_builder_model(settings: RuntimeSettings) -> ChatOpenAI:
    """The Builder sub-coordinator's loop model - MODEL-AGNOSTIC by design.

    Points at whatever OpenAI-compatible endpoint ``builder_base_url``/``builder_model``
    name (swap Qwen, deepseek, or any other without touching the system). When those are
    unset, the Builder falls back to the coordinator's own ``build_chat_model`` so the
    system still runs with a single model configured. Same UltraChatOpenAI transport
    (reasoning-delta lift + per-run token accounting) as the other model builders.
    """
    if not settings.builder_base_url or not settings.builder_model:
        # A partially-configured endpoint (exactly one of base_url/model set) is almost
        # certainly an operator mistake; fall back, but say so loudly rather than silently
        # running the Builder on the coordinator model.
        if settings.builder_base_url or settings.builder_model:
            logger.warning(
                "Builder model partially configured (base_url=%r, model=%r): BOTH are required "
                "to use a separate endpoint; falling back to the coordinator model.",
                settings.builder_base_url,
                settings.builder_model,
            )
        return build_chat_model(settings)
    timeout = settings.request_timeout_seconds if settings.request_timeout_seconds > 0 else None
    model = UltraChatOpenAI(
        model=settings.builder_model,
        base_url=settings.builder_base_url,
        api_key=settings.builder_api_key,
        timeout=_client_timeout(timeout),
        stream_chunk_timeout=timeout,
        max_retries=settings.max_retries,
        **_model_request_options(settings.builder_model),
        stream_usage=True,
    )
    if settings.builder_max_input_tokens > 0:
        model.profile = {"max_input_tokens": settings.builder_max_input_tokens}
    return model


def build_builder_worker_model(settings: RuntimeSettings) -> ChatOpenAI:
    """The Builder's SUB-WORKER model — the executor it delegates focused sub-runs to.

    Enables a model split: the LEAD loop (plan/decide/verify) runs ``build_builder_model`` and
    its sub-workers run a SECOND endpoint (e.g. lead=deepseek/H200, workers=Qwen/tesla, so heavy
    execution offloads onto the other GPU). When the worker block is unset the worker model IS
    the lead model, so the default is today's single-model behavior and NO second endpoint is
    contacted. Returns an ``UltraChatOpenAI`` INSTANCE (not a model string) so the reasoning-delta
    lift + ``stream_usage`` token accounting + ``.profile`` window are preserved on the worker.
    """
    if not settings.builder_worker_base_url or not settings.builder_worker_model:
        # Partial config (exactly one of base_url/model) is almost certainly an operator mistake.
        if settings.builder_worker_base_url or settings.builder_worker_model:
            logger.warning(
                "Builder WORKER model partially configured (base_url=%r, model=%r): BOTH are "
                "required to use a separate worker endpoint; falling back to the Builder lead model.",
                settings.builder_worker_base_url,
                settings.builder_worker_model,
            )
        return build_builder_model(settings)
    timeout = settings.request_timeout_seconds if settings.request_timeout_seconds > 0 else None
    model = UltraChatOpenAI(
        model=settings.builder_worker_model,
        base_url=settings.builder_worker_base_url,
        api_key=settings.builder_worker_api_key,
        timeout=_client_timeout(timeout),
        stream_chunk_timeout=timeout,
        max_retries=settings.max_retries,
        **_model_request_options(settings.builder_worker_model),
        stream_usage=True,
    )
    if settings.builder_worker_max_input_tokens > 0:
        model.profile = {"max_input_tokens": settings.builder_worker_max_input_tokens}
    return model
