"""The one way to ask the vision model: with a deadline, bounded concurrency and retries.

Its address and its key stay on this host. The code sandbox never sees them, and no failure
that a tool shows to the agent names them.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import openai
from langchain_core.messages import AIMessage, HumanMessage

from ultra_deepagents.model import build_vision_chat_model
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.tool_support import ToolFailure

logger = logging.getLogger(__name__)

_FAST_MAX_TOKENS = 768  # triage budget: a quick label needs no long CoT
_MAX_REASON_CHARS = 300


# A call that hangs keeps its slot, because Python cannot stop the thread that it is in. All runs of
# this process share the slots for one limit, so there are never more such threads than that.
_slots: dict[int, threading.BoundedSemaphore] = {}


class _VlmDeadlineError(Exception):
    """The whole VLM call exceeded its hard wall-clock deadline.

    httpx's ``read`` timeout is INTER-BYTE — it resets on every byte/keepalive — so a
    half-dead tesla TCP connection that dribbles bytes can hang ``.invoke()`` forever
    (this is exactly how a live run wedged for 1h43m). This caps the WHOLE call.
    """


class _VlmCapacityError(Exception):
    """The process-wide finite worker budget is occupied by calls that may be hung."""


def _invoke_with_deadline(call: Any, *, timeout: float, slots: threading.BoundedSemaphore) -> Any:
    """Run a blocking call with a hard deadline and a finite process-wide orphan cap.

    Python cannot cancel a running thread. A timed-out worker therefore retains one
    process-wide slot until its underlying request actually returns. Once every slot
    is occupied, later calls fail immediately instead of creating an unbounded series
    of daemon threads around a persistently hanging endpoint.
    """
    # Wait (bounded by the call's own deadline) for a slot, so healthy concurrent
    # vision calls queue instead of failing fast. Only a genuinely saturated pool —
    # every slot held by a hung call for a full deadline — raises. This is the
    # orphan-thread cap, not a concurrency throttle.
    if not slots.acquire(timeout=max(1.0, float(timeout))):
        raise _VlmCapacityError("vision worker capacity is saturated by stalled model calls")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - relay every error to the caller thread
            box["error"] = exc
        finally:
            slots.release()

    # As with asyncio.to_thread, the thread sees the context of its creator. LangChain keeps the
    # run there that the call belongs to, and that counts its tokens.
    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(_run,), name="vlm-invoke", daemon=True)
    try:
        worker.start()
    except BaseException:
        slots.release()
        raise
    worker.join(timeout)
    if worker.is_alive():
        raise _VlmDeadlineError(f"vision call exceeded {timeout:.0f}s wall-clock deadline")
    if "error" in box:
        raise box["error"]
    return box.get("value")


@dataclass(frozen=True, slots=True)
class VlmReply:
    """What the model wrote, how it was sampled, and what the endpoint says about itself."""

    text: str  # exactly as written, with the whitespace around it
    reasoning: str
    finish_reason: str
    usage: dict[str, Any]
    sampling: dict[str, Any]
    model_id: str
    system_fingerprint: str | None


class VisionClient:
    """The vision model of one run. Tools ask it from several threads at once."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self._model = build_vision_chat_model(settings)
        # LangChain streams the answers when a run listens. The tools only want whole ones.
        self._model.disable_streaming = True
        self._max_tokens = settings.qwen_vlm_max_tokens
        self._largest_budget = settings.qwen_vlm_max_input_tokens - 4000
        # An analysis of a hundred images fans out into many calls. No more of them are sent at a
        # time than the server works on at once (its max-num-seqs).
        self._permits = threading.Semaphore(settings.qwen_vlm_max_concurrency)
        limit = settings.qwen_vlm_max_inflight_workers
        self._slots = _slots.setdefault(limit, threading.BoundedSemaphore(limit))
        # The model answers well within the request timeout, 1.5x is headroom. That timeout runs
        # between two bytes, so only this deadline guarantees that a call returns.
        self._deadline = settings.qwen_vlm_request_timeout_seconds * 1.5

    def ask(
        self,
        images: Sequence[str],
        question: str,
        mode: str,
        *,
        response_format: dict[str, str] | None = None,
    ) -> VlmReply:
        """Ask one question about ``images``, which are data URLs. Without an answer it raises.

        A model that spends its whole budget before the first word of the answer is asked again with
        twice the budget, up to three times in all.
        """
        message = HumanMessage(
            content=[
                {"type": "text", "text": question},
                *({"type": "image_url", "image_url": {"url": url}} for url in images),
            ]
        )
        mode = mode.lower()
        budget = min(self._max_tokens, _FAST_MAX_TOKENS) if mode == "fast" else self._max_tokens
        for _ in range(3):
            sampling = _sampling(mode, budget)
            options = {"response_format": response_format} if response_format else {}
            reply = _reply(self._invoke(message, {**sampling, **options}), sampling)
            if reply.text.strip():
                return reply
            larger = min(budget * 2, self._largest_budget)
            if reply.finish_reason != "length" or larger <= budget:
                break
            budget = larger
        raise ToolFailure(
            "vision_model_no_answer",
            f"The vision model returned no answer (finish_reason={reply.finish_reason or 'unknown'}, "
            f"tokens in={reply.usage.get('input_tokens')}/out={reply.usage.get('output_tokens')}, "
            f"budget={reply.sampling['max_tokens']}). Treat as uncertain; retry with a tighter "
            "question or fewer/smaller images.",
        )

    def _invoke(self, message: HumanMessage, options: dict[str, Any]) -> AIMessage:
        model = self._model.bind(**options)
        # The permit is taken here and not in the thread that has the deadline: a call that hangs
        # would never give it back, and every other call of the run would wait for it.
        with self._permits:
            try:
                answer: AIMessage = _invoke_with_deadline(
                    lambda: model.invoke([message]), timeout=self._deadline, slots=self._slots
                )
            except Exception as error:
                failure = _failure(error)
                cause: BaseException = error
                while cause.__cause__:
                    cause = cause.__cause__
                # An endpoint may repeat the whole request in its refusal, hence the limits.
                logger.warning("%s: %.500r from %.500r", failure.code, error, cause)
                raise failure from None
        return answer


def _failure(error: Exception) -> ToolFailure:
    """What the agent is told. The exception's own text may hold an address, so it is left out.

    None of these is worth another call. The model's client has repeated what it could, and a
    connection that hangs would only bind another thread.
    """
    if isinstance(error, (_VlmDeadlineError, openai.APITimeoutError)):
        code, reason = "vision_model_timeout", "The vision model did not respond in time."
    elif isinstance(error, _VlmCapacityError):
        code, reason = "vision_model_saturated", "Too many calls to the vision model are stalled."
    elif isinstance(error, openai.APIStatusError) and error.status_code < 500:
        code = "vision_model_refused"
        reason = f"The vision model refused the request (HTTP {error.status_code})."
        if isinstance(error.body, dict) and error.body.get("message"):
            reason += f' It says: "{str(error.body["message"])[:_MAX_REASON_CHARS]}".'
    elif isinstance(error, openai.APIError):
        code, reason = "vision_model_unavailable", "The vision model is unavailable."
    else:
        code, reason = "vision_model_failed", "The answer of the vision model could not be read."
    return ToolFailure(code, f"{reason} Proceed without the second opinion.")


def _sampling(mode: str, max_tokens: int) -> dict[str, Any]:
    """The request parameters of a mode; ``extra_body`` holds what only vLLM knows.
      - fast: thinking OFF, low (768) budget — quick triage/classification of MANY images.
      - grounded (default): thinking OFF, full budget — a careful descriptive/diagnostic
        read of ONE image that stays anchored to the pixels.
      - precise: thinking on, temp 0.6 — exact figure/number/OCR reads.
      - reasoning: thinking on, temp 1.0 — step-by-step verification of a SPECIFIC hypothesis.

    WHY grounded is the default for holistic judgment: traced + benchmarked (2026-06-20) on a
    head-CT NPH question, the EXTENDED-THINKING modes (reasoning temp 1.0 AND precise temp 0.6)
    repeatedly CONFABULATED the full DESH triad on a NORMAL patient — the model reasons itself
    INTO the disease the question primes. Thinking-OFF read the same slice correctly 4/4 on a
    normal patient AND 4/4 on an NPH patient (perfect discrimination) in ~1/5 the wall-clock.
    For an open-ended "what does this image show / does it show condition D" judgment, extended
    thinking is a liability, not an asset; reserve it (reasoning/precise) for a narrow, specific
    check (a single detection crop, an exact figure/number) where a verifiable target backstops it.
    """
    thinks = mode not in {"fast", "grounded"}
    sampling: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
        "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": thinks}},
    }
    if mode == "precise":
        sampling.update(temperature=0.6, top_p=0.95)
    elif thinks:
        sampling.update(temperature=1.0, top_p=0.95, presence_penalty=0.0)
    return sampling


def _reply(message: AIMessage, sampling: dict[str, Any]) -> VlmReply:
    metadata, extra = message.response_metadata, message.additional_kwargs
    return VlmReply(
        text=str(message.text),
        reasoning=str(extra.get("reasoning_content") or "").strip(),
        finish_reason=str(metadata.get("finish_reason") or ""),
        usage=dict(message.usage_metadata or {}),
        sampling=sampling,
        model_id=str(metadata.get("model_name") or ""),
        system_fingerprint=metadata.get("system_fingerprint") or None,
    )
