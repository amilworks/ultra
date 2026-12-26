"""The one way to ask the vision model: with a deadline, bounded concurrency and retries.

Its address and its key stay on this host; the code sandbox never sees them.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.model import build_vision_chat_model


def _resolve_max_inflight_vlm_workers() -> int:
    raw = os.getenv("ULTRA_QWEN_VLM_MAX_INFLIGHT_WORKERS", "").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 0
    # Bound the orphaned daemon threads a persistently hung vision endpoint can
    # leave behind, while staying well above the fleet's healthy concurrency
    # (worker_max_concurrency x per-run VLM fan-out) so real concurrent calls
    # queue for a slot instead of being failed with a misleading "stalled" error.
    return value if value > 0 else 64


_MAX_INFLIGHT_VLM_WORKERS = _resolve_max_inflight_vlm_workers()
_VLM_WORKER_SLOTS = threading.BoundedSemaphore(_MAX_INFLIGHT_VLM_WORKERS)


class _VlmDeadlineError(Exception):
    """The whole VLM call exceeded its hard wall-clock deadline.

    httpx's ``read`` timeout is INTER-BYTE — it resets on every byte/keepalive — so a
    half-dead tesla TCP connection that dribbles bytes can hang ``.invoke()`` forever
    (this is exactly how a live run wedged for 1h43m). This caps the WHOLE call.
    """


class _VlmCapacityError(Exception):
    """The process-wide finite worker budget is occupied by calls that may be hung."""


def _invoke_with_deadline(call: Any, *, timeout: float) -> Any:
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
    if not _VLM_WORKER_SLOTS.acquire(timeout=max(1.0, float(timeout))):
        raise _VlmCapacityError("vision worker capacity is saturated by stalled model calls")
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - relay every error to the caller thread
            box["error"] = exc
        finally:
            _VLM_WORKER_SLOTS.release()

    worker = threading.Thread(target=_run, name="vlm-invoke", daemon=True)
    try:
        worker.start()
    except BaseException:
        _VLM_WORKER_SLOTS.release()
        raise
    worker.join(timeout)
    if worker.is_alive():
        raise _VlmDeadlineError(f"vision call exceeded {timeout:.0f}s wall-clock deadline")
    if "error" in box:
        raise box["error"]
    return box.get("value")


_FAST_MAX_TOKENS = 768  # triage budget: a quick label needs no long CoT


def _mode_max_tokens(mode: str, default_max_tokens: int) -> int:
    return (
        min(default_max_tokens, _FAST_MAX_TOKENS)
        if str(mode).lower() == "fast"
        else default_max_tokens
    )


def _message_text(resp: Any) -> str:
    """Extract text from an AIMessage whose content may be a str OR a list of content
    blocks (some vLLM response shapes) — str(list) would otherwise emit a Python repr."""
    content = getattr(resp, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        out: list[str] = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                out.append(str(block["text"]))
        return " ".join(out).strip()
    return str(content).strip()


def _message_exact_text(resp: Any) -> str | None:
    """Return the exact text carried by one model content field.

    Ordinary vision responses intentionally use :func:`_message_text` for convenient
    normalization. Durable paper evidence must instead hash the exact ``AIMessage``
    text, including leading/trailing whitespace. A structured response with multiple
    content blocks has no single lossless text representation, so refuse it rather
    than inventing separators and calling the result raw provenance.
    """

    content = getattr(resp, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if isinstance(block, str):
            return block
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                return text
    return None


def _message_reasoning(resp: Any) -> str:
    """The non-streamed response may carry the CoT under 'reasoning' OR 'reasoning_content'."""
    ak = getattr(resp, "additional_kwargs", {}) or {}
    return str(ak.get("reasoning_content") or ak.get("reasoning") or "").strip()


def _message_response_identity(resp: Any) -> tuple[str | None, str | None]:
    """Return endpoint-reported identity metadata without inventing missing values."""

    metadata = getattr(resp, "response_metadata", {}) or {}
    if not isinstance(metadata, dict):
        return None, None
    model_values = {
        str(metadata[key]).strip()
        for key in ("model_name", "model", "model_id")
        if isinstance(metadata.get(key), str) and str(metadata[key]).strip()
    }
    if len(model_values) > 1:
        raise ValueError("endpoint returned conflicting model identity fields")
    model_id = next(iter(model_values), None)
    fingerprint_raw = metadata.get("system_fingerprint")
    fingerprint = (
        str(fingerprint_raw).strip()
        if isinstance(fingerprint_raw, str) and str(fingerprint_raw).strip()
        else None
    )
    return model_id, fingerprint


def _sampling_preset(mode: str, max_tokens: int) -> dict[str, Any]:
    """Per-request sampling. Modes, all with ``top_k`` + ``chat_template_kwargs``
    via ``extra_body`` (vLLM extensions):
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
    mode = str(mode).lower()
    if mode == "fast":
        return {
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
        }
    if mode == "grounded":
        # thinking OFF (no confabulation) but the FULL output budget, unlike fast's 768 cap —
        # a thorough grounded read, the validated default for descriptive/diagnostic judgment.
        return {
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
        }
    base: dict[str, Any] = {
        "max_tokens": max_tokens,
        "top_p": 0.95,
        "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
    }
    if mode == "precise":
        return {**base, "temperature": 0.6}
    return {**base, "temperature": 1.0, "presence_penalty": 0.0}


class VisionClient:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings
        self._model = build_vision_chat_model(settings)
        # Shared across every inspect_images call this run: when the agent fans out many
        # parallel image inspections (a 100-image analysis), this caps how many actually
        # hit the VLM at once so we never exceed the server's max-num-seqs. langgraph runs
        # sync tools in a thread pool, so a threading.Semaphore bounds them correctly.
        self._semaphore = threading.Semaphore(max(1, int(settings.qwen_vlm_max_concurrency)))
        # Hard wall-clock cap on a single VLM HTTP call. The VLM answers well within the
        # request timeout; 1.5x is headroom. httpx's inter-byte read timeout cannot bound a
        # dribbling half-dead connection, so this is the real guarantee the call returns.
        self._wall_clock_cap = max(1.0, float(settings.qwen_vlm_request_timeout_seconds) * 1.5)

    def ask(
        self,
        images: Sequence[str],
        question: str,
        mode: str,
        *,
        response_format: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Ask one question about ``images`` (data URLs) with the mode's preset, bounded
        concurrency, transient-error backoff (3 attempts), and a monotonic budget-doubling
        retry on mid-<think> truncation. Returns {content, reasoning, finish, usage, ...}
        or {error}."""
        message = HumanMessage(
            content=[
                {"type": "text", "text": question},
                *({"type": "image_url", "image_url": {"url": url}} for url in images),
            ]
        )
        max_tokens = _mode_max_tokens(mode, int(self._settings.qwen_vlm_max_tokens))
        content = reasoning = finish = ""
        response_model_id: str | None = None
        response_system_fingerprint: str | None = None
        usage: dict[str, Any] = {}
        for attempt in range(3):
            transient: Exception | None = None
            bind_kwargs = _sampling_preset(mode, max_tokens)
            if response_format is not None:
                bind_kwargs["response_format"] = dict(response_format)
            # Acquire OUTSIDE the deadline-bounded call so the permit is always released
            # in this (surviving) thread — never in an abandoned worker thread (which
            # would leak the permit and starve every other vision call, as it did live).
            self._semaphore.acquire()  # bound concurrent VLM calls to the server's capacity
            try:
                resp = _invoke_with_deadline(
                    lambda: self._model.bind(**bind_kwargs).invoke([message]),
                    timeout=self._wall_clock_cap,
                )
            except _VlmDeadlineError:
                # A stalled/half-dead connection httpx's inter-byte timeout cannot catch.
                # Fail fast — retrying re-hits the dead connection and leaks another thread.
                return {
                    "error": (
                        f"ERROR: vision model did not respond within {self._wall_clock_cap:.0f}s "
                        "(connection stalled). Proceed without the second opinion."
                    )
                }
            except _VlmCapacityError:
                return {
                    "error": (
                        "ERROR: vision model call capacity is occupied by stalled requests; "
                        "no additional worker thread was created. Proceed without the second opinion."
                    )
                }
            except (TimeoutError, ConnectionError, OSError) as exc:
                transient = exc  # backoff + retry happens after the semaphore is released
            except Exception as exc:  # noqa: BLE001 - any other model error -> structured, never raise
                return {
                    "error": (
                        f"ERROR: vision model call failed ({type(exc).__name__}: {str(exc)[:160]}). "
                        "Proceed without the second opinion."
                    )
                }
            finally:
                self._semaphore.release()
            if transient is not None:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))  # brief backoff on a transient endpoint blip
                    continue
                return {
                    "error": (
                        f"ERROR: vision model unavailable after retries ({type(transient).__name__}: "
                        f"{str(transient)[:160]}). Proceed without the second opinion."
                    )
                }
            content = _message_text(resp)
            exact_content = _message_exact_text(resp)
            reasoning = _message_reasoning(resp)
            try:
                response_model_id, response_system_fingerprint = _message_response_identity(resp)
            except ValueError as exc:
                return {
                    "error": (
                        f"ERROR: vision model response identity was invalid ({exc}). "
                        "Proceed without the second opinion."
                    )
                }
            finish = str((resp.response_metadata or {}).get("finish_reason") or "")
            usage = resp.usage_metadata or {}
            if not content and finish == "length" and attempt < 2:
                grown = min(max_tokens * 2, self._settings.qwen_vlm_max_input_tokens - 4000)
                if (
                    grown > max_tokens
                ):  # only retry if the budget can actually grow within the window
                    max_tokens = grown
                    continue
            break
        return {
            "content": content,
            "exact_content": exact_content,
            "reasoning": reasoning,
            "finish": finish,
            "usage": usage,
            "budget": max_tokens,
            "sampling": _sampling_preset(mode, max_tokens),
            "response_model_id": response_model_id,
            "response_system_fingerprint": response_system_fingerprint,
        }
