"""Keeps the control syntax of a model server out of the text that a person reads."""

from __future__ import annotations

import re

from ultra_deepagents.run.errors import ModelProtocolLeakError

DEEPSEEK_DSML_MARKERS = ("<｜DSML｜", "</｜DSML｜", "<|DSML|", "</|DSML|")

# Under collapse the model also emits the SAME tool markup with the DSML
# prefix dropped — observed in production as floods of bare
# "<invoke name=…>" / "</invoke>" / "</tool_calls>" lines in the visible
# answer. A single quoted tag is legitimate prose (a user may ask about tool
# syntax), so bare markup only trips on sustained density inside a sliding
# window, mirroring the reasoning-quality guard's philosophy: require a local
# pathology, never an isolated stylistic occurrence.
_BARE_TOOL_MARKUP_RE = re.compile(
    r"</?(?:invoke|tool_calls|tool)(?:\s+[a-z_]+=\"[^\"]*\")*\s*>",
    flags=re.IGNORECASE,
)
_BARE_MARKUP_WINDOW_CHARS = 2048
_BARE_MARKUP_MIN_TAGS = 6
_BARE_MARKUP_MIN_DENSITY = 0.25


class ProtocolLeakGuard:
    """Quarantine split control-token prefixes before message publication.

    vLLM's DeepSeek tool parser normally converts DSML into structured tool
    calls. If the model emits an invalid opening/closing sequence, vLLM passes
    the protocol through as ordinary content. Chunks can split inside a marker,
    so keep only the longest possible marker prefix and release all other text.
    Bare (prefix-dropped) tool markup is detected by window density instead.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._window = ""

    def _check_bare_markup(self, released: str) -> None:
        if not released:
            return
        self._window = (self._window + released)[-_BARE_MARKUP_WINDOW_CHARS:]
        matches = _BARE_TOOL_MARKUP_RE.findall(self._window)
        if len(matches) < _BARE_MARKUP_MIN_TAGS:
            return
        markup_chars = sum(len(m) for m in matches)
        if markup_chars / max(1, len(self._window)) >= _BARE_MARKUP_MIN_DENSITY:
            raise ModelProtocolLeakError(
                protocol="bare_tool_markup",
                signal="tool_markup_flood",
            )

    def feed(self, text: str) -> str:
        candidate = self._pending + text
        if any(marker in candidate for marker in DEEPSEEK_DSML_MARKERS):
            raise ModelProtocolLeakError(
                protocol="deepseek_dsml",
                signal="deepseek_dsml_control_token",
            )
        keep = 0
        for marker in DEEPSEEK_DSML_MARKERS:
            max_prefix = min(len(candidate), len(marker) - 1)
            for prefix_length in range(max_prefix, 0, -1):
                if candidate.endswith(marker[:prefix_length]):
                    keep = max(keep, prefix_length)
                    break
        if keep:
            safe = candidate[:-keep]
            self._pending = candidate[-keep:]
            self._check_bare_markup(safe)
            return safe
        self._pending = ""
        self._check_bare_markup(candidate)
        return candidate

    def finish(self) -> str:
        pending = self._pending
        self._pending = ""
        return pending

    @staticmethod
    def validate(text: str) -> None:
        if any(marker in text for marker in DEEPSEEK_DSML_MARKERS):
            raise ModelProtocolLeakError(
                protocol="deepseek_dsml",
                signal="deepseek_dsml_control_token",
            )
        # Whole-text density check for the prefix-dropped variant: applied to
        # complete (non-streamed) visible text with the same thresholds, using
        # the worst window rather than the full-document average so a long
        # valid answer cannot dilute a trailing markup flood.
        text_tail_start = 0
        while text_tail_start < len(text):
            window = text[text_tail_start : text_tail_start + _BARE_MARKUP_WINDOW_CHARS]
            matches = _BARE_TOOL_MARKUP_RE.findall(window)
            if len(matches) >= _BARE_MARKUP_MIN_TAGS:
                markup_chars = sum(len(m) for m in matches)
                if markup_chars / max(1, len(window)) >= _BARE_MARKUP_MIN_DENSITY:
                    raise ModelProtocolLeakError(
                        protocol="bare_tool_markup",
                        signal="tool_markup_flood",
                    )
            text_tail_start += _BARE_MARKUP_WINDOW_CHARS // 2
