"""How requests are searched for words."""

from __future__ import annotations

import re

FENCED_CODE_BLOCK = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_NEGATED_CLAUSE = re.compile(
    r"\b(?:do\s+not|don't|dont|without|avoid(?:ing)?)\b[^.?!;\n]*"
    r"|\bno\s+(?:plots?|figures?|charts?|graphs?|visuali[sz]ations?|csvs?|"
    r"numerical\s+experiments?|simulations?|experiments?|metrics?|statistics?)\b[^.?!;\n]*",
    re.IGNORECASE,
)


def whole_words(*patterns: str) -> re.Pattern[str]:
    """Match whole words: "cell" in "cell_count", but not in "excellent"."""
    return re.compile(rf"(?<![a-z])(?:{'|'.join(patterns)})(?![a-z])", re.IGNORECASE)


def request_classification_text(text: str) -> str:
    """Normalize request text before keyword-based contract classification.

    Guards should classify the user's request, not example/source code or
    explicitly negated work such as "do not create plots".
    """
    stripped = FENCED_CODE_BLOCK.sub(" ", str(text or ""))
    return _NEGATED_CLAUSE.sub(" ", stripped)
