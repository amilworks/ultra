from __future__ import annotations

import re


def whole_words(*patterns: str) -> re.Pattern[str]:
    """Match whole words: "cell" in "cell_count", but not in "excellent"."""
    return re.compile(rf"(?<![a-z])(?:{'|'.join(patterns)})(?![a-z])", re.IGNORECASE)
