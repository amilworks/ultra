"""Text of a provider's tool protocol must not reach the user as an answer."""

from __future__ import annotations

import pytest
from ultra_deepagents.run.errors import ModelProtocolLeakError
from ultra_deepagents.run.protocol_guard import ProtocolLeakGuard


def test_bare_tool_markup_flood_trips_protocol_guard():
    """The production leak variant WITHOUT the DSML prefix — floods of bare
    invoke/tool_calls tags — must trip the guard even though no DSML marker
    ever appears."""
    guard = ProtocolLeakGuard()
    # Condensed verbatim shape from the observed production response.
    flood = (
        '<invoke name="read_file">\n</invoke>\n' * 6 + "</tool_calls>\n<tool>\n</tool>\n</invoke>\n"
    )
    with pytest.raises(ModelProtocolLeakError) as excinfo:
        for chunk in [flood[i : i + 37] for i in range(0, len(flood), 37)]:
            guard.feed(chunk)
    assert excinfo.value.details == {
        "protocol": "bare_tool_markup",
        "quality_signal": "tool_markup_flood",
    }


def test_bare_tool_markup_validate_catches_trailing_flood_in_long_answer():
    long_valid_answer = "The delta rule updates W by an outer product correction. " * 200
    flood = '<invoke name="read_file">\n</invoke>\n' * 10
    with pytest.raises(ModelProtocolLeakError):
        ProtocolLeakGuard.validate(long_valid_answer + flood)


def test_isolated_tool_markup_mentions_do_not_trip_guard():
    """Prose that legitimately QUOTES a tag or two must stream unharmed."""
    guard = ProtocolLeakGuard()
    prose = (
        'In Anthropic\'s dialect a call looks like <invoke name="read_file"> '
        "followed by </invoke>, whereas OpenAI uses JSON tool_calls. "
        "The retrieval MAE was 4.07 for the delta rule versus 5.62 additive, "
        "a ratio of 1.38, computed over 64 probes with d=32. " * 8
    )
    released = "".join(guard.feed(prose[i : i + 53]) for i in range(0, len(prose), 53))
    released += guard.finish()
    assert released == prose
    ProtocolLeakGuard.validate(prose)


def test_scientific_html_and_inequalities_do_not_trip_guard():
    guard = ProtocolLeakGuard()
    prose = (
        "For d<32 the bound tightens; note x < y > z comparisons and HTML like "
        "<table><tr><td>4.07</td></tr></table> or <b>bold</b> markup. " * 20
    )
    released = "".join(guard.feed(prose[i : i + 41]) for i in range(0, len(prose), 41))
    released += guard.finish()
    assert released == prose
    ProtocolLeakGuard.validate(prose)
