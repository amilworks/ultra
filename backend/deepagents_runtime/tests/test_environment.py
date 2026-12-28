"""What an operator can write into a variable that holds a number."""

from __future__ import annotations

import pytest
from ultra_deepagents.environment import env_int


@pytest.mark.parametrize(
    ("written", "number"), [(None, 5), ("", 5), ("  ", 5), (" 7 ", 7), ("0", 0)]
)
def test_a_missing_or_blank_variable_has_the_default(monkeypatch, written, number):
    monkeypatch.delenv("ULTRA_A_LIMIT", raising=False)
    if written is not None:
        monkeypatch.setenv("ULTRA_A_LIMIT", written)

    assert env_int("ULTRA_A_LIMIT", 5) == number


@pytest.mark.parametrize("written", ["4 GB", "1.5", "-1", "101"])
def test_a_value_that_cannot_be_right_is_refused_by_the_name_of_its_variable(monkeypatch, written):
    monkeypatch.setenv("ULTRA_A_LIMIT", written)

    with pytest.raises(ValueError, match=r"^ULTRA_A_LIMIT must be a whole number, from 0 to 100$"):
        env_int("ULTRA_A_LIMIT", 5, maximum=100)
