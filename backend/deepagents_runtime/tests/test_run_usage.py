"""How the tokens of a run's model calls are read, added up and named."""

from __future__ import annotations

from typing import Any

import pytest
from fake_agent import model_finished
from ultra_deepagents.run.usage import TokenUsage, usage_event_id


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ({"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}, TokenUsage(8, 2, 10)),
        ({"input_tokens": 8, "output_tokens": 2}, TokenUsage(8, 2, 10)),
        ({"total_tokens": 10}, TokenUsage(0, 0, 10)),
        ({"input_tokens": "8", "output_tokens": -2, "total_tokens": None}, TokenUsage(8, 0, 8)),
        ({"input_tokens": "many"}, TokenUsage()),
        (None, TokenUsage()),
    ],
)
def test_reads_what_a_provider_reports(reported: Any, expected: TokenUsage) -> None:
    assert TokenUsage.read(reported) == expected


def test_only_a_call_that_took_tokens_counts() -> None:
    assert not TokenUsage(model="deepseek_v4")
    assert TokenUsage(total_tokens=1)


def test_a_sum_has_the_first_model_that_is_known() -> None:
    first = TokenUsage.read({"input_tokens": 8, "output_tokens": 2, "model": " deepseek_v4 "})
    usage = TokenUsage() + first + TokenUsage(1, 1, 2, model="qwen3-vl")

    assert usage.payload() == {
        "input_tokens": 9,
        "output_tokens": 3,
        "total_tokens": 12,
        "model": "deepseek_v4",
    }
    assert "model" not in TokenUsage(1, 1, 2).payload()


def test_a_model_call_has_the_same_id_in_every_attempt() -> None:
    assert usage_event_id("run-1", model_finished(step="model:4f2")) == "run-1:model:model:4f2"


def test_a_long_step_name_becomes_a_short_id() -> None:
    step = "|".join(["tools:4f2"] * 40)
    first, second = (
        usage_event_id("run-1", model_finished(step=name)) for name in (step, f"{step}|model:1")
    )

    assert first != second
    assert max(len(first), len(second)) < 60
