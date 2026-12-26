from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fake_agent import FakeAgent, Published, TitleModel, run_of
from langchain_core.messages import AIMessage
from ultra_deepagents.run.finish import complete
from ultra_deepagents.run.recovery import RunState
from ultra_deepagents.run.usage import TokenUsage
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.title_generation import (
    ConversationTitle,
    ConversationTitleResult,
    _build_title_model,
    fallback_conversation_title,
    sanitize_generated_title,
)

RARESPOT = "Run RareSpot on this prairie dog image and discuss burrow detections."


class SilentModel(TitleModel):
    """Never answers."""

    canceled = False

    async def ainvoke(self, _messages: Any) -> AIMessage:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.canceled = True
            raise


def _settings(**values: Any) -> RuntimeSettings:
    return RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        title_generation_enabled=values.pop("title_generation_enabled", True),
        **values,
    )


def _title(
    model: Any,
    goal: str,
    *,
    messages: list[dict[str, Any]] | None = None,
    answer: str = "",
    outputs: tuple[dict[str, Any], ...] = (),
    grace_seconds: float = 2.0,
    **settings: Any,
) -> ConversationTitleResult:
    """The title that a run gets, whose agent takes no time at all."""

    async def scenario() -> ConversationTitleResult:
        title = ConversationTitle(
            "run-1",
            _settings(**settings),
            goal=goal,
            messages=messages or [{"role": "user", "content": goal}],
            model_factory=lambda _settings: model,
        )
        title.start()
        return await title.result(answer, list(outputs), grace_seconds=grace_seconds)

    return asyncio.run(scenario())


def test_the_model_is_asked_while_the_run_has_no_answer_yet():
    model = TitleModel("RareSpot Prairie Dog Analysis")

    result = _title(model, RARESPOT, answer="Detected prairie dogs and burrows.")

    assert result == ConversationTitleResult("RareSpot Prairie Dog Analysis", "llm", "deepseek_v4")
    [asked] = model.asked  # the title names a subject, so nobody asks again
    assert f"Goal: {RARESPOT}" in asked
    assert "Detected prairie dogs" not in asked


def test_a_title_without_a_subject_is_asked_for_again_with_the_answer():
    model = TitleModel("Image Content Analysis", "CT Head Scan Analysis")
    overlay = {"kind": "figure", "title": "Overlay", "path": "a.png", "tool_name": "collector"}

    result = _title(
        model,
        "Describe this image.",
        answer="This is a head CT with enlarged ventricles.",
        outputs=({"payload": overlay},),
    )

    assert result == ConversationTitleResult(
        "CT Head Scan Analysis", "llm", "deepseek_v4", "response_aware_upgrade"
    )
    assert "Assistant result: This is a head CT with enlarged ventricles." in model.asked[1]
    assert "Artifacts/tools: figure Overlay a.png collector" in model.asked[1]


def test_a_run_counts_what_its_title_took():
    model = TitleModel(
        "Image Content Analysis",
        "CT Head Scan Analysis",
        usage={"input_tokens": 71, "output_tokens": 9, "total_tokens": 80},
    )

    async def scenario() -> Published:
        events = Published()
        run = run_of(FakeAgent(), events)
        title = ConversationTitle(
            "run", run.settings, goal="Describe this.", messages=[], model_factory=lambda _: model
        )
        title.start()
        state = RunState([], from_checkpoint=False, usage=TokenUsage(1000, 50, 1050))
        await complete(run, state, "This is a head CT.", title)
        return events

    title_usage, completed = asyncio.run(scenario())

    assert title_usage["event_kind"] == "run.token_usage"
    assert title_usage["payload"] == {
        "usage_event_id": "run:title",
        "input_tokens": 142,
        "output_tokens": 18,
        "total_tokens": 160,
        "model": "deepseek_v4",
        "provider": "openai-compatible",
    }
    assert completed["payload"]["conversation_title"] == "CT Head Scan Analysis"
    assert completed["payload"]["usage"]["total_tokens"] == 1050 + 160


def test_the_first_title_stays_when_the_second_is_no_better():
    model = TitleModel("Image Content Analysis", "Image Data Overview")

    result = _title(model, "Describe this image.", answer="It is an image.")

    assert result == ConversationTitleResult("Image Content Analysis", "llm", "deepseek_v4")


def test_a_run_whose_title_model_fails_gets_a_title_of_its_words(caplog):
    goal = (
        "Please train a compact UNet segmentation model on the uploaded microscopy masks, "
        "save the weights, and plot training curves."
    )

    result = _title(TitleModel(RuntimeError("SECRET at /private/path")), goal)

    assert result.title == "UNet Segmentation Training"
    assert result.to_payload() == {
        "strategy": "fallback",
        "model": "deepseek_v4",
        "reason": "title_model_error",
    }
    [warning] = caplog.records
    assert warning.run_id == "run-1"
    assert "SECRET" in warning.exc_text


def test_a_title_of_words_also_knows_the_answer():
    result = _title(
        TitleModel(RuntimeError("away")),
        "Process the uploaded microscopy data as discussed.",
        answer="Trained a compact UNet segmentation model on the masks and saved weights.",
    )

    assert result.title == "UNet Segmentation Training"


@pytest.mark.parametrize("said", ['{"title": ""}', '{"title": null}', '{"title": "CT He', "{}"])
def test_the_json_of_an_answer_without_a_title_is_no_title(said):
    assert sanitize_generated_title(said) == ""
    assert sanitize_generated_title(f"Here it is: {said}") == ""


def test_a_run_does_not_wait_for_a_silent_title_model():
    model = SilentModel()

    result = _title(model, "Align the CT slices of these patients.", grace_seconds=0.05)

    assert (result.title, result.reason) == ("CT Slice Alignment", "early_title_unresolved")
    assert model.canceled


def test_a_run_that_ends_early_stops_the_call_of_the_title_model():
    model = SilentModel()

    async def scenario() -> None:
        title = ConversationTitle(
            "run-1", _settings(), goal="Hello.", messages=[], model_factory=lambda _settings: model
        )
        title.cancel()  # before there is a call
        title.start()
        await asyncio.sleep(0)
        title.cancel()
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert model.canceled


@pytest.mark.parametrize(
    ("enabled", "role", "reason"),
    [(True, "assistant", "thread_already_titled"), (False, "user", "disabled")],
)
def test_the_model_is_not_asked_when_nobody_needs_its_title(enabled, role, reason):
    model = TitleModel()

    result = _title(
        model,
        "Compare these two uploaded arXiv papers on attention mechanisms.",
        messages=[{"role": "user", "content": "first"}, {"role": role, "content": "second"}],
        title_generation_enabled=enabled,
    )

    assert (result.title, result.strategy) == ("Attention Paper Comparison", "fallback")
    assert result.reason == reason
    assert model.asked == []


class BindRecordingModel:
    def __init__(self):
        self.bind_kwargs = None

    def bind(self, **kwargs):
        self.bind_kwargs = kwargs
        return self


def test_build_title_model_disables_thinking_and_caps_tokens():
    recording = BindRecordingModel()

    model = _build_title_model(_settings(), lambda _settings: recording)

    assert model is recording
    assert recording.bind_kwargs == {
        "max_tokens": 96,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def test_build_title_model_keeps_model_unbound_when_thinking_allowed():
    recording = BindRecordingModel()

    model = _build_title_model(
        _settings(title_thinking_disabled=False), lambda _settings: recording
    )

    assert model is recording
    assert recording.bind_kwargs is None


def test_fallback_conversation_title_varies_across_scientific_prompt_shapes():
    cases = [
        (
            "Run RareSpot on the prairie dog block, quantify burrows, and upload outputs back to BisQue.",
            "RareSpot Burrow Quantification",
        ),
        (
            "Compare these two uploaded arXiv papers on attention mechanisms and create a limitations table.",
            "Attention Paper Comparison",
        ),
        (
            "Create a matplotlib y = x^2 and y = x^3 plot with the source code attached.",
            "Matplotlib Function Plot",
        ),
        (
            "Inspect this OME-TIFF time series for channel drift and summarize the image metadata.",
            "OME-TIFF Channel Drift",
        ),
        (
            "Write code and visualize how bubble sort works with a small animated trace.",
            "Bubble Sort Visualization",
        ),
    ]

    titles = [fallback_conversation_title(prompt) for prompt, _expected in cases]

    assert titles == [expected for _prompt, expected in cases]
    assert len(set(titles)) == len(cases)
    assert all(len(title) <= 52 for title in titles)


@pytest.mark.parametrize(
    ("goal", "title"),
    [
        ("Extract the protein alignment from this file", "Extract Protein Alignment From File"),
        ("Align the CT slices of these two patients", "CT Slice Alignment"),
        ("Find the tumour in this CT scan", "Find Tumour CT Scan"),
        ("Where does the UNet mask miss regions of high strain?", "UNet Segmentation"),
        ("How suitable is PCA for these samples?", "How Suitable PCA These Samples"),
        ("Plot the PCA of the iris data", "PCA Visualization"),
    ],
)
def test_fallback_titles_take_whole_words(goal, title):
    assert fallback_conversation_title(goal) == title
