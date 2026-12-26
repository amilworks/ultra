"""Which helpers a run gets, by its attached files, its words and the thread before it."""

from __future__ import annotations

import logging

import pytest
from ultra_deepagents.agent.surface import select_subagents
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings

NONE: list[str] = []
LOOK = ["vision-reasoner", "ocr-reader"]
CODE = ["code-runner", "qwen-code-runner"]
PAPERS = ["literature-reviewer"]


def _settings(**overrides) -> RuntimeSettings:
    return RuntimeSettings(
        **{
            "openai_base_url": "http://model.test/v1",
            "openai_model": "deepseek_v4",
            "qwen_vlm_enabled": True,
            "qwen_vlm_base_url": "http://vision.test/v1",
            "qwen_vlm_api_key": "key",
        }
        | overrides
    )


def _chosen(
    goal: str,
    *,
    files: tuple[tuple[str, str], ...] = (),
    earlier: tuple[str, ...] = (),
    settings: RuntimeSettings | None = None,
    **job,
) -> list[str]:
    payload = {
        "run_id": "run-1",
        "thread_id": "thread-1",
        "user_id": "user-1",
        "goal": goal,
        "messages": [
            *({"role": "user", "content": text} for text in earlier),
            # What the model wrote decides nothing.
            {"role": "assistant", "content": "I wrote a script that plots the image."},
            {"role": "user", "content": goal},
        ],
        "file_ids": [name for name, _ in files],
        "resource_descriptors": [
            {
                "type": "selected_resource",
                "file_id": name,
                "original_name": name,
                "resource_kind": kind,
            }
            for name, kind in files
        ],
    }
    context = RunJobEnvelope.from_dict(payload | job).to_context(
        artifact_root="/outputs", workspace_root="/workspace"
    )
    return [spec.name for spec in select_subagents(context, settings or _settings())]


@pytest.mark.parametrize(
    ("goal", "helpers"),
    [
        # Whole words, not parts of other words.
        ("What is a Voronoi tessellation?", NONE),
        ("That is an excellent summary, thanks.", NONE),
        ("The order was cancelled.", NONE),
        ("Explain the constraint on the strain tensor.", NONE),
        ("Improve this manuscript description.", NONE),
        ("What is a geometric mean?", NONE),
        ("Configure the photon counter in the context of scandium.", NONE),
        ("Which transcription factor binds here?", NONE),
        ("Count the cells.", LOOK),
        ("What does cell_count mean?", LOOK),
        ("Look at the second\none again.", LOOK),
        ("Transcribe the handwritten label.", LOOK),
        ("Is this a false-positive?", LOOK),
        ("Detect prairie dog burrows in this image.", LOOK),
        ("Analyze the RareSpot detections.", LOOK),
        # Every form of a word.
        ("Simulate the Lorenz system.", CODE),
        ("Run a simulation and analyse the metrics.", CODE),
        ("Debugging this workflow takes ages.", CODE),
        ("Is the result reproducible?", CODE),
        ("Run train_model.py", CODE),
        ("Plot the histogram.", LOOK + CODE),
        ("Solve a stochastic ODE.", NONE),
        ("Say hello.", NONE),
    ],
)
def test_words_of_the_request(goal: str, helpers: list[str]) -> None:
    assert _chosen(goal) == helpers


@pytest.mark.parametrize(
    ("name", "kind", "helpers"),
    [
        ("plate.tif", "image", LOOK),
        ("talk.mp4", "video", LOOK),
        ("brain.nii.gz", "file", LOOK),
        ("scan.pdf", "document", LOOK),
        ("slides.pptx", "document", LOOK),
        ("counts.csv", "table", CODE),
        ("counts.xlsx", "file", CODE),
        ("notes.md", "document", NONE),
        ("settings.json", "document", NONE),
    ],
)
def test_types_of_the_attached_files(name: str, kind: str, helpers: list[str]) -> None:
    assert _chosen("What is in here?", files=((name, kind),)) == helpers


def test_each_attached_file_counts() -> None:
    files = (("notes.md", "document"), ("counts.csv", "table"), ("plate.tif", "image"))
    assert _chosen("What is in here?", files=files) == LOOK + CODE


def test_a_file_that_the_job_does_not_describe_may_be_an_image() -> None:
    assert _chosen("What is in here?", file_ids=["upload-1"]) == LOOK
    assert _chosen("What is in here?", resource_uris=["bisque://image-1"]) == LOOK
    assert _chosen("What is in here?", dataset_uris=["bisque://dataset-1"]) == LOOK


@pytest.mark.parametrize(
    ("earlier", "helpers"),
    [
        (("Write a script that analyses this table.",), CODE),
        (("Describe the picture.",), LOOK),
        (("Describe the picture.", "Thanks.", "Write a script for it."), LOOK + CODE),
        (("Detect the prairie dogs and write a script for it.",), LOOK),
        (("Say hello.",), NONE),
    ],
)
def test_a_follow_up_has_the_helpers_of_the_turns_before(
    earlier: tuple[str, ...], helpers: list[str]
) -> None:
    assert _chosen("Now do the same for the second one.", earlier=earlier) == helpers


@pytest.mark.parametrize(
    ("name", "kind", "helpers"),
    [
        ("plate.tif", "image", LOOK),
        ("counts.csv", "table", CODE),
        ("notes.md", "document", NONE),
        ("paper.pdf", "document", PAPERS + LOOK),
    ],
)
def test_a_follow_up_has_the_helpers_of_the_files_before(
    name: str, kind: str, helpers: list[str]
) -> None:
    files = [{"original_name": name, "resource_kind": kind}]

    assert _chosen("Now the other one.", earlier_files=files) == helpers


def test_pages_and_tables_are_looked_at_in_an_ingested_paper() -> None:
    paper = {"knowledge_context": {"ingested_papers": [{"paper_id": "paper-1"}]}}

    assert _chosen("Read Table 2.", **paper) == PAPERS + LOOK
    assert _chosen("Now the other one.", earlier=("Read Table 2.",), **paper) == PAPERS + LOOK
    assert _chosen("Is this a suitable method?", **paper) == PAPERS
    assert _chosen("Read Table 2.") == NONE


@pytest.mark.parametrize(
    "overrides",
    [{"qwen_vlm_base_url": ""}, {"qwen_vlm_api_key": ""}, {"qwen_vlm_api_key": "EMPTY"}],
)
def test_a_vision_model_without_its_settings_is_reported_once(overrides, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="ultra_deepagents.agent.routing"):
        chosen = _chosen("Write a script for this image.", settings=_settings(**overrides))

    assert chosen == ["code-runner"]
    [warning] = caplog.records
    assert "QWEN_VLM_BASE_URL" in warning.message or "QWEN_VLM_API_KEY" in warning.message


def test_no_vision_helpers_without_the_vision_model(caplog) -> None:
    chosen = _chosen("Write a script for this image.", settings=_settings(qwen_vlm_enabled=False))

    assert chosen == ["code-runner"]
    assert not caplog.records
