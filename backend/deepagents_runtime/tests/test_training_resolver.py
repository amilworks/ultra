"""ServingWeightsResolver: its two requests, and what a failure of each means for the run."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from tool_harness import FakeControlPlane
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.training.resolver import ServingWeightsResolver

MODEL = "yolov5_rarespot"
RESOLVE = f"/v2/training/models/{MODEL}/resolve"
OBSERVATIONS = f"/v2/training/models/{MODEL}/canary-observations"
OBSERVATION = {
    "run_id": "run-1",
    "canary_version_id": "v1",
    "canary_metrics": {"detection_count": 3},
}
RESOLUTION = {
    "model_key": MODEL,
    "weights_uri": "/srv/training-store/weights/yolov5_rarespot/v1/weights.pt",
    "weights_sha256": "a" * 64,
    "version_id": "yolov5_rarespot-v1",
    "is_canary": True,
    "is_baked": False,
}


def _resolver() -> ServingWeightsResolver:
    return ServingWeightsResolver(
        RuntimeSettings(
            openai_base_url="http://model.test/v1",
            openai_model="model",
            control_base_url="http://control.test:8088",
            control_worker_token="worker-token",
            control_status_timeout_seconds=2.0,
        )
    )


def test_the_worker_asks_which_version_answers_a_run(monkeypatch) -> None:
    control = FakeControlPlane(monkeypatch, {RESOLVE: RESOLUTION})
    assert _resolver().resolve(MODEL, "run 1&2") == RESOLUTION

    [request] = control.requests
    assert request.method == "GET"
    assert str(request.url) == f"http://control.test:8088{RESOLVE}?run_id=run+1%262"
    assert request.headers["X-Ultra-Worker-Token"] == "worker-token"
    assert set(request.extensions["timeout"].values()) == {2.0}


def test_a_run_on_the_version_of_a_live_trial_is_reported(monkeypatch) -> None:
    control = FakeControlPlane(monkeypatch, {OBSERVATIONS: (201, {"observation_id": "obs-1"})})
    assert _resolver().record_canary_observation(MODEL, OBSERVATION) == {"observation_id": "obs-1"}

    [request] = control.requests
    assert request.method == "POST"
    assert json.loads(request.content) == OBSERVATION


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (httpx.ConnectError("refused"), "No answer from the control plane (ConnectError)"),
        (httpx.ReadTimeout("late"), "The control plane did not answer in time"),
        ((404, {"error": "unknown model"}), "unknown model (HTTP 404)"),
        ((500, {}), "Internal Server Error (HTTP 500)"),
    ],
)
def test_a_run_goes_on_without_an_answer_and_the_log_says_why(
    monkeypatch, caplog, answer, said
) -> None:
    FakeControlPlane(monkeypatch, {RESOLVE: answer, OBSERVATIONS: answer})
    with caplog.at_level(logging.WARNING):
        assert _resolver().resolve(MODEL, "run-1") is None
        assert _resolver().record_canary_observation(MODEL, OBSERVATION) is None
    assert [record.getMessage() for record in caplog.records] == [
        f"GET {RESOLVE}?run_id=run-1 did not work: {said}",
        f"POST {OBSERVATIONS} did not work: {said}",
    ]


def test_an_answer_that_is_no_object_counts_as_none(monkeypatch) -> None:
    FakeControlPlane(monkeypatch, {RESOLVE: ["v1"]})
    assert _resolver().resolve(MODEL, "run-1") is None
