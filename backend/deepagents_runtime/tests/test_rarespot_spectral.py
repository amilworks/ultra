from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ultra_deepagents.rarespot.spectral import (  # noqa: E402
    SpectralInstabilityConfig,
    SpectralInstabilityScorer,
    detections,
)

YOLOV5 = Path(__file__).resolve().parents[3] / "third_party" / "yolov5"


def test_spectral_filter_preserves_shape_and_reports_retained_energy():
    scorer = SpectralInstabilityScorer(
        SpectralInstabilityConfig(imgsz=32, preservation_ratio=0.5)
    )
    feature_map = torch.rand((2, 4, 16, 16), dtype=torch.float32)

    filtered, diagnostics = scorer.apply_adaptive_spectral_filter(feature_map)

    assert filtered.shape == feature_map.shape
    assert len(diagnostics) == 2
    assert all(0.0 <= item["retained_energy_fraction"] <= 1.0 for item in diagnostics)
    assert all(item["dominant_channel_index"] >= 0 for item in diagnostics)


def test_discrepancy_breakdown_scores_lost_class_spatial_and_confidence_jitter():
    scorer = SpectralInstabilityScorer(SpectralInstabilityConfig())
    original = torch.tensor(
        [
            [0.0, 0.0, 20.0, 20.0, 0.90, 0.0],
            [40.0, 40.0, 60.0, 60.0, 0.80, 1.0],
            [80.0, 80.0, 100.0, 100.0, 0.70, 0.0],
        ]
    )
    filtered = torch.tensor(
        [
            [1.0, 1.0, 21.0, 21.0, 0.50, 0.0],
            [40.0, 40.0, 60.0, 60.0, 0.80, 0.0],
        ]
    )

    breakdown = scorer.discrepancy_breakdown(original, filtered)

    assert breakdown["lost"] == 1.0
    assert breakdown["class_jitter"] == 1.0
    assert breakdown["confidence_jitter"] == pytest.approx(0.4)
    assert breakdown["matched"] == 2.0
    assert breakdown["score"] == pytest.approx(2.0 * 1 + 0.5 * 1 + 0.25 * 0.4)


def _detections(monkeypatch, rows: list[list[float]]) -> torch.Tensor:
    # Rows as YOLOv5's Detect layer returns them: centre, size, objectness and
    # one probability per class.
    monkeypatch.syspath_prepend(str(YOLOV5))
    pytest.importorskip("utils.general")
    return detections(torch.tensor(rows), SpectralInstabilityConfig())


def test_confidence_shift_is_the_fall_the_detector_would_report(monkeypatch):
    before = _detections(monkeypatch, [[50.0, 50.0, 40.0, 40.0, 0.9, 0.95, 0.05]])
    after = _detections(monkeypatch, [[50.0, 50.0, 40.0, 40.0, 0.9, 0.35, 0.05]])

    scorer = SpectralInstabilityScorer(SpectralInstabilityConfig())
    breakdown = scorer.discrepancy_breakdown(before, after)

    assert breakdown["mean_confidence_shift"] == pytest.approx(0.9 * (0.95 - 0.35))


def test_the_score_counts_the_boxes_the_detector_reports(monkeypatch):
    found = _detections(
        monkeypatch,
        [
            [100.0, 100.0, 40.0, 40.0, 0.90, 0.50, 0.05],  # weaker than the box below
            [104.0, 100.0, 40.0, 40.0, 0.70, 0.95, 0.05],
            [300.0, 300.0, 40.0, 40.0, 0.30, 0.40, 0.20],  # 0.12, below the threshold
        ],
    )

    assert [round(value, 3) for value in found[0].tolist()] == [84.0, 80.0, 124.0, 120.0, 0.665, 0.0]
    assert len(found) == 1
