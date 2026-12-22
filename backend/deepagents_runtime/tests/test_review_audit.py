import pytest
from ultra_deepagents.training.review_audit import compare


def test_equal_budget_charges_uncertain_time_and_counts_unmatched_boxes():
    dog = {
        "class_name": "prairie_dog",
        "box": {"x": 0, "y": 10, "width": 6, "height": 8},
        "decision": "accepted",
    }
    base = {
        "width": 32,
        "height": 32,
        "seconds": 10,
        "annotations": [dog],
        "audit": [dog],
        "status": "complete",
    }
    rows = [
        {**base, "source_sha256": "a" * 64},
        {**base, "source_sha256": "b" * 64, "status": "draft"},
        {**base, "source_sha256": "c" * 64, "audit": []},
        {**base, "source_sha256": "d" * 64, "annotations": []},
        {**base, "source_sha256": "e" * 64},
    ]
    scores = compare(rows, 49, 42)
    assert scores == compare(rows, 49, 42)
    result = scores["observed"]
    assert result["completed"] == 3 and result["accurate"] == 1
    assert result["accurate_per_minute"] == pytest.approx(60 / 49)
    assert result["missed"] == result["extra"] == result["fp_per_empty_frame"] == 1
    assert result["per_class"]["prairie_dog"]["recall"] == 0.5
    with pytest.raises(ValueError):
        compare(rows + rows, 49, 42)
