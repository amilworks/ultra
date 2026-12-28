"""Offline, equal-time replay of an adjudicated review queue. No model writes."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.training.rarespot.metrics import match_operating_point


def _labels(rows: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        x, y, w, h = (float(row["box"][k]) for k in ("x", "y", "width", "height"))
        if not (
            x >= 0
            and y >= 0
            and w > 0
            and h > 0
            and x + w <= width + 0.001
            and y + h <= height + 0.001
        ):
            raise ValueError("Expected boxes in the original image coordinates")
        result.append(
            {
                "class_id": RECIPE.class_names.index(row["class_name"]),
                "cx": x + w / 2,
                "cy": y + h / 2,
                "w": w,
                "h": h,
            }
        )
    return result


def compare(rows: list[dict[str, Any]], seconds: float, seed: int) -> dict[str, Any]:
    """Replay observed order against one preregistered random order, charging
    each image its recorded effort. A partly reviewed last frame earns no credit.
    """
    if not rows or not 0 < seconds < math.inf:
        raise ValueError("Supply a nonempty review ledger and a finite time budget")
    audited = {}
    for row in rows:
        sha = row["source_sha256"]
        cost = float(row["seconds"])
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or sha in audited or not 0 < cost < math.inf:
            raise ValueError("Expected unique image hashes and positive elapsed times")
        if row["status"] not in ("draft", "complete"):
            raise ValueError("Unknown review state")
        annotations = row["annotations"]
        if row["status"] == "complete" and any(
            a["decision"] not in ("accepted", "rejected") for a in annotations
        ):
            raise ValueError("An unresolved label cannot complete a review")
        width, height = int(row["width"]), int(row["height"])
        audited[sha] = (
            cost,
            row["status"] == "complete",
            _labels(row["audit"], width, height),
            _labels([a for a in annotations if a["decision"] == "accepted"], width, height),
        )

    def measure(order: list[str]) -> dict[str, Any]:
        truth, reviews = {}, {}
        spent, accurate = 0.0, 0
        for sha in order:
            cost, complete, gt, boxes = audited[sha]
            if spent + cost > seconds:
                break
            spent += cost
            if not complete:
                continue
            truth[sha], reviews[sha] = gt, boxes
            outcome = match_operating_point(
                gt_by_tile={sha: gt}, pred_by_tile={sha: boxes}, class_names=RECIPE.class_names
            )
            accurate += int(all(v["fp"] == v["fn"] == 0 for v in outcome["per_class"].values()))
        scores = match_operating_point(
            gt_by_tile=truth, pred_by_tile=reviews, class_names=RECIPE.class_names
        )
        return {
            "completed": len(truth),
            "accurate": accurate,
            "accurate_per_minute": accurate * 60 / seconds,
            "missed": sum(v["fn"] for v in scores["per_class"].values()),
            "extra": sum(v["fp"] for v in scores["per_class"].values()),
            "fp_per_empty_frame": scores["fp_per_empty_frame"],
            "per_class": scores["per_class"],
        }

    random_order = sorted(audited)
    random.Random(seed).shuffle(random_order)
    return {
        "seconds": seconds,
        "seed": seed,
        "observed": measure(list(audited)),
        "random": measure(random_order),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(compare(json.loads(args.ledger.read_text()), args.seconds, args.seed), indent=2)
    )
