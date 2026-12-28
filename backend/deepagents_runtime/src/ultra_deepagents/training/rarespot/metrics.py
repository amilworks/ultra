"""The pure half of the two-pass evaluation: parse, match and assemble. No torch."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.rarespot.tiling import xyxy_iou

DETECTION_SCHEMA = "detection.v1"
DETECTION_KERNEL = "yolov5_two_pass/v1"
REQUIRED_SLICES = ("prior_train", "held_out_test")

# YOLOv5 🚀 2026-07-01 Python-3.10.12 torch-2.3.1+cu121 CUDA:0 (NVIDIA H200, 143771MiB)
_RUNTIME_LINE = re.compile(r"torch-(\S+) (?:CUDA:\d+ \((.+), \d+MiB\)|(CPU))")


def parse_val_output(text: str, *, class_names: Sequence[str]) -> dict[str, Any]:
    """Parse the vendored val.py summary table (pf = '%22s' + '%11i'*2 +
    '%11.3g'*4: Class, Images, Labels, P, R, mAP@.5, mAP@.5:.95). The P/R
    columns are at val.py's floating max-F1 operating point — recorded under
    explicit *_max_f1 names so they are never mistaken for the numbers at the
    recipe's confidence."""
    known = {"all", *class_names}
    rows: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < 7:
            continue
        name = " ".join(tokens[:-6])
        if name not in known:
            continue
        try:
            parsed = [float(token) for token in tokens[-6:]]
        except ValueError:
            continue
        rows[name] = {
            "images": parsed[0],
            "labels": parsed[1],
            "precision_max_f1": parsed[2],
            "recall_max_f1": parsed[3],
            "ap50": parsed[4],
            "ap50_95": parsed[5],
        }
    if "all" not in rows:
        raise ValueError("val.py output carried no 'all' summary row - refusing to trust this pass")
    summary = rows["all"]
    per_class: dict[str, dict[str, Any]] = {}
    for name in class_names:
        row = rows.get(name)
        if row is None:
            continue
        per_class[name] = {
            "ap50": row["ap50"],
            "ap50_95": row["ap50_95"],
            "label_count": int(row["labels"]),
            "precision_max_f1": row["precision_max_f1"],
            "recall_max_f1": row["recall_max_f1"],
        }
    return {
        "map50": summary["ap50"],
        "map50_95": summary["ap50_95"],
        "images": int(summary["images"]),
        "labels": int(summary["labels"]),
        "per_class": per_class,
    }


def parse_runtime(text: str) -> dict[str, str]:
    """The PyTorch release and the device of a YOLOv5 pass, as it names them itself."""
    match = _RUNTIME_LINE.search(text)
    if match is None:
        raise ValueError("val.py did not say which PyTorch and device it ran on")
    torch, gpu, cpu = match.groups()
    return {"torch": torch, "device": gpu or cpu}


def read_yolo_rows(path: Path, *, with_conf: bool) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            row = {
                "class_id": int(float(parts[0])),
                "cx": float(parts[1]),
                "cy": float(parts[2]),
                "w": float(parts[3]),
                "h": float(parts[4]),
                "confidence": float(parts[5]) if with_conf and len(parts) > 5 else None,
            }
        except ValueError:
            continue
        rows.append(row)
    return rows


def _corners(box: dict[str, Any]) -> list[float]:
    half_w, half_h = box["w"] / 2.0, box["h"] / 2.0
    return [box["cx"] - half_w, box["cy"] - half_h, box["cx"] + half_w, box["cy"] + half_h]


def match_operating_point(
    *,
    gt_by_tile: dict[str, list[dict[str, Any]]],
    pred_by_tile: dict[str, list[dict[str, Any]]],
    class_names: Sequence[str],
    iou_threshold: float = RECIPE.match_iou,
) -> dict[str, Any]:
    """Fresh greedy IoU matcher for pass-2 operating-point metrics: per-class
    tp/fp/fn at the deployed conf, plus FP-per-empty-frame (which val.py cannot
    produce — its fp is back-derived at max-F1 and empty frames append nothing)."""
    id_to_name = {index: name for index, name in enumerate(class_names)}
    per_class: dict[str, dict[str, Any]] = {
        name: {"tp": 0, "fp": 0, "fn": 0, "predicted_count": 0, "label_count": 0}
        for name in class_names
    }
    empty_frame_count = 0
    fp_on_empty_frames = 0
    for tile, gt_rows in gt_by_tile.items():
        preds = sorted(
            pred_by_tile.get(tile, []),
            key=lambda row: float(row.get("confidence") or 0.0),
            reverse=True,
        )
        known_preds = [row for row in preds if row["class_id"] in id_to_name]
        if not gt_rows:
            empty_frame_count += 1
            for row in known_preds:
                stats = per_class[id_to_name[row["class_id"]]]
                stats["predicted_count"] += 1
                stats["fp"] += 1
                fp_on_empty_frames += 1
            continue
        matched: set[int] = set()
        for row in known_preds:
            stats = per_class[id_to_name[row["class_id"]]]
            stats["predicted_count"] += 1
            best_iou = 0.0
            best_index: int | None = None
            for index, gt_row in enumerate(gt_rows):
                if index in matched or gt_row["class_id"] != row["class_id"]:
                    continue
                iou = xyxy_iou(_corners(row), _corners(gt_row))
                if iou >= iou_threshold and iou > best_iou:
                    best_iou, best_index = iou, index
            if best_index is not None:
                matched.add(best_index)
                stats["tp"] += 1
            else:
                stats["fp"] += 1
        for index, gt_row in enumerate(gt_rows):
            name = id_to_name.get(gt_row["class_id"])
            if name is None:
                continue
            per_class[name]["label_count"] += 1
            if index not in matched:
                per_class[name]["fn"] += 1

    for stats in per_class.values():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        stats["precision"] = round(tp / (tp + fp), 6) if (tp + fp) else None
        stats["recall"] = round(tp / (tp + fn), 6) if (tp + fn) else None
    total_tp = sum(stats["tp"] for stats in per_class.values())
    total_fp = sum(stats["fp"] for stats in per_class.values())
    total_fn = sum(stats["fn"] for stats in per_class.values())
    return {
        "precision": round(total_tp / (total_tp + total_fp), 6) if (total_tp + total_fp) else None,
        "recall": round(total_tp / (total_tp + total_fn), 6) if (total_tp + total_fn) else None,
        "fp_per_empty_frame": (
            round(fp_on_empty_frames / empty_frame_count, 6) if empty_frame_count else None
        ),
        "empty_frame_count": empty_frame_count,
        "fp_on_empty_frames": fp_on_empty_frames,
        "per_class": per_class,
    }


def assemble_detection_metrics(
    *,
    class_names: Sequence[str],
    slices: dict[str, dict[str, Any]],
    pass1_by_slice: dict[str, dict[str, Any]],
    op_metrics: dict[str, Any] | None,
    operating_point: dict[str, Any],
    kernel: str = DETECTION_KERNEL,
    passes: int | None = None,
    wall_clock_s: float = 0.0,
    runtime: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pure aggregation over parsed pass outputs into the detection.v1 blob.

    The five mandatory conventions (plan 7.4): (1) per_slice always present
    with both slice names — an EMPTY held_out_test emits label_count 0 with
    null metric values, never an omitted key; (2) per_class always present
    keyed by manifest class names; (3) predicted_count/label_count always
    present per class under exactly those key names; (4) per-slice label_count
    present for the min-support rule; (5) null metric values only where the
    enclosing scope's label_count == 0.
    """
    per_slice: dict[str, dict[str, Any]] = {}
    populated: list[tuple[str, int, dict[str, Any]]] = []
    for name in REQUIRED_SLICES:
        spec = dict(slices.get(name) or {})
        label_count = max(0, int(spec.get("label_count") or 0))
        spec_per_class = {
            class_name: int((spec.get("per_class_label_count") or {}).get(class_name) or 0)
            for class_name in class_names
        }
        pass1 = pass1_by_slice.get(name)
        if label_count > 0 and pass1:
            populated.append((name, label_count, pass1))
            slice_classes: dict[str, dict[str, Any]] = {}
            for class_name in class_names:
                row = dict((pass1.get("per_class") or {}).get(class_name) or {})
                class_labels = int(row.get("label_count") or spec_per_class[class_name])
                slice_classes[class_name] = {
                    "ap50": row.get("ap50") if class_labels > 0 else None,
                    "ap50_95": row.get("ap50_95") if class_labels > 0 else None,
                    "label_count": class_labels,
                }
            per_slice[name] = {
                "map50": pass1.get("map50"),
                "map50_95": pass1.get("map50_95"),
                "label_count": label_count,
                "per_class": slice_classes,
            }
        else:
            per_slice[name] = {
                "map50": None,
                "map50_95": None,
                "label_count": label_count,
                "per_class": {
                    class_name: {
                        "ap50": None,
                        "ap50_95": None,
                        "label_count": spec_per_class[class_name],
                    }
                    for class_name in class_names
                },
            }

    op_per_class = dict((op_metrics or {}).get("per_class") or {})
    per_class: dict[str, dict[str, Any]] = {}
    for class_name in class_names:
        weight = 0
        ap50_acc = 0.0
        ap95_acc = 0.0
        for _, _, pass1 in populated:
            row = (pass1.get("per_class") or {}).get(class_name) or {}
            class_labels = int(row.get("label_count") or 0)
            if class_labels > 0 and row.get("ap50") is not None:
                ap50_acc += float(row["ap50"]) * class_labels
                ap95_acc += float(row.get("ap50_95") or 0.0) * class_labels
                weight += class_labels
        op_row = dict(op_per_class.get(class_name) or {})
        spec_total = sum(
            int(((slices.get(name) or {}).get("per_class_label_count") or {}).get(class_name) or 0)
            for name in REQUIRED_SLICES
        )
        per_class[class_name] = {
            "ap50": round(ap50_acc / weight, 6) if weight else None,
            "ap50_95": round(ap95_acc / weight, 6) if weight else None,
            "recall_at_op": op_row.get("recall"),
            "precision_at_op": op_row.get("precision"),
            "predicted_count": int(op_row.get("predicted_count") or 0),
            "label_count": int(op_row.get("label_count") or 0) or spec_total or weight,
        }

    total_weight = sum(label_count for _, label_count, _ in populated)
    if total_weight:
        aggregate_map50 = round(
            sum(
                float(pass1.get("map50") or 0.0) * label_count
                for _, label_count, pass1 in populated
            )
            / total_weight,
            6,
        )
        aggregate_map50_95 = round(
            sum(
                float(pass1.get("map50_95") or 0.0) * label_count
                for _, label_count, pass1 in populated
            )
            / total_weight,
            6,
        )
    else:
        aggregate_map50 = None
        aggregate_map50_95 = None

    return {
        "schema": DETECTION_SCHEMA,
        "aggregate": {
            "map50": aggregate_map50,
            "map50_95": aggregate_map50_95,
            "precision_at_op": (op_metrics or {}).get("precision"),
            "recall_at_op": (op_metrics or {}).get("recall"),
            "fp_per_empty_frame": (op_metrics or {}).get("fp_per_empty_frame"),
            "operating_point": dict(operating_point),
        },
        "per_class": per_class,
        "per_slice": per_slice,
        "eval": {
            "passes": passes if passes is not None else len(populated) + (1 if op_metrics else 0),
            "kernel": kernel,
            "wall_clock_s": round(float(wall_clock_s), 3),
            "runtime": dict(runtime or {}),
        },
    }
