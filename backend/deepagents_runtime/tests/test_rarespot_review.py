"""RareSpot review contracts between the Go control plane and the worker.

Snapshots here are shaped exactly like Go's prepareTrainingReviewSnapshot
(review-manifest.json, <frame>.JPG and, for labeled frames, <frame>.JPG.xml in
the trainer's gt2 layout). Nothing needs the test-prairie fixtures, so these
run everywhere.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.training.adapters import MaterializeContext, TrainContext
from ultra_deepagents.training.envelope import TrainingJobEnvelope
from ultra_deepagents.training.rarespot_adapter import (
    RareSpotAdapter,
    _flight,
    _review_manifest,
    _source_groups,
    _validation_units,
)
from ultra_deepagents.training.worker import TrainingJobProcessor, TrainingWorkerSettings


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _go_xml(name: str, boxes: list[tuple[str, float, float, float, float]]) -> str:
    # Mirrors trainingReviewXML: gt2 layer, both class groups always present.
    groups = []
    for cls in ("prairie_dog", "burrow"):
        rects = "".join(
            f'<rectangle><vertex index="0" x="{x}" y="{y}"></vertex>'
            f'<vertex index="1" x="{x + w}" y="{y + h}"></vertex></rectangle>'
            for c, x, y, w, h in boxes
            if c == cls
        )
        groups.append(f'<gobject name="{cls}">{rects}</gobject>')
    return (
        f'<image name="{name}" resource_uniq="res"><gobject name="gt2">'
        f"{''.join(groups)}</gobject></image>"
    )


def _noise(seed: int) -> Image.Image:
    # A coarse random checkerboard: distinct low frequencies per frame, so
    # near-duplicate (pHash) grouping never merges two seeds.
    rng = random.Random(seed)
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    for y in range(0, 512, 64):
        for x in range(0, 512, 64):
            if rng.random() < 0.5:
                draw.rectangle((x, y, x + 63, y + 63), fill="gray")
    return image


def _snapshot(root: Path, frames: list[dict], *, score: bool) -> str:
    rows = []
    for index, f in enumerate(frames):
        img = root / f"{f['frame_id']}.JPG"
        image = _noise(f.get("seed", index))
        ImageDraw.Draw(image).rectangle((100, 100, 140, 140), fill="black")
        image.save(img, format="JPEG")
        row = {
            "frame_id": f["frame_id"],
            "source_sha256": _sha(img),
            "revision": f.get("revision", 3),
        }
        if not score:
            xml = root / f"{f['frame_id']}.JPG.xml"
            xml.write_text(_go_xml(f["name"], f["boxes"]))
            row["label_sha256"] = _sha(xml)
        rows.append(row)
    manifest = json.dumps({"frames": rows, "owner": "user-1"}, separators=(",", ":")).encode()
    (root / "review-manifest.json").write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest()


def _frame(frame_id: str, name: str, *boxes: tuple[str, float, float, float, float]) -> dict:
    return {"frame_id": frame_id, "name": name, "boxes": list(boxes)}


DOG = ("prairie_dog", 100, 100, 20, 20)


def _processor(tmp_path: Path, client: object) -> TrainingJobProcessor:
    settings = TrainingWorkerSettings(
        runtime=RuntimeSettings(openai_base_url="http://x/v1", openai_model="m"),
        workdir_root=str(tmp_path / "work"),
    )
    return TrainingJobProcessor(settings, client)


# ---------------------------------------------------------------- suggestions


def _score_ctx(tmp_path: Path, monkeypatch, boxes: list[dict]) -> tuple[MaterializeContext, Path]:
    snap = tmp_path / "training-review-x"
    snap.mkdir()
    digest = _snapshot(
        snap, [{"frame_id": "frame_a1"}, {"frame_id": "frame_b2", "revision": 7}], score=True
    )
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")

    def fake_predict(*, image_paths, output_dir, config, progress_callback=None):
        assert config.weights_path == weights and config.conf == 0.25 and config.iou == 0.45
        return [{"input_path": str(p), "boxes": boxes} for p in image_paths], None

    import ultra_deepagents.rarespot.inference as inference

    monkeypatch.setattr(inference, "predict_sources", fake_predict)
    work = tmp_path / "work"
    work.mkdir()
    params = {
        "purpose": "review_score",
        "frame_source": "local_directory",
        "frame_source_dir": str(snap),
        "review_pool_digest": digest,
        "weights_uri": str(weights),
    }
    return MaterializeContext(purpose="sync", params=params, workdir=work), work


def test_score_reviews_output_matches_go_receipt(tmp_path, monkeypatch):
    boxes = [
        {
            "class_id": 0,
            "class_name": "prairie_dog",
            "confidence": 0.61,
            "xyxy": [10.0, 12.5, 30.25, 40.0],
            "stability": 0.75,
        },
        # 1.5 px wide: below the reviewable minimum, dropped.
        {"class_id": 1, "class_name": "burrow", "confidence": 0.3, "xyxy": [5.0, 5.0, 6.5, 30.0]},
    ]
    ctx, work = _score_ctx(tmp_path, monkeypatch, boxes)
    result = RareSpotAdapter().score_reviews(ctx)
    assert re.fullmatch(r"[0-9a-f]{64}", result["weights_sha256"])
    # The settings that shaped these suggestions travel with them.
    assert result["configuration"]["conf"] == 0.25 and result["configuration"]["iou"] == 0.45
    assert {"tile_size", "tile_overlap", "stability", "stability_match_iou"} <= set(
        result["configuration"]
    )
    assert {r["frame_id"] for r in result["suggestions"]} == {"frame_a1", "frame_b2"}
    for row in result["suggestions"]:
        assert re.fullmatch(r"[0-9a-f]{16}", row["phash"])
        assert isinstance(row["revision"], int)
        assert len(row["proposals"]) == 1
        prop = row["proposals"][0]
        assert prop["class_name"] == "prairie_dog"
        assert prop["box"] == {"x": 10.0, "y": 12.5, "width": 20.25, "height": 27.5}
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", prop["id"])
    # The scratch tiles are removed; only the empty job workdir remains.
    assert list(work.iterdir()) == []
    json.dumps(result)  # What Go decodes.


def test_score_reviews_names_an_unsupported_class(tmp_path, monkeypatch):
    boxes = [{"class_id": 2, "class_name": "badger", "confidence": 0.9, "xyxy": [0, 0, 20, 20]}]
    ctx, _ = _score_ctx(tmp_path, monkeypatch, boxes)
    with pytest.raises(ValueError, match="Unsupported RareSpot class 'badger'"):
        RareSpotAdapter().score_reviews(ctx)


def test_score_reviews_names_a_missing_checkpoint_without_a_host_path(tmp_path, monkeypatch):
    ctx, _ = _score_ctx(tmp_path, monkeypatch, [])
    (tmp_path / "w.pt").unlink()
    with pytest.raises(ValueError) as caught:
        RareSpotAdapter().score_reviews(ctx)
    assert str(caught.value) == (
        "RareSpot weights not found. Place the checkpoint at data/models/yolo/RareSpotWeights.pt."
    )


# -------------------------------------------------------------- snapshot checks


def test_review_manifest_rejects_tampered_or_missing_snapshot(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    digest = _snapshot(snap, [_frame("f1", "A__0001.JPG")], score=False)
    params = {"frame_source_dir": str(snap), "review_pool_digest": digest}
    assert set(_review_manifest(params)) == {"f1"}
    (snap / "f1.JPG.xml").write_text("<image/>")
    with pytest.raises(ValueError, match="labels changed"):
        _review_manifest(params)
    # A removed or unreadable snapshot is a reviewer-facing message, not an OSError.
    for bad in ({**params, "frame_source_dir": str(tmp_path / "gone")}, {}):
        with pytest.raises(ValueError, match="no longer available"):
            _review_manifest(bad)
    (snap / "review-manifest.json").write_bytes(b"not json")
    garbled = {**params, "review_pool_digest": hashlib.sha256(b"not json").hexdigest()}
    with pytest.raises(ValueError, match="no longer available"):
        _review_manifest(garbled)


def test_review_sync_receipt_counts_groups_and_discards_tiles(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    digest = _snapshot(
        snap,
        [
            _frame("f1", "SiteA_Run1__0001.JPG", DOG),
            _frame("f2", "SiteA_Run1__0002.JPG", ("burrow", 200, 200, 30, 30)),
            _frame("f3", "SiteB_Run9__0001.JPG", ("burrow", 50, 60, 10, 12)),
        ],
        score=False,
    )

    class Client:
        def upsert_model_status(self, *a, **k):
            raise AssertionError("review sync must not write global status")

    processor = _processor(tmp_path, Client())
    job = TrainingJobEnvelope.from_dict(
        {
            "job_id": "j1",
            "model_key": "yolov5_rarespot",
            "job_type": "training.sync",
            "owner_user_id": "user-1",
            "params": {
                "purpose": "sync",
                "frame_source": "local_directory",
                "frame_source_dir": str(snap),
                "review_pool_digest": digest,
                "review_active_version": "v0",
            },
        }
    )
    summary = asyncio.run(processor._sync(job, RareSpotAdapter()))
    assert "terminal_status" not in summary
    assert summary["review_pool_digest"] == digest
    assert summary["item_count"] == 3
    assert summary["per_class"] == {"prairie_dog": 1, "burrow": 2}
    assert summary["total_objects"] == 3
    # SiteA frames share a flight; SiteB is separate (no GPS in synthetic JPEGs).
    assert summary["independent_groups"] == 2
    # Only counts leave a review check: its tiles are gone.
    assert not (tmp_path / "work" / "goldgate-sync-j1").exists()


# ------------------------------------------------------------- training split


def _local_pool(root: Path, frames: list[tuple[str, int]]) -> None:
    """frames: (name stem, seed) with one prairie dog each, labeled in gt2."""
    root.mkdir()
    for stem, seed in frames:
        image = _noise(seed)
        image.save(root / f"{stem}.JPG", format="JPEG")
        (root / f"{stem}.JPG.xml").write_text(_go_xml(f"{stem}.JPG", [DOG]))


def _rows_by_split(dataset: Path) -> dict[str, set[str]]:
    manifest = json.loads((dataset / "manifest.json").read_text())
    result: dict[str, set[str]] = {"train": set(), "val": set()}
    for row in manifest["rows"]:
        if row["label_sha256"]:
            result[row["split"]].add(row["tile"].rsplit("_", 2)[0])
    return result


def test_validation_units_follow_labeled_tile_share():
    # 45 images of one flight and 5 of another: the large flight never validates alone.
    assert _validation_units({"big": 450, "small": 50}) == {"small"}
    assert _validation_units({"big": 9, "small": 1}) == {"small"}
    # Smallest first until about 10% of labeled tiles; at least one unit trains.
    assert _validation_units({"a": 1, "b": 1, "c": 1, "d": 100}) == {"a", "b", "c"}
    assert _validation_units({"a": 5, "b": 5}) == {"a"}
    shares = {f"g{i}": 10 for i in range(30)}
    assert len(_validation_units(shares)) == 3


def test_finetune_split_holds_out_the_small_flight(tmp_path):
    source = tmp_path / "frames"
    _local_pool(
        source,
        [(f"BigRun__{i:04d}", i) for i in range(1, 5)] + [("SmallRun__0001", 99)],
    )
    work = tmp_path / "job"
    work.mkdir()
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work)
    RareSpotAdapter()._assemble_finetune_dataset(ctx)
    split = _rows_by_split(work / "dataset")
    assert split["val"] == {"SmallRun__0001"}
    assert split["train"] == {f"BigRun__{i:04d}" for i in range(1, 5)}
    manifest = json.loads((work / "dataset" / "manifest.json").read_text())
    assert manifest["split_unit"] == "source_group" and manifest["warnings"] == []
    assert manifest["splits"]["val"]["labeled_tiles"] == 1
    assert manifest["splits"]["val"]["labels"] == 1
    assert manifest["splits"]["train"]["labeled_tiles"] == 4


def test_single_flight_bisque_pool_validates_whole_frames(tmp_path):
    source = tmp_path / "frames"
    _local_pool(source, [(f"OneRun__{i:04d}", i) for i in range(1, 4)])
    work = tmp_path / "job"
    work.mkdir()
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work)
    RareSpotAdapter()._assemble_finetune_dataset(ctx)
    split = _rows_by_split(work / "dataset")
    assert split["train"] and split["val"] and split["train"].isdisjoint(split["val"])
    manifest = json.loads((work / "dataset" / "manifest.json").read_text())
    assert manifest["split_unit"] == "frame"
    assert manifest["warnings"][0].startswith("single_source_group")


def test_review_pool_needs_two_independent_flights(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    digest = _snapshot(
        snap,
        [_frame("f1", "Run1__0001.JPG", DOG), _frame("f2", "Run1__0002.JPG", DOG)],
        score=False,
    )
    work = tmp_path / "job"
    work.mkdir()
    params = {
        "frame_source": "local_directory",
        "frame_source_dir": str(snap),
        "review_pool_digest": digest,
    }
    with pytest.raises(RuntimeError, match="two independent flights"):
        RareSpotAdapter()._assemble_finetune_dataset(TrainContext(params=params, workdir=work))


def test_redelivery_reuses_the_first_complete_dataset(tmp_path):
    from unittest import mock

    import ultra_deepagents.training.rarespot_adapter as adapter_module

    source = tmp_path / "frames"
    _local_pool(source, [("RunA__0001", 1), ("RunB__0001", 2)])
    work = tmp_path / "job"
    dataset = work / "dataset"
    # A build interrupted before manifest.json leaves no dataset to keep.
    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "train" / "Stale__0001_0_0.jpg").write_bytes(b"stale")
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work, job_id="job-1")
    adapter = RareSpotAdapter()
    first = adapter._assemble_finetune_dataset(ctx)
    assert first[3] == {"split_unit": "source_group", "validation_share": 0.5, "warnings": []}
    assert not list(dataset.glob("images/*/Stale__*"))
    assert dataset.stat().st_mode & 0o777 == 0o755
    frozen = (dataset / "manifest.json").read_bytes()
    marker = dataset / "in-use-by-compute-service"
    marker.write_text("open")
    # A redelivery while the fine-tune still reads the dataset touches nothing.
    assert adapter._assemble_finetune_dataset(ctx) == first
    # Neither do changed labels: the resumed fine-tune reopens these files, so
    # the job keeps its first dataset, manifest digest and tile count.
    (source / "RunB__0001.JPG.xml").write_text(
        _go_xml("RunB__0001.JPG", [DOG, ("burrow", 300, 300, 30, 30)])
    )
    with mock.patch.object(adapter_module.logger, "warning") as warning:
        assert adapter._assemble_finetune_dataset(ctx) == first
    message, job_id = warning.call_args.args
    assert "keeps its first dataset" in message and job_id == "job-1"
    assert marker.exists()
    assert (dataset / "manifest.json").read_bytes() == frozen
    [labels] = dataset.glob("labels/*/RunB__0001_0_0.txt")
    assert len(labels.read_text().splitlines()) == 1
    assert sorted(p.name for p in work.iterdir() if p.name.startswith("dataset")) == ["dataset"]
    assert (dataset / "data.yaml").read_text().startswith(f"path: {dataset}\n")


def test_redelivery_keeps_a_dataset_with_the_older_manifest_layout(tmp_path):
    from ultra_deepagents.training.rarespot_adapter import _sha256_file

    # A fine-tune running when this worker is deployed reads a dataset whose
    # manifest has no split_unit, splits or warnings. It is kept too.
    source = tmp_path / "frames"
    _local_pool(source, [("RunA__0001", 1), ("RunB__0001", 2)])
    dataset = tmp_path / "job" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "data.yaml").write_text(f"path: {dataset}\n")
    rows = [
        {"tile": "RunA__0001_0_0.jpg", "split": "val", "label_sha256": "a" * 64},
        {"tile": "RunB__0001_0_0.jpg", "split": "train", "label_sha256": "b" * 64},
        {"tile": "RunB__0001_0_1.jpg", "split": "train", "label_sha256": ""},
    ]
    older = json.dumps({"excluded_frames": 0, "phash_kernel": "k", "rows": rows}).encode()
    (dataset / "manifest.json").write_bytes(older)
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=dataset.parent)
    data_yaml, digest, tile_count, split = RareSpotAdapter()._assemble_finetune_dataset(ctx)
    assert (dataset / "manifest.json").read_bytes() == older
    assert (data_yaml, digest, tile_count) == (
        str(dataset / "data.yaml"),
        _sha256_file(dataset / "manifest.json"),
        3,
    )
    assert split == {"split_unit": None, "validation_share": 0.5, "warnings": []}


def test_small_held_out_flight_is_reported_as_a_low_validation_share(tmp_path):
    # One flight always trains, so validation holds only the small flight.
    for big, warnings in ((9, []), (10, ["low_validation_share: 1 of 11 labeled tiles"])):
        source = tmp_path / f"frames-{big}"
        frames = [(f"BigRun__{i:04d}", i) for i in range(1, big + 1)]
        _local_pool(source, [*frames, ("SmallRun__0001", 99)])
        work = tmp_path / f"job-{big}"
        work.mkdir()
        ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work)
        *_, split = RareSpotAdapter()._assemble_finetune_dataset(ctx)
        assert split == {
            "split_unit": "source_group",
            "validation_share": round(1 / (big + 1), 4),
            "warnings": warnings,
        }
        manifest = json.loads((work / "dataset" / "manifest.json").read_text())
        assert manifest["warnings"] == warnings
        assert manifest["splits"]["val"]["labeled_tiles"] == 1


def test_train_reports_the_split_and_resubmits_the_same_fine_tune(tmp_path, monkeypatch):
    import ultra_deepagents.training.rarespot_adapter as adapter_module

    source = tmp_path / "frames"
    _local_pool(source, [("RunA__0001", 1), ("RunB__0001", 2)])
    best = tmp_path / "best.pt"
    best.write_bytes(b"best")
    warm = tmp_path / "warm.pt"
    warm.write_bytes(b"warm")
    submitted: list[tuple[str | None, dict]] = []

    class ComputeService:
        def submit_and_wait(
            self, *, executor, spec, idempotency_key=None, on_progress=None, should_cancel=None
        ):
            submitted.append((idempotency_key, spec))
            return {"weights_uri": str(best)}

    monkeypatch.setattr(adapter_module, "_compute_service_client", ComputeService)
    work = tmp_path / "job"
    work.mkdir()
    params = {"frame_source_dir": str(source), "weights_uri": str(warm)}
    ctx = TrainContext(params=params, workdir=work, job_id="job-1")
    first = RareSpotAdapter().train(ctx)
    assert first["split"] == {"split_unit": "source_group", "validation_share": 0.5, "warnings": []}
    # Redelivered after the labels changed, the job submits the same spec under
    # the same key, so the compute service resumes the fine-tune it started.
    (source / "RunB__0001.JPG.xml").write_text(
        _go_xml("RunB__0001.JPG", [DOG, ("burrow", 300, 300, 30, 30)])
    )
    assert RareSpotAdapter().train(ctx) == first
    assert submitted[1] == submitted[0]
    key, spec = submitted[0]
    assert key == "job-1:finetune"
    assert spec["new_tile_count"] == first["new_tile_count"] == 2


# -------------------------------------------------------------- label counting


def test_dropped_box_is_neither_a_count_nor_a_background_tile(tmp_path) -> None:
    source = tmp_path / "tiny"
    source.mkdir()
    Image.new("RGB", (512, 512)).save(source / "image.JPG")
    xml = source / "image.JPG.xml"
    xml.write_text(
        '<image name="image.JPG"><gobject name="gt2"><gobject name="prairie_dog">'
        '<rectangle><vertex x="10" y="10"/><vertex x="11" y="28"/></rectangle>'
        "</gobject></gobject></image>"
    )
    ctx = MaterializeContext(
        purpose="sync", params={"frame_source_dir": str(source)}, workdir=tmp_path / "work"
    )
    item = RareSpotAdapter().materialize_dataset(ctx)["items"][0]
    assert item["label_stats"]["box_count"] == 0
    assert item["label_stats"]["skipped_box_count"] == 1
    assert item["metadata"]["blocked_background"] == ["image_0_0"]
    xml.write_text(xml.read_text().replace('x="11"', 'x="12"'))
    valid = RareSpotAdapter().materialize_dataset(ctx)["items"][0]
    assert valid["label_stats"]["box_count"] == valid["label_stats"]["labeled_tile_count"] == 1
    assert not valid["metadata"]["blocked_background"]


def test_tiles_holding_part_of_a_dropped_box_are_not_background(tmp_path) -> None:
    import random

    from PIL import ImageDraw
    from ultra_deepagents.training.adapters import TrainContext

    source = tmp_path / "frames"
    source.mkdir()
    boxes = {"RunA__0001": (100, 100, 120, 120), "RunB__0001": (100, 100, 120, 120)}
    boxes["Tiny__0001"] = (10, 10, 11, 28)  # 1 px wide: dropped, its tile is blocked
    for seed, (stem, (x0, y0, x1, y1)) in enumerate(boxes.items()):
        rng = random.Random(seed)
        image = Image.new("RGB", (512, 512), "white")
        for y in range(0, 512, 64):
            for x in range(0, 512, 64):
                if rng.random() < 0.5:
                    ImageDraw.Draw(image).rectangle((x, y, x + 63, y + 63), fill="gray")
        image.save(source / f"{stem}.JPG", format="JPEG")
        (source / f"{stem}.JPG.xml").write_text(
            f'<image name="{stem}.JPG"><gobject name="gt2"><gobject name="prairie_dog">'
            f'<rectangle><vertex x="{x0}" y="{y0}"/><vertex x="{x1}" y="{y1}"/></rectangle>'
            "</gobject></gobject></image>"
        )
    work = tmp_path / "job"
    work.mkdir()
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work)
    RareSpotAdapter()._assemble_finetune_dataset(ctx)
    manifest = json.loads((work / "dataset" / "manifest.json").read_text())
    tiles = {row["tile"] for row in manifest["rows"]}
    assert {"RunA__0001_0_0.jpg", "RunB__0001_0_0.jpg"} <= tiles
    assert not any(tile.startswith("Tiny__0001") for tile in tiles)


def test_transitive_flight_and_geographic_groups():
    assert _flight("Run1__0001.JPG") == _flight("Run1__0099.JPG") == "run1"
    items = [
        {"item_id": "a", "flight": "run1", "content_sha256": "a"},
        {
            "item_id": "b",
            "flight": "run1",
            "content_sha256": "b",
            "footprint_geom": {"lat": 30, "lon": -104},
        },
        {
            "item_id": "c",
            "flight": "run2",
            "content_sha256": "c",
            "footprint_geom": {"lat": 30.0001, "lon": -104},
            "phash": "0000000000000000",
        },
        {"item_id": "d", "flight": "run3", "content_sha256": "d", "phash": "0000000000000001"},
        {"item_id": "e", "flight": "run4", "content_sha256": "e", "phash": "ffffffffffffffff"},
    ]
    assert _source_groups(items) == {"a": "a", "b": "a", "c": "a", "d": "a", "e": "e"}
