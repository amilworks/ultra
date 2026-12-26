"""Assemble the fine-tuning dataset and run YOLOv5's train.py on the compute service."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.config import RareSpotConfig
from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.training.adapters import MaterializeContext, TrainContext
from ultra_deepagents.training.phash import PHASH_KERNEL
from ultra_deepagents.training.rarespot.evaluate import compute_service_client, resolve_weights_uri
from ultra_deepagents.training.rarespot.frames import sha256_file
from ultra_deepagents.training.rarespot.splits import (
    VALIDATION_SHARE,
    split_summary,
    validation_units,
)
from ultra_deepagents.training.rarespot.tiles import materialize_dataset

logger = logging.getLogger(__name__)

HYP_PATH = Path(__file__).with_name("hyp.rarespot.finetune.yaml")


def train(ctx: TrainContext) -> dict[str, Any]:
    """Assemble the finetune mix locally, run the exact plan-6.2 command
    on the compute service and bring best.pt home.

    The compute service is deployment config: without
    ``ULTRA_COMPUTE_SERVICE_URL`` this deployment cannot train and the job
    fails cleanly with the reason."""
    params = dict(ctx.params or {})
    workdir = ctx.workdir

    data_yaml = str(params.get("data_yaml") or "").strip()
    manifest_sha = str(params.get("data_manifest_sha256") or "").strip()
    split: dict[str, Any] | None = None  # unknown for a dataset given in params
    if not data_yaml:
        data_yaml, manifest_sha, tile_count, split = assemble_finetune_dataset(ctx)
        params["data_yaml"] = data_yaml
        params["new_tile_count"] = tile_count

    # Warm start: dispatch-enriched active weights, else the baked default.
    # build_finetune_command refuses '' — never train from scratch. The
    # registry stores repo-relative URIs (the v0 seed); resolve them here.
    weights_uri = str(params.get("weights_uri") or "").strip()
    if not weights_uri:
        weights_uri = str(RareSpotConfig.from_env().weights_path)
    weights_uri = resolve_weights_uri(weights_uri)
    params["weights_uri"] = weights_uri
    params.setdefault("run_dir", str(workdir / "runs"))
    build_finetune_command(params)  # validate the full command NOW

    hyp_path = Path(str(params.get("hyp_path") or HYP_PATH))

    service = compute_service_client()
    if service is None:
        raise NotImplementedError(
            "GPU execution requires the compute service (set ULTRA_COMPUTE_SERVICE_URL)"
        )
    best_path = _run_finetune_via_service(
        service, ctx, params, weights_uri=weights_uri, hyp_path=hyp_path
    )
    return {
        "weights_uri": str(best_path),
        "hyp_sha256": sha256_file(hyp_path),
        "data_manifest_sha256": manifest_sha,
        "new_tile_count": int(params.get("new_tile_count") or 0),
        "split": split,
    }


def _run_finetune_via_service(
    service: Any,
    ctx: TrainContext,
    params: dict[str, Any],
    *,
    weights_uri: str,
    hyp_path: Path,
) -> Path:
    """Offload the finetune to the compute service and bring best.pt home.

    The dataset was assembled locally (CPU); every path passed here must be
    readable inside the service container (worker + service share the training
    volume at the same mount path). ``output_dir`` is where the service copies
    best.pt so we read a stable path independent of its ephemeral workspace.
    The job is keyed on the training job id so a redelivery resumes rather than
    relaunches."""
    output_dir = ctx.workdir / "service-out"
    # Stage the warm-start weights onto the shared workdir so the service reads
    # them by path. The default seed weights resolve to the WORKER's checkout
    # (data/models/yolo/RareSpotWeights.pt) which is not present in the service
    # container.
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    staged_weights = ctx.workdir / "warmstart.pt"
    staged_hyp = ctx.workdir / "hyp.yaml"
    try:
        if Path(weights_uri).resolve() != staged_weights.resolve():
            shutil.copy2(weights_uri, staged_weights)
        shutil.copy2(hyp_path, staged_hyp)
    except FileNotFoundError as exc:
        raise RuntimeError(f"finetune input not found on the worker: {exc}") from exc
    spec: dict[str, Any] = {
        "weights_uri": str(staged_weights),
        "data_yaml": params["data_yaml"],
        "new_tile_count": int(params.get("new_tile_count") or 0),
        "batch_size": int(params.get("batch_size") or 16),
        "hyp_path": str(staged_hyp),
        "output_dir": str(output_dir),
    }
    result = service.submit_and_wait(
        executor="rarespot.train",
        spec=spec,
        idempotency_key=(f"{ctx.job_id}:finetune" if ctx.job_id else None),
        on_progress=ctx.progress_cb,
        should_cancel=ctx.should_cancel,
    )
    best = Path(str(result.get("weights_uri") or ""))
    if not best.is_file():
        raise RuntimeError(f"compute service finetune returned unusable weights: {result!r}")
    return best


def assemble_finetune_dataset(ctx: TrainContext) -> tuple[str, str, int, dict[str, Any]]:
    """Materialize the reviewed pool and lay it out as a YOLO dataset
    (images/labels x train/val) under ``workdir/dataset``. Gold exclusion
    (defense #4: reviewed_pool MINUS active-gold ids/hashes) applies at the
    FRAME level via params.gold_exclusion_{item_ids,content_hashes}. The
    content-hashed ``manifest.json`` is the frozen-snapshot identity.

    Returns the data.yaml path, the manifest SHA-256, the tile count and
    the split summary (``split_summary``) of the dataset the job uses."""
    params = dict(ctx.params or {})
    materialize = MaterializeContext(
        purpose="finetune_mix",
        params=params,
        workdir=ctx.workdir,
        settings=ctx.settings,
    )
    manifest = materialize_dataset(materialize)
    excluded_ids = {str(v) for v in (params.get("gold_exclusion_item_ids") or [])}
    excluded_hashes = {str(v) for v in (params.get("gold_exclusion_content_hashes") or [])}

    # (source group, frame, tile image, tile labels or None for background)
    labeled: list[tuple[str, str, Path, Path | None]] = []
    background: list[tuple[str, str, Path, Path | None]] = []
    excluded_frames = 0
    for item in manifest.get("items") or []:
        if item["item_id"] in excluded_ids or item["content_sha256"] in excluded_hashes:
            excluded_frames += 1
            continue
        group = item["metadata"]["source_group"]
        blocked = set(item["metadata"]["blocked_background"])
        frames_dir = Path(item["metadata"]["frames_uri"])
        labels_dir = Path(item["label_uri"])
        for jpg in sorted(frames_dir.glob("*.jpg")):
            label = labels_dir / f"{jpg.stem}.txt"
            if label.is_file():
                labeled.append((group, item["item_id"], jpg, label))
            elif jpg.stem not in blocked:
                background.append((group, item["item_id"], jpg, None))
    if not labeled:
        raise RuntimeError(
            "finetune assembly produced zero labeled tiles "
            f"({excluded_frames} frame(s) gold-excluded)"
        )
    # Validation holds whole independent groups (flight, identical or
    # near-identical pixels, or GPS within 200 m), so overlapping tiles and
    # neighbouring frames never straddle the split.
    split_unit = "source_group"
    warnings: list[str] = []
    if len({group for group, _, _, _ in labeled}) < 2:
        if params.get("review_pool_digest"):
            raise RuntimeError(
                "Review labeled images from at least two independent flights before training."
            )
        # A BisQue pool may cover a single colony. Keep training it, but
        # validate on whole frames and say that the score is optimistic.
        split_unit = "frame"
        warnings.append(
            "single_source_group: validation holds whole frames from the same survey, "
            "so it overstates performance on a new site"
        )

    def unit(row: tuple[str, str, Path, Path | None]) -> str:
        return row[0] if split_unit == "source_group" else row[1]

    labeled_tiles: dict[str, int] = {}
    for row in labeled:
        labeled_tiles[unit(row)] = labeled_tiles.get(unit(row), 0) + 1
    if len(labeled_tiles) < 2:
        raise RuntimeError("Label at least two images before training.")
    validation = validation_units(labeled_tiles)
    held = sum(labeled_tiles[key] for key in validation)
    if held < VALIDATION_SHARE * len(labeled):
        # One unit always trains, so a large flight beside a small one
        # leaves only the small one to choose best.pt on.
        warnings.append(f"low_validation_share: {held} of {len(labeled)} labeled tiles")

    # A retry must produce exactly the same split and background sample.
    background.sort(key=lambda row: hashlib.sha256(row[2].name.encode()).digest())
    plan: list[tuple[str, Path, Path | None]] = []
    rows: list[dict[str, Any]] = []
    splits = {name: {"tiles": 0, "labeled_tiles": 0, "labels": 0} for name in ("train", "val")}
    for row in labeled + background[: max(1, len(labeled) // 5)]:
        group, _, tile, tile_label = row
        split = "val" if unit(row) in validation else "train"
        plan.append((split, tile, tile_label))
        splits[split]["tiles"] += 1
        label_sha = ""
        if tile_label is not None:
            label_sha = sha256_file(tile_label)
            splits[split]["labeled_tiles"] += 1
            splits[split]["labels"] += sum(
                1 for line in tile_label.read_text(encoding="utf-8").splitlines() if line.strip()
            )
        rows.append(
            {
                "tile": tile.name,
                "source_group": group,
                "split": split,
                "label_sha256": label_sha,
            }
        )
    record = {
        "rows": sorted(rows, key=lambda row: row["tile"]),
        "excluded_frames": excluded_frames,
        "phash_kernel": PHASH_KERNEL,
        "split_unit": split_unit,
        "splits": splits,
        "warnings": warnings,
    }
    document = json.dumps(record, sort_keys=True, indent=1).encode("utf-8")

    dataset_dir = ctx.workdir / "dataset"
    manifest_path = dataset_dir / "manifest.json"
    data_yaml = dataset_dir / "data.yaml"
    if manifest_path.is_file() and data_yaml.is_file():
        # A complete dataset is this job's frozen input. A redelivered job
        # resumes its compute-service fine-tune, which reopens these files
        # every epoch and was submitted with this tile count, so it is
        # reused even when its inputs changed since.
        frozen = manifest_path.read_bytes()
        if frozen != document:
            logger.warning(
                "Training job %s keeps its first dataset; its inputs changed since.",
                ctx.job_id,
            )
        kept = json.loads(frozen)
        return (
            str(data_yaml),
            hashlib.sha256(frozen).hexdigest(),
            len(kept["rows"]),
            split_summary(kept),
        )
    # Otherwise this is the first build. It is written beside dataset/ and
    # renamed into place, so dataset/ is either complete or absent. An
    # incomplete tree left by an interrupted build is replaced: it never
    # had a reader, because the fine-tune is submitted after assembly.
    staging = Path(tempfile.mkdtemp(prefix="dataset.tmp-", dir=ctx.workdir))
    os.chmod(staging, 0o755)  # mkdtemp creates 0700; the compute service reads it
    names = "".join(f"  {index}: {name}\n" for index, name in enumerate(RECIPE.class_names))
    try:
        for split, tile, tile_label in plan:
            image_dest = staging / "images" / split / tile.name
            image_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tile, image_dest)
            if tile_label is not None:
                label_dest = staging / "labels" / split / tile_label.name
                label_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tile_label, label_dest)
        (staging / "data.yaml").write_text(
            f"path: {dataset_dir}\n"
            "train: images/train\n"
            "val: images/val\n"
            f"names:\n{names}nc: {len(RECIPE.class_names)}\n",
            encoding="utf-8",
        )
        (staging / "manifest.json").write_bytes(document)
        retired = staging.with_name(staging.name.replace("dataset.tmp-", "dataset.old-"))
        if dataset_dir.exists():
            os.replace(dataset_dir, retired)
        os.replace(staging, dataset_dir)
        shutil.rmtree(retired, ignore_errors=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return str(data_yaml), sha256_file(manifest_path), len(rows), split_summary(record)


def build_finetune_command(params: dict[str, Any]) -> list[str]:
    """The exact plan-6.2 command: warm-start weights (NEVER ''), assembled
    data yaml, the self-authored checked-in hyp, imgsz = the recipe's tile size,
    40 epochs (60 above 1000 new tiles), batch 16, freeze 10, patience 15, seed 0,
    save-period 5.
    Deliberately absent: --close-mosaic (the vendored train.py has no such arg)
    and --image-weights (destabilizes 2-class)."""
    weights = str(params.get("weights_uri") or "").strip()
    if not weights:
        raise ValueError("finetune requires warm-start weights_uri - never train from scratch ('')")
    data_yaml = str(params.get("data_yaml") or "").strip()
    if not data_yaml:
        raise ValueError("finetune requires the assembled data_yaml")
    run_dir = str(params.get("run_dir") or "").strip()
    if not run_dir:
        raise ValueError("finetune requires run_dir")
    yolov5_path = Path(str(params.get("yolov5_path") or "/opt/rarespot/yolov5"))
    hyp_path = str(params.get("hyp_path") or HYP_PATH)
    new_tile_count = int(params.get("new_tile_count") or 0)
    epochs = 60 if new_tile_count > 1000 else 40
    batch_size = int(params.get("batch_size") or 16)
    return [
        str(params.get("python") or sys.executable),
        str(yolov5_path / "train.py"),
        "--weights",
        weights,
        "--data",
        data_yaml,
        "--hyp",
        hyp_path,
        "--imgsz",
        str(RECIPE.tile_size),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--freeze",
        "10",
        "--patience",
        "15",
        "--seed",
        "0",
        "--project",
        run_dir,
        "--name",
        "finetune",
        "--exist-ok",
        "--save-period",
        "5",
    ]


_BN_FREEZE_PATCH = """\
# GoldGate BN-freeze patch (plan 6.2): --freeze 10 sets requires_grad=False on
# layers 0-9 but frozen BatchNorm keeps updating running_mean/var toward the
# new-site batch on every forward pass -> silent forgetting on old sites.
# Apply AFTER train.py's freeze loop, before the epoch loop:
for _name, _module in model.named_modules():
    if any(_name == f"model.{_i}" or _name.startswith(f"model.{_i}.") for _i in range(10)):
        if isinstance(_module, torch.nn.modules.batchnorm._BatchNorm):
            _module.eval()
            _module.track_running_stats = False
"""


def bn_freeze_patch_source() -> str:
    """The ~5-line monkeypatch injected around the vendored train.py freeze
    loop: put frozen-layer BatchNorm into eval() with track_running_stats off."""
    return _BN_FREEZE_PATCH


def apply_bn_freeze_patch(train_py: Path) -> None:
    """Inject the patch into a STAGED copy of train.py, after its freeze loop
    (anchored on the '# Image size' block that follows it). Idempotent; the
    vendored file itself is never modified."""
    source = train_py.read_text(encoding="utf-8")
    if "GoldGate BN-freeze patch" in source:
        return
    anchor = "    # Image size\n"
    if anchor not in source:
        raise RuntimeError(
            f"BN-freeze patch anchor not found in {train_py} - the vendored "
            "train.py layout changed; re-pin the injection point"
        )
    patch = "".join(
        "    " + line + "\n" if line.strip() else "\n"
        for line in bn_freeze_patch_source().splitlines()
    )
    train_py.write_text(source.replace(anchor, patch + "\n" + anchor, 1), encoding="utf-8")
