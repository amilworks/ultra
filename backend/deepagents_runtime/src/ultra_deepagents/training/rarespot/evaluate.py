"""The two-pass evaluation and the smoke test of candidate weights, on the
compute service or in this process."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.config import RareSpotConfig
from ultra_deepagents.rarespot.inference import run_yolov5_detect
from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.training.rarespot.metrics import (
    REQUIRED_SLICES,
    assemble_detection_metrics,
    match_operating_point,
    parse_runtime,
    parse_val_output,
    read_yolo_rows,
)

logger = logging.getLogger(__name__)

# Pass-1 regime: val.py's only valid confidence (val.py itself warns above 0.001).
CURVE_CONF = 0.001


def compute_service_client() -> Any | None:
    """Return a GPU compute-service client if configured (the CPU worker sets
    ``ULTRA_COMPUTE_SERVICE_URL``), else None.

    Imported lazily: the compute-service image installs ``ultra_deepagents``
    WITHOUT its agent deps (no httpx), yet imports this adapter for the evaluate
    executor — a module-level httpx import would break that. The service node also
    deliberately leaves ``ULTRA_COMPUTE_SERVICE_URL`` unset, so the executor's
    ``evaluate_local`` call never routes back out to a service."""
    try:
        from ultra_deepagents.training.compute_client import (
            ComputeServiceClient,
            ComputeServiceConfig,
        )
    except Exception:  # noqa: BLE001 - httpx absent on the service image
        return None
    config = ComputeServiceConfig.from_env()
    return ComputeServiceClient(config) if config is not None else None


def resolve_weights_uri(uri: str) -> str:
    """Registry weights URIs may be repo-relative (the v0 seed's
    ``data/models/yolo/RareSpotWeights.pt``); subprocesses run with other
    cwds, so resolve here. Absolute paths — including the shared-store mount the
    remote executor translates — pass through untouched."""
    text = str(uri or "").strip()
    if not text or Path(text).is_absolute():
        return text
    from ultra_deepagents.rarespot.config import _resolve_repo_relative

    return str(_resolve_repo_relative(text))


def _resolve_yolov5_path(params: dict[str, Any]) -> Path:
    configured = str(params.get("yolov5_path") or "").strip()
    if configured:
        return Path(configured)
    try:
        return RareSpotConfig.from_env().yolov5_path
    except Exception:
        return Path("/opt/rarespot/yolov5")


def yolov5_revision(yolov5_path: Path) -> str:
    """Names the vendored copy by its code, since no image carries its history: the
    first 12 digits of the SHA-256 over the ``sha256sum`` list of its Python files."""
    files = {path.relative_to(yolov5_path).as_posix(): path for path in yolov5_path.rglob("*.py")}
    listing = "".join(
        f"{hashlib.sha256(files[name].read_bytes()).hexdigest()}  {name}\n"
        for name in sorted(files)
    )
    return hashlib.sha256(listing.encode()).hexdigest()[:12]


def _seed_yolov5_font(config_dir: Path) -> None:
    """yolov5's check_font DOWNLOADS Arial.ttf into its config dir when
    missing — and that download is FATAL wherever the host blocks it (proven
    twice live: 404 inside the GPU-node container, TLS failure on macOS).
    matplotlib ships DejaVuSans; seed it as Arial.ttf so no fetch happens."""
    target = config_dir / "Arial.ttf"
    if target.is_file():
        return
    try:
        import matplotlib

        source = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        if source.is_file():
            config_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    except Exception:
        logger.warning("Could not seed Arial.ttf; yolov5 may attempt a font download.")


def evaluate(
    weights_uri: str,
    gold_manifest: dict[str, Any],
    slice: str | None = None,  # noqa: A002 - plan-3.5 contract name
) -> dict[str, Any]:
    """Benchmark hook. On a CPU worker (``ULTRA_COMPUTE_SERVICE_URL`` set) this
    offloads the two-pass kernel to the GPU compute service; otherwise it runs
    the kernel locally. The service node deliberately does NOT set that env, so
    the service executor's ``evaluate_local`` call never recurses back out."""
    service = compute_service_client()
    if service is not None:
        return _evaluate_via_service(service, weights_uri, gold_manifest, slice)
    return evaluate_local(weights_uri, gold_manifest, slice)


def _evaluate_via_service(
    service: Any,
    weights_uri: str,
    gold_manifest: dict[str, Any],
    slice: str | None,  # noqa: A002 - contract name
) -> dict[str, Any]:
    result = service.submit_and_wait(
        executor="rarespot.evaluate",
        spec={"weights_uri": weights_uri, "gold_manifest": gold_manifest, "slice": slice},
    )
    detection = result.get("detection")
    if not isinstance(detection, dict) or not detection:
        raise RuntimeError(f"compute service returned no detection blob for evaluate: {result!r}")
    return detection


def evaluate_local(
    weights_uri: str,
    gold_manifest: dict[str, Any],
    slice: str | None = None,  # noqa: A002 - plan-3.5 contract name
) -> dict[str, Any]:
    """Two-pass kernel (``yolov5_two_pass/v1``): val.py at conf 0.001 per
    populated slice (curve metrics), the production detect path at the
    recipe's confidence over the gold tiles (operating-point metrics). Runs where
    torch + a GPU are available (the compute service, or a GPU worker directly)."""
    started = time.monotonic()
    weights_uri = resolve_weights_uri(weights_uri)
    manifest = dict(gold_manifest or {})
    slices_spec = {
        str(name): dict(spec or {}) for name, spec in (manifest.get("slices") or {}).items()
    }
    eval_params = dict(manifest.get("params") or {})
    requested = REQUIRED_SLICES if slice in (None, "", "all") else (str(slice),)
    yolov5_path = _resolve_yolov5_path(eval_params)
    workdir = Path(eval_params.get("workdir") or tempfile.mkdtemp(prefix="goldgate-eval-"))

    pass1_by_slice: dict[str, dict[str, Any]] = {}
    runtime = {"yolov5": yolov5_revision(yolov5_path)}
    passes = 0
    for name in requested:
        spec = slices_spec.get(name) or {}
        if int(spec.get("label_count") or 0) <= 0 or not spec.get("data_yaml"):
            continue  # empty slice: still emitted by the assembler (null metrics)
        stdout = _run_val_pass(
            weights_uri=weights_uri,
            data_yaml=str(spec["data_yaml"]),
            yolov5_path=yolov5_path,
            workdir=workdir / f"val_{name}",
            python=str(eval_params.get("python") or sys.executable),
        )
        pass1_by_slice[name] = parse_val_output(stdout, class_names=RECIPE.class_names)
        runtime.update(parse_runtime(stdout))
        passes += 1

    op_metrics = _run_operating_point_pass(
        weights_uri=weights_uri,
        slices_spec=slices_spec,
        requested=requested,
        yolov5_path=yolov5_path,
        workdir=workdir,
    )
    if op_metrics is not None:
        passes += 1

    return assemble_detection_metrics(
        class_names=RECIPE.class_names,
        slices=slices_spec,
        pass1_by_slice=pass1_by_slice,
        op_metrics=op_metrics,
        operating_point={"conf": RECIPE.conf, "iou": RECIPE.iou},
        passes=passes,
        wall_clock_s=time.monotonic() - started,
        runtime=runtime,
    )


def _run_val_pass(
    *,
    weights_uri: str,
    data_yaml: str,
    yolov5_path: Path,
    workdir: Path,
    python: str,
) -> str:
    """Pass 1: val.py at conf 0.001 — its only valid regime for mAP.
    NEVER pass the recipe's confidence to val.py (plan 7.3)."""
    workdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["YOLOv5_AUTOINSTALL"] = "false"
    env["YOLOV5_CONFIG_DIR"] = str((workdir / ".yolov5-config").resolve())
    _seed_yolov5_font(workdir / ".yolov5-config")
    # Hermetic matplotlib cache: a cold font-cache build writes a warning
    # to stderr that masked a real failure's tail once (found live).
    env["MPLCONFIGDIR"] = str((workdir / ".mpl").resolve())
    env["PYTHONPATH"] = f"{yolov5_path}{os.pathsep}{env.get('PYTHONPATH', '')}"
    command = [
        python,
        str(yolov5_path / "val.py"),
        "--weights",
        str(weights_uri),
        "--data",
        data_yaml,
        "--imgsz",
        str(RECIPE.tile_size),
        "--conf-thres",
        str(CURVE_CONF),
        "--iou-thres",
        "0.6",
        "--task",
        "val",
        "--verbose",
        "--project",
        str(workdir),
        "--name",
        "val",
        "--exist-ok",
    ]
    result = subprocess.run(
        command,
        cwd=str(yolov5_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    (workdir / "val.stdout.log").write_text(result.stdout or "", encoding="utf-8")
    (workdir / "val.stderr.log").write_text(result.stderr or "", encoding="utf-8")
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-4000:]
        raise RuntimeError(f"yolov5 val.py pass failed: {tail}")
    return f"{result.stdout or ''}\n{result.stderr or ''}"


def _run_operating_point_pass(
    *,
    weights_uri: str,
    slices_spec: dict[str, dict[str, Any]],
    requested: tuple[str, ...],
    yolov5_path: Path,
    workdir: Path,
) -> dict[str, Any] | None:
    """Pass 2: the actual production path (run_yolov5_detect + classwise NMS
    at the recipe's confidence) plus a fresh IoU matcher — the numbers that
    measure the shipped model."""
    gt_by_tile: dict[str, list[dict[str, Any]]] = {}
    pred_by_tile: dict[str, list[dict[str, Any]]] = {}
    ran_any = False
    for name in requested:
        spec = slices_spec.get(name) or {}
        tiles_dir = str(spec.get("tiles_dir") or "")
        if int(spec.get("label_count") or 0) <= 0 or not tiles_dir:
            continue
        labels_dir = Path(str(spec.get("labels_dir") or ""))
        out_dir = workdir / f"op_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        config = RareSpotConfig.from_paths(
            weights_path=weights_uri,
            yolov5_path=yolov5_path,
            artifact_root=out_dir,
            tile_size=RECIPE.tile_size,
            conf=RECIPE.conf,
            iou=RECIPE.iou,
            spectral=False,
            stability=False,
        )
        _seed_yolov5_font(out_dir / ".yolov5-config")
        detect_labels = run_yolov5_detect(
            source_dir=Path(tiles_dir), output_dir=out_dir, config=config
        )
        ran_any = True
        for tile_path in sorted(Path(tiles_dir).glob("*.jpg")):
            key = f"{name}/{tile_path.stem}"
            gt_by_tile[key] = read_yolo_rows(labels_dir / f"{tile_path.stem}.txt", with_conf=False)
            pred_by_tile[key] = read_yolo_rows(
                detect_labels / f"{tile_path.stem}.txt", with_conf=True
            )
    if not ran_any:
        return None
    return match_operating_point(
        gt_by_tile=gt_by_tile,
        pred_by_tile=pred_by_tile,
        class_names=RECIPE.class_names,
    )


def smoke_test(weights_uri: str, gold_sample: Any) -> None:
    """Structural sanity check on candidate weights (plan 6.2). Offloaded to the
    GPU compute service on a CPU worker — it needs torch + the yolov5 fork, which
    the worker doesn't have; the service node runs the kernel locally. A failed
    smoke makes the service job fail, so ComputeServiceError bubbles up and the
    training phase fails BEFORE version registration."""
    service = compute_service_client()
    if service is not None:
        service.submit_and_wait(
            executor="rarespot.smoke",
            spec={"weights_uri": weights_uri, "gold_sample": gold_sample},
        )
        return
    smoke_test_local(weights_uri, gold_sample)


def smoke_test_local(weights_uri: str, gold_sample: Any) -> None:
    """Plan 6.2: assert names/nc on the checkpoint, then one real detect
    pass over a sample tile dir asserting parseable YOLO-txt labels."""
    from ultra_deepagents.rarespot.tiling import yolo_line_to_xyxy
    from ultra_deepagents.training.checkpoint_opt import inspect_checkpoint

    sample = dict(gold_sample) if isinstance(gold_sample, dict) else {"tiles_dir": str(gold_sample)}
    tiles_dir = Path(str(sample.get("tiles_dir") or ""))
    if not tiles_dir.is_dir():
        raise RuntimeError(f"smoke test needs a gold sample tile dir; got {tiles_dir}")
    yolov5_path = _resolve_yolov5_path(sample)

    report = inspect_checkpoint(Path(weights_uri), yolov5_path)
    names = _normalize_names(report.get("model_names"))
    nc = report.get("model_nc")
    expected = dict(enumerate(RECIPE.class_names))
    if names != expected or (nc is not None and int(nc) != len(expected)):
        raise RuntimeError(
            f"candidate rejected: checkpoint names/nc mismatch (names={names!r}, nc={nc!r}; "
            f"expected names={expected!r}, nc={len(expected)})"
        )

    out_dir = Path(str(sample.get("workdir") or tempfile.mkdtemp(prefix="goldgate-smoke-")))
    config = RareSpotConfig.from_paths(
        weights_path=weights_uri,
        yolov5_path=yolov5_path,
        artifact_root=out_dir,
        tile_size=RECIPE.tile_size,
        conf=RECIPE.conf,
        iou=RECIPE.iou,
        spectral=False,
        stability=False,
    )
    labels_dir = run_yolov5_detect(source_dir=tiles_dir, output_dir=out_dir, config=config)
    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise RuntimeError("smoke test produced no detection labels on the gold sample")
    parsed_any = False
    for label_file in label_files:
        for line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if yolo_line_to_xyxy(
                line=line,
                width=RECIPE.tile_size,
                height=RECIPE.tile_size,
                class_names=RECIPE.class_names,
            ):
                parsed_any = True
                break
        if parsed_any:
            break
    if not parsed_any:
        raise RuntimeError(
            "smoke test labels are not parseable YOLO-txt (format drift would silently "
            "break detect.py/overlays/GObject-XML parsing)"
        )


def _normalize_names(raw: Any) -> dict[int, str] | None:
    if isinstance(raw, dict):
        try:
            return {int(key): str(value) for key, value in raw.items()}
        except (TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)):
        return dict(enumerate(str(value) for value in raw))
    return None
