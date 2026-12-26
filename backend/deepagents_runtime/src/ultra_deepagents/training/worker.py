"""GoldGate NATS training worker (plan sections 4.6, 9.2).

Takes jobs from the queue, and holds the lease of each while it works on it:

- **Five generic phase branches** ``training.{sync, assemble, finetune,
  benchmark, gold_freeze}``; each resolves the adapter from the registry by the
  envelope's ``model_key`` and hard-fails (``no adapter registered``) BEFORE
  leasing work it can't do. No model-named branches, ever.
- **Every processor step offloads via ``asyncio.to_thread``** — never a raw
  blocking call on the loop, which extends the deadline of the job's message.
- **SIGTERM drains until idle**: the worker takes no more jobs and lets those
  in hand end. Never SIGKILL mid-train.

Entry point: ``python -m ultra_deepagents.training.worker``.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import os
import shutil
import socket
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nats.js.api import ConsumerConfig

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.control_plane import Conflict, ControlPlaneError, Unavailable
from ultra_deepagents.training.adapters import (
    MaterializeContext,
    ModelAdapter,
    NoAdapterRegistered,
    TrainContext,
    get_adapter,
)
from ultra_deepagents.training.control_client import TrainingControlClient
from ultra_deepagents.training.envelope import TrainingJobEnvelope
from ultra_deepagents.training.manifests import MANIFESTS, ModelManifest
from ultra_deepagents.worker.heartbeat import Heartbeat
from ultra_deepagents.worker.lease import LeaseKeepalive, renewal_interval
from ultra_deepagents.worker.loop import Ack, Delivery, Drop, Outcome, Retry, WorkerLoop
from ultra_deepagents.worker.process import run_worker

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class TrainingWorkerSettings:
    """Training-worker knobs, composed over RuntimeSettings (control base URL,
    worker token, and the shared NATS fallbacks come from there)."""

    runtime: RuntimeSettings
    nats_url: str = "nats://127.0.0.1:4222"
    stream: str = "ULTRA_RUNS"
    jobs_subject: str = "ultra.training.jobs"
    durable: str = "ultra-training-worker"
    ack_wait_seconds: float = 300.0
    lease_ttl_seconds: float = 3600.0
    redelivery_delay_seconds: float = 30.0
    worker_id: str = "ultra-training-worker"
    worker_kind: str = "training"
    max_deliver: int = 20
    max_concurrency: int = 1
    workdir_root: str = ""

    @classmethod
    def from_env(cls, runtime: RuntimeSettings | None = None) -> TrainingWorkerSettings:
        runtime = runtime or RuntimeSettings.from_env()
        return cls(
            runtime=runtime,
            nats_url=os.getenv("ULTRA_TRAINING_NATS_URL", runtime.nats_url),
            stream=os.getenv("ULTRA_CONTROL_NATS_TRAINING_STREAM", runtime.nats_stream),
            jobs_subject=os.getenv(
                "ULTRA_CONTROL_NATS_TRAINING_JOBS_SUBJECT", "ultra.training.jobs"
            ),
            durable=os.getenv(
                "ULTRA_CONTROL_NATS_TRAINING_WORKER_DURABLE", "ultra-training-worker"
            ),
            # The redelivery clock is decoupled from job length: the worker
            # loop extends the ack with in_progress(), so a multi-hour epoch
            # never races AckWait. A SHORT AckWait is what bounds recovery
            # when a worker dies un-acked — with max_ack_pending=1 a dead
            # delivery freezes the whole queue for exactly this long (observed
            # live: the 3600s original wedged the queue for an hour, silently).
            ack_wait_seconds=max(
                1.0, float(os.getenv("ULTRA_TRAINING_NATS_ACK_WAIT_SECONDS", "300"))
            ),
            # The lease is control-plane liveness (renewed all the time); its
            # TTL is the crash-recovery window before another worker may take
            # the job over.
            lease_ttl_seconds=max(
                1.0, float(os.getenv("ULTRA_TRAINING_CONTROL_LEASE_TTL_SECONDS", "3600"))
            ),
            redelivery_delay_seconds=max(
                0.0, float(os.getenv("ULTRA_TRAINING_REDELIVERY_DELAY_SECONDS", "30"))
            ),
            worker_id=os.getenv(
                "ULTRA_TRAINING_WORKER_ID",
                f"ultra-training-worker@{socket.gethostname()}:{os.getpid()}",
            ),
            worker_kind=os.getenv("ULTRA_TRAINING_WORKER_KIND", "training"),
            # 20 mirrors the run-worker golden constant. It must be large
            # enough that lease-conflict redeliveries (spaced ack_wait apart)
            # span past the lease TTL — a crashed worker's stale lease blocks
            # takeover until it expires, and exhausting MaxDeliver before then
            # would orphan the job.
            max_deliver=max(1, int(os.getenv("ULTRA_TRAINING_WORKER_MAX_DELIVER", "20"))),
            max_concurrency=max(1, int(os.getenv("ULTRA_TRAINING_WORKER_MAX_CONCURRENCY", "1"))),
            workdir_root=os.getenv("ULTRA_TRAINING_WORKDIR_ROOT", "").strip(),
        )


def compute_gold_content_hash(items: list[dict[str, Any]]) -> str:
    """SHA256 over the sorted (content_sha256, gt_label_sha256) pairs — the
    canonical-benchmark identity: identical bytes+labels, identically for boxes
    and masks; any drift changes the hash (plan 4.5)."""
    pairs = sorted(
        (str(item.get("content_sha256") or ""), str(item.get("gt_label_sha256") or ""))
        for item in items
    )
    digest = hashlib.sha256()
    for content_sha, label_sha in pairs:
        digest.update(content_sha.encode("utf-8"))
        digest.update(b":")
        digest.update(label_sha.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def run_generic_leakage_defenses(
    manifest: ModelManifest,
    train_pool: list[dict[str, Any]],
    gold_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The always-on generic defenses (plan 4.4): source-id disjointness,
    content-hash disjointness, and the structural requires_phash NULL assertion
    (a buggy materializer must not silently skip the near-dup defense)."""
    violations: list[dict[str, Any]] = []
    train_ids = {_primary_source_id(row) for row in train_pool or []} - {""}
    train_shas = {str(row.get("content_sha256") or "") for row in train_pool or []} - {""}
    for item in gold_items:
        item_id = str(item.get("item_id") or "")
        source_id = _primary_source_id(item)
        if source_id and source_id in train_ids:
            violations.append(
                {
                    "check": "source_id_disjointness",
                    "item_id": item_id,
                    "reason": f"gold source id {source_id!r} appears in the assembled training pool",
                }
            )
        content_sha = str(item.get("content_sha256") or "")
        if content_sha and content_sha in train_shas:
            violations.append(
                {
                    "check": "content_hash_disjointness",
                    "item_id": item_id,
                    "reason": "gold content_sha256 appears in the assembled training pool",
                }
            )
        if manifest.requires_phash and not str(item.get("phash") or "").strip():
            violations.append(
                {
                    "check": "requires_phash",
                    "item_id": item_id,
                    "reason": "manifest requires_phash but the gold item's phash is NULL - "
                    "the near-dup defense cannot be skipped silently",
                }
            )
    return violations


def _primary_source_id(row: dict[str, Any]) -> str:
    source_ref = row.get("source_ref") or {}
    return str(
        source_ref.get("bisque_image_id")
        or source_ref.get("store_path")
        or row.get("item_id")
        or ""
    ).strip()


class TrainingJobProcessor:
    """Phase → adapter-hook dispatch (five generic branches). Every step is
    offloaded via ``asyncio.to_thread``; blocking work never rides the loop."""

    def __init__(
        self, settings: TrainingWorkerSettings, client: TrainingControlClient | Any
    ) -> None:
        self._settings = settings
        self._client = client

    async def process(self, job: TrainingJobEnvelope, adapter: ModelAdapter) -> dict[str, Any]:
        handlers: dict[str, Callable[..., Any]] = {
            "training.sync": self._sync,
            "training.assemble": self._train_phase,
            "training.finetune": self._train_phase,
            "training.benchmark": self._benchmark,
            "training.gold_freeze": self._gold_freeze,
        }
        handler = handlers.get(job.job_type)
        if handler is None:
            return {
                "terminal_status": "failed",
                "error": f"unknown training phase {job.job_type!r}",
            }
        return await handler(job, adapter)

    def _job_workdir(self, job: TrainingJobEnvelope) -> Path:
        configured = str((job.params or {}).get("workdir") or "").strip()
        if configured:
            path = Path(configured)
            path.mkdir(parents=True, exist_ok=True)
            return path
        root = self._settings.workdir_root or tempfile.gettempdir()
        path = Path(root) / f"goldgate-{job.job_type.rsplit('.', 1)[-1]}-{job.job_id}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------ sync

    async def _sync(self, job: TrainingJobEnvelope, adapter: ModelAdapter) -> dict[str, Any]:
        ctx = MaterializeContext(
            purpose="sync",
            params=dict(job.params),
            workdir=self._job_workdir(job),
            settings=self._settings.runtime,
        )
        if job.params.get("review_pool_digest"):
            # A review job only reports counts or suggestions. Its tiles (up to
            # ~150 per frame for every completed frame) are never reused: the
            # training job re-tiles its own snapshot.
            try:
                if job.params.get("purpose") == "review_score":
                    return await asyncio.to_thread(adapter.score_reviews, ctx)
                manifest = await asyncio.to_thread(adapter.materialize_dataset, ctx)
            finally:
                if not str(job.params.get("workdir") or "").strip():
                    await asyncio.to_thread(shutil.rmtree, ctx.workdir, True)
        else:
            manifest = await asyncio.to_thread(adapter.materialize_dataset, ctx)
        items = list(manifest.get("items") or [])
        per_class: dict[str, int] = {}
        total_objects = 0
        for item in items:
            for name, count in (
                (item.get("label_stats") or {}).get("per_class_box_count") or {}
            ).items():
                per_class[str(name)] = per_class.get(str(name), 0) + int(count)
                total_objects += int(count)
        # Gate A counts skeleton: the control plane evaluates the policy row +
        # the fixed active-passes-gold precondition against these (plan 7.1).
        status_payload = {
            "model_key": job.model_key,
            "reviewed_images": len(items),
            "per_class_new_objects": per_class,
            "unsupported_class_counts": dict(manifest.get("unsupported_class_counts") or {}),
            "retrain_gate_counts": {
                "reviewed_images": len(items),
                "total_objects": total_objects,
                "per_class": per_class,
            },
        }
        if job.params.get("review_pool_digest"):
            # Private receipts live with the job. Only the owner-scoped projection
            # in Go can compare the labels with an earlier successful training run.
            return {
                "item_count": len(items),
                "total_objects": total_objects,
                "per_class": per_class,
                "review_pool_digest": job.params["review_pool_digest"],
                "independent_groups": manifest["independent_groups"],
            }
        await asyncio.to_thread(self._client.upsert_model_status, status_payload)
        return {
            "terminal_status": "succeeded",
            "item_count": len(items),
            "total_objects": total_objects,
            "skipped_objects": sum(
                i["label_stats"].get("skipped_box_count", 0) for i in items if "label_stats" in i
            ),
            "per_class_new_objects": per_class,
            "unsupported_class_counts": dict(manifest.get("unsupported_class_counts") or {}),
        }

    # ----------------------------------------------------------- gold freeze

    async def _gold_freeze(self, job: TrainingJobEnvelope, adapter: ModelAdapter) -> dict[str, Any]:
        manifest = MANIFESTS.get(job.model_key)
        if manifest is None:
            return {
                "terminal_status": "failed",
                "error": f"no ModelManifest registered for model_key={job.model_key}",
            }
        params = dict(job.params)
        # The exclusion inventory is DEPLOYMENT config, exactly like the frame
        # source: the UI freeze dispatch sends only the gold_set_id, and which
        # trained-on identity list this worker excludes against is an install
        # fact. Params still override for tests/replays.
        for key, env_name in (
            ("exclusion_inventory_uri", "ULTRA_TRAINING_EXCLUSION_INVENTORY_URI"),
            ("inventory_sha256", "ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256"),
            ("split_manifest_uri", "ULTRA_TRAINING_SPLIT_MANIFEST_URI"),
        ):
            if not str(params.get(key) or "").strip():
                value = str(os.getenv(env_name) or "").strip()
                if value:
                    params[key] = value
        gold_dir = os.getenv("ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR", "").strip()
        if gold_dir:
            params.update(frame_source="local_directory", frame_source_dir=gold_dir)
        items = [dict(item) for item in (params.get("items") or [])]
        if params.get("materialize", not items):
            ctx = MaterializeContext(
                purpose="gold_cut",
                params=params,
                workdir=self._job_workdir(job),
                settings=self._settings.runtime,
            )
            dataset = await asyncio.to_thread(adapter.materialize_dataset, ctx)
            items = list(dataset.get("items") or [])

        assignments = dict(params.get("slice_assignments") or {})
        assignment_path = os.getenv("ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI", "").strip()
        if assignment_path and not assignments:
            assignments = await asyncio.to_thread(_load_json_file, Path(assignment_path))
            if set(assignments) != {str(i["item_id"]) for i in items} or set(
                assignments.values()
            ) != {"prior_train", "held_out_test"}:
                raise ValueError(
                    "Each test image needs a split assignment, including an independent held-out survey."
                )
        default_slice = str(params.get("default_slice") or "prior_train")
        for item in items:
            item.setdefault(
                "slice", str(assignments.get(str(item.get("item_id"))) or default_slice)
            )

        train_pool = list(params.get("train_pool") or [])
        violations = run_generic_leakage_defenses(manifest, train_pool, items)

        # Extra-check availability is asserted at freeze EXECUTION, not boot:
        # a manifest name with no implementation fails the freeze (plan 4.4).
        missing = [
            name
            for name in manifest.leakage_defenses_extra
            if name not in adapter.implemented_leakage_checks
        ]
        if missing:
            violations.append(
                {
                    "check": "extra_defense_unresolved",
                    "item_id": "",
                    "reason": f"manifest leakage_defenses_extra {missing} not implemented by the adapter",
                }
            )
        else:
            try:
                extra = await asyncio.to_thread(
                    adapter.extra_leakage_checks, train_pool, items, params=params
                )
            except Exception as exc:
                # A refusal (inventory sha/kernel mismatch, missing config) is
                # fail-closed: the freeze fails with the reason recorded.
                violations.append(
                    {
                        "check": "extra_defense_refused",
                        "item_id": "",
                        "reason": str(exc) or exc.__class__.__name__,
                    }
                )
            else:
                violations.extend(extra or [])

        # The eval-ready split layout (plan 4.6/7.2: per-slice images/labels +
        # data.yaml + manifest.json) is what the benchmark's gold_manifest_uri
        # points at. Written only for a clean freeze; a layout failure is
        # fail-closed like any other violation.
        if not violations and items and not str(params.get("split_manifest_uri") or "").strip():
            gold_root = Path(
                os.getenv("ULTRA_TRAINING_GOLD_ROOT") or str(self._job_workdir(job) / "gold")
            )
            try:
                params["split_manifest_uri"] = await asyncio.to_thread(
                    _write_gold_split_layout,
                    items,
                    gold_root,
                    job.model_key,
                    str(params.get("gold_set_id") or job.job_id),
                    manifest,
                )
            except Exception as exc:
                violations.append(
                    {
                        "check": "gold_layout_failed",
                        "item_id": "",
                        "reason": str(exc) or exc.__class__.__name__,
                    }
                )

        content_hash = compute_gold_content_hash(items)
        label_stats = _aggregate_gold_label_stats(items)
        gold_status = "failed" if violations else "frozen"
        provenance = dict(params.get("provenance") or {})
        # Gold-v1 launch state (plan D4-amended): a gold set with no held-out
        # items is pending the post-checkpoint survey - derived from the DATA,
        # not asserted by a param.
        if not any(str(item.get("slice")) == "held_out_test" for item in items):
            provenance.setdefault("held_out_state", "pending_new_survey")
        for key in (
            "exclusion_inventory_uri",
            "inventory_sha256",
            "geo_radius_m",
            "held_out_state",
        ):
            if params.get(key) is not None:
                provenance.setdefault(key, params[key])
        result_payload = {
            "gold_set_id": str(params.get("gold_set_id") or ""),
            "status": gold_status,
            "content_hash": content_hash,
            "item_count": len(items),
            "label_stats": label_stats,
            "strata_summary": dict(params.get("strata_summary") or {}),
            "provenance": provenance,
            "split_manifest_uri": str(params.get("split_manifest_uri") or ""),
            "failure_reasons": violations,
            "items": items,
        }
        await asyncio.to_thread(self._client.finalize_gold_set, result_payload)
        summary: dict[str, Any] = {
            "gold_status": gold_status,
            "content_hash": content_hash,
            "item_count": len(items),
            "violation_count": len(violations),
        }
        if violations:
            summary["terminal_status"] = "failed"
            summary["error"] = (
                f"gold freeze failed: {len(violations)} leakage violation(s); "
                f"first: {violations[0].get('check')}: {violations[0].get('reason')}"
            )
        else:
            summary["terminal_status"] = "succeeded"
        return summary

    # ------------------------------------------------------------- benchmark

    async def _benchmark(self, job: TrainingJobEnvelope, adapter: ModelAdapter) -> dict[str, Any]:
        manifest = MANIFESTS.get(job.model_key)
        params = dict(job.params)
        weights_uri = str(params.get("weights_uri") or "").strip()
        if not weights_uri:
            return {"terminal_status": "failed", "error": "benchmark requires params.weights_uri"}
        gold_manifest = params.get("gold_manifest")
        if not isinstance(gold_manifest, dict):
            manifest_uri = str(params.get("gold_manifest_uri") or "").strip()
            if not manifest_uri:
                return {
                    "terminal_status": "failed",
                    "error": "benchmark requires params.gold_manifest or params.gold_manifest_uri",
                }
            gold_manifest = await asyncio.to_thread(_load_json_file, Path(manifest_uri))
        metrics = await asyncio.to_thread(
            adapter.evaluate, weights_uri, gold_manifest, params.get("slice"), job_id=job.job_id
        )
        # Guardrails (Gate B) evaluate control-plane side (M2); the worker sends
        # metrics + report only.
        run_payload = {
            "model_version_id": str(params.get("model_version_id") or ""),
            "gold_set_id": str(params.get("gold_set_id") or ""),
            "gold_set_content_hash": str(params.get("gold_set_content_hash") or ""),
            "metric_schema": manifest.metric_schema if manifest else "",
            "kernel_version": str((metrics.get("eval") or {}).get("kernel") or ""),
            "metrics": metrics,
            "report_uri": str(params.get("report_uri") or ""),
        }
        await asyncio.to_thread(self._client.insert_benchmark_run, run_payload)
        return {
            "terminal_status": "succeeded",
            "metric_schema": run_payload["metric_schema"],
            "kernel_version": run_payload["kernel_version"],
            "aggregate": dict(metrics.get("aggregate") or {}),
        }

    # ------------------------------------------------- assemble / finetune (M3)

    async def _train_phase(self, job: TrainingJobEnvelope, adapter: ModelAdapter) -> dict[str, Any]:
        # Forward compute-service progress (epoch N/M + best mAP) to the control
        # plane as training.progress events so the Training page shows live
        # progress. Runs on the compute client's poll thread.
        def _emit_progress(progress: dict[str, Any]) -> None:
            completed = int(progress.get("completed") or 0)
            total = int(progress.get("total") or 0)
            metrics = progress.get("metrics") or {}
            metadata: dict[str, Any] = {"completed": completed, "total": total}
            if isinstance(metrics, dict):
                if metrics.get("map50") is not None:
                    metadata["map50"] = metrics["map50"]
                if metrics.get("map50_95") is not None:
                    metadata["map50_95"] = metrics["map50_95"]
            self._client.append_event(
                "training.progress",
                str(progress.get("message") or (f"{completed}/{total}" if total else "training")),
                metadata,
            )

        ctx = TrainContext(
            params=dict(job.params),
            workdir=self._job_workdir(job),
            settings=self._settings.runtime,
            job_id=job.job_id,
            progress_cb=_emit_progress,
        )
        try:
            artifact = await asyncio.to_thread(adapter.train, ctx)
        except NotImplementedError as exc:
            # The M3 branch: fail cleanly with the reason, never wedge the job.
            return {"terminal_status": "failed", "error": str(exc) or "trainer not implemented"}
        except Exception as exc:  # noqa: BLE001
            # A compute-service cancel (operator freed the GPU) surfaces as a clean
            # "canceled" terminal status instead of a generic failure.
            from ultra_deepagents.training.compute_client import ComputeJobCancelled

            if isinstance(exc, ComputeJobCancelled):
                return {"terminal_status": "canceled", "error": str(exc)}
            raise
        # Reached once an adapter's trainer exists: smoke-test BEFORE version
        # registration (plan 6.2), then register the candidate.
        weights_uri = str((artifact or {}).get("weights_uri") or "")
        if job.params.get("review_pool_digest"):
            # Registration and the job receipt commit together in the control
            # plane. A stale worker can never create a candidate on its own.
            sample = {"tiles_dir": str(ctx.workdir / "dataset" / "images" / "val")}
            await asyncio.to_thread(adapter.smoke_test, weights_uri, sample, job_id=job.job_id)
            return {
                "weights_uri": weights_uri,
                # The candidate is identified by its bytes, not only by a path
                # inside a job scratch directory.
                "weights_sha256": await asyncio.to_thread(_sha256_path, Path(weights_uri)),
                "review_pool_digest": job.params["review_pool_digest"],
                "hyp_sha256": artifact["hyp_sha256"],
                "data_manifest_sha256": artifact["data_manifest_sha256"],
                # Split unit, validation share and warnings (manifest.json).
                "split": artifact.get("split"),
            }
        gold_sample = job.params.get("gold_sample")
        if gold_sample is not None:
            await asyncio.to_thread(adapter.smoke_test, weights_uri, gold_sample, job_id=job.job_id)
        await asyncio.to_thread(
            self._client.register_model_version,
            {
                "status": "candidate",
                "weights_uri": weights_uri,
                "provenance": {
                    "weights_sha256": await asyncio.to_thread(_sha256_path, Path(weights_uri)),
                    "job_id": job.job_id,
                    "job_type": job.job_type,
                    "review_pool_digest": job.params.get("review_pool_digest"),
                    "warm_start_version_id": job.params.get("warm_start_version_id"),
                    "gold_content_hash": job.params.get("gold_content_hash"),
                    "hyp_sha256": (artifact or {}).get("hyp_sha256"),
                    "data_manifest_sha256": (artifact or {}).get("data_manifest_sha256"),
                    # Split unit, validation share and warnings (manifest.json).
                    "split": (artifact or {}).get("split"),
                },
            },
        )
        return {"terminal_status": "succeeded", "weights_uri": weights_uri}


def _write_gold_split_layout(
    items: list[dict[str, Any]],
    root: Path,
    model_key: str,
    gold_set_id: str,
    manifest: ModelManifest,
) -> str:
    """Lay the frozen gold out for the two-pass eval kernel: per-slice sibling
    ``images/``+``labels/`` dirs (yolov5's img2label_paths convention), a
    ``data.yaml`` per slice with the manifest's classes, and ``manifest.json``
    with the slices spec evaluate() consumes. Returns the manifest.json path."""
    base = root / model_key / gold_set_id
    class_items = sorted(
        ((int(key), str(value)) for key, value in (manifest.classes or {}).items()),
        key=lambda pair: pair[0],
    )
    names_yaml = "".join(f"  {index}: {name}\n" for index, name in class_items)
    slices: dict[str, dict[str, Any]] = {}
    for item in items:
        slice_name = str(item.get("slice") or "prior_train")
        slice_dir = base / slice_name
        images_dir = slice_dir / "images"
        labels_dir = slice_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = Path(str((item.get("metadata") or {}).get("frames_uri") or ""))
        label_dir = Path(str(item.get("label_uri") or ""))
        spec = slices.setdefault(slice_name, {"label_count": 0, "item_count": 0})
        spec["item_count"] += 1
        for jpg in sorted(frames_dir.glob("*.jpg")):
            shutil.copy2(jpg, images_dir / jpg.name)
            txt = label_dir / f"{jpg.stem}.txt"
            if txt.is_file():
                shutil.copy2(txt, labels_dir / txt.name)
                spec["label_count"] += len(txt.read_text(encoding="utf-8").splitlines())
    for slice_name, spec in slices.items():
        slice_dir = base / slice_name
        data_yaml = slice_dir / "data.yaml"
        data_yaml.write_text(
            f"path: {slice_dir}\ntrain: images\nval: images\n"
            f"names:\n{names_yaml}nc: {len(class_items)}\n",
            encoding="utf-8",
        )
        spec["data_yaml"] = str(data_yaml)
        spec["tiles_dir"] = str(slice_dir / "images")
        spec["labels_dir"] = str(slice_dir / "labels")
    manifest_path = base / "manifest.json"
    manifest_path.write_text(
        json.dumps({"slices": slices, "params": {}}, sort_keys=True, indent=1),
        encoding="utf-8",
    )
    return str(manifest_path)


def _aggregate_gold_label_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    tile_count = 0
    box_count = 0
    per_class: dict[str, int] = {}
    per_slice: dict[str, int] = {}
    for item in items:
        stats = item.get("label_stats") or {}
        tile_count += int(stats.get("tile_count") or 0)
        box_count += int(stats.get("box_count") or 0)
        for name, count in (stats.get("per_class_box_count") or {}).items():
            per_class[str(name)] = per_class.get(str(name), 0) + int(count)
        slice_name = str(item.get("slice") or "")
        if slice_name:
            per_slice[slice_name] = per_slice.get(slice_name, 0) + 1
    return {
        "tile_count": tile_count,
        "box_count": box_count,
        "per_class_box_count": per_class,
        "per_slice_item_count": per_slice,
    }


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a JSON object")
    return data


class NATSTrainingWorker:
    def __init__(
        self,
        settings: TrainingWorkerSettings | None = None,
        *,
        client_factory: Callable[[TrainingJobEnvelope], Any] | None = None,
        processor_factory: Callable[
            [TrainingWorkerSettings, Any], TrainingJobProcessor
        ] = TrainingJobProcessor,
    ) -> None:
        self.settings = settings or TrainingWorkerSettings.from_env()
        self._client_factory = client_factory or self._default_client_factory
        self._processor_factory = processor_factory
        self._heartbeat = Heartbeat(
            self.settings.runtime,
            worker_id=self.settings.worker_id,
            worker_kind=self.settings.worker_kind,
            metadata=lambda: {
                "active_tasks": self.loop.jobs_in_hand,
                "max_concurrency": self.settings.max_concurrency,
            },
        )
        self.loop = WorkerLoop(
            self.settings.nats_url,
            self.settings.stream,
            ConsumerConfig(
                durable_name=self.settings.durable,
                filter_subject=self.settings.jobs_subject,
                ack_wait=self.settings.ack_wait_seconds,
                max_deliver=self.settings.max_deliver,
                max_ack_pending=self.settings.max_concurrency,
            ),
            self._handle,
            concurrency=self.settings.max_concurrency,
            on_stop="drain",
            on_idle=self._heartbeat.idle,
        )

    def _default_client_factory(self, job: TrainingJobEnvelope) -> TrainingControlClient:
        return TrainingControlClient(
            self.settings.runtime,
            job,
            worker_id=self.settings.worker_id,
            lease_ttl_seconds=self.settings.lease_ttl_seconds,
        )

    async def _handle(self, delivery: Delivery) -> Outcome:
        try:
            job = TrainingJobEnvelope.from_dict(delivery.payload)
        except ValueError as error:
            return Drop(str(error))
        client = self._client_factory(job)

        # Resolve the adapter BEFORE leasing work this worker can't do
        # (plan 3.5/9.2). Unknown model_key is terminal, not retryable.
        try:
            adapter = get_adapter(job.model_key)
        except NoAdapterRegistered as error:
            await asyncio.to_thread(
                client.append_event,
                "training.job.adapter_missing",
                str(error),
                {
                    "model_key": job.model_key,
                    "job_type": job.job_type,
                    "worker_id": self.settings.worker_id,
                },
            )
            outcome = await self._fail(job, client, str(error))
            return outcome if isinstance(outcome, Retry) else Drop(str(error))

        try:
            await asyncio.to_thread(client.acquire_lease)
        except Conflict:
            # The job is over, or the lease of a worker that died has not run
            # out. Retrying every redelivery_delay would burn MaxDeliver in
            # minutes while a stale lease can persist for the full TTL — space
            # conflict retries a whole AckWait apart instead.
            logger.info(
                "The lease of a training job is taken, or the job is over.", extra=_about(job)
            )
            return Retry(
                max(self.settings.redelivery_delay_seconds, self.settings.ack_wait_seconds)
            )
        except ControlPlaneError as error:
            logger.warning(
                "The lease of a training job was not granted.",
                extra={**_about(job), "error": str(error)},
            )
            return Retry(self.settings.redelivery_delay_seconds)

        work = asyncio.create_task(self._work(job, adapter, client))
        keepalive = LeaseKeepalive(
            job.job_id,
            client.renew_lease,
            every=renewal_interval(self.settings.lease_ttl_seconds),
            on_lost=work.cancel,
            each_time=functools.partial(self._heartbeat.send, "busy", job.job_id),
        )
        try:
            return await work
        except asyncio.CancelledError:
            if not keepalive.lost:
                raise
            logger.warning(
                "A training job in hand is over, or another worker has it.", extra=_about(job)
            )
            return Ack()
        finally:
            await keepalive.stop()
            await asyncio.to_thread(client.release_lease)

    async def _work(self, job: TrainingJobEnvelope, adapter: ModelAdapter, client: Any) -> Outcome:
        await asyncio.to_thread(self._heartbeat.send, "busy", job.job_id)
        logger.info("A training job starts.", extra=_about(job))
        try:
            processor = self._processor_factory(self.settings, client)
            summary = dict(await processor.process(job, adapter) or {})
            status = summary.pop("terminal_status", "succeeded")
            reason = str(summary.get("error") or "") if status == "failed" else ""
            await asyncio.to_thread(client.finish_job, status, error=reason, output_summary=summary)
        except Unavailable as error:
            # Not a failure of the job: it runs again, and finds the work on
            # the GPU done.
            logger.warning(
                "The control plane did not take the result of a training job.",
                extra={**_about(job), "error": str(error)},
            )
            return Retry(self.settings.redelivery_delay_seconds)
        except Exception as error:
            logger.warning("A training job has failed.", extra=_about(job), exc_info=True)
            return await self._fail(job, client, str(error) or type(error).__name__)
        logger.info(
            "A training job has ended.", extra={**_about(job), "status": status, "reason": reason}
        )
        return Ack()

    async def _fail(self, job: TrainingJobEnvelope, client: Any, reason: str) -> Outcome:
        """Store why the job failed. Until then it counts as running."""
        try:
            await asyncio.to_thread(client.finish_job, "failed", error=reason)
        except Conflict:
            logger.warning(
                "A training job that failed was over, or another worker has it.", extra=_about(job)
            )
        except ControlPlaneError as error:
            logger.warning(
                "The failure of a training job was not stored.",
                extra={**_about(job), "error": str(error)},
            )
            return Retry(self.settings.redelivery_delay_seconds)
        return Ack()


def _about(job: TrainingJobEnvelope) -> dict[str, str]:
    return {"job_id": job.job_id, "job_type": job.job_type, "model_key": job.model_key}


async def amain() -> None:
    await NATSTrainingWorker().loop.run()


def main() -> None:
    run_worker(amain)


if __name__ == "__main__":
    main()
