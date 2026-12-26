"""GoldGate training worker unit tests — no network, no torch, no NATS.

Covers: envelope parse/validation, what the control plane is told, the adapter
registry, the five phase branches through a fake control client, gold
content-hash determinism, and the generic fail-closed freeze defenses.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any

import pytest
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.control_plane import Conflict, ControlPlane, Refused, Unavailable
from ultra_deepagents.training.adapters import (
    ADAPTERS,
    MaterializeContext,
    ModelAdapter,
    NoAdapterRegistered,
    TrainContext,
    get_adapter,
)
from ultra_deepagents.training.control_client import TrainingControlClient
from ultra_deepagents.training.envelope import TrainingJobEnvelope
from ultra_deepagents.training.manifests import RARESPOT_MANIFEST
from ultra_deepagents.training.rarespot import evaluate as evaluate_module
from ultra_deepagents.training.worker import (
    NATSTrainingWorker,
    TrainingJobProcessor,
    TrainingWorkerSettings,
    compute_gold_content_hash,
    run_generic_leakage_defenses,
)
from worker_stand_ins import ControlPlane as ControlPlaneStandIn


def _runtime_settings(**overrides) -> RuntimeSettings:
    values = {
        "openai_base_url": "http://example.test/v1",
        "openai_model": "deepseek_v4",
        "control_base_url": "https://control.example.test",
    }
    values.update(overrides)
    return RuntimeSettings(**values)


def _worker_settings(**overrides) -> TrainingWorkerSettings:
    values = {
        "runtime": _runtime_settings(),
        "lease_ttl_seconds": 30.0,
        "redelivery_delay_seconds": 1.0,
        "worker_id": "training-worker-test",
    }
    values.update(overrides)
    return TrainingWorkerSettings(**values)


def _job_payload(**overrides) -> dict:
    payload = {
        "job_id": "training_job_1",
        "dispatch_id": "dispatch-1",
        "model_key": "yolov5_rarespot",
        "job_type": "training.sync",
        "gpu_pool": "titan",
        "owner_user_id": "agent-user",
        "owner_org_id": "agent-org",
        "params": {"frame_source_dir": "/data/frames"},
        "metadata": {"origin": "test"},
    }
    payload.update(overrides)
    return payload


# ------------------------------------------------------------------- envelope


def test_envelope_parses_full_payload() -> None:
    job = TrainingJobEnvelope.from_dict(_job_payload())
    assert job.job_id == "training_job_1"
    assert job.dispatch_id == "dispatch-1"
    assert job.model_key == "yolov5_rarespot"
    assert job.job_type == "training.sync"
    assert job.gpu_pool == "titan"
    assert job.owner_user_id == "agent-user"
    assert job.owner_org_id == "agent-org"
    assert job.params == {"frame_source_dir": "/data/frames"}
    assert job.metadata == {"origin": "test"}


def test_envelope_requires_identity_and_phase() -> None:
    with pytest.raises(ValueError, match="job_id"):
        TrainingJobEnvelope.from_dict(_job_payload(job_id=""))
    with pytest.raises(ValueError, match="model_key"):
        TrainingJobEnvelope.from_dict(_job_payload(model_key=""))
    with pytest.raises(ValueError, match="training.bogus"):
        TrainingJobEnvelope.from_dict(_job_payload(job_type="training.bogus"))
    with pytest.raises(ValueError, match="object"):
        TrainingJobEnvelope.from_dict("not-a-dict")  # type: ignore[arg-type]


def test_envelope_is_tolerant_of_wrong_typed_optional_fields() -> None:
    job = TrainingJobEnvelope.from_dict(
        _job_payload(params="not-a-dict", metadata=42, owner_user_id="", owner_org_id=None)
    )
    assert job.params == {}
    assert job.metadata == {}
    assert job.owner_user_id == "local-user"
    assert job.owner_org_id == "local-org"


# ------------------------------------------------------------------- registry


def test_get_adapter_unknown_model_key_raises() -> None:
    with pytest.raises(NoAdapterRegistered, match="model_key=unknown_model"):
        get_adapter("unknown_model")
    with pytest.raises(NoAdapterRegistered):
        get_adapter("")


def test_get_adapter_resolves_rarespot() -> None:
    adapter = get_adapter("yolov5_rarespot")
    assert adapter.model_key == "yolov5_rarespot"
    # Every manifest-declared extra defense must resolve to an implementation.
    for name in RARESPOT_MANIFEST.leakage_defenses_extra:
        assert name in adapter.implemented_leakage_checks


def test_materialize_context_validates_purpose() -> None:
    # The plan-3.5 purposes are all legal - including the ASSEMBLE mix.
    MaterializeContext(purpose="finetune_mix")
    with pytest.raises(ValueError, match="purpose"):
        MaterializeContext(purpose="bogus_purpose")


# ---------------------------------------------------------------- worker flow


class FakeAck:
    def __init__(self, payload: dict) -> None:
        self.data = json.dumps(payload).encode("utf-8")
        self.acked = 0
        self.naked = 0
        self.termed = 0
        self.nak_delays: list[float | None] = []
        self.in_progress_count = 0

    async def ack(self) -> None:
        self.acked += 1

    async def nak(self, delay=None) -> None:
        self.naked += 1
        self.nak_delays.append(delay)

    async def term(self) -> None:
        self.termed += 1

    async def in_progress(self) -> None:
        self.in_progress_count += 1


class FakeControlClient:
    def __init__(self, *, lease_error: Exception | None = None) -> None:
        self.lease_error = lease_error
        self.leases: list[str] = []
        self.statuses: list[tuple[str, str]] = []
        self.events: list[str] = []
        self.model_status_payloads: list[dict] = []
        self.gold_payloads: list[dict] = []
        self.benchmark_payloads: list[dict] = []
        self.registered_versions: list[dict] = []

    def acquire_lease(self) -> None:
        if self.lease_error is not None:
            raise self.lease_error
        self.leases.append("acquired")

    def renew_lease(self) -> None:
        self.leases.append("renewed")

    def release_lease(self) -> None:
        self.leases.append("released")

    def append_event(self, event_type: str, message: str, metadata=None) -> None:
        self.events.append(event_type)

    def finish_job(self, status: str, *, error: str = "", output_summary=None) -> None:
        self.statuses.append((status, error))

    def upsert_model_status(self, payload: dict) -> None:
        self.model_status_payloads.append(payload)

    def finalize_gold_set(self, payload: dict) -> None:
        self.gold_payloads.append(payload)

    def insert_benchmark_run(self, payload: dict) -> None:
        self.benchmark_payloads.append(payload)

    def register_model_version(self, payload: dict) -> None:
        self.registered_versions.append(payload)


async def _no_heartbeat(*_args, **_kwargs) -> None:
    return None


def _worker(client: FakeControlClient, **settings_overrides) -> NATSTrainingWorker:
    return NATSTrainingWorker(
        settings=_worker_settings(**settings_overrides),
        client_factory=lambda job: client,
        worker_heartbeat_func=_no_heartbeat,
    )


class FakeGoldAdapter(ModelAdapter):
    """Registered under the rarespot key for worker-flow tests (monkeypatched)."""

    model_key = "yolov5_rarespot"
    implemented_leakage_checks = ("aerial_geospatial_overlap",)

    def __init__(self, *, items: list[dict], extra_violations: list[dict] | None = None) -> None:
        self._items = items
        self._extra_violations = list(extra_violations or [])
        self.extra_called_with: dict | None = None

    def materialize_dataset(self, ctx: MaterializeContext) -> dict:
        return {"model_key": self.model_key, "purpose": ctx.purpose, "items": list(self._items)}

    def train(self, ctx: TrainContext) -> dict:
        raise NotImplementedError("GPU execution runs on the GPU-node worker deployment")

    def evaluate(self, weights_uri, gold_manifest, slice=None, *, job_id):  # noqa: A002
        return {
            "schema": "detection.v1",
            "aggregate": {"map50": 0.5},
            "per_class": {},
            "per_slice": {},
            "eval": {"passes": 3, "kernel": "yolov5_two_pass/v1", "wall_clock_s": 0.1},
        }

    def smoke_test(self, weights_uri, gold_sample, *, job_id) -> None:
        return None

    def extra_leakage_checks(self, train_pool, gold_items, *, params=None):
        self.extra_called_with = dict(params or {})
        return list(self._extra_violations)


def _gold_items() -> list[dict]:
    return [
        {
            "item_id": "frame-1",
            "source_ref": {"bisque_image_id": "00-abc", "frame_stem": "frame-1"},
            "content_sha256": "a" * 64,
            "gt_label_sha256": "b" * 64,
            "phash": "0f0f0f0f0f0f0f0f",
            "label_stats": {
                "tile_count": 165,
                "box_count": 3,
                "per_class_box_count": {"burrow": 3},
            },
        },
        {
            "item_id": "frame-2",
            "source_ref": {"bisque_image_id": "00-def", "frame_stem": "frame-2"},
            "content_sha256": "c" * 64,
            "gt_label_sha256": "d" * 64,
            "phash": "f0f0f0f0f0f0f0f0",
            "label_stats": {
                "tile_count": 165,
                "box_count": 2,
                "per_class_box_count": {"prairie_dog": 2},
            },
        },
    ]


def test_unknown_model_key_fails_terminally_before_lease() -> None:
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(model_key="no_such_model"))
    asyncio.run(worker._process_message(message))
    assert client.leases == []  # hard-fail BEFORE leasing
    assert client.statuses[0][0] == "failed"
    assert "no adapter registered" in client.statuses[0][1]
    assert client.events == ["training.job.adapter_missing"]
    assert message.termed == 1
    assert message.acked == 0


def test_malformed_payload_is_terminated_not_redelivered() -> None:
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(job_type="training.not_a_phase"))
    asyncio.run(worker._process_message(message))
    assert message.termed == 1
    assert client.statuses == []


def test_lease_conflict_naks_for_redelivery() -> None:
    client = FakeControlClient(lease_error=Conflict(409, "held elsewhere"))
    worker = _worker(client, ack_wait_seconds=120.0, redelivery_delay_seconds=1.0)
    message = FakeAck(_job_payload())
    asyncio.run(worker._process_message(message))
    assert message.naked == 1
    assert message.acked == 0
    assert client.statuses == []
    # Conflict retries are spaced a whole AckWait apart, NOT the short
    # redelivery delay: a crashed worker's stale lease persists up to the
    # lease TTL, and MaxDeliver-spaced retries must outlast it.
    assert message.nak_delays == [120.0]


def test_lease_unavailable_naks_with_short_delay() -> None:
    client = FakeControlClient(lease_error=Unavailable(None, "control plane down"))
    worker = _worker(client, ack_wait_seconds=120.0, redelivery_delay_seconds=1.0)
    message = FakeAck(_job_payload())
    asyncio.run(worker._process_message(message))
    assert message.naked == 1
    assert message.acked == 0
    assert client.statuses == []
    assert message.nak_delays == [1.0]


def test_finetune_not_implemented_fails_cleanly_with_reason(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")  # force default registration before patching
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", FakeGoldAdapter(items=[]))
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(job_type="training.finetune"))
    asyncio.run(worker._process_message(message))
    [(status, error)] = client.statuses
    assert status == "failed"
    assert "GPU-node worker deployment" in error
    assert client.leases == ["acquired", "released"]
    assert message.acked == 1


class SplitTrainer(FakeGoldAdapter):
    split = {
        "split_unit": "frame",
        "validation_share": 0.05,
        "warnings": ["single_source_group: ...", "low_validation_share: 1 of 20 labeled tiles"],
    }

    def train(self, ctx: TrainContext) -> dict:
        weights = ctx.workdir / "best.pt"
        weights.write_bytes(b"trained")
        return {
            "weights_uri": str(weights),
            "hyp_sha256": "a" * 64,
            "data_manifest_sha256": "b" * 64,
            "split": self.split,
        }


def test_candidate_provenance_records_the_weights_and_the_split(monkeypatch, tmp_path) -> None:
    get_adapter("yolov5_rarespot")
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", SplitTrainer(items=[]))
    client = FakeControlClient()
    worker = _worker(client, workdir_root=str(tmp_path))
    asyncio.run(worker._process_message(FakeAck(_job_payload(job_type="training.assemble"))))
    assert client.statuses[-1] == ("succeeded", "")
    [(model_key, payload)] = client.registered_versions
    assert model_key == "yolov5_rarespot"
    # Without it no agent worker serves the version (training/serving.py).
    assert payload["provenance"]["weights_sha256"] == hashlib.sha256(b"trained").hexdigest()
    assert payload["provenance"]["data_manifest_sha256"] == "b" * 64
    assert payload["provenance"]["split"] == SplitTrainer.split


def test_gold_freeze_happy_path_finalizes_frozen(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")
    adapter = FakeGoldAdapter(items=_gold_items())
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
    client = FakeControlClient()
    worker = _worker(client)
    params = {
        "exclusion_inventory_uri": "/srv/training-store/inventory.json",
        "inventory_sha256": "e" * 64,
        "default_slice": "prior_train",
        "split_manifest_uri": "store:/gold/yolov5_rarespot/gs-1/manifest.json",
    }
    message = FakeAck(_job_payload(job_type="training.gold_freeze", params=params))
    asyncio.run(worker._process_message(message))

    assert len(client.gold_payloads) == 1
    payload = client.gold_payloads[0]
    assert payload["status"] == "frozen"
    assert payload["item_count"] == 2
    assert payload["failure_reasons"] == []
    assert payload["content_hash"] == compute_gold_content_hash(_gold_items())
    assert payload["provenance"]["inventory_sha256"] == "e" * 64
    assert all(item["slice"] == "prior_train" for item in payload["items"])
    assert payload["label_stats"]["per_class_box_count"] == {"burrow": 3, "prairie_dog": 2}
    # The adapter extras received the freeze params (inventory URI + sha).
    assert adapter.extra_called_with is not None
    assert adapter.extra_called_with["inventory_sha256"] == "e" * 64
    assert client.statuses[-1][0] == "succeeded"
    assert message.acked == 1


def test_gold_freeze_violations_fail_closed(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")
    violation = {
        "check": "phash_near_dup",
        "item_id": "frame-2",
        "reason": "near-dup of trained tile",
    }
    adapter = FakeGoldAdapter(items=_gold_items(), extra_violations=[violation])
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(job_type="training.gold_freeze", params={}))
    asyncio.run(worker._process_message(message))

    payload = client.gold_payloads[0]
    assert payload["status"] == "failed"
    assert violation in payload["failure_reasons"]
    status, error = client.statuses[-1]
    assert status == "failed"
    assert "leakage violation" in error


def test_gold_freeze_requires_phash_is_structural(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")
    items = _gold_items()
    items[0]["phash"] = None  # a buggy materializer cannot skip defense 3 silently
    adapter = FakeGoldAdapter(items=items)
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(job_type="training.gold_freeze", params={}))
    asyncio.run(worker._process_message(message))

    payload = client.gold_payloads[0]
    assert payload["status"] == "failed"
    assert any(reason["check"] == "requires_phash" for reason in payload["failure_reasons"])


def test_sync_phase_upserts_model_status_counts(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")
    adapter = FakeGoldAdapter(items=_gold_items())
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
    client = FakeControlClient()
    worker = _worker(client)
    message = FakeAck(_job_payload(job_type="training.sync"))
    asyncio.run(worker._process_message(message))

    assert len(client.model_status_payloads) == 1
    payload = client.model_status_payloads[0]
    assert payload["model_key"] == "yolov5_rarespot"
    assert payload["reviewed_images"] == 2
    assert payload["retrain_gate_counts"] == {
        "reviewed_images": 2,
        "total_objects": 5,
        "per_class": {"burrow": 3, "prairie_dog": 2},
    }
    assert client.statuses[-1][0] == "succeeded"


def test_benchmark_phase_inserts_benchmark_run(monkeypatch) -> None:
    get_adapter("yolov5_rarespot")
    adapter = FakeGoldAdapter(items=[])
    monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
    client = FakeControlClient()
    worker = _worker(client)
    params = {
        "weights_uri": "/srv/model-store/weights/v0.pt",
        "gold_manifest": {"slices": {}},
        "model_version_id": "yolov5_rarespot-v0",
        "gold_set_id": "gs-1",
        "gold_set_content_hash": "f" * 64,
    }
    message = FakeAck(_job_payload(job_type="training.benchmark", params=params))
    asyncio.run(worker._process_message(message))

    assert len(client.benchmark_payloads) == 1
    payload = client.benchmark_payloads[0]
    assert payload["model_version_id"] == "yolov5_rarespot-v0"
    assert payload["gold_set_content_hash"] == "f" * 64
    assert payload["metric_schema"] == "detection.v1"
    assert payload["kernel_version"] == "yolov5_two_pass/v1"
    assert payload["metrics"]["aggregate"]["map50"] == 0.5
    assert client.statuses[-1][0] == "succeeded"


def test_a_redelivered_benchmark_waits_for_the_same_compute_job(monkeypatch) -> None:
    submitted: list[dict] = []

    class ComputeClient:
        def submit_and_wait(self, **job) -> dict:
            submitted.append(job)
            return {"detection": {"schema": "detection.v1"}}

    monkeypatch.setattr(evaluate_module, "compute_service_client", ComputeClient)
    params = {"weights_uri": "/srv/model-store/weights/v0.pt", "gold_manifest": {"slices": {}}}
    payload = _job_payload(job_type="training.benchmark", params=params)
    for _delivery in range(2):
        asyncio.run(_worker(FakeControlClient())._process_message(FakeAck(payload)))

    assert submitted[0] == submitted[1]
    assert submitted[0]["idempotency_key"] == "training_job_1:evaluate"


# --------------------------------------------------------------- gold hashing


def test_gold_content_hash_is_order_independent_and_label_sensitive() -> None:
    items = _gold_items()
    reversed_hash = compute_gold_content_hash(list(reversed(items)))
    assert compute_gold_content_hash(items) == reversed_hash
    mutated = [dict(item) for item in items]
    mutated[0]["gt_label_sha256"] = "9" * 64  # an ignore-box edit moves the label sha
    assert compute_gold_content_hash(mutated) != reversed_hash
    assert len(reversed_hash) == 64


def test_generic_defenses_catch_train_gold_overlap() -> None:
    items = _gold_items()
    train_pool = [
        {
            "item_id": "frame-1",
            "source_ref": {"bisque_image_id": "00-abc"},
            "content_sha256": "z" * 64,
        },
        {
            "item_id": "other",
            "source_ref": {"bisque_image_id": "00-zzz"},
            "content_sha256": "c" * 64,
        },
    ]
    violations = run_generic_leakage_defenses(RARESPOT_MANIFEST, train_pool, items)
    checks = {violation["check"] for violation in violations}
    assert "source_id_disjointness" in checks  # frame-1 id in both pools
    assert "content_hash_disjointness" in checks  # frame-2 sha in the train pool
    assert run_generic_leakage_defenses(RARESPOT_MANIFEST, [], items) == []


# ------------------------------------------------------------------- settings


def test_worker_settings_env_defaults(monkeypatch) -> None:
    for name in (
        "ULTRA_CONTROL_NATS_TRAINING_JOBS_SUBJECT",
        "ULTRA_CONTROL_NATS_TRAINING_WORKER_DURABLE",
        "ULTRA_TRAINING_NATS_ACK_WAIT_SECONDS",
        "ULTRA_TRAINING_CONTROL_LEASE_TTL_SECONDS",
        "ULTRA_TRAINING_NATS_URL",
        "ULTRA_CONTROL_NATS_TRAINING_STREAM",
    ):
        monkeypatch.delenv(name, raising=False)
    runtime = _runtime_settings(nats_url="nats://shared:4222", nats_stream="SHARED")
    settings = TrainingWorkerSettings.from_env(runtime)
    assert (settings.nats_url, settings.stream) == ("nats://shared:4222", "SHARED")
    assert settings.jobs_subject == "ultra.training.jobs"
    assert settings.durable == "ultra-training-worker"
    # Short AckWait bounds crash recovery (in_progress() keepalive touches
    # carry long jobs); the lease TTL is the crash-takeover window.
    assert settings.ack_wait_seconds == 300.0
    assert settings.lease_ttl_seconds == 3600.0
    assert settings.max_deliver == 20

    monkeypatch.setenv("ULTRA_CONTROL_NATS_TRAINING_JOBS_SUBJECT", "ultra.training.jobs.test")
    monkeypatch.setenv("ULTRA_CONTROL_NATS_TRAINING_WORKER_DURABLE", "ultra-training-worker-test")
    monkeypatch.setenv("ULTRA_TRAINING_NATS_URL", "nats://training:4222")
    monkeypatch.setenv("ULTRA_CONTROL_NATS_TRAINING_STREAM", "TRAINING")
    settings = TrainingWorkerSettings.from_env(runtime)
    assert (settings.nats_url, settings.stream) == ("nats://training:4222", "TRAINING")
    assert settings.jobs_subject == "ultra.training.jobs.test"
    assert settings.durable == "ultra-training-worker-test"


# ------------------------------------------------- what the control plane is told


JOB_PATH = "/v2/training/jobs/training_job_1"
VERSIONS_PATH = "/v2/training/models/yolov5_rarespot/versions"
UNAVAILABLE = (503, {"error": "the store is not ready"})


def _client(control: ControlPlaneStandIn, **settings) -> TrainingControlClient:
    return TrainingControlClient(
        _runtime_settings(control_base_url=control.url, **settings),
        TrainingJobEnvelope.from_dict(_job_payload()),
        worker_id="worker-1",
        lease_ttl_seconds=600.0,
    )


@pytest.fixture
def pauses(monkeypatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    return waited


def test_every_request_names_the_owner_of_the_job_and_then_the_lease() -> None:
    with ControlPlaneStandIn() as control:
        client = _client(control, control_worker_token="token-1")
        client.acquire_lease()
        client.renew_lease()
        client.finish_job("succeeded", output_summary={"items": 2})
        client.release_lease()

    assert [(r.method, r.path, r.body) for r in control.requests] == [
        ("POST", f"{JOB_PATH}/lease", {"worker_id": "worker-1", "ttl_seconds": 600.0}),
        ("PATCH", f"{JOB_PATH}/lease", {"lease_token": "lease-1", "ttl_seconds": 600.0}),
        (
            "PATCH",
            f"{JOB_PATH}/status",
            {"status": "succeeded", "error": "", "output_summary": {"items": 2}},
        ),
        ("DELETE", f"{JOB_PATH}/lease", {"lease_token": "lease-1"}),
    ]
    for request in control.requests:
        assert request.headers["X-Ultra-User-Id"] == "agent-user"
        assert request.headers["X-Ultra-Org-Id"] == "agent-org"
        assert request.headers["X-Ultra-Role"] == "researcher"
        assert request.headers["X-Ultra-Worker-Token"] == "token-1"
    leases = [request.headers["X-Ultra-Training-Lease"] for request in control.requests]
    assert leases == [None, "lease-1", "lease-1", "lease-1"]


@pytest.mark.parametrize(
    ("send", "path"),
    [
        (lambda client: client.finish_job("succeeded"), f"{JOB_PATH}/status"),
        (lambda client: client.upsert_model_status({"n": 1}), f"{JOB_PATH}/status-result"),
        (lambda client: client.insert_benchmark_run({"n": 1}), f"{JOB_PATH}/benchmark-result"),
        (lambda client: client.finalize_gold_set({"n": 1}), f"{JOB_PATH}/gold-result"),
        (lambda client: client.register_model_version({"n": 1}), VERSIONS_PATH),
    ],
)
def test_a_result_is_sent_until_it_arrives(send, path: str, pauses: list[float]) -> None:
    method = "PATCH" if path.endswith("/status") else "POST"
    with ControlPlaneStandIn() as control:
        control.plan(method, path, UNAVAILABLE, (500, {"error": "internal error"}))
        send(_client(control))

    first, *others = control.sent(method, path)
    assert others == [first, first]
    assert pauses == [2.0, 4.0]


def test_a_result_that_is_refused_is_not_sent_again(pauses: list[float]) -> None:
    with ControlPlaneStandIn() as control:
        control.plan("POST", f"{JOB_PATH}/gold-result", (400, {"error": "no such status"}))
        with pytest.raises(Refused, match="no such status"):
            _client(control).finalize_gold_set({})

    assert len(control.requests) == 1


def test_a_report_of_progress_is_sent_once_and_never_fails(pauses: list[float]) -> None:
    with ControlPlaneStandIn() as control:
        control.plan("POST", f"{JOB_PATH}/events", UNAVAILABLE)
        _client(control).append_event("training.progress", "epoch 1/30", {"completed": 1})

    assert control.sent("POST", f"{JOB_PATH}/events") == [
        {
            "event_type": "training.progress",
            "message": "epoch 1/30",
            "metadata": {"completed": 1},
        }
    ]


def test_a_job_that_runs_again_registers_the_same_version() -> None:
    with ControlPlaneStandIn() as control:
        client = _client(control)
        client.register_model_version({"weights_uri": "/runs/best.pt"})
        control.plan("POST", VERSIONS_PATH, (409, {"error": "already exists"}))
        client.register_model_version({"weights_uri": "/runs/best.pt"})
        control.plan("POST", VERSIONS_PATH, (409, {"error": "no lineage exists for model x"}))
        with pytest.raises(Conflict, match="no lineage"):
            client.register_model_version({"weights_uri": "/runs/best.pt"})

    assert (
        control.sent("POST", VERSIONS_PATH)
        == [{"version_id": "version_1", "weights_uri": "/runs/best.pt"}] * 3
    )


def test_only_results_may_take_long(monkeypatch) -> None:
    timeouts: dict[str, float] = {}

    def request(self, method: str, path: str, body: Any = None, *, timeout: float, headers=None):
        timeouts[path.rpartition("/")[2]] = timeout
        return {"lease_token": "lease-1"}

    monkeypatch.setattr(ControlPlane, "request", request)
    with ControlPlaneStandIn() as control:
        client = _client(control, control_status_timeout_seconds=2.0)
    client.acquire_lease()
    client.append_event("training.progress", "epoch 1/30")
    client.finish_job("succeeded")
    client.finalize_gold_set({})

    assert timeouts == {"lease": 2.0, "events": 2.0, "status": 30.0, "gold-result": 30.0}


# --------------------------------------------------------------- RareSpot review


class FakeReviewTrainer(FakeGoldAdapter):
    def __init__(self, weights: str) -> None:
        super().__init__(items=[])
        self.weights = weights
        self.smoke_samples: list[dict] = []

    def train(self, ctx: TrainContext) -> dict:
        return {
            "weights_uri": self.weights,
            "hyp_sha256": "a" * 64,
            "data_manifest_sha256": "b" * 64,
            "split": {"split_unit": "source_group", "validation_share": 0.25, "warnings": []},
        }

    def smoke_test(self, weights_uri, gold_sample, *, job_id) -> None:
        self.smoke_samples.append(gold_sample)


def test_review_training_receipt_names_the_weights_by_digest(tmp_path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"candidate-weights")
    client = FakeControlClient()
    processor = TrainingJobProcessor(_worker_settings(workdir_root=str(tmp_path / "work")), client)
    job = TrainingJobEnvelope.from_dict(
        _job_payload(job_type="training.assemble", params={"review_pool_digest": "d" * 64})
    )
    adapter = FakeReviewTrainer(str(weights))
    receipt = asyncio.run(processor._train_phase(job, adapter))
    assert receipt == {
        "weights_uri": str(weights),
        "weights_sha256": hashlib.sha256(b"candidate-weights").hexdigest(),
        "review_pool_digest": "d" * 64,
        "hyp_sha256": "a" * 64,
        "data_manifest_sha256": "b" * 64,
        "split": {"split_unit": "source_group", "validation_share": 0.25, "warnings": []},
    }
    # The control plane registers the candidate with this receipt, never the worker.
    assert client.registered_versions == []
    assert adapter.smoke_samples[0]["tiles_dir"].endswith("dataset/images/val")


class RecordingGoldAdapter(FakeGoldAdapter):
    def materialize_dataset(self, ctx: MaterializeContext) -> dict:
        self.materialized_params = dict(ctx.params)
        return super().materialize_dataset(ctx)


def test_gold_freeze_reads_the_configured_independent_survey(monkeypatch, tmp_path) -> None:
    assignments = tmp_path / "slices.json"
    assignments.write_text(json.dumps({"frame-1": "prior_train", "frame-2": "held_out_test"}))
    monkeypatch.setenv("ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR", str(tmp_path / "survey"))
    monkeypatch.setenv("ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI", str(assignments))
    get_adapter("yolov5_rarespot")
    params = {
        "exclusion_inventory_uri": "/srv/training-store/inventory.json",
        "inventory_sha256": "e" * 64,
        "split_manifest_uri": "store:/gold/yolov5_rarespot/gs-1/manifest.json",
    }

    def freeze() -> tuple[FakeControlClient, RecordingGoldAdapter]:
        adapter = RecordingGoldAdapter(items=_gold_items())
        monkeypatch.setitem(ADAPTERS, "yolov5_rarespot", adapter)
        client = FakeControlClient()
        message = FakeAck(_job_payload(job_type="training.gold_freeze", params=dict(params)))
        asyncio.run(_worker(client)._process_message(message))
        return client, adapter

    client, adapter = freeze()
    assert adapter.materialized_params["frame_source"] == "local_directory"
    assert adapter.materialized_params["frame_source_dir"] == str(tmp_path / "survey")
    (payload,) = client.gold_payloads
    assert {item["item_id"]: item["slice"] for item in payload["items"]} == {
        "frame-1": "prior_train",
        "frame-2": "held_out_test",
    }
    # Every frame needs an assignment, and the survey must hold out a slice.
    for broken in (
        {"frame-1": "prior_train"},
        {"frame-1": "prior_train", "frame-2": "prior_train"},
    ):
        assignments.write_text(json.dumps(broken))
        client, _ = freeze()
        assert client.gold_payloads == []
        assert client.statuses[-1][0] == "failed"
        assert "split assignment" in client.statuses[-1][1]
