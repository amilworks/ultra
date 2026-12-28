"""What the image worker answers for its jobs.

The convert job logic lives in test_imaging_job.py; this covers the ack/nak/term decisions —
in particular that a POISON job (one that always fails) is terminated at the delivery cap
instead of looping forever (criterion C4).
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import re
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import nats
import pytest
from nats.js.api import ConsumerConfig
from ultra_deepagents.derivatives.errors import (
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.imaging import bioio_engine, worker
from ultra_deepagents.imaging import engine as imaging_engine
from ultra_deepagents.imaging.convert import ConvertResult
from ultra_deepagents.imaging.job import run_derive_pyramid_job
from ultra_deepagents.imaging.transcode import TranscodeResult
from ultra_deepagents.worker.loop import WorkerLoop
from worker_stand_ins import NATS, Message, settle, until

_JOB = {
    "src_path": "/in.tif",
    "dst_path": "/out.tif",
    "resource_id": "res_1",
    "source_sha256": "a" * 64,
    "source_size_bytes": 123,
}


def test_the_worker_listens_by_default_where_the_control_plane_sends():
    config = Path(__file__).resolve().parents[2] / "controlplane/internal/config/config.go"
    defaults = dict(
        re.findall(r'(\w+): +envString\("\w+", "([^"]*)"\)', config.read_text(encoding="utf-8"))
    )

    assert worker.DEFAULT_SUBJECT == defaults["NATSImageJobsSubject"]
    assert worker.DEFAULT_STREAM == defaults["NATSStream"]


def _strict_viewer_info():
    return {
        "dims_order": "YX",
        "axis_sizes": {"T": 1, "C": 1, "Z": 1, "Y": 4, "X": 4},
        "dtype": "uint16",
        "channel_names": ["Channel 1"],
        "physical_spacing": {"x": 1.0, "y": 1.0, "z": 1.0},
        "metadata": {
            "selected_scene_id": "scene-0",
            "spacing_units": {"x": "voxel", "y": "voxel", "z": "voxel"},
        },
        "viewer": {"tile_scheme": None, "atlas_scheme": None},
        "tile_scheme": None,
    }


def test_production_source_resolver_uses_strict_scene_zero_publication(monkeypatch):
    public_metadata_only = {
        "kind": "unsupported",
        "decodable": False,
        "axis_sizes": {"T": 1, "C": 2, "Z": 1, "Y": 8, "X": 12},
        "scene_count": 2,
        "selected_scene_index": 0,
        "selected_scene_id": "Scene:0",
        "viewer": {"available_surfaces": ["metadata"]},
    }
    strict_scene_zero = {
        **public_metadata_only,
        "kind": "image",
        "decodable": True,
        "viewer": {"available_surfaces": ["2d", "metadata"]},
    }

    class FakeBioioEngine:
        def viewer_info(self, _path):
            return public_metadata_only

        def strict_publication_viewer_info(self, _path):
            return strict_scene_zero

    monkeypatch.setattr(bioio_engine, "BioioEngine", FakeBioioEngine)
    resolver = worker._resolve_source_viewer_info_fn()

    assert resolver is not None
    assert resolver("multi-scene.czi") == strict_scene_zero


def test_generic_metadata_only_bioio_scene_zero_publishes_through_worker_resolver(
    monkeypatch, tmp_path
):
    class FakeDask:
        shape = (1, 2, 1, 8, 12)
        chunks = ((1,), (1, 1), (1,), (8,), (12,))
        dtype = "uint16"

    class FakeBioImage:
        scenes = ("Scene:0", "Scene:1")
        physical_pixel_sizes = None

        def __init__(self, _path):
            self.current_scene = "Scene:1"

        def set_scene(self, scene):
            self.current_scene = self.scenes[scene] if isinstance(scene, int) else scene

        @property
        def dims(self):
            shape = (1, 2, 1, 8, 12) if self.current_scene == "Scene:0" else (1, 1, 1, 2, 3)
            return SimpleNamespace(order="TCZYX", shape=shape)

        @property
        def channel_names(self):
            return ("A", "B") if self.current_scene == "Scene:0" else ("wrong-scene",)

        def get_image_dask_data(self, order):
            assert order == "TCZYX"
            assert self.current_scene == "Scene:0"
            return FakeDask()

    monkeypatch.setitem(sys.modules, "bioio", SimpleNamespace(BioImage=FakeBioImage))
    source = tmp_path / "multi-scene.czi"
    source.write_bytes(b"multi-scene-source")
    destination = tmp_path / "derived" / "res_1__pyramid.tif"
    engine = bioio_engine.BioioEngine()
    public = engine.viewer_info(str(source))
    strict = engine.strict_publication_viewer_info(str(source))
    assert public["kind"] == "unsupported" and public["viewer"]["available_surfaces"] == [
        "metadata"
    ]
    assert strict["kind"] == "image" and strict["selected_scene_index"] == 0
    derived = json.loads(json.dumps(strict))
    derived["display_defaults"] = {"channels": [1]}

    def transcode(_src, dst, *, prefer):
        assert prefer == "first"
        with open(dst, "wb") as stream:
            stream.write(b"intermediate")
        return TranscodeResult(
            dst,
            2,
            0,
            "Scene:0",
            num_c=2,
            num_z=1,
            num_t=1,
            dtype="uint16",
            series_names=["Scene:0", "Scene:1"],
        )

    def convert(src, dst, *, spec):
        assert src.endswith(".transcode.ome.tif")
        with open(dst, "wb") as stream:
            stream.write(b"derived")
        return ConvertResult(src, dst, 0, "", "")

    source_resolver = worker._resolve_source_viewer_info_fn()
    assert source_resolver is not None
    result = run_derive_pyramid_job(
        {
            "resource_id": "res_1",
            "src_path": str(source),
            "dst_path": str(destination),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_size_bytes": source.stat().st_size,
            "fmt": "auto",
        },
        convert_fn=convert,
        meta_fn=lambda _path: {"image_num_x": 12, "image_num_y": 8, "image_num_c": 2},
        transcode_fn=transcode,
        viewer_info_fn=lambda _path: derived,
        source_viewer_info_fn=source_resolver,
        require_manifest=True,
    )

    manifest = json.loads(destination.with_suffix(".manifest.json").read_text())
    assert result["status"] == "succeeded"
    assert manifest["producer"] == {
        "reader": "bioio",
        "series_count": 2,
        "series_index": 0,
        "series_name": "Scene:0",
    }
    assert manifest["semantics"]["display"]["default_channels"] == [0, 1]


def _run(
    msg: Message,
    *,
    max_deliver: int = worker.DEFAULT_MAX_DELIVER,
    viewer_info_fn=None,
    extend_every: float | None = None,
) -> None:
    handle = functools.partial(
        worker._handle, viewer_info_fn=viewer_info_fn, max_deliver=max_deliver
    )
    settle(
        WorkerLoop(
            "nats://test", "ULTRA_RUNS", ConsumerConfig(), handle, extend_every=extend_every
        ),
        msg,
    )


def test_successful_job_is_acked(monkeypatch):
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda job, **kwargs: {"resource_id": "res_1", "levels": 4},
    )
    msg = Message(_JOB)
    _run(msg)
    assert msg.answers == ["ack"]


def test_scene_derive_job_is_dispatched_instead_of_acknowledged_as_unrelated(monkeypatch):
    calls: list[dict] = []

    def derive(job):
        calls.append(dict(job))
        return {
            "resource_id": job["resource_id"],
            "status": "succeeded",
            "chunk_count": 4,
        }

    monkeypatch.setattr(worker, "run_scene3d_derive_job", derive, raising=False)
    msg = Message(
        {
            "job_id": "imgjob_scene_1",
            "job_type": "scene.derive",
            "metadata": {
                "resource_id": "file_scene_1",
                "src_path": "/in.ply",
                "dst_dir": "/derived/file_scene_1__scene3d.v5.sha256-" + "b" * 64,
                "source_sha256": "b" * 64,
                "source_size_bytes": 456,
                "splat_delivery": "spark-rad-v1",
            },
        }
    )

    _run(msg)

    assert msg.answers == ["ack"]
    assert calls == [
        {
            "resource_id": "file_scene_1",
            "src_path": "/in.ply",
            "dst_dir": "/derived/file_scene_1__scene3d.v5.sha256-" + "b" * 64,
            "source_sha256": "b" * 64,
            "source_size_bytes": 456,
            "splat_delivery": "spark-rad-v1",
            "force_id": "imgjob_scene_1",
        }
    ]


def test_long_conversion_extends_jetstream_ack_deadline(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def blocking_job(job, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return {"resource_id": job["resource_id"], "levels": 4}

    monkeypatch.setattr(worker, "run_derive_pyramid_job", blocking_job)
    msg = Message(_JOB)
    finished = threading.Event()

    def handle() -> None:
        try:
            _run(msg, extend_every=0.005)
        finally:
            finished.set()

    thread = threading.Thread(target=handle)
    thread.start()
    assert started.wait(timeout=5)
    deadline = time.monotonic() + 2
    while msg.extended == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert msg.extended > 0
    release.set()
    thread.join(timeout=5)
    assert finished.is_set() and msg.answers == ["ack"]
    progress_after_ack = msg.extended
    time.sleep(0.02)
    assert msg.extended == progress_after_ack


@pytest.mark.parametrize("job_type", ["something.else", ["scene.derive"]])
def test_an_unknown_job_type_is_dropped(monkeypatch, job_type):
    def _should_not_run(job, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("foreign job must not be executed")

    monkeypatch.setattr(worker, "run_derive_pyramid_job", _should_not_run)
    msg = Message({"job_type": job_type, "metadata": {"x": 1}})
    _run(msg)
    assert msg.answers == ["term"]


def test_legacy_job_missing_source_identity_is_retired_without_marker(monkeypatch, tmp_path):
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    msg = Message({"resource_id": "res_1", "src_path": "/in.tif", "dst_path": str(dst)})

    _run(msg)

    assert msg.answers == ["ack"]
    assert not (tmp_path / "derived" / "res_1__pyramid.failed").exists()


def test_transient_failure_below_cap_is_naked_for_retry(monkeypatch):
    def _boom(job, **kwargs):
        raise TransientDerivativeError("viewer_info_unavailable")

    monkeypatch.setattr(worker, "run_derive_pyramid_job", _boom)
    msg = Message(_JOB, attempt=1)
    _run(msg, max_deliver=5)
    assert msg.answers == ["nak 30.0"]


def test_poison_job_at_cap_is_terminated_not_redelivered(monkeypatch):
    # The crux: a job that always fails must be term()'d once it reaches the delivery
    # cap so it leaves the consumer for good — it cannot wedge the worker forever.
    def _boom(job, **kwargs):
        raise TransientDerivativeError("engine_unavailable")

    monkeypatch.setattr(worker, "run_derive_pyramid_job", _boom)
    msg = Message(_JOB, attempt=5)
    _run(msg, max_deliver=5)
    assert msg.answers == ["term"]


def test_poison_job_writes_failure_marker(monkeypatch, tmp_path):
    # On permanent failure, the worker drops a <fileID>__pyramid.failed sidecar so the
    # control plane can back off re-enqueuing a doomed convert (the 707k-redelivery fix).
    src = tmp_path / "source.tif"
    src.write_bytes(b"source")
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {
        "src_path": str(src),
        "dst_path": str(dst),
        "resource_id": "res_1",
        "source_sha256": "a" * 64,
        "source_size_bytes": 123,
        "tile_size": 512,
        "compression": "lzw",
        "layout": "topdirs",
        "fmt": "auto",
    }

    def _boom(job, **kwargs):
        raise DeterministicDerivativeError("unsupported_source")

    monkeypatch.setattr(worker, "run_derive_pyramid_job", _boom)
    msg = Message(job, attempt=5)
    _run(msg, max_deliver=5)

    marker = tmp_path / "derived" / "res_1__pyramid.failed"
    assert msg.answers == ["term"] and marker.exists()
    payload = json.loads(marker.read_text())
    assert payload["resource_id"] == "res_1"
    assert payload["code"] == "unsupported_source"
    assert "error" not in payload
    assert "src_path" not in payload
    assert payload["source_sha256"] == "a" * 64
    assert payload["conversion_spec"]["tile_size"] == 512
    assert stat.S_IMODE(marker.stat().st_mode) == 0o644


def test_failure_marker_cannot_publish_after_source_deletion(monkeypatch, tmp_path):
    import fcntl

    src = tmp_path / "source.tif"
    src.write_bytes(b"source")
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {**_JOB, "src_path": str(src), "dst_path": str(dst)}
    lock_path = tmp_path / ".locks" / ".res_1__pyramid.lock"
    lock_path.parent.mkdir()
    lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            DeterministicDerivativeError("unsupported_source")
        ),
    )
    msg = Message(job, attempt=5)
    finished = threading.Event()

    def handle_message() -> None:
        try:
            _run(msg, max_deliver=5, extend_every=0.005)
        finally:
            finished.set()

    thread = threading.Thread(target=handle_message)
    thread.start()
    try:
        deadline = time.monotonic() + 2
        while msg.extended == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not finished.is_set(), "failure marker ignored the lifecycle lock"
        assert msg.extended > 0, "failure-marker publication stopped AckWait heartbeats"
        src.unlink()
        lock_path.unlink()
    finally:
        fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
        os.close(lock_descriptor)
        thread.join(timeout=5)

    assert finished.is_set()
    assert msg.answers == ["ack"] and not dst.with_suffix(".failed").exists()
    progress_after_ack = msg.extended
    time.sleep(0.02)
    assert msg.extended == progress_after_ack


def test_the_worker_works_again_after_nats_was_away(monkeypatch):
    monkeypatch.setattr(
        worker, "run_derive_pyramid_job", lambda job, **kwargs: {"resource_id": "res_1"}
    )
    server = NATS()
    monkeypatch.setattr(nats, "connect", server.connect)
    monkeypatch.setattr("ultra_deepagents.worker.loop._FIRST_PAUSE_SECONDS", 0.01)
    msg = Message(_JOB)

    async def scenario() -> None:
        running = asyncio.create_task(worker.run_worker_loop())
        await until(lambda: server.consumer)
        server.connections[0].is_closed = True
        server.jobs.append(msg)
        await until(lambda: msg.answers)
        running.cancel()

    asyncio.run(scenario())

    assert msg.answers == ["ack"]


def test_failure_marker_io_failure_is_naked_not_terminated(monkeypatch, tmp_path):
    src = tmp_path / "source.tif"
    src.write_bytes(b"source")
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {**_JOB, "src_path": str(src), "dst_path": str(dst)}
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            DeterministicDerivativeError("unsupported_source")
        ),
    )
    monkeypatch.setattr(
        worker.tempfile,
        "mkstemp",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("disk temporarily unavailable")),
    )

    msg = Message(job, attempt=5)
    _run(msg, max_deliver=5)

    assert msg.answers == ["nak 30.0"]


def test_transient_failure_does_not_write_failure_marker(monkeypatch, tmp_path):
    # A below-cap (retryable) failure must NOT mark the resource as permanently failed.
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {**_JOB, "dst_path": str(dst)}
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda job, **kwargs: (_ for _ in ()).throw(
            TransientDerivativeError("viewer_info_unavailable")
        ),
    )
    msg = Message(job, attempt=1)
    _run(msg, max_deliver=5)
    assert msg.answers == ["nak 30.0"]
    assert not (tmp_path / "derived" / "res_1__pyramid.failed").exists()


def test_failure_marker_path_swaps_tif_suffix():
    assert worker._failure_marker_path("/a/b/res__pyramid.tif") == "/a/b/res__pyramid.failed"
    assert worker._failure_marker_path("/a/b/res__pyramid") == "/a/b/res__pyramid.failed"


def test_stale_job_is_acked_without_marker(monkeypatch, tmp_path):
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {**_JOB, "dst_path": str(dst)}
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            StaleDerivativeJobError("source_generation_changed")
        ),
    )

    msg = Message(job)
    _run(msg)

    assert msg.answers == ["ack"]
    assert not dst.with_suffix(".failed").exists()


def test_nonregular_source_generation_is_acked_without_marker_through_worker(tmp_path):
    for source_kind in ("directory", "symlink"):
        case = tmp_path / source_kind
        case.mkdir()
        if source_kind == "directory":
            source = case / "source.tif"
            source.mkdir()
        else:
            referent = case / "referent.tif"
            referent.write_bytes(b"source")
            source = case / "source.tif"
            source.symlink_to(referent)
        dst = case / "derived" / "res_1__pyramid.tif"
        msg = Message(
            {
                **_JOB,
                "src_path": str(source),
                "dst_path": str(dst),
                "source_size_bytes": 6,
            }
        )

        _run(msg, viewer_info_fn=lambda _path: _strict_viewer_info())

        assert msg.answers == ["ack"]
        assert not dst.with_suffix(".failed").exists()


def test_invalid_format_terms_with_source_bound_marker_before_converter(tmp_path):
    source = tmp_path / "source.tif"
    source.write_bytes(b"source")
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    msg = Message(
        {
            **_JOB,
            "src_path": str(source),
            "dst_path": str(dst),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_size_bytes": source.stat().st_size,
            "fmt": "not-a-real-format",
        }
    )

    _run(msg, viewer_info_fn=lambda _path: _strict_viewer_info())

    marker = dst.with_suffix(".failed")
    assert msg.answers == ["term"]
    marker_payload = json.loads(marker.read_text())
    assert marker_payload["code"] == "invalid_conversion_spec"
    assert marker_payload["conversion_spec"]["fmt"] == "not-a-real-format"


def test_plain_value_error_is_not_misclassified_as_deterministic(monkeypatch, tmp_path):
    dst = tmp_path / "derived" / "res_1__pyramid.tif"
    job = {**_JOB, "dst_path": str(dst)}
    monkeypatch.setattr(
        worker,
        "run_derive_pyramid_job",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("missing viewer info")),
    )

    msg = Message(job)
    _run(msg)

    assert msg.answers == ["nak 30.0"]
    assert not dst.with_suffix(".failed").exists()


def test_ack_happens_only_after_manifest_commit(monkeypatch, tmp_path):
    manifest = tmp_path / "res_1__pyramid.manifest.json"
    artifact = tmp_path / "res_1__pyramid.sha256-abc.tif"

    class ManifestCheckingMsg(Message):
        def _answer(self, answer: str) -> None:
            assert manifest.is_file()
            super()._answer(answer)

    def _publish(job, **kwargs):
        assert kwargs["require_manifest"] is True
        manifest.write_text("{}")
        return {
            "resource_id": "res_1",
            "derived_path": str(artifact),
            "manifest_path": str(manifest),
            "status": "succeeded",
        }

    monkeypatch.setattr(worker, "run_derive_pyramid_job", _publish)
    msg = ManifestCheckingMsg(_JOB)
    _run(msg)
    assert msg.answers == ["ack"]


def test_the_first_view_is_prepared_after_the_ack(monkeypatch):
    monkeypatch.setattr(
        worker, "run_derive_pyramid_job", lambda job, **kwargs: {"resource_id": "res_1"}
    )
    msg = Message(_JOB)
    answers = []

    def viewer_info(path):
        answers.append((path, list(msg.answers)))
        raise RuntimeError("a failure here is no failure of the job")

    _run(msg, viewer_info_fn=viewer_info)

    assert answers == [("/in.tif", ["ack"])]
    assert msg.answers == ["ack"]


def test_viewer_info_resolver_accepts_non_libbio_engine(monkeypatch):
    class SemanticEngine:
        def viewer_info(self, path):
            return {"path": path}

    semantic_engine = SemanticEngine()
    monkeypatch.setattr(imaging_engine, "build_engine", lambda prefer_real: semantic_engine)

    resolved = worker._resolve_viewer_info_fn()

    assert resolved is not None
    assert resolved("/source.czi") == {"path": "/source.czi"}
