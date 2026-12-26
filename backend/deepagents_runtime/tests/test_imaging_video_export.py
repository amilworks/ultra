from __future__ import annotations

import errno
import hashlib
import itertools
import json
import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import pytest
from ultra_deepagents.derivatives.errors import (
    DerivativeJobError,
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock
from ultra_deepagents.imaging import video_export
from ultra_deepagents.imaging.video_export import run_video_export_job
from ultra_deepagents.imaging.worker import _extract_supported_payload


def _recipe(resource_id: str, source_sha256: str, source_size: int) -> dict[str, Any]:
    return {
        "schema": "ultra.image-video-export-recipe.v1",
        "renderer_revision": "ultra.slice-video-renderer.v1",
        "resource_id": resource_id,
        "source": {"sha256": source_sha256, "size_bytes": source_size},
        "axes": {"T": 2, "C": 3, "Z": 4},
        "mode": "z_sweep",
        "profile": "complete",
        "fps": 24,
        "source_frame_count": 4,
        "frame_indices": [0, 1, 2, 3],
        "fixed_z": 1,
        "fixed_t": 1,
        "strict_scalar_slice": False,
        "channels": [0, 2],
        "channel_colors": ["#ff0000", "#00ffff"],
        "enhancement": "",
        "negative": False,
        "scalar_render_mode": "intensity",
        "scalar_threshold_value": None,
        "scalar_threshold_foreground": "",
        "full_resolution": False,
        "max_frame_edge": 1024,
    }


def _job(tmp_path: Path) -> dict[str, Any]:
    source = tmp_path / "source.ome.tiff"
    source.write_bytes(b"immutable-source")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    recipe = _recipe("file_stack", source_sha256, source.stat().st_size)
    render_id = hashlib.sha256(
        json.dumps(recipe, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    derived = tmp_path / "derived"
    base = f"file_stack__video.{render_id}"
    return {
        "resource_id": "file_stack",
        "src_path": str(source),
        "source_sha256": source_sha256,
        "source_size_bytes": source.stat().st_size,
        "render_id": render_id,
        "recipe": recipe,
        "output_path": str(derived / f"{base}.mp4"),
        "manifest_path": str(derived / f"{base}.manifest.json"),
        "queued_path": str(derived / f"{base}.queued.json"),
        "progress_path": str(derived / f"{base}.progress.json"),
        "failed_path": str(derived / f"{base}.failed.json"),
        "owner_role": "researcher",
        "owner_user_id": "user-a",
        "owner_org_id": "org-a",
        "force_id": "vidjob_1",
    }


def test_worker_routes_typed_video_job_and_preserves_owner() -> None:
    envelope = {
        "job_id": "vidjob_1",
        "job_type": "image.render_video",
        "owner_user_id": "user-a",
        "owner_org_id": "org-a",
        "metadata": {"src_path": "/data/source", "owner_role": "researcher"},
    }
    extracted = _extract_supported_payload(envelope)
    assert extracted is not None
    job_type, payload = extracted
    assert job_type == "image.render_video"
    assert payload["owner_user_id"] == "user-a"
    assert payload["owner_org_id"] == "org-a"
    assert payload["force_id"] == "vidjob_1"


def test_video_recipe_identity_rejects_mutated_frame_schedule(tmp_path: Path) -> None:
    job = _job(tmp_path)
    # Keep the recipe semantically valid while changing one source selector, so
    # this exercises the immutable identity check rather than schema validation.
    job["recipe"]["fixed_t"] = 0
    with pytest.raises(video_export.DeterministicDerivativeError) as raised:
        video_export._validate_job(job)
    assert raised.value.code == "video_recipe_identity_mismatch"


def test_recipes_of_the_control_plane_keep_their_identity() -> None:
    # imageservice_video_export_test.go checks that Go sends exactly these recipes.
    shared = Path(__file__).resolve().parents[2] / "shared" / "video_export_recipes.json"
    cases = json.loads(shared.read_text(encoding="utf-8"))["cases"]
    assert cases
    for case in cases:
        recipe = case["recipe"]
        assert (
            video_export._validate_recipe(recipe, case["render_id"], recipe["resource_id"])
            == recipe
        )


def _frames(count: int) -> dict[str, Any]:
    return {
        "axes": {"T": 2, "C": 3, "Z": count},
        "source_frame_count": count,
        "frame_indices": list(range(count)),
    }


def _channels(count: int) -> dict[str, Any]:
    axes = {"T": 2, "C": count, "Z": 4}
    return {"axes": axes, "channels": list(range(count)), "channel_colors": []}


@pytest.mark.parametrize(
    ("within", "beyond", "code"),
    [
        (_frames(1200), _frames(1201), "invalid_video_recipe"),
        (_channels(8), _channels(9), "invalid_video_recipe"),
        ({"enhancement": "x" * 128}, {"enhancement": "x" * 129}, "invalid_video_recipe"),
        ({"fps": 24}, {"fps": 25}, "unsupported_video_recipe"),
        ({"max_frame_edge": 1024}, {"max_frame_edge": 2048}, "unsupported_video_recipe"),
    ],
)
def test_a_recipe_stays_within_the_limits(
    within: dict[str, Any], beyond: dict[str, Any], code: str
) -> None:
    def validate(change: dict[str, Any]) -> None:
        recipe = _recipe("file_stack", "a" * 64, 10) | change
        written = json.dumps(recipe, separators=(",", ":")).encode()
        video_export._validate_recipe(recipe, hashlib.sha256(written).hexdigest(), "file_stack")

    validate(within)
    with pytest.raises(DeterministicDerivativeError) as refused:
        validate(beyond)
    assert refused.value.code == code


# A PNG header with a stable 7x5 geometry. The stand-in for ffmpeg never decodes the frames.
FRAME = (
    b"\x89PNG\r\n\x1a\n"
    + b"\x00\x00\x00\rIHDR"
    + (7).to_bytes(4, "big")
    + (5).to_bytes(4, "big")
    + b"\x08\x06\x00\x00\x00"
)


class _FrameRoute(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        pass

    def do_GET(self) -> None:
        server: Any = self.server
        server.asked.append((self.path, self.headers))
        status, media_type, body = server.answer
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def control_plane(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Gives every request for a frame its ``answer``, and keeps what it was ``asked``."""
    with ThreadingHTTPServer(("127.0.0.1", 0), _FrameRoute) as server:
        server.answer, server.asked = (200, "image/png", FRAME), []  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        monkeypatch.setenv("ULTRA_CONTROL_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ULTRA_CONTROL_WORKER_TOKEN", "worker-secret")
        yield server
        server.shutdown()


def test_a_frame_is_asked_for_as_the_viewer_shows_it(tmp_path: Path, control_plane) -> None:
    job = _job(tmp_path)

    assert video_export._frame_reader(job)(3) == FRAME

    [(path, headers)] = control_plane.asked
    route, _, query = path.partition("?")
    assert route == "/v2/internal/uploads/file_stack/render-frame"
    assert dict(parse_qsl(query)) == {
        "axis": "z",
        "z": "3",
        "t": "1",
        "channels": "0,2",
        "channel_colors": "#ff0000,#00ffff",
        "scalar_render_mode": "intensity",
        "full_resolution": "false",
        "cache_key": f"video-v1:{job['render_id']}",
    }
    assert headers["X-Ultra-Worker-Token"] == "worker-secret"
    for name in ("user_id", "org_id", "role"):
        assert headers[f"X-Ultra-{name.replace('_', '-')}"] == job[f"owner_{name}"]


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ((404, "application/json", b"{}"), StaleDerivativeJobError("source_generation_changed")),
        *(
            (
                (status, "application/json", b"{}"),
                DeterministicDerivativeError("video_frame_request_rejected"),
            )
            for status in (400, 413, 415, 422)
        ),
        *(
            (
                (status, "application/json", b"{}"),
                TransientDerivativeError("video_frame_service_unavailable"),
            )
            for status in (302, 401, 409, 429, 500, 503)
        ),
        *(
            ((200, media_type, body), DeterministicDerivativeError("invalid_video_frame"))
            for media_type, body in [
                ("text/html", FRAME),
                ("image/png", b""),
                ("image/png", FRAME + b"x"),
            ]
        ),
    ],
)
def test_the_answer_decides_whether_a_video_is_tried_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control_plane,
    answer: tuple[int, str, bytes],
    error: DerivativeJobError,
) -> None:
    monkeypatch.setattr(video_export, "MAX_FRAME_BYTES", len(FRAME))
    control_plane.answer = answer
    with pytest.raises(type(error), match=f"^{error}$"):
        video_export._frame_reader(_job(tmp_path))(0)


@pytest.mark.parametrize(
    ("setting", "value", "code"),
    [
        ("ULTRA_CONTROL_WORKER_TOKEN", " ", "video_frame_service_not_configured"),
        ("ULTRA_CONTROL_BASE_URL", "", "video_frame_service_not_configured"),
        ("ULTRA_CONTROL_BASE_URL", "http://control.test", "video_frame_service_unavailable"),
    ],
)
def test_a_video_is_tried_again_when_the_control_plane_is_not_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control_plane,
    setting: str,
    value: str,
    code: str,
) -> None:
    monkeypatch.setenv(setting, value)
    with pytest.raises(TransientDerivativeError, match=f"^{code}$"):
        video_export._frame_reader(_job(tmp_path))(0)
    assert control_plane.asked == []


@pytest.fixture
def ffmpeg(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Put a shell script in the place of ffmpeg; ``$output`` is the file it has to write.

    Returns a function that replaces the script; ``None`` means that there is no ffmpeg.
    """
    directory = tmp_path_factory.mktemp("bin")
    program = directory / "ffmpeg"

    def install(script: str | None) -> None:
        program.unlink(missing_ok=True)
        if script is None:
            monkeypatch.setenv("PATH", str(directory))
            return
        program.write_text(f"#!/bin/sh\nfor output; do :; done\n{script}\n", encoding="utf-8")
        program.chmod(0o755)
        monkeypatch.setenv("PATH", f"{directory}:/bin:/usr/bin")

    monkeypatch.setenv("ULTRA_CONTROL_BASE_URL", "http://control-plane:8000")
    monkeypatch.setenv("ULTRA_CONTROL_WORKER_TOKEN", "worker-secret")
    monkeypatch.setattr(video_export, "_fetch_frame", lambda *_args, **_kwargs: FRAME)
    install('cat > /dev/null; echo run >> "${0%/*}/runs"; printf fake-mp4 > "$output"')
    install.runs = directory / "runs"  # type: ignore[attr-defined]
    return install


def _derived(job: dict[str, Any]) -> set[str]:
    """What the export left in the shared folder, by the last part of the name."""
    folder = Path(job["output_path"]).parent
    return {entry.name.removeprefix(Path(job["output_path"]).stem) for entry in folder.iterdir()}


def test_video_job_publishes_manifest_last_with_exact_recipe(tmp_path: Path, ffmpeg) -> None:
    job = _job(tmp_path)
    result = run_video_export_job(job)
    assert result["status"] == "ready"
    manifest = json.loads(Path(job["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["schema"] == "ultra.image-video-export-manifest.v1"
    assert manifest["render_id"] == job["render_id"]
    assert manifest["recipe"] == job["recipe"]
    assert manifest["artifact"]["width"] == 8
    assert manifest["artifact"]["height"] == 6
    assert manifest["artifact"]["frame_count"] == 4
    assert Path(job["output_path"]).read_bytes() == b"fake-mp4"
    assert _derived(job) == {".mp4", ".manifest.json"}


def _delete(job: dict[str, Any], kind: str) -> None:
    """What the control plane does: a tombstone under the lock, then the owned files go."""
    root = Path(job["output_path"]).parent.parent
    with publication_lock(DerivativeTarget(root, job["resource_id"], Path(job["src_path"]))):
        marker = root / ".tombstones" / kind / job["resource_id"]
        marker.parent.mkdir(parents=True)
        marker.write_text("deleted\n", encoding="utf-8")
        if kind == "permanent":
            for entry in Path(job["output_path"]).parent.iterdir():
                entry.unlink()


@pytest.mark.parametrize("kind", ["permanent", "deleted"])
@pytest.mark.parametrize("frame", [1, 4])
def test_a_file_can_be_deleted_while_its_video_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ffmpeg, kind: str, frame: int
) -> None:
    job = _job(tmp_path)
    frames = itertools.count(1)

    def fetch(*_args: object, **_kwargs: object) -> bytes:
        if next(frames) == frame:
            deletion = threading.Thread(target=_delete, args=(job, kind), daemon=True)
            deletion.start()
            deletion.join(5)
            assert not deletion.is_alive(), "the deletion had to wait for the video"
        return FRAME

    monkeypatch.setattr(video_export, "_fetch_frame", fetch)
    with pytest.raises(StaleDerivativeJobError, match="resource_deleted"):
        run_video_export_job(job)
    assert _derived(job) == set()
    assert video_export.write_video_failure_marker(job, "video_encoding_failed") == "stale"
    assert _derived(job) == set()


def test_a_second_export_of_the_same_video_waits_for_the_first_and_uses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ffmpeg
) -> None:
    job = _job(tmp_path)
    drawing, go_on = threading.Event(), threading.Event()

    def fetch(*_args: object, **_kwargs: object) -> bytes:
        drawing.set()
        assert go_on.wait(5)
        return FRAME

    monkeypatch.setattr(video_export, "_fetch_frame", fetch)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run_video_export_job, job)
        assert drawing.wait(5)
        second = pool.submit(run_video_export_job, job)
        with pytest.raises(FutureTimeout):
            second.result(0.2)
        go_on.set()
        assert first.result(5) == second.result(5)
    assert ffmpeg.runs.read_text(encoding="utf-8").splitlines() == ["run"]
    assert _derived(job) == {".mp4", ".manifest.json"}


def test_a_full_disk_is_reported_as_such_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ffmpeg
) -> None:
    job = _job(tmp_path)
    replace = os.replace

    def fail(source: Path, destination: Path) -> None:
        if str(destination) == job["output_path"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError) as raised:
            run_video_export_job(job)
    assert raised.value.errno == errno.ENOSPC
    assert _derived(job) == {".progress.json"}
    assert run_video_export_job(job)["status"] == "ready"


@pytest.mark.parametrize(
    ("script", "error", "reason"),
    [
        pytest.param(
            "head -c 200000 /dev/zero | tr '\\0' x >&2; echo 'disk is full' >&2; cat > /dev/null; exit 1",
            TransientDerivativeError("video_encoding_failed"),
            "disk is full",
            id="says a lot",
        ),
        pytest.param(
            "echo 'bad frame' >&2; exit 1",
            TransientDerivativeError("video_encoding_failed"),
            "bad frame",
            id="does not read the frames",
        ),
        pytest.param(
            "cat > /dev/null; echo 'nothing to write' >&2",
            TransientDerivativeError("video_encoding_failed"),
            "nothing to write",
            id="writes no file",
        ),
        pytest.param(
            "cat > /dev/null; echo 'nothing to write' >&2; : > \"$output\"",
            TransientDerivativeError("video_encoding_failed"),
            "nothing to write",
            id="writes an empty file",
        ),
        pytest.param(
            "echo \"Unknown encoder 'libx264'\" >&2; exit 8",
            DeterministicDerivativeError("video_encoder_unavailable"),
            "Unknown encoder 'libx264'",
            id="lacks the encoder",
        ),
        pytest.param(
            "echo \"Unrecognized option 'preset'.\" >&2; exit 8",
            DeterministicDerivativeError("video_encoder_unavailable"),
            "Unrecognized option 'preset'.",
            id="lacks the options of the encoder",
        ),
        pytest.param(
            None,
            DeterministicDerivativeError("video_encoder_unavailable"),
            "No such file or directory: 'ffmpeg'",
            id="is not installed",
        ),
    ],
)
def test_the_log_says_why_ffmpeg_failed_and_the_job_only_that_it_did(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ffmpeg,
    script: str | None,
    error: DerivativeJobError,
    reason: str,
) -> None:
    job = _job(tmp_path)
    ffmpeg(script)
    more_than_a_pipe_holds = FRAME + bytes(100_000)
    monkeypatch.setattr(video_export, "_fetch_frame", lambda *_a, **_k: more_than_a_pipe_holds)
    with pytest.raises(type(error), match=f"^{error}$"):
        run_video_export_job(job)
    (message,) = caplog.messages
    assert message.endswith(reason)
    assert len(message) < 2200
    assert _derived(job) == {".progress.json"}
