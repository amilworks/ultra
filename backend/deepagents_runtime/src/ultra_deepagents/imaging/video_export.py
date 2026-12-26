"""Strict, source-bound scientific slice video export.

The encoder never interprets source pixels itself.  Every PNG frame is fetched from
the control plane's worker-only alias of the same selector-aware ``/slice`` endpoint
used by Lens.  This keeps channel fusion, time selection, medical windowing, and
nearest-neighbour mask thresholding identical between the interactive view and MP4.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from ultra_deepagents.derivatives.errors import (
    PROGRAM_OUTPUT_LIMIT,
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
    is_transient_io_error,
    log_program_failure,
)
from ultra_deepagents.derivatives.files import (
    FileIdentity,
    digest_file,
    encode_record,
    fsync_directory,
    parse_strict_json,
    read_regular,
    write_atomic,
)
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock, work_lock
from ultra_deepagents.imaging.constants import MAX_COMPOSITE_CHANNELS
from ultra_deepagents.imaging.engine_api import SCRUB_MAX_DIMENSION

VIDEO_MANIFEST_SCHEMA = "ultra.image-video-export-manifest.v1"
VIDEO_RECIPE_SCHEMA = "ultra.image-video-export-recipe.v1"
VIDEO_RENDERER_REVISION = "ultra.slice-video-renderer.v1"
VIDEO_STATUS_SCHEMA = "ultra.image-video-export-status.v1"
MAX_FRAME_BYTES = 64 << 20
MAX_MARKER_BYTES = 1 << 20

# The control plane writes its recipes within the same limits: backend/shared/imaging_limits.json.
FRAMES_PER_SECOND = 24
MAX_FRAMES = 1200
MAX_ENHANCEMENT_LENGTH = 128
# x264 takes no larger picture.
MAX_ENCODED_EDGE = 16_384
# The control plane starts a video again that shows no progress for ten minutes.
FRAME_TIMEOUT_SECONDS = 180
ENCODER_TIMEOUT_SECONDS = 300

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RESOURCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
# What ffmpeg says when it was built without libx264, whose options it then does not know either.
_ENCODER_MISSING_RE = re.compile(r"Unknown encoder|Unrecognized option")


def _strict_int(value: Any, *, minimum: int = 0, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DeterministicDerivativeError("invalid_video_recipe")
    return int(value)


def _strict_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise DeterministicDerivativeError("invalid_video_recipe")
    return value


def _exact_dict(
    value: Any, expected: set[str], *, code: str = "invalid_video_recipe"
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise DeterministicDerivativeError(code)
    return dict(value)


def _recipe_in_canonical_order(recipe: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "schema",
        "renderer_revision",
        "resource_id",
        "source",
        "axes",
        "mode",
        "profile",
        "fps",
        "source_frame_count",
        "frame_indices",
        "fixed_z",
        "fixed_t",
        "strict_scalar_slice",
        "channels",
        "channel_colors",
        "enhancement",
        "negative",
        "scalar_render_mode",
        "scalar_threshold_value",
        "scalar_threshold_foreground",
        "full_resolution",
        "max_frame_edge",
    }
    recipe = _exact_dict(recipe, expected)
    source = _exact_dict(recipe["source"], {"sha256", "size_bytes"})
    axes = _exact_dict(recipe["axes"], {"T", "C", "Z"})
    return {
        "schema": recipe["schema"],
        "renderer_revision": recipe["renderer_revision"],
        "resource_id": recipe["resource_id"],
        "source": {"sha256": source["sha256"], "size_bytes": source["size_bytes"]},
        "axes": {"T": axes["T"], "C": axes["C"], "Z": axes["Z"]},
        "mode": recipe["mode"],
        "profile": recipe["profile"],
        "fps": recipe["fps"],
        "source_frame_count": recipe["source_frame_count"],
        "frame_indices": recipe["frame_indices"],
        "fixed_z": recipe["fixed_z"],
        "fixed_t": recipe["fixed_t"],
        "strict_scalar_slice": recipe["strict_scalar_slice"],
        "channels": recipe["channels"],
        "channel_colors": recipe["channel_colors"],
        "enhancement": recipe["enhancement"],
        "negative": recipe["negative"],
        "scalar_render_mode": recipe["scalar_render_mode"],
        "scalar_threshold_value": recipe["scalar_threshold_value"],
        "scalar_threshold_foreground": recipe["scalar_threshold_foreground"],
        "full_resolution": recipe["full_resolution"],
        "max_frame_edge": recipe["max_frame_edge"],
    }


def _validate_recipe(recipe: dict[str, Any], render_id: str, resource_id: str) -> dict[str, Any]:
    ordered = _recipe_in_canonical_order(recipe)
    if (
        ordered["schema"] != VIDEO_RECIPE_SCHEMA
        or ordered["renderer_revision"] != VIDEO_RENDERER_REVISION
    ):
        raise DeterministicDerivativeError("unsupported_video_recipe")
    if ordered["resource_id"] != resource_id:
        raise DeterministicDerivativeError("invalid_video_recipe")
    source = ordered["source"]
    if not isinstance(source["sha256"], str) or _SHA256_RE.fullmatch(source["sha256"]) is None:
        raise DeterministicDerivativeError("invalid_video_recipe")
    _strict_int(source["size_bytes"], field="source.size_bytes")
    axes = ordered["axes"]
    for axis in ("T", "C", "Z"):
        _strict_int(axes[axis], minimum=1, field=f"axes.{axis}")
    if ordered["mode"] not in {"z_sweep", "time_series"} or ordered["profile"] not in {
        "preview",
        "complete",
    }:
        raise DeterministicDerivativeError("invalid_video_recipe")
    if _strict_int(ordered["fps"], minimum=1, field="fps") != FRAMES_PER_SECOND:
        raise DeterministicDerivativeError("unsupported_video_recipe")
    source_count = _strict_int(ordered["source_frame_count"], minimum=2, field="source_frame_count")
    expected_source_count = axes["Z"] if ordered["mode"] == "z_sweep" else axes["T"]
    if source_count != expected_source_count:
        raise DeterministicDerivativeError("invalid_video_recipe")
    raw_indices = ordered["frame_indices"]
    if not isinstance(raw_indices, list) or not 1 <= len(raw_indices) <= MAX_FRAMES:
        raise DeterministicDerivativeError("invalid_video_recipe")
    indices = [_strict_int(value, field="frame_indices") for value in raw_indices]
    if indices != sorted(set(indices)) or indices[0] != 0 or indices[-1] != source_count - 1:
        raise DeterministicDerivativeError("invalid_video_recipe")
    if ordered["profile"] == "complete" and indices != list(range(source_count)):
        raise DeterministicDerivativeError("invalid_video_recipe")
    fixed_z = _strict_int(ordered["fixed_z"], field="fixed_z")
    fixed_t = _strict_int(ordered["fixed_t"], field="fixed_t")
    if fixed_z >= axes["Z"] or fixed_t >= axes["T"]:
        raise DeterministicDerivativeError("invalid_video_recipe")
    channels = ordered["channels"]
    if not isinstance(channels, list) or not 1 <= len(channels) <= MAX_COMPOSITE_CHANNELS:
        raise DeterministicDerivativeError("invalid_video_recipe")
    normalized_channels = [_strict_int(value, field="channels") for value in channels]
    if len(set(normalized_channels)) != len(normalized_channels) or any(
        value >= axes["C"] for value in normalized_channels
    ):
        raise DeterministicDerivativeError("invalid_video_recipe")
    colors = ordered["channel_colors"]
    if not isinstance(colors, list) or (colors and len(colors) != len(normalized_channels)):
        raise DeterministicDerivativeError("invalid_video_recipe")
    if any(
        not isinstance(value, str) or _HEX_COLOR_RE.fullmatch(value) is None for value in colors
    ):
        raise DeterministicDerivativeError("invalid_video_recipe")
    if not isinstance(ordered["strict_scalar_slice"], bool):
        raise DeterministicDerivativeError("invalid_video_recipe")
    if ordered["strict_scalar_slice"] and len(normalized_channels) != 1:
        raise DeterministicDerivativeError("invalid_video_recipe")
    enhancement = ordered["enhancement"]
    if not isinstance(enhancement, str) or len(enhancement) > MAX_ENHANCEMENT_LENGTH:
        raise DeterministicDerivativeError("invalid_video_recipe")
    if not isinstance(ordered["negative"], bool) or ordered["full_resolution"] is not False:
        raise DeterministicDerivativeError("invalid_video_recipe")
    # Frames are asked for without their full resolution, and then have this size at most.
    frame_edge = _strict_int(ordered["max_frame_edge"], minimum=1, field="max_frame_edge")
    if frame_edge != SCRUB_MAX_DIMENSION:
        raise DeterministicDerivativeError("unsupported_video_recipe")
    mode = ordered["scalar_render_mode"]
    if mode not in {"intensity", "mask"}:
        raise DeterministicDerivativeError("invalid_video_recipe")
    threshold = ordered["scalar_threshold_value"]
    foreground = ordered["scalar_threshold_foreground"]
    if mode == "mask":
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not float("-inf") < float(threshold) < float("inf")
        ):
            raise DeterministicDerivativeError("invalid_video_recipe")
        if foreground != "above" or ordered["strict_scalar_slice"]:
            raise DeterministicDerivativeError("invalid_video_recipe")
    elif threshold is not None or foreground != "":
        raise DeterministicDerivativeError("invalid_video_recipe")
    canonical = json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != render_id:
        raise DeterministicDerivativeError("video_recipe_identity_mismatch")
    return ordered


def _validate_job(job: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "resource_id",
        "src_path",
        "source_sha256",
        "source_size_bytes",
        "render_id",
        "recipe",
        "output_path",
        "manifest_path",
        "queued_path",
        "progress_path",
        "failed_path",
        "owner_role",
        "owner_user_id",
        "owner_org_id",
        "force_id",
    }
    if (
        not isinstance(job, dict)
        or not set(job).issubset(expected)
        or not expected.difference({"force_id"}).issubset(job)
    ):
        raise DeterministicDerivativeError("invalid_video_job")
    resource_id = _strict_string(job["resource_id"], field="resource_id")
    render_id = _strict_string(job["render_id"], field="render_id")
    if _RESOURCE_RE.fullmatch(resource_id) is None or _SHA256_RE.fullmatch(render_id) is None:
        raise DeterministicDerivativeError("invalid_video_job")
    source_sha = _strict_string(job["source_sha256"], field="source_sha256")
    source_size = _strict_int(job["source_size_bytes"], field="source_size_bytes")
    if _SHA256_RE.fullmatch(source_sha) is None:
        raise DeterministicDerivativeError("invalid_video_job")
    recipe = _validate_recipe(job["recipe"], render_id, resource_id)
    if recipe["source"] != {"sha256": source_sha, "size_bytes": source_size}:
        raise DeterministicDerivativeError("invalid_video_job")
    source = Path(_strict_string(job["src_path"], field="src_path"))
    output = Path(_strict_string(job["output_path"], field="output_path"))
    manifest = Path(_strict_string(job["manifest_path"], field="manifest_path"))
    queued = Path(_strict_string(job["queued_path"], field="queued_path"))
    progress = Path(_strict_string(job["progress_path"], field="progress_path"))
    failed = Path(_strict_string(job["failed_path"], field="failed_path"))
    base = f"{resource_id}__video.{render_id}"
    expected_names = {
        output: base + ".mp4",
        manifest: base + ".manifest.json",
        queued: base + ".queued.json",
        progress: base + ".progress.json",
        failed: base + ".failed.json",
    }
    if any(path.name != name for path, name in expected_names.items()):
        raise DeterministicDerivativeError("invalid_video_job")
    if len({path.parent for path in expected_names}) != 1 or output.parent.name != "derived":
        raise DeterministicDerivativeError("invalid_video_job")
    owner_user_id = _strict_string(job["owner_user_id"], field="owner_user_id")
    owner_org_id = _strict_string(job["owner_org_id"], field="owner_org_id")
    owner_role = _strict_string(job["owner_role"], field="owner_role")
    return {
        **job,
        "resource_id": resource_id,
        "render_id": render_id,
        "source_sha256": source_sha,
        "source_size_bytes": source_size,
        "recipe": recipe,
        "src_path": source,
        "output_path": output,
        "manifest_path": manifest,
        "queued_path": queued,
        "progress_path": progress,
        "failed_path": failed,
        "owner_user_id": owner_user_id,
        "owner_org_id": owner_org_id,
        "owner_role": owner_role,
    }


def _write_record(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_atomic(path, encode_record(record), mode=0o600, infix="tmp-")
        fsync_directory(path.parent)
    except OSError as exc:
        raise TransientDerivativeError("video_status_publication_failed") from exc


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise DeterministicDerivativeError("invalid_video_frame")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if not (1 <= width <= MAX_ENCODED_EDGE and 1 <= height <= MAX_ENCODED_EDGE):
        raise DeterministicDerivativeError("invalid_video_frame")
    return width, height


def _frame_url(
    control_base_url: str,
    resource_id: str,
    recipe: dict[str, Any],
    source_index: int,
    render_id: str,
) -> str:
    query: dict[str, str] = {
        "axis": "z",
        "full_resolution": "false",
        "cache_key": f"video-v1:{render_id}",
    }
    if recipe["mode"] == "z_sweep":
        query.update({"z": str(source_index), "t": str(recipe["fixed_t"])})
    else:
        query.update({"z": str(recipe["fixed_z"]), "t": str(source_index)})
    if recipe["strict_scalar_slice"]:
        query["c"] = str(recipe["channels"][0])
        if recipe["enhancement"]:
            query["enhancement"] = recipe["enhancement"]
        query["negative"] = "true" if recipe["negative"] else "false"
    else:
        query["channels"] = ",".join(str(value) for value in recipe["channels"])
        if recipe["channel_colors"]:
            query["channel_colors"] = ",".join(recipe["channel_colors"])
        query["scalar_render_mode"] = recipe["scalar_render_mode"]
        if recipe["scalar_render_mode"] == "mask":
            query["scalar_threshold_value"] = format(
                float(recipe["scalar_threshold_value"]), ".17g"
            )
            query["scalar_threshold_foreground"] = "above"
    return (
        control_base_url.rstrip("/")
        + "/v2/internal/uploads/"
        + urllib.parse.quote(resource_id, safe="")
        + "/render-frame?"
        + urllib.parse.urlencode(query)
    )


def _fetch_frame(
    url: str, *, worker_token: str, owner_user_id: str, owner_org_id: str, owner_role: str
) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "image/png",
            "X-Ultra-Worker-Token": worker_token,
            "X-Ultra-User-Id": owner_user_id,
            "X-Ultra-Org-Id": owner_org_id,
            "X-Ultra-Role": owner_role,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=FRAME_TIMEOUT_SECONDS) as response:
            content_type = response.headers.get_content_type()
            data = response.read(MAX_FRAME_BYTES + 1)
    except urllib.error.HTTPError as exc:
        with suppress(Exception):
            exc.read(4096)
        if exc.code == 404:
            raise StaleDerivativeJobError("source_generation_changed") from exc
        if exc.code in {400, 413, 415, 422}:
            raise DeterministicDerivativeError("video_frame_request_rejected") from exc
        raise TransientDerivativeError("video_frame_service_unavailable") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TransientDerivativeError("video_frame_service_unavailable") from exc
    if content_type != "image/png" or len(data) == 0 or len(data) > MAX_FRAME_BYTES:
        raise DeterministicDerivativeError("invalid_video_frame")
    return data


def _manifest_ready(job: dict[str, Any]) -> bool:
    try:
        payload = parse_strict_json(
            read_regular(job["manifest_path"], label="video manifest", max_bytes=MAX_MARKER_BYTES)
        )
    except (OSError, ValueError):
        return False
    if (
        payload.get("schema") != VIDEO_MANIFEST_SCHEMA
        or payload.get("render_id") != job["render_id"]
    ):
        return False
    source = payload.get("source")
    artifact = payload.get("artifact")
    if (
        set(payload) != {"schema", "render_id", "created_at", "source", "recipe", "artifact"}
        or source != {"sha256": job["source_sha256"], "size_bytes": job["source_size_bytes"]}
        or payload.get("recipe") != job["recipe"]
        or not isinstance(artifact, dict)
        or set(artifact)
        != {
            "basename",
            "sha256",
            "size_bytes",
            "media_type",
            "width",
            "height",
            "frame_count",
            "fps",
        }
        or artifact.get("basename") != job["output_path"].name
        or artifact.get("media_type") != "video/mp4"
        or artifact.get("frame_count") != len(job["recipe"]["frame_indices"])
        or artifact.get("fps") != job["recipe"]["fps"]
        or not isinstance(artifact.get("size_bytes"), int)
        or artifact["size_bytes"] <= 0
        or not isinstance(artifact.get("width"), int)
        or artifact["width"] <= 0
        or not isinstance(artifact.get("height"), int)
        or artifact["height"] <= 0
        or not isinstance(artifact.get("sha256"), str)
        or _SHA256_RE.fullmatch(artifact["sha256"]) is None
    ):
        return False
    try:
        digest, identity = digest_file(job["output_path"], label="video")
    except (OSError, ValueError):
        return False
    return bool(digest == artifact["sha256"] and identity.size_bytes == artifact["size_bytes"])


def _frame_reader(job: dict[str, Any]) -> Callable[[int], bytes]:
    """How this job gets one PNG frame from the control plane, by its index in the source."""
    base_url = os.environ.get("ULTRA_CONTROL_BASE_URL", "").strip()
    worker_token = os.environ.get("ULTRA_CONTROL_WORKER_TOKEN", "").strip()
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not worker_token:
        raise TransientDerivativeError("video_frame_service_not_configured")

    def read(source_index: int) -> bytes:
        return _fetch_frame(
            _frame_url(base_url, job["resource_id"], job["recipe"], source_index, job["render_id"]),
            worker_token=worker_token,
            owner_user_id=job["owner_user_id"],
            owner_org_id=job["owner_org_id"],
            owner_role=job["owner_role"],
        )

    return read


class _Encoder:
    """An ffmpeg that turns PNG frames into one MP4.

    Its error output goes to a file without a name, so ffmpeg never waits for a reader.
    """

    def __init__(self, output: Path, *, fps: int) -> None:
        self._output = output
        self._errors = tempfile.TemporaryFile()
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            (
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
                "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,"
                "format=yuv420p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-threads",
            "2",
            "-y",
            str(output),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._errors,
            )
        except OSError as exc:
            self._errors.close()
            log_program_failure("ffmpeg", None, str(exc))
            if is_transient_io_error(exc):
                raise TransientDerivativeError("video_encoder_unavailable") from exc
            raise DeterministicDerivativeError("video_encoder_unavailable") from exc
        assert self._process.stdin is not None
        self._frames = self._process.stdin

    def __enter__(self) -> _Encoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._process.kill()
        with suppress(OSError):
            self._frames.close()
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=10)
        self._errors.close()

    def write(self, frame: bytes) -> None:
        try:
            self._frames.write(frame)
        except OSError as exc:
            raise self._failure() from exc

    def finish(self) -> None:
        """Wait until the video is complete."""
        try:
            self._frames.close()
            finished = self._process.wait(timeout=ENCODER_TIMEOUT_SECONDS) == 0
            complete = finished and self._output.stat().st_size > 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise self._failure() from exc
        if not complete:
            raise self._failure()

    def _failure(self) -> DeterministicDerivativeError | TransientDerivativeError:
        """Log why ffmpeg failed, and tell whether it would fail the same way again."""
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=5)  # it may still be writing what went wrong
        size = self._errors.seek(0, os.SEEK_END)
        self._errors.seek(max(0, size - PROGRAM_OUTPUT_LIMIT))
        errors = self._errors.read(PROGRAM_OUTPUT_LIMIT).decode("utf-8", "replace")
        log_program_failure("ffmpeg", self._process.poll(), errors)
        if _ENCODER_MISSING_RE.search(errors):
            return DeterministicDerivativeError("video_encoder_unavailable")
        return TransientDerivativeError("video_encoding_failed")


def _target(job: dict[str, Any]) -> DerivativeTarget:
    return DerivativeTarget(job["output_path"].parent.parent, job["resource_id"], job["src_path"])


def _status(job: dict[str, Any], *, frames_completed: int) -> dict[str, Any]:
    recipe = job["recipe"]
    return {
        "schema": VIDEO_STATUS_SCHEMA,
        "render_id": job["render_id"],
        "resource_id": job["resource_id"],
        "source": recipe["source"],
        "mode": recipe["mode"],
        "profile": recipe["profile"],
        "source_frame_count": recipe["source_frame_count"],
        "frames_total": len(recipe["frame_indices"]),
        "frames_completed": frames_completed,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _remove(*paths: Path) -> None:
    for path in paths:
        with suppress(OSError):
            path.unlink()


def _publish_progress(
    job: dict[str, Any], target: DerivativeTarget, *, frames_completed: int
) -> None:
    with publication_lock(target):
        _write_record(job["progress_path"], _status(job, frames_completed=frames_completed))
        _remove(job["queued_path"], job["failed_path"])


def _encode(
    job: dict[str, Any], target: DerivativeTarget, output: Path, read_frame: Callable[[int], bytes]
) -> tuple[int, int]:
    """Draw and encode every frame into ``output``; returns the width and height of a frame."""
    indices = job["recipe"]["frame_indices"]
    geometry: tuple[int, int] | None = None
    _publish_progress(job, target, frames_completed=0)
    reported = time.monotonic()
    with _Encoder(output, fps=job["recipe"]["fps"]) as encoder:
        for completed, source_index in enumerate(indices, start=1):
            frame = read_frame(source_index)
            dimensions = _png_dimensions(frame)
            if geometry not in (None, dimensions):
                raise DeterministicDerivativeError("video_frame_geometry_changed")
            geometry = dimensions
            encoder.write(frame)
            if completed == len(indices) or time.monotonic() - reported >= 1:
                _publish_progress(job, target, frames_completed=completed)
                reported = time.monotonic()
        encoder.finish()
    assert geometry is not None  # a recipe names at least one frame
    return geometry


def _publish(
    job: dict[str, Any],
    target: DerivativeTarget,
    generation: FileIdentity,
    encoded: Path,
    geometry: tuple[int, int],
) -> None:
    """Make an encoded video visible: first the file, then the manifest that vouches for it."""
    output: Path = job["output_path"]
    recipe = job["recipe"]
    width, height = geometry
    with encoded.open("rb") as stream:
        os.fsync(stream.fileno())
    digest, identity = digest_file(encoded, label="video")
    manifest = {
        "schema": VIDEO_MANIFEST_SCHEMA,
        "render_id": job["render_id"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": recipe["source"],
        "recipe": recipe,
        "artifact": {
            "basename": output.name,
            "sha256": digest,
            "size_bytes": identity.size_bytes,
            "media_type": "video/mp4",
            "width": width + (width % 2),
            "height": height + (height % 2),
            "frame_count": len(recipe["frame_indices"]),
            "fps": recipe["fps"],
        },
    }
    with publication_lock(target):
        target.require_unchanged(generation)
        os.replace(encoded, output)
        fsync_directory(output.parent)
        _write_record(job["manifest_path"], manifest)
        _remove(job["queued_path"], job["progress_path"], job["failed_path"])


def run_video_export_job(raw_job: dict[str, Any]) -> dict[str, Any]:
    """Draw, encode and publish one video.

    Drawing takes minutes and holds only the work lock, so the resource can be deleted
    meanwhile. The publication lock then refuses the next progress record or the result, and
    the job ends.
    """
    job = _validate_job(raw_job)
    read_frame = _frame_reader(job)
    target = _target(job)
    generation = target.verify_source(job["source_sha256"], job["source_size_bytes"])
    output: Path = job["output_path"]
    with work_lock(target, "video"):
        target.require_unchanged(generation)
        if not _manifest_ready(job):
            encoded = output.with_name(f".{output.stem}.tmp-{secrets.token_hex(8)}.mp4")
            try:
                geometry = _encode(job, target, encoded, read_frame)
                _publish(job, target, generation, encoded, geometry)
            except StaleDerivativeJobError:
                # Given up for good. A progress record would hold back a new request.
                _remove(job["progress_path"])
                raise
            finally:
                _remove(encoded)
    return {"resource_id": job["resource_id"], "render_id": job["render_id"], "status": "ready"}


def write_video_failure_marker(raw_job: dict[str, Any] | None, code: str) -> str:
    """Publish a sanitized terminal status for a validated video job."""

    try:
        if raw_job is None:
            return "not_applicable"
        job = _validate_job(raw_job)
        if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None:
            code = "video_export_failed"
        with publication_lock(_target(job)):
            _write_record(job["failed_path"], {**_status(job, frames_completed=0), "code": code})
            _remove(job["queued_path"], job["progress_path"])
        return "written"
    except StaleDerivativeJobError:
        return "stale"
    except (TransientDerivativeError, OSError):
        return "retryable"
    except Exception:
        return "not_applicable"
