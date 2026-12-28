"""NATS worker for immutable scientific image and scene derivatives.

Runs the typed pyramid, scene, or source-bound video renderer off-thread, and acks only
after durable publication. Pyramid metadata is read back via the real engine when available.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from nats.js.api import ConsumerConfig

from ultra_deepagents.derivatives.errors import (
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.derivatives.locks import publication_lock
from ultra_deepagents.imaging.derivative_manifest import pyramid_target
from ultra_deepagents.imaging.job import run_derive_pyramid_job
from ultra_deepagents.imaging.video_export import run_video_export_job, write_video_failure_marker
from ultra_deepagents.scene3d.job import run_scene3d_derive_job
from ultra_deepagents.worker.loop import Ack, Delivery, Drop, Outcome, Retry, WorkerLoop

logger = logging.getLogger(__name__)

# The defaults of the control plane, which sends the jobs.
DEFAULT_SUBJECT = "ultra.data_agent.jobs"
DEFAULT_STREAM = "ULTRA_RUNS"
DEFAULT_DURABLE = "ultra-image-convert-worker"
# Failed tries after which a job is given up. Override with ULTRA_IMGSVC_MAX_DELIVER.
DEFAULT_MAX_DELIVER = 5
# Deliveries beyond that: for a failure marker that the storage does not take at once, and as an
# end for a job that kills the process and so is never given up here.
EXTRA_DELIVERIES = 15
RETRY_DELAY_SECONDS = 30.0
ACK_WAIT_SECONDS = 30.0
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _resolve_meta_fn() -> Callable[[str], dict[str, Any]] | None:
    """Return the real engine's ``meta`` if the native lib is present, else None."""
    try:
        from ultra_deepagents.imaging.engine import build_engine
        from ultra_deepagents.imaging.native_engine import LibBioImageEngine

        engine = build_engine(prefer_real=True)
        if isinstance(engine, LibBioImageEngine):

            def resolved(path: str) -> dict[str, Any]:
                return dict(engine.meta(path))

            return resolved
    except Exception:
        logger.warning("imaging worker: real engine unavailable; pyramid metadata will be skipped")
    return None


def _resolve_viewer_info_fn() -> Callable[[str], dict[str, Any]] | None:
    """Return the real engine's ``viewer_info`` for semantic publication checks.

    Strict derivative jobs fail closed when this is unavailable: the worker must prove
    that conversion preserved T/Z/C, dtype, scene, channel order, and spacing before it
    can publish a serving manifest.
    """
    try:
        from ultra_deepagents.imaging.engine import build_engine

        engine = build_engine(prefer_real=True)
        viewer_info = getattr(engine, "viewer_info", None)
        if callable(viewer_info):

            def resolved(path: str) -> dict[str, Any]:
                return dict(viewer_info(path))

            return resolved
    except Exception:
        return None
    return None


def _resolve_source_viewer_info_fn() -> Callable[[str], dict[str, Any]] | None:
    """Resolve BioIO source semantics for proprietary preferred-reader jobs."""

    try:
        from ultra_deepagents.imaging.bioio_engine import BioioEngine

        engine = BioioEngine()

        def resolved(path: str) -> dict[str, Any]:
            return dict(engine.strict_publication_viewer_info(path))

        return resolved
    except Exception:
        return None


def extract_derive_pyramid_payload(envelope: dict[str, Any]) -> dict[str, Any] | None:
    """Return the derive-pyramid job params from a raw message, or None if not ours.

    Accepts either a direct job dict or an image job envelope (where the
    convert params live under ``metadata`` and ``job_type`` selects the handler).
    """
    job_type = envelope.get("job_type")
    if job_type and job_type != "image.derive_pyramid":
        return None
    meta = envelope.get("metadata")
    if isinstance(meta, dict) and "src_path" in meta:
        payload = dict(meta)
        envelope_job_id = envelope.get("job_id")
        if envelope_job_id is not None:
            payload["force_id"] = str(envelope_job_id)
        return payload
    return envelope


def _extract_supported_payload(
    envelope: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Return ``(job_type, payload)`` for a derivative this worker owns.

    Legacy direct payloads predate typed envelopes and remain image-pyramid jobs. Typed
    scene jobs use the same JetStream subject and an independent durable consumer; they
    must therefore be routed here rather than acknowledged as foreign work.
    """

    job_type = envelope.get("job_type")
    if job_type in (None, "", "image.derive_pyramid"):
        payload = extract_derive_pyramid_payload(envelope)
        return ("image.derive_pyramid", payload) if payload is not None else None
    if job_type not in ("scene.derive", "image.render_video"):
        return None

    metadata = envelope.get("metadata")
    if not isinstance(metadata, dict) or "src_path" not in metadata:
        return None
    payload = dict(metadata)
    envelope_job_id = envelope.get("job_id")
    if envelope_job_id is not None:
        payload["force_id"] = str(envelope_job_id)
    if job_type == "image.render_video":
        payload["owner_user_id"] = str(envelope.get("owner_user_id") or "")
        payload["owner_org_id"] = str(envelope.get("owner_org_id") or "local-org")
    return str(job_type), payload


def _failure_marker_path(dst_path: str) -> str:
    """Sidecar path the control plane checks to back off a permanently-failed derive.
    Mirrors Go's derivedPyramidFailedName: ``<fileID>__pyramid.failed`` next to the
    would-be ``<fileID>__pyramid.tif`` pyramid."""
    return dst_path[:-4] + ".failed" if dst_path.endswith(".tif") else dst_path + ".failed"


def _write_failure_marker(job: dict[str, Any] | None, exc: DeterministicDerivativeError) -> str:
    """Record that this resource's pyramid derivation permanently failed.

    so the control plane stops re-enqueuing a doomed conversion on every viewer open
    (which would keep burning the engine — the failure mode behind the 707k-redelivery
    incident). The marker's mtime gives the control plane a backoff window; a later
    successful derive or an explicit re-derive clears it. The typed result keeps a
    transient marker-publication failure retryable instead of silently terminating the
    only delivery that could publish the durable failure record.
    """
    try:
        dst = (job or {}).get("dst_path")
        src = (job or {}).get("src_path")
        if not dst or not src:
            return "not_applicable"
        with publication_lock(pyramid_target(Path(str(dst)), Path(str(src)))):
            marker = _failure_marker_path(str(dst))
            directory = os.path.dirname(marker)
            os.makedirs(directory, exist_ok=True)
            payload = {
                "schema": "ultra.image-derived-pyramid-failure.v1",
                "resource_id": (job or {}).get("resource_id"),
                "source_sha256": (job or {}).get("source_sha256"),
                "source_size_bytes": (job or {}).get("source_size_bytes"),
                "conversion_spec": {
                    "tile_size": (job or {}).get("tile_size", 512),
                    "compression": (job or {}).get("compression", "lzw"),
                    "layout": (job or {}).get("layout", "topdirs"),
                    "fmt": (job or {}).get("fmt", "auto"),
                },
                "code": exc.code,
            }
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{os.path.basename(marker)}.", dir=directory
            )
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    os.fchmod(stream.fileno(), 0o644)
                    json.dump(
                        payload,
                        stream,
                        allow_nan=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, marker)
                directory_descriptor = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_descriptor)
                finally:
                    os.close(directory_descriptor)
            finally:
                with suppress(OSError):
                    os.unlink(temporary)
        return "written"
    except StaleDerivativeJobError:
        return "stale"
    except (TransientDerivativeError, OSError):
        logger.warning("imaging worker: deterministic failure marker is temporarily unavailable")
        return "retryable"
    except Exception:
        logger.exception("imaging worker: invalid deterministic failure marker payload")
        return "not_applicable"


def _has_strict_source_identity(job: dict[str, Any]) -> bool:
    sha256 = job.get("source_sha256")
    size = job.get("source_size_bytes")
    return (
        isinstance(sha256, str)
        and _SHA256_RE.fullmatch(sha256) is not None
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
    )


async def _handle(
    delivery: Delivery,
    *,
    meta_fn: Callable[[str], dict[str, Any]] | None = None,
    viewer_info_fn: Callable[[str], dict[str, Any]] | None = None,
    source_viewer_info_fn: Callable[[str], dict[str, Any]] | None = None,
    max_deliver: int = DEFAULT_MAX_DELIVER,
) -> Outcome:
    extracted = _extract_supported_payload(delivery.payload)
    if extracted is None:
        return Drop(f"not an image job: {delivery.payload.get('job_type')!r}")
    job_type, job = extracted
    if not _has_strict_source_identity(job):
        logger.info(
            "retiring stale %s job without immutable source identity: resource=%s",
            job_type,
            job.get("resource_id"),
        )
        return Ack()
    try:
        if job_type == "scene.derive":
            result = await asyncio.to_thread(run_scene3d_derive_job, job)
        elif job_type == "image.render_video":
            result = await asyncio.to_thread(run_video_export_job, job)
        else:
            result = await asyncio.to_thread(
                run_derive_pyramid_job,
                job,
                meta_fn=meta_fn,
                viewer_info_fn=viewer_info_fn,
                source_viewer_info_fn=source_viewer_info_fn,
                require_manifest=True,
            )
    except Exception as exc:
        return await _settle_failure(job_type, job, exc, delivery.attempt, max_deliver)
    logger.info("%s done: resource=%s", job_type, result.get("resource_id"))

    async def prewarm(_confirmed: bool) -> None:
        # The FIRST viewer open is instant once the source's viewer-info sidecar exists and the
        # pyramid lies on local disk (it hangs over remote NFS). Best-effort.
        src = job.get("src_path")
        if viewer_info_fn is not None and src:
            try:
                await asyncio.to_thread(viewer_info_fn, str(src))
            except Exception:
                logger.debug("viewer-info pre-warm skipped for %s", src)
        derived_path = result.get("derived_path")
        if derived_path:
            try:
                from ultra_deepagents.imaging.service import localize_pyramid

                await asyncio.to_thread(localize_pyramid, str(derived_path))
            except Exception:
                logger.debug("pyramid cache pre-warm skipped for %s", derived_path)

    return Ack() if job_type == "scene.derive" else Ack(after=prewarm)


async def _settle_failure(
    job_type: str, job: dict[str, Any], exc: Exception, attempt: int, max_deliver: int
) -> Outcome:
    """Try again, or give up and leave a marker for the control plane."""
    resource = job.get("resource_id")
    if isinstance(exc, StaleDerivativeJobError):
        logger.info("retiring stale %s job: resource=%s code=%s", job_type, resource, exc.code)
        return Ack()
    logger.warning(
        "%s failed at attempt %d: resource=%s", job_type, attempt, resource, exc_info=exc
    )
    if not isinstance(exc, DeterministicDerivativeError) and attempt < max_deliver:
        return Retry(RETRY_DELAY_SECONDS)
    code = getattr(exc, "code", "retry_limit_exhausted")
    marker = "not_applicable"
    if job_type == "image.render_video":
        marker = await asyncio.to_thread(write_video_failure_marker, job, code)
    elif job_type == "image.derive_pyramid" and isinstance(exc, DeterministicDerivativeError):
        marker = await asyncio.to_thread(_write_failure_marker, job, exc)
    if marker == "stale":
        return Ack()
    if marker == "retryable":
        return Retry(RETRY_DELAY_SECONDS)
    return Drop(f"{job_type} of {resource} failed for good: {code}")


async def run_worker_loop(
    *, nats_url: str | None = None, subject: str | None = None, durable: str | None = None
) -> None:
    max_deliver = int(os.environ.get("ULTRA_IMGSVC_MAX_DELIVER") or DEFAULT_MAX_DELIVER)
    consumer = ConsumerConfig(
        durable_name=durable
        or os.environ.get("ULTRA_CONTROL_NATS_IMAGE_WORKER_DURABLE", DEFAULT_DURABLE),
        filter_subject=subject
        or os.environ.get("ULTRA_CONTROL_NATS_IMAGE_JOBS_SUBJECT", DEFAULT_SUBJECT),
        ack_wait=ACK_WAIT_SECONDS,
        max_deliver=max_deliver + EXTRA_DELIVERIES,
    )
    await WorkerLoop(
        nats_url or os.environ.get("ULTRA_CONTROL_NATS_URL", "nats://127.0.0.1:4222"),
        os.environ.get("ULTRA_CONTROL_NATS_STREAM", DEFAULT_STREAM),
        consumer,
        functools.partial(
            _handle,
            meta_fn=_resolve_meta_fn(),
            viewer_info_fn=_resolve_viewer_info_fn(),
            source_viewer_info_fn=_resolve_source_viewer_info_fn(),
            max_deliver=max_deliver,
        ),
    ).run()
