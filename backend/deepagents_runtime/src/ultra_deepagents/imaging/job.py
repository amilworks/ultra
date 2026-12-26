"""The ``image.derive_pyramid`` job: make the tiled pyramid that a large source is served from.

``imgcnv`` writes the pyramid. Microscopy formats that bioio reads better become a plain OME-TIFF
first. ``derivative_manifest`` checks the result and publishes it. The converters and the readers
are parameters, so the tests need none of these programs.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, fields
from typing import Any

from ultra_deepagents.derivatives.errors import (
    DerivativeJobError,
    DeterministicDerivativeError,
    StaleDerivativeJobError,
    TransientDerivativeError,
)
from ultra_deepagents.imaging.convert import (
    ConversionInputError,
    ConvertResult,
    PyramidSpec,
    derive_pyramid,
)
from ultra_deepagents.imaging.derivative_manifest import ViewerInfoFn, run_strict_publication
from ultra_deepagents.imaging.transcode import (
    TranscodedScene,
    TranscodeError,
    TranscodeInputError,
    transcode_to_ome_tiff,
)

__all__ = ["ConvertFn", "DerivePyramidJob", "MetaFn", "TranscodeFn", "run_derive_pyramid_job"]

ConvertFn = Callable[..., ConvertResult]
MetaFn = Callable[[str], dict[str, Any]]
TranscodeFn = Callable[[str, str], TranscodedScene]


@dataclass(frozen=True)
class DerivePyramidJob:
    """One generation of a source, named by the digest and size it has in the catalog."""

    resource_id: str
    src_path: str
    dst_path: str
    source_sha256: str
    source_size_bytes: int
    spec: PyramidSpec
    force: bool
    force_id: str | None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DerivePyramidJob:
        spec = {
            field.name: payload[field.name]
            for field in fields(PyramidSpec)
            if field.name in payload
        }
        force_id = payload.get("force_id")
        return cls(
            resource_id=str(payload["resource_id"]),
            src_path=str(payload["src_path"]),
            dst_path=str(payload["dst_path"]),
            source_sha256=str(payload["source_sha256"]),
            source_size_bytes=int(payload["source_size_bytes"]),
            spec=PyramidSpec(**spec),
            force=payload.get("force") is True,
            force_id=None if force_id is None else str(force_id),
        )


def _extension_of(path: str) -> str:
    """Lowercase file extension without the dot; tolerates series/page-suffixed names
    (e.g. ``scan.czi_3`` -> ``czi``)."""
    base = os.path.basename(path).lower()
    match = re.search(r"\.([a-z0-9]+)(?:_\d+)?$", base)
    return match.group(1) if match else ""


def _prefer_bioio_extensions() -> frozenset[str]:
    """Proprietary microscopy formats that bioio reads and libbioimage does not, or not well: it
    shows the mosaics of Zeiss .czi unstitched, has no reader for Nikon .nd2, and fails for many
    Leica .lif and DeltaVision .dv/.r3d. There is no fallback to libbioimage when bioio fails: the
    manifest names the reader that chose the scene. The matching bioio plugins are baked into the
    image. Override with ULTRA_IMGSVC_PREFER_BIOIO_EXTS (comma-separated, e.g. "czi,nd2,lif,dv").

    NOT here: plain TIFF/OME-TIFF/SVS slides (libbioimage decodes those natively) and .zarr, which
    the ngff service serves from its own chunks.
    """
    raw = os.environ.get("ULTRA_IMGSVC_PREFER_BIOIO_EXTS")
    if raw is not None:
        return frozenset(e.strip().lstrip(".").lower() for e in raw.split(",") if e.strip())
    return frozenset({"czi", "nd2", "lif", "dv", "r3d"})


def _meta_int(meta: dict[str, Any], key: str) -> int:
    try:
        return int(meta.get(key, 0))
    except (TypeError, ValueError):
        return 0


def _is_tiled_pyramid(meta: dict[str, Any]) -> bool:
    """Whether tiles of every size can be read from the source itself. A copy would show nothing
    new, and for an orthomosaic of 4.7 GB it takes 21 GB."""
    return _meta_int(meta, "image_num_resolution_levels") > 1 and _meta_int(meta, "tile_num_x") > 0


def _transcode(source: str, destination: str, transcode_fn: TranscodeFn) -> TranscodedScene:
    try:
        return transcode_fn(source, destination)
    except TranscodeInputError as exc:
        raise DeterministicDerivativeError("unsupported_source") from exc
    except TranscodeError as exc:
        raise TransientDerivativeError("transcode_unavailable") from exc


def _convert(source: str, destination: str, spec: PyramidSpec, convert_fn: ConvertFn) -> None:
    try:
        convert_fn(source, destination, spec=spec)
    except DerivativeJobError:
        raise
    except ConversionInputError as exc:
        raise DeterministicDerivativeError("conversion_rejected") from exc
    except ValueError as exc:
        raise DeterministicDerivativeError("invalid_conversion_spec") from exc
    except Exception as exc:
        raise TransientDerivativeError("conversion_unavailable") from exc


def run_derive_pyramid_job(
    payload: dict[str, Any],
    *,
    convert_fn: ConvertFn = derive_pyramid,
    transcode_fn: TranscodeFn = transcode_to_ome_tiff,
    meta_fn: MetaFn | None = None,
    viewer_info_fn: ViewerInfoFn | None = None,
    source_viewer_info_fn: ViewerInfoFn | None = None,
) -> dict[str, Any]:
    """Convert the source of a job and publish its pyramid, unless that has been done before.

    ``meta_fn`` is the metadata as libbioimage has it, ``viewer_info_fn`` what the image service
    says about a file, and ``source_viewer_info_fn`` what bioio says about the formats it reads.
    """
    job = DerivePyramidJob.from_dict(payload)
    if job.force and job.force_id is None:
        raise StaleDerivativeJobError("invalid_force_request")
    if viewer_info_fn is None:
        raise TransientDerivativeError("viewer_info_unavailable")
    with_bioio = _extension_of(job.src_path) in _prefer_bioio_extensions()

    def produce(destination: str, spec: PyramidSpec) -> dict[str, Any] | None:
        if with_bioio:
            intermediate = destination + ".transcode.ome.tif"
            try:
                scene = _transcode(job.src_path, intermediate, transcode_fn)
                _convert(intermediate, destination, spec, convert_fn)
            finally:
                with suppress(OSError):
                    os.remove(intermediate)
            return asdict(scene)
        try:
            meta = None if meta_fn is None else dict(meta_fn(job.src_path))
        except Exception:  # the converter decides whether the source can be read
            meta = None
        if meta is not None:
            if _is_tiled_pyramid(meta):
                return None
            if _meta_int(meta, "image_num_x") < 1:  # recognized, but there is no decoder for it
                raise DeterministicDerivativeError("unsupported_source")
        _convert(job.src_path, destination, spec, convert_fn)
        return {}

    return run_strict_publication(
        resource_id=job.resource_id,
        src_path=job.src_path,
        dst_path=job.dst_path,
        source_sha256=job.source_sha256,
        source_size_bytes=job.source_size_bytes,
        viewer_info_fn=viewer_info_fn,
        source_viewer_info_fn=source_viewer_info_fn if with_bioio else viewer_info_fn,
        source_reader="bioio" if with_bioio else "libbioimage",
        conversion_spec=asdict(job.spec),
        produce_fn=produce,
        force=job.force,
        force_id=job.force_id,
    )
