"""Derived-artifact conversion: source image -> tiled pyramidal OME/BigTIFF.

The 50GB serving story is "convert once, read bounded": a non-tiled source is
converted a single time into a tiled, pyramidal artifact that the image service
then serves via bounded tile/region reads (see the engine-understanding doc).
This module builds and runs that conversion with the ``imgcnv`` CLI — the
canonical way to write a tiled TIFF pyramid (``-options "... tiles N pyramid
subdirs"``).

The command builders are pure and unit-tested; the runner shells out to the
engine CLI and is exercised where ``imgcnv`` is installed. The eventual
``image.derive_pyramid`` NATS job calls :func:`derive_pyramid`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

from ultra_deepagents.derivatives.errors import log_program_failure
from ultra_deepagents.derivatives.files import is_count

__all__ = [
    "DEFAULT_IMGCNV",
    "ConversionDependencyError",
    "ConversionError",
    "ConversionInputError",
    "ConversionProcessError",
    "ConversionResourceError",
    "ConvertResult",
    "PyramidSpec",
    "convert_command",
    "derive_pyramid",
]

DEFAULT_IMGCNV = "imgcnv"

_COMPRESSIONS = frozenset({"none", "packbits", "lzw", "jpeg", "zip", "lzma", "jxr"})
_LAYOUTS = frozenset({"subdirs", "topdirs"})
_FORMATS = frozenset({"auto", "bigtiff", "ome-bigtiff"})
_DETERMINISTIC_INPUT_DIAGNOSTICS = (
    "input format is not supported",
    "unsupported input format",
)


class ConversionError(RuntimeError):
    """Base class for converter failures with an explicit retry disposition."""


class ConversionInputError(ConversionError):
    """The immutable input/spec is unsupported, corrupt, or invalid."""


class ConversionDependencyError(ConversionError):
    """The converter executable or runtime dependency is unavailable."""


class ConversionResourceError(ConversionError):
    """The converter was killed, timed out, or exhausted a runtime resource."""


class ConversionProcessError(ConversionError):
    """The converter failed operationally without proving deterministic input failure."""


@dataclass(frozen=True)
class PyramidSpec:
    """How to write the derived tiled pyramid.

    ``layout='topdirs'`` writes each pyramid level as its own top-level TIFF page,
    which keeps the native (level 0) tiles addressable via ``-tile SZ,XID,YID,0``.
    The ``subdirs`` SubIFD layout (COG style) leaves the base level unreadable via
    the embedded-tile reader in this engine build, so ``topdirs`` is the serving default.

    A job can ask for the format ``auto``: the publisher replaces it by the one that keeps every
    plane of the source.
    """

    tile_size: int = 512
    compression: str = "lzw"
    layout: str = "topdirs"
    fmt: str = "bigtiff"

    def __post_init__(self) -> None:
        if not is_count(self.tile_size, 1):
            raise ValueError(f"tile_size must be a positive int, got {self.tile_size!r}")
        for name, value, known in (
            ("compression", self.compression, _COMPRESSIONS),
            ("layout", self.layout, _LAYOUTS),
            ("fmt", self.fmt, _FORMATS),
        ):
            if value not in known:
                raise ValueError(f"{name} must be one of {sorted(known)}, got {value!r}")

    def options(self) -> str:
        """The ``-options`` of ``imgcnv``."""
        return f"compression {self.compression} tiles {self.tile_size} pyramid {self.layout}"


@dataclass
class ConvertResult:
    src: str
    dst: str
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def convert_command(
    src, dst, *, spec: PyramidSpec | None = None, imgcnv_bin: str = DEFAULT_IMGCNV
) -> list[str]:
    """Build the ``imgcnv`` argv that converts ``src`` to a tiled pyramid at ``dst``."""
    spec = spec or PyramidSpec()
    return [imgcnv_bin, "-i", str(src), "-o", str(dst), "-t", spec.fmt, "-options", spec.options()]


def derive_pyramid(
    src,
    dst,
    *,
    spec: PyramidSpec | None = None,
    imgcnv_bin: str = DEFAULT_IMGCNV,
    timeout: float | None = None,
) -> ConvertResult:
    """Convert ``src`` into a tiled pyramidal artifact at ``dst``.

    Raises :class:`RuntimeError` if the conversion exits non-zero. This is the
    one-time, memory-heavy step; run it as a background job, not in the serving
    path.
    """
    resolved = shutil.which(imgcnv_bin) or imgcnv_bin
    # Ensure the destination directory exists — imgcnv won't create it and fails
    # with "Cannot write into" otherwise (e.g. a fresh derived/ on first upload).
    parent = os.path.dirname(str(dst))
    if parent:
        os.makedirs(parent, exist_ok=True)
    cmd = convert_command(src, dst, spec=spec, imgcnv_bin=resolved)
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=timeout
        )
    except FileNotFoundError as exc:
        raise ConversionDependencyError("imgcnv executable is unavailable") from exc
    except subprocess.TimeoutExpired as exc:
        raise ConversionResourceError("imgcnv conversion timed out") from exc
    except OSError as exc:
        raise ConversionProcessError("imgcnv could not be executed") from exc
    result = ConvertResult(str(src), str(dst), proc.returncode, proc.stdout, proc.stderr)
    if not result.ok:
        output = f"{proc.stdout}\n{proc.stderr}"
        log_program_failure("imgcnv", proc.returncode, output)
        message = f"imgcnv conversion failed (exit {proc.returncode})"
        if proc.returncode in (-9, 137):
            raise ConversionResourceError(message)
        if any(marker in output.lower() for marker in _DETERMINISTIC_INPUT_DIAGNOSTICS):
            raise ConversionInputError(message)
        raise ConversionProcessError(message)
    return result
