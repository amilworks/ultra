"""Write a microscopy file as a plain OME-TIFF, so that ``imgcnv`` can make a pyramid of it.

libbioimage lists readers that do not work in our build (Leica ``.lif`` is one of them), and reads
some other formats badly. bioio reads all of these with plugins in pure Python, slowly and as a
whole: well enough once per file in the background, but not for every picture.

Of a file with several scenes the first one is taken, as in the viewer.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

__all__ = [
    "TranscodedScene",
    "TranscodeError",
    "TranscodeInputError",
    "TranscodeDependencyError",
    "TranscodeOperationalError",
    "TranscodeResourceError",
    "transcode_to_ome_tiff",
]

# Extensions bioio plugins (and libbioimage) commonly handle; used to recover from
# series/page-suffixed upload names (e.g. "scan.lif_15") that defeat bioio's
# extension-based plugin detection. Covers the installed bioio reader plugins
# (czi/dv/lif/nd2/sldy/...) plus other microscopy containers libbioimage knows.
_BIOIO_EXTS = frozenset(
    {
        "lif",
        "czi",
        "nd2",
        "dv",
        "r3d",
        "mrc",
        "sldy",
        "zarr",
        "lsm",
        "oib",
        "oif",
        "vsi",
        "scn",
        "svs",
        "ndpi",
        "ims",
        "zvi",
        "sld",
        "ipl",
    }
)


def _clean_extension_alias(src: str) -> str | None:
    """If ``src`` has a series/page-suffixed name (``…\\.lif_15``) whose base extension
    is a known bioio format, return a temp symlink path with the clean extension so
    bioio's extension-based plugin detection works. The caller removes the temp dir.
    Returns None when no such recovery applies."""
    base = os.path.basename(src).lower()
    match = re.search(r"\.([a-z0-9]+)_\d+$", base)  # ".lif_15" -> "lif"
    if not match or match.group(1) not in _BIOIO_EXTS:
        return None
    ext = match.group(1)
    tmpdir = tempfile.mkdtemp(prefix="ultra_transcode_")
    link = os.path.join(tmpdir, f"input.{ext}")
    target = os.path.abspath(src)
    try:
        os.symlink(target, link)
    except OSError:
        try:
            os.link(target, link)  # symlinks unsupported (e.g. some mounts) -> hardlink
        except OSError:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return None
    return link


class TranscodeError(RuntimeError):
    """Base class for BioIO failures with an explicit retry disposition."""


class TranscodeInputError(TranscodeError):
    """Decoded source content is deterministically empty or invalid."""


class TranscodeDependencyError(TranscodeError):
    """A required BioIO/tifffile dependency is unavailable."""


class TranscodeOperationalError(TranscodeError):
    """An operational filesystem/runtime failure may succeed on retry."""


class TranscodeResourceError(TranscodeError):
    """The transcode exhausted memory or another runtime resource."""


@dataclass(frozen=True)
class TranscodedScene:
    """The scene that was written, in the words of the pyramid's manifest."""

    series_count: int
    series_index: int
    series_name: str


def transcode_to_ome_tiff(src: str, dst: str) -> TranscodedScene:
    """Read the first scene of ``src`` with bioio and write it to ``dst`` as OME-TIFF.

    Raises a structured transcode error: unreadable/unsupported source failures are
    deterministic, while missing dependencies, I/O failures, and resource exhaustion
    remain retryable in the worker.
    """
    try:
        import tifffile
        from bioio import BioImage
        from bioio_base.exceptions import UnsupportedFileFormatError
    except Exception as exc:  # noqa: BLE001 - dependency import failures are retryable
        raise TranscodeDependencyError("bioio transcode dependencies are unavailable") from exc

    alias_dir: str | None = None
    try:
        img = BioImage(src)
    except UnsupportedFileFormatError as exc:
        raise TranscodeDependencyError(
            "bioio has no available plugin for the source format"
        ) from exc
    except MemoryError as exc:
        raise TranscodeResourceError("bioio exhausted memory while opening the source") from exc
    except OSError as exc:
        raise TranscodeOperationalError("bioio source open failed") from exc
    except Exception as first_exc:  # noqa: BLE001 - unreadable / no matching plugin
        # bioio detects the plugin by extension; a series-suffixed name ("scan.lif_15")
        # has no recognized extension, so retry via a clean-extension temp symlink.
        alias = _clean_extension_alias(src)
        if alias is None:
            raise TranscodeOperationalError("bioio source open failed") from first_exc
        alias_dir = os.path.dirname(alias)
        try:
            img = BioImage(alias)
        except UnsupportedFileFormatError as exc:
            shutil.rmtree(alias_dir, ignore_errors=True)
            raise TranscodeDependencyError(
                "bioio has no available plugin for the source format"
            ) from exc
        except MemoryError as exc:
            shutil.rmtree(alias_dir, ignore_errors=True)
            raise TranscodeResourceError("bioio exhausted memory while opening the source") from exc
        except OSError as exc:
            shutil.rmtree(alias_dir, ignore_errors=True)
            raise TranscodeOperationalError("bioio source open failed") from exc
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(alias_dir, ignore_errors=True)
            raise TranscodeOperationalError("bioio source open failed") from exc

    try:
        try:
            count = len(img.scenes) or 1
        except Exception:  # noqa: BLE001
            count = 1
        try:
            img.set_scene(0)
            name = str(img.current_scene)
            data = img.get_image_data("TCZYX")  # always 5D, contiguous
        except MemoryError as exc:
            raise TranscodeResourceError("bioio exhausted memory while reading the source") from exc
        except OSError as exc:
            raise TranscodeOperationalError("bioio source read failed") from exc
        except Exception as exc:  # noqa: BLE001
            raise TranscodeOperationalError("bioio source read failed") from exc

        if data is None or getattr(data, "size", 0) == 0:
            raise TranscodeInputError("bioio returned an empty decoded array")

        metadata: dict[str, Any] = {"axes": "TCZYX"}
        try:
            spacing = img.physical_pixel_sizes  # (Z, Y, X) in microns, any may be None
            for axis in "XYZ":
                if size := getattr(spacing, axis, None):
                    metadata[f"PhysicalSize{axis}"] = float(size)
                    metadata[f"PhysicalSize{axis}Unit"] = "µm"
        except Exception:  # noqa: BLE001 - spacing is best-effort metadata
            pass
        try:
            names = img.channel_names
            if names:
                metadata["Channel"] = {"Name": [str(n) for n in names]}
        except Exception:  # noqa: BLE001 - channel names are best-effort metadata
            pass

        try:
            tifffile.imwrite(dst, data, ome=True, bigtiff=True, metadata=metadata)
        except MemoryError as exc:
            raise TranscodeResourceError("OME-TIFF transcode exhausted memory") from exc
        except OSError as exc:
            raise TranscodeOperationalError("OME-TIFF transcode write failed") from exc
        except Exception as exc:  # noqa: BLE001 - invalid source array/metadata
            raise TranscodeOperationalError("OME-TIFF transcode write failed") from exc

        return TranscodedScene(series_count=count, series_index=0, series_name=name)
    finally:
        if alias_dir:
            shutil.rmtree(alias_dir, ignore_errors=True)
