"""Pictures as the vision model gets them: bounded, cropped, scaled and encoded."""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Sequence
from typing import BinaryIO

from PIL import Image

from ultra_deepagents.tool_support import RunPaths, ToolFailure

_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
_MAX_BYTES = 100_000_000
_MAX_PIXELS = 50_000_000  # a 24MP image once crashed the V100 engine
# Pillow itself refuses to open a picture with more than twice as many pixels, in the whole process.
Image.MAX_IMAGE_PIXELS = _MAX_PIXELS


def load_picture(
    files: RunPaths, path: str, *, bbox: Sequence[float] | None = None, max_edge: int
) -> tuple[str, tuple[int, int]]:
    """One of the run's pictures, or the part of it around ``bbox``, as a data URL and its size."""
    file = files.find(path)
    if file.suffix.lower() not in _SUFFIXES:
        raise ToolFailure("not_an_image", f"{file.name} is not a recognized image file.")
    with files.open(file) as stream:
        image = _decode(stream, file.name)
    if bbox and len(bbox) == 4:
        image = _crop_around(image, bbox, zoom_to=int(max_edge * 0.6))
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode(), image.size


def _decode(stream: BinaryIO, name: str) -> Image.Image:
    # Both limits are checked before a pixel is decoded: a small file can hold a picture that
    # takes gigabytes of memory.
    if os.fstat(stream.fileno()).st_size > _MAX_BYTES:
        raise _too_large(name)
    try:
        with Image.open(stream) as image:
            if image.width * image.height <= _MAX_PIXELS:
                return image.convert("RGB")
    except Image.DecompressionBombError:
        pass
    except Exception:  # what the decoders raise for a damaged file differs from format to format
        raise ToolFailure("unreadable_image", f"{name} cannot be read as an image.") from None
    raise _too_large(name)


def _too_large(name: str) -> ToolFailure:
    return ToolFailure(
        "image_too_large",
        f"{name} is too large to be looked at: at most {_MAX_BYTES // 1_000_000} MB and "
        f"{_MAX_PIXELS // 1_000_000} million pixels are possible. Make a smaller copy first.",
    )


def _crop_around(image: Image.Image, bbox: Sequence[float], *, zoom_to: int) -> Image.Image:
    """The box with enough around it that the object is not cut off, enlarged when it is tiny."""
    (left, right), (top, bottom) = sorted(bbox[::2]), sorted(bbox[1::2])
    margin = max(2.0 * (right - left), 2.0 * (bottom - top), 96.0)
    crop = (
        max(0, int(left - margin)),
        max(0, int(top - margin)),
        min(image.width, int(right + margin)),
        min(image.height, int(bottom + margin)),
    )
    if crop[0] >= crop[2] or crop[1] >= crop[3]:  # the box lies outside of the picture
        return image
    image = image.crop(crop)
    scale = min(4.0, zoom_to / max(image.size))
    if scale <= 1.0:
        return image
    return image.resize(
        (int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS
    )
