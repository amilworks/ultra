"""Pictures as the vision model gets them: bounded, cropped, scaled and encoded."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
MAX_IMAGE_BYTES = 100_000_000  # 100MB on-disk cap (reject before decode)
MAX_IMAGE_PIXELS = 50_000_000  # ~50MP decode cap — a 24MP image once crashed the V100 engine
# Defuse PIL decompression bombs globally: raise instead of warn past this pixel count.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def prepare_image(
    path: Path, bbox: list[float] | None, *, max_edge: int
) -> tuple[str, tuple[int, int]]:
    # Pixel-cap BEFORE convert(): a decompression bomb / pathological image must be
    # rejected before it allocates gigabytes (the late max_edge resize is too late).
    with Image.open(path) as probe:
        if probe.size[0] * probe.size[1] > MAX_IMAGE_PIXELS:
            raise ValueError(f"image dimensions too large ({probe.size[0]}x{probe.size[1]})")
    im = Image.open(path).convert("RGB")
    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        longer = max(x2 - x1, y2 - y1, 1.0)
        pad = max(2.0 * longer, 96.0)  # context padding so the object isn't edge-cropped
        box = (
            max(0, int(x1 - pad)),
            max(0, int(y1 - pad)),
            min(im.size[0], int(x2 + pad)),
            min(
                im.size[1], int(y2 + pad)
            ),  # clamp: out-of-bounds bbox -> empty crop -> hallucination
        )
        if box[2] > box[0] and box[3] > box[1]:
            im = im.crop(box)
            # upsample tiny crops so fine structure is legible (the burrow/cell detail)
            target = int(max_edge * 0.6)
            if max(im.size) < target:
                scale = min(4.0, target / max(im.size))
                im = im.resize(
                    (max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))),
                    Image.LANCZOS,
                )
    if max(im.size) > max_edge:
        im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return url, im.size
