"""Cut the reviewed frames into labeled tiles, on the grid the detector uses."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image

from ultra_deepagents.rarespot.artifacts import sha256_file
from ultra_deepagents.rarespot.recipe import BURROW, PRAIRIE_DOG, RECIPE
from ultra_deepagents.rarespot.tiling import Tile, build_sliding_tiles, tile_stride
from ultra_deepagents.training.adapters import MaterializeContext
from ultra_deepagents.training.gt2_census import layer_boxes, select_gt_layer
from ultra_deepagents.training.manifests import RARESPOT_MANIFEST
from ultra_deepagents.training.phash import phash64_file
from ultra_deepagents.training.rarespot.frames import (
    FrameSource,
    extract_frame_exif,
    resolve_frame_source,
)
from ultra_deepagents.training.rarespot.splits import (
    flight,
    related,
    review_manifest,
    source_groups,
)

IGNORE_CLASSES = frozenset({"prairie_dog_in_burrow"})
# YOLOv5's letterbox gray: removes the region from BOTH loss and eval with zero
# patches to train.py/val.py (plan 5b).
GRAY_FILL_RGB = (114, 114, 114)
JPEG_QUALITY = 95
IGNORE_SIDECAR_NAME = "ignore_boxes.json"


def reconcile_class(raw_name: str) -> tuple[str, str]:
    """Trim (BisQue preserves leading whitespace) and map a reviewer class name
    to its disposition: ``map`` (model class), ``ignore`` (gray-fill region),
    or ``dropped``. No non-model class ever feeds a positive label."""
    name = str(raw_name or "").strip()
    if name in RECIPE.class_names:
        return name, "map"
    if name in IGNORE_CLASSES:
        return name, "ignore"
    return name, "dropped"


def materialize_dataset(ctx: MaterializeContext) -> dict[str, Any]:
    source = resolve_frame_source(ctx)
    params = dict(ctx.params or {})
    frames = [str(stem) for stem in (params.get("frame_stems") or source.list_frames())]
    workdir = Path(ctx.workdir)
    groups: dict[str, str] = {}
    review = review_manifest(params) if params.get("review_pool_digest") else {}
    if review and set(frames) != set(review):
        raise ValueError("Review source list changed.")
    if ctx.purpose == "finetune_mix" or review:
        identities = []
        for stem in sorted(frames):
            image, xml = source.fetch(stem)
            name = ET.parse(xml).getroot().get("name") or stem
            identity = {
                "item_id": stem,
                "flight": flight(name) or flight(stem),
                "content_sha256": sha256_file(image),
                "phash": phash64_file(image),
                "footprint_geom": extract_frame_exif(image)[1],
            }
            if any(related(identity, held) for held in params.get("held_out_sources", [])):
                raise ValueError(
                    f"{name} overlaps the independent test set. Reopen it and exclude it from training."
                )
            identities.append(identity)
        groups = source_groups(identities)
    items: list[dict[str, Any]] = []
    unsupported: dict[str, dict[str, Any]] = {}
    for stem in frames:
        item, frame_unsupported = _materialize_frame(
            source=source, stem=stem, workdir=workdir, site_id=str(params.get("site_id") or "")
        )
        if review and item["label_stats"]["skipped_box_count"]:
            raise ValueError(
                f"Some labels on {stem} are too small to train. Resize them and try again."
            )
        if groups:
            item["metadata"]["source_group"] = groups[stem]
        items.append(item)
        for name, row in frame_unsupported.items():
            bucket = unsupported.setdefault(name, {"count": 0, "disposition": row["disposition"]})
            bucket["count"] += row["count"]
    return {
        "model_key": RARESPOT_MANIFEST.model_key,
        "purpose": ctx.purpose,
        "independent_groups": len(
            {
                groups[item["item_id"]]
                for item in items
                if groups and item["label_stats"]["labeled_tile_count"]
            }
        ),
        "tile_spec": {
            "tile_size": RECIPE.tile_size,
            "overlap": RECIPE.tile_overlap,
            "stride": tile_stride(RECIPE.tile_size, RECIPE.tile_overlap),
        },
        "masking_spec": {
            "fill_rgb": list(GRAY_FILL_RGB),
            "box_to_pixel_expansion": "round-out",
            "classes": sorted(IGNORE_CLASSES),
        },
        "gt_layer_priority": list(RARESPOT_MANIFEST.gt_layer_priority),
        "items": items,
        "unsupported_class_counts": unsupported,
    }


def _materialize_frame(
    *,
    source: FrameSource,
    stem: str,
    workdir: Path,
    site_id: str = "",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    image_path, xml_path = source.fetch(stem)

    # Step 1a: EXIF BEFORE tiling — tiles are stripped downstream.
    exif_present, footprint_geom = extract_frame_exif(image_path)

    # GT layer selection per manifest gt_layer_priority (reused census
    # logic; gt2_census.GT_LAYER_PRIORITY == manifest.gt_layer_priority,
    # names trimmed, duplicate same-priority layers fail).
    image_element = ET.parse(xml_path).getroot()
    resource_uniq = str(image_element.get("resource_uniq") or "").strip() or None
    layer_name, layer = select_gt_layer(image_element)

    mapped_boxes: list[dict[str, Any]] = []
    ignore_boxes: list[dict[str, Any]] = []
    unsupported: dict[str, dict[str, Any]] = {}
    for box in layer_boxes(layer):
        name, disposition = reconcile_class(box["class"])
        if disposition == "map":
            mapped_boxes.append({**box, "class": name, "class_id": RECIPE.class_names.index(name)})
            continue
        bucket = unsupported.setdefault(name, {"count": 0, "disposition": disposition})
        bucket["count"] += 1
        if disposition == "ignore":
            ignore_boxes.append(
                {
                    "class": name,
                    "x0": round(box["cx"] - box["w"] / 2.0, 2),
                    "y0": round(box["cy"] - box["h"] / 2.0, 2),
                    "x1": round(box["cx"] + box["w"] / 2.0, 2),
                    "y1": round(box["cy"] + box["h"] / 2.0, 2),
                }
            )

    frames_dir = workdir / "frames" / stem
    labels_dir = workdir / "labels" / stem
    frames_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    label_texts: list[tuple[str, str]] = []
    represented: set[int] = set()
    blocked_background: list[str] = []
    with Image.open(image_path) as image:
        width, height = image.size
        rgb = image.convert("RGB")
        grid = build_sliding_tiles(
            width=width,
            height=height,
            tile_size=RECIPE.tile_size,
            overlap=RECIPE.tile_overlap,
        )
        for tile in grid.tiles:
            crop = rgb.crop((tile.x0, tile.y0, tile.x1, tile.y1))
            _gray_fill_ignore_regions(crop, tile, ignore_boxes)
            tile_name = f"{stem}_{tile.grid_y}_{tile.grid_x}"
            crop.save(frames_dir / f"{tile_name}.jpg", format="JPEG", quality=JPEG_QUALITY)
            rows = _tile_label_rows(tile, mapped_boxes, represented)
            # An overlapping crop may contain part of a target whose centre
            # is elsewhere. Never teach the network that this is empty.
            if not rows and any(_intersects_tile(tile, b) for b in mapped_boxes):
                blocked_background.append(tile_name)
            if rows:
                text = "\n".join(rows) + "\n"
                (labels_dir / f"{tile_name}.txt").write_text(text, encoding="utf-8")
                label_texts.append((tile_name, text))

    # Ignore sidecar folded into gt_label_sha256: editing ignore boxes
    # changes content_hash and invalidates cached benchmarks (plan 4.5).
    ignore_json = json.dumps(ignore_boxes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (labels_dir / IGNORE_SIDECAR_NAME).write_bytes(ignore_json)
    label_bytes = b"".join(
        f"{tile_name}\n".encode() + text.encode("utf-8") for tile_name, text in sorted(label_texts)
    )
    gt_label_sha256 = hashlib.sha256(label_bytes + b"\0" + ignore_json).hexdigest()

    per_class_count = {name: 0 for name in RECIPE.class_names}
    for index in represented:
        per_class_count[mapped_boxes[index]["class"]] += 1
    box_count = len(represented)

    item = {
        "item_id": stem,
        "source_ref": {
            "bisque_image_id": resource_uniq,
            "frame_stem": stem,
            "source": type(source).__name__,
            "path": str(image_path),
        },
        "content_sha256": sha256_file(image_path),
        "phash": phash64_file(image_path),
        "label_kind": "boxes",
        "gt_label_sha256": gt_label_sha256,
        "label_uri": str(labels_dir),
        "width": int(width),
        "height": int(height),
        "exif_present": exif_present,
        "footprint_geom": footprint_geom,
        "label_stats": {
            "tile_count": len(grid.tiles),
            "labeled_tile_count": len(label_texts),
            "box_count": box_count,
            "skipped_box_count": len(mapped_boxes) - box_count,
            "blocked_background_count": len(blocked_background),
            "per_class_box_count": per_class_count,
        },
        "strata_tags": {
            "class_presence": _class_presence(per_class_count),
            "box_density": _box_density(box_count),
            "site_id": site_id or None,
        },
        "metadata": {
            "gt_layer": layer_name,
            "blocked_background": blocked_background,
            "ignore_boxes": ignore_boxes,
            "unsupported_class_counts": unsupported,
            "frames_uri": str(frames_dir),
        },
    }
    return item, unsupported


def _gray_fill_ignore_regions(
    crop: Image.Image, tile: Tile, ignore_boxes: list[dict[str, Any]]
) -> None:
    """Fill each ignore box's pixels with letterbox gray on the tile BEFORE it
    is saved — train tiles AND gold eval tiles identically (plan 5b). Box→pixel
    expansion rule: round-out (floor mins, ceil maxes)."""
    for box in ignore_boxes:
        x0 = max(math.floor(float(box["x0"])), tile.x0)
        y0 = max(math.floor(float(box["y0"])), tile.y0)
        x1 = min(math.ceil(float(box["x1"])), tile.x1)
        y1 = min(math.ceil(float(box["y1"])), tile.y1)
        if x1 <= x0 or y1 <= y0:
            continue
        crop.paste(GRAY_FILL_RGB, (x0 - tile.x0, y0 - tile.y0, x1 - tile.x0, y1 - tile.y0))


def _intersects_tile(tile: Tile, box: dict[str, Any]) -> bool:
    return bool(
        box["cx"] + box["w"] / 2 > tile.x0
        and box["cx"] - box["w"] / 2 < tile.x1
        and box["cy"] + box["h"] / 2 > tile.y0
        and box["cy"] - box["h"] / 2 < tile.y1
    )


def _tile_label_rows(
    tile: Tile, mapped_boxes: list[dict[str, Any]], represented: set[int] | None = None
) -> list[str]:
    """YOLO-txt rows for boxes whose CENTER falls inside the tile, clipped to
    the tile and normalized. A center in the overlap band labels both tiles —
    every tile is independently labeled, exactly what the trainer sees."""
    rows: list[str] = []
    for index, box in enumerate(mapped_boxes):
        cx, cy = float(box["cx"]), float(box["cy"])
        if not (tile.x0 <= cx < tile.x1 and tile.y0 <= cy < tile.y1):
            continue
        bx0 = max(cx - float(box["w"]) / 2.0, float(tile.x0))
        by0 = max(cy - float(box["h"]) / 2.0, float(tile.y0))
        bx1 = min(cx + float(box["w"]) / 2.0, float(tile.x1))
        by1 = min(cy + float(box["h"]) / 2.0, float(tile.y1))
        if (bx1 - bx0) < 2.0 - 1e-9 or (by1 - by0) < 2.0 - 1e-9:
            continue
        if represented is not None:
            represented.add(index)
        tw, th = float(tile.width), float(tile.height)
        norm_cx = ((bx0 + bx1) / 2.0 - tile.x0) / tw
        norm_cy = ((by0 + by1) / 2.0 - tile.y0) / th
        norm_w = (bx1 - bx0) / tw
        norm_h = (by1 - by0) / th
        rows.append(f"{int(box['class_id'])} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}")
    return rows


def _class_presence(per_class_count: dict[str, int]) -> str:
    has_dog = per_class_count.get(PRAIRIE_DOG, 0) > 0
    has_burrow = per_class_count.get(BURROW, 0) > 0
    if has_dog and has_burrow:
        return "both"
    if has_dog:
        return f"{PRAIRIE_DOG}-only"
    if has_burrow:
        return f"{BURROW}-only"
    return "empty"


def _box_density(box_count: int) -> str:
    if box_count <= 0:
        return "empty"
    if box_count <= 3:
        return "sparse"
    if box_count <= 15:
        return "medium"
    return "dense"
