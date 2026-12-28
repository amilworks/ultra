"""Which frames may train, validate or test: the review snapshot, the groups of
related frames and the leakage checks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.artifacts import sha256_file
from ultra_deepagents.rarespot.geospatial import haversine_m
from ultra_deepagents.training.phash import PHASH_KERNEL, hamming
from ultra_deepagents.training.rarespot.frames import frame_stem

HELD_OUT_PHASH_HAMMING = 6
DEFAULT_GEO_RADIUS_M = 200.0
# Fine-tune validation holds at least this share of labeled tiles when it can.
VALIDATION_SHARE = 0.1


class LeakageCheckRefused(RuntimeError):  # noqa: N818 - "refusal" is the plan-5e term
    """Fail-closed refusal: the exclusion inventory cannot be trusted (sha or
    pHash-kernel mismatch), so the freeze must not proceed on it."""


def review_manifest(params: dict[str, Any]) -> dict[str, Any]:
    """Verify a control-plane review snapshot and return its rows by frame id.

    Every failure is a ValueError with a message the reviewer can act on. A
    missing or unreadable snapshot (for example after it was cleaned up) never
    surfaces as a raw OSError, KeyError or JSON error.
    """
    try:
        directory = Path(params["frame_source_dir"])
        # Parse the same bytes whose digest was checked.
        raw = (directory / "review-manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != params["review_pool_digest"]:
            raise ValueError("Review snapshot changed. Check the reviews again.")
        frames = json.loads(raw)["frames"]
        result: dict[str, Any] = {}
        for row in frames:
            stem = row["frame_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem) or stem in result:
                raise ValueError("Invalid review source identity")
            if sha256_file(directory / f"{stem}.JPG") != row["source_sha256"]:
                raise ValueError("Review image changed. Check the reviews again.")
            if (
                row.get("label_sha256")
                and sha256_file(directory / f"{stem}.JPG.xml") != row["label_sha256"]
            ):
                raise ValueError("Review labels changed. Check the reviews again.")
            result[stem] = row
    except (OSError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            "The review snapshot is unreadable or no longer available. Check the reviews again."
        ) from exc
    return result


def flight(name: str) -> str:
    match = re.fullmatch(r"(.+)__\d+", frame_stem(Path(name).name))
    return match.group(1).casefold() if match else ""


def related(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.get("content_sha256") and a["content_sha256"] == b.get("content_sha256"):
        return True
    if a.get("flight") and a["flight"] == (b.get("flight") or flight(b.get("frame_stem") or "")):
        return True
    if (
        a.get("phash")
        and b.get("phash")
        and hamming(a["phash"], b["phash"]) < HELD_OUT_PHASH_HAMMING
    ):
        return True
    x, y = _item_center(a), _item_center(b)
    return bool(x and y and haversine_m(*x, *y) <= DEFAULT_GEO_RADIUS_M)


def source_groups(sources: list[dict[str, Any]]) -> dict[str, str]:
    # Connected components keep transitive chains of nearby pictures together.
    parents = list(range(len(sources)))

    def find(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, a in enumerate(sources):
        for j in range(i):
            if find(i) != find(j) and related(a, sources[j]):
                parents[find(i)] = find(j)
    keys: dict[int, str] = {}
    for i, a in enumerate(sources):
        key = a["content_sha256"]
        keys[find(i)] = min(keys.get(find(i), key), key)
    return {a["item_id"]: keys[find(i)] for i, a in enumerate(sources)}


def validation_units(labeled_tiles: dict[str, int], share: float = VALIDATION_SHARE) -> set[str]:
    """Choose validation units by labeled-tile share, not by unit count.

    Smallest units first (ties by key, so a retry picks the same split) until
    at least ``share`` of labeled tiles validate; at least one unit trains. A
    large flight is therefore never the validation set while a small one
    trains, and the shares recorded in manifest.json show the outcome.
    """
    total = sum(labeled_tiles.values())
    validation: set[str] = set()
    held = 0
    for key in sorted(labeled_tiles, key=lambda k: (labeled_tiles[k], k)):
        if held >= share * total or len(validation) == len(labeled_tiles) - 1:
            break
        validation.add(key)
        held += labeled_tiles[key]
    return validation


def split_summary(record: dict[str, Any]) -> dict[str, Any]:
    """The split a fine-tune used, read from its dataset manifest: the unit,
    the share of labeled tiles that validate and the warnings. A manifest
    without ``split_unit`` or ``warnings`` (the older layout) reports None
    and no warnings."""
    labeled = [row["split"] for row in record["rows"] if row["label_sha256"]]
    return {
        "split_unit": record.get("split_unit"),
        "validation_share": round(labeled.count("val") / len(labeled), 4) if labeled else 0.0,
        "warnings": list(record.get("warnings") or []),
    }


def extra_leakage_checks(
    train_pool: list[dict[str, Any]],
    gold_items: list[dict[str, Any]],
    *,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Identity exclusion vs the recovered-train-v0 inventory + the scoped
    geographic guard (``aerial_geospatial_overlap``). Held-out only for the
    geographic/near-dup/identity rules — ``prior_train`` gold measures
    trained-on geography BY DESIGN and is exempt (plan 4.4-5 scope)."""
    params = dict(params or {})
    inventory = _load_verified_inventory(params)

    inventory_stems: set[str] = set()
    for run_stems in (inventory.get("frame_stems") or {}).values():
        inventory_stems.update(str(stem) for stem in run_stems or [])
    tiles = list(inventory.get("tiles") or [])
    for row in tiles:
        stem = str(row.get("stem") or "").strip()
        if stem:
            inventory_stems.add(stem)
    inventory_shas = {str(row.get("content_sha256")) for row in tiles if row.get("content_sha256")}
    inventory_phashes = [str(row["phash"]) for row in tiles if row.get("phash")]
    inventory_centers = [
        center
        for center in (_center_from(entry) for entry in inventory.get("exif_frame_centers") or [])
        if center
    ]

    radius_m = float(params.get("geo_radius_m") or DEFAULT_GEO_RADIUS_M)
    prior_centers = [
        center
        for center in (
            _item_center(item) for item in gold_items if item.get("slice") == "prior_train"
        )
        if center
    ]
    train_centers = [center for center in (_item_center(row) for row in train_pool or []) if center]

    violations: list[dict[str, Any]] = []
    for item in gold_items:
        if str(item.get("slice") or "") != "held_out_test":
            continue  # prior_train is exempt from every rule below
        item_id = str(item.get("item_id") or "")
        stem = _item_stem(item)

        if stem and stem in inventory_stems:
            violations.append(
                _violation(
                    "identity_stem",
                    item_id,
                    f"held_out_test frame stem {stem!r} appears in the trained-on inventory",
                )
            )
        content_sha = str(item.get("content_sha256") or "")
        if content_sha and content_sha in inventory_shas:
            violations.append(
                _violation(
                    "identity_content_sha256",
                    item_id,
                    "held_out_test item content_sha256 matches a trained-on inventory tile",
                )
            )
        item_phash = str(item.get("phash") or "")
        if item_phash:
            near = _nearest_hamming(item_phash, inventory_phashes)
            if near is not None and near < HELD_OUT_PHASH_HAMMING:
                violations.append(
                    _violation(
                        "phash_near_dup",
                        item_id,
                        f"held_out_test item pHash within Hamming {near} (< {HELD_OUT_PHASH_HAMMING}) "
                        "of a trained-on inventory tile",
                    )
                )
        center = _item_center(item)
        if center is not None:
            for other in (*inventory_centers, *prior_centers, *train_centers):
                distance = haversine_m(center[0], center[1], other[0], other[1])
                if distance <= radius_m:
                    violations.append(
                        _violation(
                            "aerial_geospatial_overlap",
                            item_id,
                            f"held_out_test frame center within {distance:.1f}m "
                            f"(radius {radius_m:.0f}m) of prior/trained-on geography",
                        )
                    )
                    break
    return violations


def _load_verified_inventory(params: dict[str, Any]) -> dict[str, Any]:
    """Verify sha BEFORE consuming (WORM is a mount convention, not an
    integrity check) and refuse cross-kernel pHash comparison (plan 5e)."""
    uri = str(params.get("exclusion_inventory_uri") or "").strip()
    expected_sha = str(params.get("inventory_sha256") or "").strip().lower()
    if not uri or not expected_sha:
        raise LeakageCheckRefused(
            "exclusion inventory not configured (params.exclusion_inventory_uri + "
            "params.inventory_sha256 are required) - refusing to freeze without the "
            "trained-on identity list"
        )
    raw = Path(uri).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha:
        raise LeakageCheckRefused(
            f"exclusion inventory sha mismatch: expected {expected_sha}, file is {actual_sha}"
        )
    inventory: dict[str, Any] = json.loads(raw.decode("utf-8"))
    kernel = str(inventory.get("phash_kernel") or "")
    if kernel != PHASH_KERNEL:
        raise LeakageCheckRefused(
            f"pHash kernel mismatch: inventory={kernel!r} local={PHASH_KERNEL!r} - "
            "cross-kernel Hamming comparisons are meaningless"
        )
    return inventory


def _violation(check: str, item_id: str, reason: str) -> dict[str, Any]:
    return {
        "check": check,
        "defense": "aerial_geospatial_overlap",
        "item_id": item_id,
        "reason": reason,
    }


def _item_stem(item: dict[str, Any]) -> str:
    source_ref = item.get("source_ref") or {}
    return str(source_ref.get("frame_stem") or item.get("item_id") or "").strip()


def _item_center(item: dict[str, Any]) -> tuple[float, float] | None:
    geom = item.get("footprint_geom") or (item.get("metadata") or {}).get("footprint_geom") or {}
    return _center_from(geom)


def _center_from(entry: Any) -> tuple[float, float] | None:
    if not isinstance(entry, dict):
        return None
    lat = entry.get("center_lat", entry.get("lat"))
    lon = entry.get("center_lon", entry.get("lon"))
    if lat is None or lon is None:
        return None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def _nearest_hamming(phash: str, candidates: list[str]) -> int | None:
    best: int | None = None
    for candidate in candidates:
        try:
            distance = hamming(phash, candidate)
        except ValueError:
            continue
        if best is None or distance < best:
            best = distance
            if best == 0:
                break
    return best
