"""Parity: the limits of the image services must match backend/shared/imaging_limits.json, as those of the Go server do."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from ultra_deepagents.imaging import atlas, constants, job, video_export
from ultra_deepagents.imaging.hdf5 import limits

_SHARED = Path(__file__).parents[2] / "shared"


def _renders_a_video_of(frames: int) -> bool:
    """The worker checks the length of a video together with the rest of its recipe."""
    cases = json.loads((_SHARED / "video_export_recipes.json").read_text(encoding="utf-8"))["cases"]
    recipe = cases[0]["recipe"]
    recipe["axes"]["Z"] = recipe["source_frame_count"] = frames
    recipe["frame_indices"] = list(range(frames))
    written = json.dumps(recipe, ensure_ascii=False, separators=(",", ":")).encode()
    try:
        video_export._validate_recipe(
            recipe, hashlib.sha256(written).hexdigest(), recipe["resource_id"]
        )
    except video_export.DeterministicDerivativeError:
        return False
    return True


def test_limits_match_the_shared_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ULTRA_IMGSVC_PREFER_BIOIO_EXTS", raising=False)
    shared = json.loads((_SHARED / "imaging_limits.json").read_text(encoding="utf-8"))
    del shared["_comment"]
    frames = shared.pop("max_video_frames")
    assert _renders_a_video_of(frames) and not _renders_a_video_of(frames + 1)
    # What bounds a volume here is its voxels, of four bytes at most, or the bytes of a mask.
    largest_volume = max(4 * atlas.SCALAR_PREVIEW_MAX_VOXELS, atlas.SCALAR_MASK_MAX_BYTES)
    assert largest_volume <= shared.pop("max_scalar_volume_bytes")
    assert shared == {
        "max_tile_edge": constants.MAX_TILE_EDGE,
        "max_composite_channels": constants.MAX_COMPOSITE_CHANNELS,
        "max_feature_ids": limits.FEATURE_FILTER_MAX_IDS,
        "max_feature_ids_bytes": limits.FEATURE_FILTER_MAX_QUERY_BYTES,
        "bioio_extensions": sorted(f".{extension}" for extension in job._prefer_bioio_extensions()),
    }
