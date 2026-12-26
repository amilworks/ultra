"""Parity: the limits of the image services must match backend/shared/imaging_limits.json, as those of the Go server do."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ultra_deepagents.imaging import atlas, job, limits, video_export
from ultra_deepagents.imaging.hdf5 import limits as hdf5_limits

_SHARED = Path(__file__).parents[2] / "shared"


def test_limits_match_the_shared_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ULTRA_IMGSVC_PREFER_BIOIO_EXTS", raising=False)
    shared = json.loads((_SHARED / "imaging_limits.json").read_text(encoding="utf-8"))
    del shared["_comment"]
    # What bounds a volume here is its voxels, of four bytes at most, or the bytes of a mask.
    largest_volume = max(4 * atlas.SCALAR_PREVIEW_MAX_VOXELS, atlas.SCALAR_MASK_MAX_BYTES)
    assert largest_volume <= shared.pop("max_scalar_volume_bytes")
    assert shared == {
        "max_tile_edge": limits.MAX_TILE_EDGE,
        "max_composite_channels": limits.MAX_COMPOSITE_CHANNELS,
        "max_video_frames": video_export.MAX_FRAMES,
        "video_frames_per_second": video_export.FRAMES_PER_SECOND,
        "max_video_frame_edge": limits.SCRUB_MAX_DIMENSION,
        "max_video_enhancement_length": video_export.MAX_ENHANCEMENT_LENGTH,
        "max_feature_ids": hdf5_limits.FEATURE_FILTER_MAX_IDS,
        "max_feature_ids_bytes": hdf5_limits.FEATURE_FILTER_MAX_QUERY_BYTES,
        "bioio_extensions": sorted(f".{extension}" for extension in job._prefer_bioio_extensions()),
    }
