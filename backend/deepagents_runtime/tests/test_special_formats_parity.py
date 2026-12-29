"""Parity: the Python special-format registry must match backend/shared/special_formats.json
(the canonical spec the Go registry also mirrors), and answer the same for the folders in
special_formats_cases.json."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ultra_deepagents.imaging.special_formats import (
    SPECIAL_FORMATS,
    DirMarker,
    detect_by_dir,
    detect_by_name,
)

_SHARED = os.path.join(os.path.dirname(__file__), "..", "..", "shared")


def _shared(name: str) -> dict:
    with open(os.path.join(_SHARED, name), encoding="utf-8") as fh:
        return json.load(fh)


def _dir_markers(spec: dict) -> tuple[tuple[DirMarker, ...], ...]:
    return tuple(
        tuple(
            DirMarker(**{**marker, "needs_list_at": tuple(marker.get("needs_list_at", ()))})
            for marker in markers
        )
        for markers in spec.get("dir_markers", [])
    )


def test_python_registry_matches_shared_json():
    shared = {f["id"]: f for f in _shared("special_formats.json")["formats"]}
    ours = {sf.id: sf for sf in SPECIAL_FORMATS}
    assert set(ours) == set(shared), "registry ids drifted from special_formats.json"
    for fid, sf in ours.items():
        spec = shared[fid]
        assert list(sf.extensions) == list(spec["extensions"]), fid
        assert sf.shape == spec["shape"], fid
        assert sf.dir_markers == _dir_markers(spec), fid
        assert sf.serve == spec["serve"], fid
        assert sf.resource_kind == spec.get("resource_kind", ""), fid


def test_detect_ome_zarr_by_name():
    assert detect_by_name("scan.ome.zarr").id == "ome-zarr"
    assert detect_by_name("scan.zarr").id == "ome-zarr"
    assert detect_by_name("scan.zarr_3").id == "ome-zarr"  # series-suffixed
    assert detect_by_name("scan.tif") is None


@pytest.mark.parametrize(
    "folder", _shared("special_formats_cases.json")["folders"], ids=lambda folder: folder["name"]
)
def test_detect_by_dir(folder, tmp_path):
    for name, content in folder["files"].items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content))

    found = detect_by_dir(str(tmp_path))
    assert (found.id if found else None) == folder["format"]

    # The ngff service draws the thumbnails, so its reader has to say the same of the picture.
    if "zarr.json" in folder["files"]:
        reader = pytest.importorskip("ultra_deepagents.ngff.reader")
        try:
            drawn = reader.is_ome_zarr(str(tmp_path / folder.get("picture", "")))
        except reader.NgffError:
            drawn = False
        assert (found is not None) == drawn


def test_detect_by_dir_reads_only_a_small_regular_file(tmp_path):
    reader = pytest.importorskip("ultra_deepagents.ngff.reader")
    limit = SPECIAL_FORMATS[0].dir_markers[1][0].max_bytes
    assert limit == reader._MAX_METADATA_JSON_BYTES

    folder = tmp_path / "store"
    folder.mkdir()
    text = '{"attributes": {"ome": {"multiscales": [{}]}}}'
    for size, counts in ((limit, True), (limit + 1, False)):
        (folder / "zarr.json").write_text(text.ljust(size))
        assert (detect_by_dir(str(folder)) is not None) == counts, size

    linked = tmp_path / "linked"
    linked.mkdir()
    (tmp_path / "elsewhere.json").write_text(text)
    (linked / "zarr.json").symlink_to(tmp_path / "elsewhere.json")
    assert detect_by_dir(str(linked)) is None


def test_detect_by_dir_survives_deep_nesting(tmp_path):
    (tmp_path / "zarr.json").write_text('{"attributes": ' + "[" * 100_000 + "]" * 100_000 + "}")
    assert detect_by_dir(str(tmp_path)) is None
