"""RareSpot adapter tests — real test-prairie fixtures, no network, no torch.

Materialization runs against one real GT frame (EnrNE_Day2_Run1__0211: the
frame that carries ONLY the gt2 layer, with 6 prairie_dog_in_burrow boxes);
the leakage checks run against a mini inventory the test writes itself; the
two-pass kernel is exercised through its pure functions (parse/match/assemble)
with synthetic inputs.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import platform
import threading
import xml.etree.ElementTree as ET
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import takewhile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml
from ultra_deepagents.rarespot.tiling import build_sliding_tiles
from ultra_deepagents.training.adapters import MaterializeContext, TrainContext
from ultra_deepagents.training.gt2_census import layer_boxes, select_gt_layer
from ultra_deepagents.training.phash import PHASH_KERNEL
from ultra_deepagents.training.rarespot import evaluate as evaluate_module
from ultra_deepagents.training.rarespot import finetune as finetune_module
from ultra_deepagents.training.rarespot.adapter import RareSpotAdapter
from ultra_deepagents.training.rarespot.evaluate import yolov5_revision
from ultra_deepagents.training.rarespot.finetune import (
    HYP_PATH,
    assemble_finetune_dataset,
    build_finetune_command,
)
from ultra_deepagents.training.rarespot.frames import (
    BisqueFrameSource,
    LocalDirectoryFrameSource,
    resolve_frame_source,
)
from ultra_deepagents.training.rarespot.metrics import (
    assemble_detection_metrics,
    match_operating_point,
    parse_runtime,
    parse_val_output,
)
from ultra_deepagents.training.rarespot.splits import LeakageCheckRefused
from ultra_deepagents.training.rarespot.tiles import GRAY_FILL_RGB, reconcile_class

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_PRAIRIE = REPO_ROOT / "test-prairie"
FRAME = "EnrNE_Day2_Run1__0211"

# The survey frames are not in the repository; everything else runs without them.
needs_survey_frames = pytest.mark.skipif(
    not (TEST_PRAIRIE / f"{FRAME}.JPG").is_file(),
    reason="test-prairie fixtures not present",
)


def _gt2_counts() -> Counter:
    root = ET.parse(TEST_PRAIRIE / f"{FRAME}.JPG.xml").getroot()
    _, layer = select_gt_layer(root)
    return Counter(box["class"] for box in layer_boxes(layer))


def _gt2_pdib_boxes() -> list[dict]:
    root = ET.parse(TEST_PRAIRIE / f"{FRAME}.JPG.xml").getroot()
    _, layer = select_gt_layer(root)
    return [box for box in layer_boxes(layer) if box["class"] == "prairie_dog_in_burrow"]


@pytest.fixture(scope="module")
def materialized(tmp_path_factory) -> tuple[dict, Path]:
    source_root = tmp_path_factory.mktemp("frames")
    for suffix in (".JPG", ".JPG.xml"):
        os.symlink(TEST_PRAIRIE / f"{FRAME}{suffix}", source_root / f"{FRAME}{suffix}")
    workdir = tmp_path_factory.mktemp("workdir")
    adapter = RareSpotAdapter()
    ctx = MaterializeContext(
        purpose="gold_cut",
        params={"frame_source_dir": str(source_root), "site_id": "EnrNE"},
        workdir=workdir,
    )
    return adapter.materialize_dataset(ctx), workdir


# -------------------------------------------------------------- frame source


@needs_survey_frames
def test_local_directory_frame_source_lists_gt_frames() -> None:
    source = LocalDirectoryFrameSource(TEST_PRAIRIE)
    frames = source.list_frames()
    assert FRAME in frames
    assert "test_no_gt" not in frames  # no XML, no frame
    image_path, xml_path = source.fetch(FRAME)
    assert image_path.name == f"{FRAME}.JPG"
    assert xml_path.name == f"{FRAME}.JPG.xml"


# ------------------------------------------------------- bisque frame source

BISQUE_ENV_NAMES = (
    "ULTRA_TRAINING_BISQUE_ROOT_URL",
    "ULTRA_CONTROL_BISQUE_ROOT_URL",
    "ULTRA_TRAINING_BISQUE_USERNAME",
    "ULTRA_CONTROL_BISQUE_USERNAME",
    "ULTRA_TRAINING_BISQUE_PASSWORD",
    "ULTRA_CONTROL_BISQUE_PASSWORD",
    "ULTRA_TRAINING_BISQUE_DATASET",
    "ULTRA_TRAINING_BISQUE_TAG_QUERY",
    "ULTRA_TRAINING_BISQUE_CACHE_DIR",
)
BISQUE_BASIC_AUTH = "Basic " + base64.b64encode(b"goldgate:hunter2").decode("ascii")
FAKE_JPEG = b"\xff\xd8\xff\xe0goldgate-fake-jpeg\xff\xd9"


class _BisqueHTTPServer(ThreadingHTTPServer):
    """Serves canned BisQue-shaped XML keyed by EXACT path?query strings; every
    request (path + Authorization header) is recorded for server-side asserts."""

    def __init__(self, address) -> None:  # noqa: ANN001 - handler pinned below
        super().__init__(address, _BisqueHTTPHandler)
        self.routes: dict[str, bytes] = {}
        self.requests: list[tuple[str, str]] = []
        self.force_status: int | None = None

    @property
    def root_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def request_paths(self) -> list[str]:
        return [path for path, _ in self.requests]


class _BisqueHTTPHandler(BaseHTTPRequestHandler):
    server: _BisqueHTTPServer

    def do_GET(self) -> None:  # noqa: N802 - http.server contract
        self.server.requests.append((self.path, self.headers.get("Authorization") or ""))
        if self.server.force_status is not None:
            self.send_response(self.server.force_status)
            self.end_headers()
            return
        body = self.server.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # noqa: ANN002 - silence test noise
        pass


@pytest.fixture()
def bisque_server(monkeypatch):
    # Hermetic: a developer's real BisQue env must not leak into the canned pool.
    for name in BISQUE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    server = _BisqueHTTPServer(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _bisque_source(server: _BisqueHTTPServer, cache_dir: Path, **kwargs) -> BisqueFrameSource:
    return BisqueFrameSource(
        root_url=server.root_url,
        username="goldgate",
        password="hunter2",
        cache_dir=cache_dir,
        **kwargs,
    )


def _image_xml(root_url: str, uniq: str, name: str, layer: str) -> bytes:
    return (
        f'<image resource_uniq="{uniq}" name="{name}" uri="{root_url}/data_service/{uniq}">'
        f'<tag name="filename" value="{name}"/>'
        f'<gobject name="{layer}"><gobject name="prairie_dog">'
        '<rectangle><vertex index="0" x="10.0" y="20.0"/><vertex index="1" x="42.0" y="52.0"/>'
        "</rectangle></gobject></gobject></image>"
    ).encode()


def _seed_default_pool(server: _BisqueHTTPServer) -> list[str]:
    """Two-member Prairie_Dog_Active_Learning pool: 0210 gt2-reviewed, 0299 only
    an unreviewed ' testing' layer. Returns the exact expected list_frames()
    request sequence (paths + query strings pinned)."""
    root = server.root_url
    search = (
        "/data_service/dataset/?query=Prairie_Dog_Active_Learning&wpublic=owner%2Cshared&limit=100"
    )
    server.routes[search] = (
        f'<resource uri="{root}/data_service/dataset">'
        f'<dataset name="Prairie_Dog_Active_Learning" resource_uniq="00-DS" '
        f'uri="{root}/data_service/00-DS"/></resource>'
    ).encode()
    server.routes["/data_service/00-DS?view=deep"] = (
        f'<dataset name="Prairie_Dog_Active_Learning" resource_uniq="00-DS" '
        f'uri="{root}/data_service/00-DS">'
        f'<value index="0" type="object">{root}/data_service/00-IMG1</value>'
        f'<value index="1" type="object">{root}/data_service/00-IMG2</value>'
        "</dataset>"
    ).encode()
    server.routes["/data_service/00-IMG1?view=deep"] = _image_xml(
        root, "00-IMG1", "EnrNE_Day2_Run1__0210.JPG", "gt2"
    )
    server.routes["/data_service/00-IMG2?view=deep"] = _image_xml(
        root, "00-IMG2", "EnrNE_Day2_Run1__0299.JPG", " testing"
    )
    server.routes["/blob_service/00-IMG1"] = FAKE_JPEG
    return [
        search,
        "/data_service/00-DS?view=deep",
        "/data_service/00-IMG1?view=deep",
        "/data_service/00-IMG2?view=deep",
    ]


def test_bisque_frame_source_requires_config_at_construction(monkeypatch) -> None:
    for name in BISQUE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="root URL"):
        BisqueFrameSource(username="u", password="p")
    with pytest.raises(ValueError, match="credentials"):
        BisqueFrameSource(root_url="https://bisque.example.edu")
    with pytest.raises(ValueError, match="credentials"):
        BisqueFrameSource(root_url="https://bisque.example.edu", username="u")


def test_bisque_frame_source_env_fallbacks(monkeypatch, tmp_path) -> None:
    for name in BISQUE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ULTRA_CONTROL_BISQUE_ROOT_URL", "https://bisque.example.edu/")
    monkeypatch.setenv("ULTRA_CONTROL_BISQUE_USERNAME", "fleet")
    monkeypatch.setenv("ULTRA_CONTROL_BISQUE_PASSWORD", "secret")
    monkeypatch.setenv("ULTRA_TRAINING_BISQUE_CACHE_DIR", str(tmp_path / "cache"))
    source = BisqueFrameSource()  # construction is offline: no requests yet
    assert source._root_url == "https://bisque.example.edu"
    assert source._cache_dir == tmp_path / "cache"
    assert source._cache_dir.is_dir()
    # The TRAINING pair outranks the CONTROL pair.
    monkeypatch.setenv("ULTRA_TRAINING_BISQUE_ROOT_URL", "https://training.example.edu")
    assert BisqueFrameSource()._root_url == "https://training.example.edu"


def test_bisque_list_frames_returns_gt2_reviewed_stems(bisque_server, tmp_path) -> None:
    expected_paths = _seed_default_pool(bisque_server)
    source = _bisque_source(bisque_server, tmp_path)
    assert source.list_frames() == ["EnrNE_Day2_Run1__0210"]
    # Server-side pin: EXACT paths + query strings, in order, all Basic-authed.
    assert bisque_server.request_paths == expected_paths
    assert all(auth == BISQUE_BASIC_AUTH for _, auth in bisque_server.requests)
    # The unreviewed frame is excluded from the pool but still fetchable.
    unreviewed_xml = tmp_path / "EnrNE_Day2_Run1__0299.JPG.xml"
    assert unreviewed_xml.is_file()


def test_bisque_fetch_round_trip_writes_image_and_xml(bisque_server, tmp_path) -> None:
    expected_paths = _seed_default_pool(bisque_server)
    source = _bisque_source(bisque_server, tmp_path)
    image_path, xml_path = source.fetch("EnrNE_Day2_Run1__0210")
    assert image_path == tmp_path / "EnrNE_Day2_Run1__0210.JPG"
    assert xml_path == tmp_path / "EnrNE_Day2_Run1__0210.JPG.xml"
    assert image_path.read_bytes() == FAKE_JPEG
    # The cached XML must work IDENTICALLY to the local-directory path:
    # <image> root, resource_uniq attr, manifest GT layer selectable.
    root = ET.parse(xml_path).getroot()
    assert root.tag == "image"
    assert root.get("resource_uniq") == "00-IMG1"
    layer_name, layer = select_gt_layer(root)
    assert layer_name == "gt2"
    assert len(layer_boxes(layer)) == 1
    assert bisque_server.request_paths == [*expected_paths, "/blob_service/00-IMG1"]
    # Second fetch reuses the cached bytes (uniq marker match): no new requests.
    source.fetch("EnrNE_Day2_Run1__0210")
    assert bisque_server.request_paths == [*expected_paths, "/blob_service/00-IMG1"]


def test_bisque_fetch_unknown_stem_raises(bisque_server, tmp_path) -> None:
    _seed_default_pool(bisque_server)
    source = _bisque_source(bisque_server, tmp_path)
    with pytest.raises(FileNotFoundError, match="nope"):
        source.fetch("nope")


def test_bisque_tag_query_route_paginates_to_exhaustion(
    bisque_server, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(BisqueFrameSource, "PAGE_LIMIT", 2)
    root = bisque_server.root_url
    page1 = "/data_service/image/?tag_query=gt2&wpublic=owner%2Cshared&limit=2"
    page2 = "/data_service/image/?tag_query=gt2&wpublic=owner%2Cshared&limit=2&offset=2"
    listing = '<image resource_uniq="{u}" name="{n}.JPG" uri="{r}/data_service/{u}"/>'
    bisque_server.routes[page1] = (
        f'<resource uri="{root}/data_service/image">'
        + listing.format(u="00-A", n="frame_a", r=root)
        + listing.format(u="00-B", n="frame_b", r=root)
        + "</resource>"
    ).encode()
    bisque_server.routes[page2] = (
        f'<resource uri="{root}/data_service/image">'
        + listing.format(u="00-C", n="frame_c", r=root)
        + "</resource>"
    ).encode()
    for uniq, name in (("00-A", "frame_a"), ("00-B", "frame_b"), ("00-C", "frame_c")):
        bisque_server.routes[f"/data_service/{uniq}?view=deep"] = _image_xml(
            root, uniq, f"{name}.JPG", "gt2"
        )
    source = _bisque_source(bisque_server, tmp_path, tag_query="gt2")
    assert source.list_frames() == ["frame_a", "frame_b", "frame_c"]
    assert bisque_server.request_paths == [
        page1,
        page2,
        "/data_service/00-A?view=deep",
        "/data_service/00-B?view=deep",
        "/data_service/00-C?view=deep",
    ]


def test_bisque_401_maps_to_a_clear_credential_error(bisque_server, tmp_path) -> None:
    bisque_server.force_status = 401
    source = _bisque_source(bisque_server, tmp_path)
    with pytest.raises(RuntimeError, match="credentials"):
        source.list_frames()


def test_resolve_frame_source_routes_bisque_with_params(monkeypatch, tmp_path) -> None:
    for name in BISQUE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ULTRA_TRAINING_BISQUE_ROOT_URL", "https://bisque.example.edu")
    monkeypatch.setenv("ULTRA_TRAINING_BISQUE_USERNAME", "fleet")
    monkeypatch.setenv("ULTRA_TRAINING_BISQUE_PASSWORD", "secret")
    ctx = MaterializeContext(
        purpose="sync",
        params={"frame_source": "bisque", "frame_source_dir": str(tmp_path / "cache")},
        workdir=tmp_path,
    )
    source = resolve_frame_source(ctx)
    assert isinstance(source, BisqueFrameSource)
    assert source._cache_dir == tmp_path / "cache"


# ------------------------------------------------------------ materialization


@needs_survey_frames
def test_materialize_emits_standard_item_with_exif_and_identity(materialized) -> None:
    manifest, _ = materialized
    assert manifest["model_key"] == "yolov5_rarespot"
    assert manifest["purpose"] == "gold_cut"
    assert manifest["tile_spec"] == {"tile_size": 512, "overlap": 0.25, "stride": 384}
    items = manifest["items"]
    assert len(items) == 1
    item = items[0]
    assert item["item_id"] == FRAME
    assert item["label_kind"] == "boxes"
    assert item["width"] == 6000 and item["height"] == 4000
    # EXIF extracted BEFORE tiling (step 1a): GPS present on the source frame.
    assert item["exif_present"] is True
    geom = item["footprint_geom"]
    assert 47.0 < geom["center_lat"] < 48.0
    assert -108.0 < geom["center_lon"] < -107.0
    assert geom["alt_msl"] is not None and geom["alt_msl"] > 700
    assert geom["footprint_polygon"] is None and geom["agl_m"] is None
    # Identity: sha256 + pHash per frame.
    assert len(item["content_sha256"]) == 64
    assert len(item["gt_label_sha256"]) == 64
    assert len(item["phash"]) == 16
    int(item["phash"], 16)
    # source_ref carries the BisQue resource_uniq parsed from the GObject XML.
    assert item["source_ref"]["bisque_image_id"].startswith("00-")
    assert item["source_ref"]["frame_stem"] == FRAME


@needs_survey_frames
def test_materialize_selects_gt2_and_matches_census_counts(materialized) -> None:
    manifest, _ = materialized
    item = manifest["items"][0]
    assert item["metadata"]["gt_layer"] == "gt2"
    expected = _gt2_counts()
    per_class = item["label_stats"]["per_class_box_count"]
    assert per_class["prairie_dog"] == expected["prairie_dog"]
    assert per_class["burrow"] == expected["burrow"]
    assert item["label_stats"]["box_count"] == expected["prairie_dog"] + expected["burrow"]
    # pdib is counted with its disposition, never as a label.
    pdib = manifest["unsupported_class_counts"]["prairie_dog_in_burrow"]
    assert pdib == {"count": expected["prairie_dog_in_burrow"], "disposition": "ignore"}
    assert len(item["metadata"]["ignore_boxes"]) == expected["prairie_dog_in_burrow"]


@needs_survey_frames
def test_materialize_tiles_full_frame_and_labels_only_model_classes(materialized) -> None:
    manifest, workdir = materialized
    item = manifest["items"][0]
    grid = build_sliding_tiles(width=6000, height=4000, tile_size=512, overlap=0.25)
    assert item["label_stats"]["tile_count"] == len(grid.tiles)
    frames_dir = workdir / "frames" / FRAME
    assert len(list(frames_dir.glob("*.jpg"))) == len(grid.tiles)
    labels_dir = Path(item["label_uri"])
    label_files = sorted(labels_dir.glob("*.txt"))
    assert label_files, "the GT frame must produce labeled tiles"
    class_ids = set()
    for label_file in label_files:
        for line in label_file.read_text().splitlines():
            class_ids.add(int(line.split()[0]))
    assert class_ids <= {0, 1}  # nc=2; no third class ever reaches the trainer


@needs_survey_frames
def test_pdib_boxes_became_gray_ignore_regions_with_no_label_rows(materialized) -> None:
    from PIL import Image

    manifest, workdir = materialized
    item = manifest["items"][0]
    grid = build_sliding_tiles(width=6000, height=4000, tile_size=512, overlap=0.25)
    pdib_boxes = _gt2_pdib_boxes()
    assert pdib_boxes
    checked = 0
    for box in pdib_boxes:
        cx, cy = box["cx"], box["cy"]
        tile = next(
            (
                candidate
                for candidate in grid.tiles
                if candidate.x0 + 4 <= cx < candidate.x1 - 4
                and candidate.y0 + 4 <= cy < candidate.y1 - 4
            ),
            None,
        )
        if tile is None:
            continue
        checked += 1
        tile_name = f"{FRAME}_{tile.grid_y}_{tile.grid_x}"
        with Image.open(workdir / "frames" / FRAME / f"{tile_name}.jpg") as tile_image:
            pixel = tile_image.convert("RGB").getpixel((int(cx) - tile.x0, int(cy) - tile.y0))
        # JPEG q95 ringing tolerance around the exact letterbox gray fill.
        assert all(abs(channel - fill) <= 8 for channel, fill in zip(pixel, GRAY_FILL_RGB)), (
            f"pdib box at ({cx:.0f},{cy:.0f}) was not gray-filled on {tile_name}: {pixel}"
        )
        # No label row was emitted for the ignore box.
        label_path = Path(item["label_uri"]) / f"{tile_name}.txt"
        if label_path.is_file():
            for line in label_path.read_text().splitlines():
                parts = line.split()
                row_cx = float(parts[1]) * tile.width + tile.x0
                row_cy = float(parts[2]) * tile.height + tile.y0
                assert not (abs(row_cx - cx) < 4 and abs(row_cy - cy) < 4), (
                    f"ignore box leaked a label row on {tile_name}"
                )
    assert checked > 0, "no pdib box landed strictly inside a tile - fixture assumption broke"


@needs_survey_frames
def test_ignore_sidecar_is_folded_into_gt_label_sha(materialized) -> None:
    manifest, _ = materialized
    item = manifest["items"][0]
    labels_dir = Path(item["label_uri"])
    sidecar = labels_dir / "ignore_boxes.json"
    assert sidecar.is_file()
    ignore_json = sidecar.read_bytes()
    label_bytes = b"".join(
        f"{path.stem}\n".encode() + path.read_bytes() for path in sorted(labels_dir.glob("*.txt"))
    )
    expected = hashlib.sha256(label_bytes + b"\0" + ignore_json).hexdigest()
    assert item["gt_label_sha256"] == expected


def test_taxonomy_reconcile_trims_and_maps() -> None:
    assert reconcile_class(" prairie_dog ") == ("prairie_dog", "map")
    assert reconcile_class("burrow") == ("burrow", "map")
    assert reconcile_class(" prairie_dog_in_burrow") == ("prairie_dog_in_burrow", "ignore")
    assert reconcile_class("coyote") == ("coyote", "dropped")


# -------------------------------------------------------------- leakage extras


def _write_inventory(tmp_path: Path, *, kernel: str = PHASH_KERNEL) -> tuple[str, str]:
    inventory = {
        "corpus": "recovered-train-v0",
        "phash_kernel": kernel,
        "frame_stems": {"run1_tiles": ["frameA"], "run2_tiles": []},
        "tiles": [
            {
                "relpath": "images/run1_tiles/frameA_0_0.jpg",
                "run": "run1_tiles",
                "stem": "frameA",
                "content_sha256": "c" * 64,
                "phash": "0000000000000000",
                "label_sha256": None,
                "per_class_box_count": {},
            }
        ],
        "exif_frame_centers": [{"stem": "frameA", "lat": 47.7520, "lon": -107.7670}],
    }
    path = tmp_path / "inventory.json"
    raw = json.dumps(inventory, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def _gold_item(
    item_id: str,
    *,
    slice_name: str,
    phash: str = "ffffffffffffffff",
    sha: str = "d" * 64,
    center=None,
) -> dict:
    item = {
        "item_id": item_id,
        "slice": slice_name,
        "source_ref": {"frame_stem": item_id},
        "content_sha256": sha,
        "gt_label_sha256": "e" * 64,
        "phash": phash,
    }
    if center is not None:
        item["footprint_geom"] = {"center_lat": center[0], "center_lon": center[1]}
    return item


def test_leakage_stem_identity_violates_held_out_but_exempts_prior(tmp_path) -> None:
    uri, sha = _write_inventory(tmp_path)
    adapter = RareSpotAdapter()
    params = {"exclusion_inventory_uri": uri, "inventory_sha256": sha}
    held_out = adapter.extra_leakage_checks(
        [], [_gold_item("frameA", slice_name="held_out_test")], params=params
    )
    assert any(violation["check"] == "identity_stem" for violation in held_out)
    prior = adapter.extra_leakage_checks(
        [], [_gold_item("frameA", slice_name="prior_train")], params=params
    )
    assert prior == []


def test_leakage_content_sha_identity(tmp_path) -> None:
    uri, sha = _write_inventory(tmp_path)
    adapter = RareSpotAdapter()
    params = {"exclusion_inventory_uri": uri, "inventory_sha256": sha}
    violations = adapter.extra_leakage_checks(
        [], [_gold_item("fresh", slice_name="held_out_test", sha="c" * 64)], params=params
    )
    assert any(violation["check"] == "identity_content_sha256" for violation in violations)


def test_leakage_phash_near_dup_held_out_only(tmp_path) -> None:
    uri, sha = _write_inventory(tmp_path)
    adapter = RareSpotAdapter()
    params = {"exclusion_inventory_uri": uri, "inventory_sha256": sha}
    near = "0000000000000003"  # Hamming 2 from the inventory tile
    violations = adapter.extra_leakage_checks(
        [], [_gold_item("fresh", slice_name="held_out_test", phash=near)], params=params
    )
    assert any(violation["check"] == "phash_near_dup" for violation in violations)
    assert (
        adapter.extra_leakage_checks(
            [], [_gold_item("fresh", slice_name="prior_train", phash=near)], params=params
        )
        == []
    )
    far = adapter.extra_leakage_checks(
        [],
        [_gold_item("fresh", slice_name="held_out_test", phash="ffffffffffffffff")],
        params=params,
    )
    assert far == []


def test_leakage_geo_radius_against_inventory_and_prior_gold(tmp_path) -> None:
    uri, sha = _write_inventory(tmp_path)
    adapter = RareSpotAdapter()
    params = {"exclusion_inventory_uri": uri, "inventory_sha256": sha, "geo_radius_m": 200}
    # ~11m from the inventory EXIF center -> violation.
    close = adapter.extra_leakage_checks(
        [],
        [_gold_item("fresh", slice_name="held_out_test", center=(47.7521, -107.7670))],
        params=params,
    )
    assert any(violation["check"] == "aerial_geospatial_overlap" for violation in close)
    # ~100km away -> clean.
    far = adapter.extra_leakage_checks(
        [], [_gold_item("fresh", slice_name="held_out_test", center=(48.5, -106.5))], params=params
    )
    assert far == []
    # Within the radius of a prior_train GOLD center (no inventory center near).
    items = [
        _gold_item("prior", slice_name="prior_train", center=(48.5000, -106.5000)),
        _gold_item("candidate", slice_name="held_out_test", center=(48.5005, -106.5000)),  # ~55m
    ]
    mixed = adapter.extra_leakage_checks([], items, params=params)
    assert any(
        violation["check"] == "aerial_geospatial_overlap" and violation["item_id"] == "candidate"
        for violation in mixed
    )


def test_leakage_refuses_kernel_mismatch(tmp_path) -> None:
    uri, sha = _write_inventory(tmp_path, kernel="phash64/other-kernel@9/params")
    adapter = RareSpotAdapter()
    with pytest.raises(LeakageCheckRefused, match="kernel mismatch"):
        adapter.extra_leakage_checks(
            [],
            [_gold_item("fresh", slice_name="held_out_test")],
            params={"exclusion_inventory_uri": uri, "inventory_sha256": sha},
        )


def test_leakage_refuses_sha_mismatch(tmp_path) -> None:
    uri, _ = _write_inventory(tmp_path)
    adapter = RareSpotAdapter()
    with pytest.raises(LeakageCheckRefused, match="sha mismatch"):
        adapter.extra_leakage_checks(
            [],
            [_gold_item("fresh", slice_name="held_out_test")],
            params={"exclusion_inventory_uri": uri, "inventory_sha256": "0" * 64},
        )


def test_leakage_refuses_missing_inventory_config() -> None:
    adapter = RareSpotAdapter()
    with pytest.raises(LeakageCheckRefused, match="not configured"):
        adapter.extra_leakage_checks(
            [], [_gold_item("fresh", slice_name="held_out_test")], params={}
        )


# ---------------------------------------------------------- two-pass (pure)


VAL_OUTPUT = """
val: data=/tmp/gold.yaml, weights=['w.pt'], conf_thres=0.001
                 Class     Images     Labels          P          R     mAP@.5 mAP@.5:.95
                   all        176         29      0.905      0.897      0.937      0.554
           prairie_dog        176         10        0.9        0.9       0.95        0.6
                burrow        176         19       0.91       0.89       0.92       0.51
Speed: 0.2ms pre-process, 5.1ms inference, 1.0ms NMS per image
"""


def test_parse_val_output_reads_the_vendored_table() -> None:
    parsed = parse_val_output(VAL_OUTPUT, class_names=["prairie_dog", "burrow"])
    assert parsed["map50"] == pytest.approx(0.937)
    assert parsed["map50_95"] == pytest.approx(0.554)
    assert parsed["labels"] == 29
    assert parsed["per_class"]["prairie_dog"]["ap50"] == pytest.approx(0.95)
    assert parsed["per_class"]["burrow"]["label_count"] == 19
    # max-F1 P/R are recorded under explicit names, never as op-point numbers.
    assert parsed["per_class"]["burrow"]["precision_max_f1"] == pytest.approx(0.91)
    with pytest.raises(ValueError, match="no 'all' summary row"):
        parse_val_output("garbage\n", class_names=["prairie_dog", "burrow"])


def test_match_operating_point_counts_tp_fp_fn_and_empty_frames() -> None:
    gt = {
        "s/tile_a": [{"class_id": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2, "confidence": None}],
        "s/tile_empty": [],
    }
    preds = {
        "s/tile_a": [
            {"class_id": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2, "confidence": 0.9},  # tp
            {
                "class_id": 1,
                "cx": 0.1,
                "cy": 0.1,
                "w": 0.1,
                "h": 0.1,
                "confidence": 0.6,
            },  # fp (burrow)
        ],
        "s/tile_empty": [
            {
                "class_id": 0,
                "cx": 0.3,
                "cy": 0.3,
                "w": 0.1,
                "h": 0.1,
                "confidence": 0.5,
            },  # fp on empty
        ],
    }
    result = match_operating_point(
        gt_by_tile=gt, pred_by_tile=preds, class_names=["prairie_dog", "burrow"], iou_threshold=0.5
    )
    dog = result["per_class"]["prairie_dog"]
    assert (dog["tp"], dog["fp"], dog["fn"]) == (1, 1, 0)
    assert dog["predicted_count"] == 2
    assert dog["label_count"] == 1
    burrow = result["per_class"]["burrow"]
    assert (burrow["tp"], burrow["fp"], burrow["fn"]) == (0, 1, 0)
    assert result["empty_frame_count"] == 1
    assert result["fp_per_empty_frame"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1 / 3)


def test_assemble_detection_metrics_empty_held_out_contract() -> None:
    """Plan 7.3 emission contract: per_slice.held_out_test is ALWAYS present —
    label_count 0 with null metric values, never an omitted key — and the
    per-class predicted_count/label_count keys are always present (conv. 3)."""
    metrics = assemble_detection_metrics(
        class_names=["prairie_dog", "burrow"],
        slices={
            "prior_train": {
                "label_count": 29,
                "per_class_label_count": {"prairie_dog": 10, "burrow": 19},
            },
            "held_out_test": {"label_count": 0},
        },
        pass1_by_slice={
            "prior_train": {
                "map50": 0.9,
                "map50_95": 0.55,
                "per_class": {
                    "prairie_dog": {"ap50": 0.95, "ap50_95": 0.6, "label_count": 10},
                    "burrow": {"ap50": 0.85, "ap50_95": 0.5, "label_count": 19},
                },
            }
        },
        op_metrics={
            "precision": 0.9,
            "recall": 0.88,
            "fp_per_empty_frame": 0.02,
            "per_class": {
                "prairie_dog": {
                    "predicted_count": 11,
                    "label_count": 10,
                    "precision": 0.91,
                    "recall": 0.9,
                },
                "burrow": {
                    "predicted_count": 20,
                    "label_count": 19,
                    "precision": 0.89,
                    "recall": 0.87,
                },
            },
        },
        operating_point={"conf": 0.25, "iou": 0.45},
        passes=3,
        wall_clock_s=12.5,
        runtime={"torch": "2.3.1+cu121", "device": "NVIDIA H200", "yolov5": "0123456789ab"},
    )
    assert metrics["schema"] == "detection.v1"
    held_out = metrics["per_slice"]["held_out_test"]
    assert held_out["label_count"] == 0
    assert held_out["map50"] is None and held_out["map50_95"] is None
    assert held_out["per_class"]["prairie_dog"] == {"ap50": None, "ap50_95": None, "label_count": 0}
    prior = metrics["per_slice"]["prior_train"]
    assert prior["map50"] == 0.9 and prior["label_count"] == 29
    # Convention 3: predicted_count/label_count under exactly those key names.
    dog = metrics["per_class"]["prairie_dog"]
    assert dog["predicted_count"] == 11 and dog["label_count"] == 10
    assert dog["recall_at_op"] == 0.9 and dog["precision_at_op"] == 0.91
    aggregate = metrics["aggregate"]
    assert aggregate["map50"] == pytest.approx(0.9)  # single populated slice
    assert aggregate["fp_per_empty_frame"] == 0.02
    assert aggregate["operating_point"] == {"conf": 0.25, "iou": 0.45}
    assert metrics["eval"] == {
        "passes": 3,
        "kernel": "yolov5_two_pass/v1",
        "wall_clock_s": 12.5,
        "runtime": {"torch": "2.3.1+cu121", "device": "NVIDIA H200", "yolov5": "0123456789ab"},
    }


def test_assemble_detection_metrics_fully_empty_gold() -> None:
    metrics = assemble_detection_metrics(
        class_names=["prairie_dog", "burrow"],
        slices={},
        pass1_by_slice={},
        op_metrics=None,
        operating_point={"conf": 0.25, "iou": 0.45},
        wall_clock_s=0.0,
    )
    assert metrics["aggregate"]["map50"] is None
    for slice_name in ("prior_train", "held_out_test"):
        assert metrics["per_slice"][slice_name]["label_count"] == 0
    for class_name in ("prairie_dog", "burrow"):
        row = metrics["per_class"][class_name]
        assert row["predicted_count"] == 0 and row["label_count"] == 0
    assert metrics["eval"]["passes"] == 0


@pytest.mark.parametrize("gpu", ["NVIDIA H200", None])
def test_a_benchmark_records_the_runtime_it_was_measured_on(gpu, tmp_path, monkeypatch) -> None:
    """The line about PyTorch and the device comes from YOLOv5's own select_device,
    run on a stand-in for torch, which is not installed here."""
    vendored = REPO_ROOT / "third_party" / "yolov5"
    source = (vendored / "utils" / "torch_utils.py").read_text(encoding="utf-8")
    select = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "select_device")
    printed: list[str] = []
    scope = {
        "os": os,
        "platform": platform,
        "git_describe": lambda: "",
        "file_date": lambda: "2026-07-01",
        "LOGGER": SimpleNamespace(info=printed.append),
        "torch": SimpleNamespace(
            __version__="2.3.1+cu121",
            device=str,
            cuda=SimpleNamespace(
                is_available=lambda: gpu is not None,
                get_device_properties=lambda _: SimpleNamespace(name=gpu, total_memory=141 << 30),
            ),
        ),
    }
    exec(compile(ast.Module([select], type_ignores=[]), "torch_utils.py", "exec"), scope)
    scope["select_device"]()
    monkeypatch.setattr(evaluate_module, "_run_val_pass", lambda **_: VAL_OUTPUT + printed[0])
    metrics = evaluate_module.evaluate_local(
        "/w.pt",
        {
            "slices": {"prior_train": {"label_count": 29, "data_yaml": "/gold.yaml"}},
            "params": {"yolov5_path": str(vendored), "workdir": str(tmp_path)},
        },
    )
    assert metrics["eval"]["runtime"] == {
        "torch": "2.3.1+cu121",
        "device": gpu or "CPU",
        "yolov5": yolov5_revision(vendored),
    }
    with pytest.raises(ValueError, match="which PyTorch and device"):
        parse_runtime(VAL_OUTPUT)


def test_the_yolov5_revision_names_the_code_and_nothing_else(tmp_path) -> None:
    (tmp_path / "utils").mkdir()
    (tmp_path / "detect.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "utils" / "general.py").write_text("b = 2\n", encoding="utf-8")
    revision = yolov5_revision(tmp_path)
    assert len(revision) == 12
    (tmp_path / "README.md").write_text("words", encoding="utf-8")
    assert yolov5_revision(tmp_path) == revision
    (tmp_path / "utils" / "general.py").write_text("b = 3\n", encoding="utf-8")
    assert yolov5_revision(tmp_path) != revision


def test_the_yolov5_copy_has_every_module_it_imports() -> None:
    """The copy leaves out parts of upstream. Many of its imports stand inside
    functions, so a run finds a missing module only when it gets there."""
    vendored = REPO_ROOT / "third_party" / "yolov5"
    imported = set()
    for path in vendored.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, path
                imported.add(node.module)
    own = {name for name in imported if name.split(".")[0] in {"models", "utils", "export", "val"}}
    assert {"utils.segment.general", "models.tf", "export", "val"} <= own
    for name in own:
        module = vendored / name.replace(".", "/")
        assert module.with_suffix(".py").is_file() or (module / "__init__.py").is_file(), name


# ------------------------------------------------------------- finetune (M3)


def test_build_finetune_command_golden_argv() -> None:
    params = {
        "python": "python",
        "weights_uri": "/weights/active.pt",
        "data_yaml": "/ds/assembled_finetune.yaml",
        "yolov5_path": "/opt/rarespot/yolov5",
        "run_dir": "/runs/job-1",
        "new_tile_count": 500,
    }
    argv = build_finetune_command(params)
    assert argv == [
        "python",
        "/opt/rarespot/yolov5/train.py",
        "--weights",
        "/weights/active.pt",
        "--data",
        "/ds/assembled_finetune.yaml",
        "--hyp",
        str(HYP_PATH),
        "--imgsz",
        "512",
        "--epochs",
        "40",
        "--batch-size",
        "16",
        "--freeze",
        "10",
        "--patience",
        "15",
        "--seed",
        "0",
        "--project",
        "/runs/job-1",
        "--name",
        "finetune",
        "--exist-ok",
        "--save-period",
        "5",
    ]
    # 60-epoch rule above 1000 new tiles.
    argv_large = build_finetune_command({**params, "new_tile_count": 1001})
    assert argv_large[argv_large.index("--epochs") + 1] == "60"
    # GPU-node overflow batch size override.
    argv_override = build_finetune_command({**params, "batch_size": 8})
    assert argv_override[argv_override.index("--batch-size") + 1] == "8"
    # Forbidden knobs never appear (no --close-mosaic arg in the vendored tree;
    # --image-weights destabilizes 2-class).
    assert not any("close" in token for token in argv)
    assert "--image-weights" not in argv


def test_build_finetune_command_refuses_scratch_training() -> None:
    with pytest.raises(ValueError, match="never train from scratch"):
        build_finetune_command({"weights_uri": "", "data_yaml": "/d.yaml", "run_dir": "/r"})


def test_train_without_the_compute_service_fails_with_the_reason(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ULTRA_COMPUTE_SERVICE_URL", raising=False)
    adapter = RareSpotAdapter()
    ctx = TrainContext(
        params={
            "weights_uri": "/weights/active.pt",
            "data_yaml": "/ds/assembled.yaml",
            "run_dir": str(tmp_path),
        },
        workdir=tmp_path,
    )
    with pytest.raises(NotImplementedError, match="compute service"):
        adapter.train(ctx)


class _FakeComputeClient:
    """Stands in for ComputeServiceClient in adapter routing tests."""

    def __init__(self, result: dict) -> None:
        self.result = result
        self.calls: list[dict] = []

    def submit_and_wait(
        self, *, executor, spec, idempotency_key=None, on_progress=None, should_cancel=None
    ):
        self.calls.append({"executor": executor, "spec": spec, "idempotency_key": idempotency_key})
        if on_progress is not None:
            on_progress({"completed": 1, "total": 1, "message": "done", "metrics": {"map50": 0.7}})
        return self.result


def test_train_routes_to_compute_service_when_configured(tmp_path, monkeypatch) -> None:
    best = tmp_path / "best.pt"
    best.write_bytes(b"weights")
    fake = _FakeComputeClient({"weights_uri": str(best), "epochs": 40, "best_map50": 0.72})
    monkeypatch.setattr(finetune_module, "compute_service_client", lambda: fake)

    weights = tmp_path / "warm.pt"
    weights.write_bytes(b"warm")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: x\ntrain: images/train\nval: images/val\n", encoding="utf-8")

    adapter = RareSpotAdapter()
    ctx = TrainContext(
        params={
            "weights_uri": str(weights),
            "data_yaml": str(data_yaml),
            "run_dir": str(tmp_path / "runs"),
            "data_manifest_sha256": "manifestsha",
            "new_tile_count": 321,
        },
        workdir=tmp_path,
        job_id="job42",
    )
    out = adapter.train(ctx)
    assert out["weights_uri"] == str(best)
    assert out["hyp_sha256"] == hashlib.sha256(HYP_PATH.read_bytes()).hexdigest()
    assert out["data_manifest_sha256"] == "manifestsha"
    assert out["split"] is None  # params supplied the dataset, not its split
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["executor"] == "rarespot.train"
    assert call["idempotency_key"] == "job42:finetune"
    assert call["spec"]["data_yaml"] == str(data_yaml)
    # Warm weights + hyp are STAGED onto the shared workdir so the service can read
    # them by path; the spec points at the staged copies, which now exist.
    assert call["spec"]["weights_uri"] == str(tmp_path / "warmstart.pt")
    assert (tmp_path / "warmstart.pt").is_file()
    assert call["spec"]["hyp_path"] == str(tmp_path / "hyp.yaml")
    assert (tmp_path / "hyp.yaml").is_file()
    assert call["spec"]["new_tile_count"] == 321
    assert call["spec"]["output_dir"].endswith("service-out")


def test_evaluate_and_smoke_test_route_to_compute_service_when_configured(monkeypatch) -> None:
    detection = {"schema": "detection.v1", "aggregate": {"map50": 0.81}}
    fake = _FakeComputeClient({"detection": detection})
    monkeypatch.setattr(evaluate_module, "compute_service_client", lambda: fake)

    adapter = RareSpotAdapter()
    out = adapter.evaluate("/weights/best.pt", {"slices": {}}, None, job_id="job42")
    assert out == detection
    adapter.smoke_test("/weights/best.pt", {"tiles_dir": "/tiles"}, job_id="job42")
    assert [(call["executor"], call["idempotency_key"]) for call in fake.calls] == [
        ("rarespot.evaluate", "job42:evaluate"),
        ("rarespot.smoke", "job42:smoke"),
    ]
    assert {call["spec"]["weights_uri"] for call in fake.calls} == {"/weights/best.pt"}


def test_evaluate_falls_through_to_local_when_service_unconfigured(monkeypatch) -> None:
    monkeypatch.setattr(evaluate_module, "compute_service_client", lambda: None)
    captured: dict = {}

    def _fake_local(weights_uri, gold_manifest, slice=None):  # noqa: A002
        captured["called"] = True
        return {"schema": "detection.v1"}

    monkeypatch.setattr(evaluate_module, "evaluate_local", _fake_local)
    out = RareSpotAdapter().evaluate("/w.pt", {"slices": {}}, None, job_id="job42")
    assert captured.get("called") is True
    assert out == {"schema": "detection.v1"}


class _BatchNorm:
    training = True

    def eval(self) -> None:
        self.training = False


class _Model:
    """What the start of an epoch needs of a YOLOv5 model: twelve layers with BatchNorm."""

    def __init__(self) -> None:
        self.batchnorm = {f"model.{index}.bn": _BatchNorm() for index in range(12)}

    def named_modules(self):
        return [("", self), *self.batchnorm.items()]

    def train(self) -> None:
        for module in self.batchnorm.values():
            module.training = True


def test_frozen_batchnorm_keeps_its_statistics_in_every_epoch() -> None:
    """Runs the lines of YOLOv5's own train.py, in their order, on stand-in
    modules: torch is not installed here."""
    source = (REPO_ROOT / "third_party" / "yolov5" / "train.py").read_text(encoding="utf-8")
    train = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "train")
    layers = next(n for n in train.body if ast.unparse(n).startswith("freeze = "))
    [epochs] = [
        n for n in ast.walk(train) if isinstance(n, ast.For) and ast.unparse(n.target) == "epoch"
    ]
    start_of_epoch = list(takewhile(lambda n: "image_weights" not in ast.unparse(n), epochs.body))

    command = build_finetune_command(
        {"weights_uri": "/w.pt", "data_yaml": "/d.yaml", "run_dir": "/r"}
    )
    model = _Model()
    scope = {
        "freeze": [int(command[command.index("--freeze") + 1])],
        "model": model,
        "de_parallel": lambda model: model,
        "callbacks": mock.Mock(),
        "nn": SimpleNamespace(
            modules=SimpleNamespace(batchnorm=SimpleNamespace(_BatchNorm=_BatchNorm))
        ),
    }
    exec(compile(ast.Module([layers], type_ignores=[]), "train.py", "exec"), scope)
    for _ in range(2):
        exec(compile(ast.Module(start_of_epoch, type_ignores=[]), "train.py", "exec"), scope)
        assert [name for name, module in model.batchnorm.items() if not module.training] == [
            f"model.{index}.bn" for index in range(10)
        ]


def test_hyp_file_matches_the_plan_recipe() -> None:
    hyp = yaml.safe_load(HYP_PATH.read_text(encoding="utf-8"))
    assert hyp["lr0"] == 0.0032
    assert hyp["lrf"] == 0.12
    assert hyp["momentum"] == 0.937
    assert hyp["weight_decay"] == 0.0005
    assert hyp["warmup_epochs"] == 2.0
    assert hyp["hsv_h"] == 0.015 and hyp["hsv_s"] == 0.7 and hyp["hsv_v"] == 0.4
    assert hyp["fliplr"] == 0.5 and hyp["flipud"] == 0.5  # nadir aerial: flipud ON
    assert hyp["degrees"] == 0.0 and hyp["shear"] == 0.0 and hyp["perspective"] == 0.0
    assert hyp["mixup"] == 0.0 and hyp["copy_paste"] == 0.0
    assert hyp["mosaic"] == 1.0
    # Every key the vendored train.py/loss.py actually consumes must exist —
    # a missing key is a KeyError mid-run.
    required = {
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "warmup_momentum",
        "warmup_bias_lr",
        "box",
        "cls",
        "cls_pw",
        "obj",
        "obj_pw",
        "iou_t",
        "anchor_t",
        "fl_gamma",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "mosaic",
        "mixup",
        "copy_paste",
    }
    assert required <= set(hyp)


@needs_survey_frames
def test_assemble_finetune_dataset_layout_exclusion_and_identity(tmp_path) -> None:
    source_root = tmp_path / "frames"
    source_root.mkdir()
    for suffix in (".JPG", ".JPG.xml"):
        os.symlink(TEST_PRAIRIE / f"{FRAME}{suffix}", source_root / f"{FRAME}{suffix}")
    workdir = tmp_path / "job"
    workdir.mkdir()
    ctx = TrainContext(
        params={"frame_source_dir": str(source_root), "site_id": "EnrNE"},
        workdir=workdir,
    )
    # One labeled frame cannot be split into training and validation.
    with pytest.raises(RuntimeError, match="at least two images"):
        assemble_finetune_dataset(ctx)
    # Independent synthetic survey, with no shared GPS, flight or pixels.
    from PIL import Image, ImageDraw

    independent = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(independent).rectangle((100, 100, 120, 120), fill="black")
    independent.save(source_root / "Second__0001.JPG")
    (source_root / "Second__0001.JPG.xml").write_text(
        '<image name="Second__0001.JPG"><gobject name="gt2"><gobject name="burrow">'
        '<rectangle><vertex x="100" y="100"/><vertex x="120" y="120"/></rectangle>'
        "</gobject></gobject></image>"
    )
    data_yaml, manifest_sha, tile_count, summary = assemble_finetune_dataset(ctx)

    dataset = workdir / "dataset"
    assert data_yaml == str(dataset / "data.yaml")
    assert tile_count > 0
    train_images = sorted((dataset / "images" / "train").glob("*.jpg"))
    val_images = sorted((dataset / "images" / "val").glob("*.jpg"))
    assert train_images and val_images  # never an empty side
    # Every labeled train image has its label twin.
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    labeled_rows = [row for row in manifest["rows"] if row["label_sha256"]]
    assert labeled_rows
    assert len({r["split"] for r in manifest["rows"] if r["tile"].startswith(FRAME)}) == 1
    assert {r["source_group"] for r in manifest["rows"] if r["split"] == "train"}.isdisjoint(
        r["source_group"] for r in manifest["rows"] if r["split"] == "val"
    )
    for row in labeled_rows:
        split = row["split"]
        stem = Path(row["tile"]).stem
        assert (dataset / "labels" / split / f"{stem}.txt").is_file()
    assert manifest_sha == hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest()
    # The one-tile survey validates alone, far under 10% of the labeled tiles.
    assert summary == {
        "split_unit": "source_group",
        "validation_share": round(1 / len(labeled_rows), 4),
        "warnings": [f"low_validation_share: 1 of {len(labeled_rows)} labeled tiles"],
    }
    assert manifest["warnings"] == summary["warnings"]

    # Gold exclusion by frame identity empties the pool -> loud refusal.
    ctx_excluded = TrainContext(
        params={
            "frame_source_dir": str(source_root),
            "gold_exclusion_item_ids": [FRAME, "Second__0001"],
        },
        workdir=tmp_path / "job2",
    )
    (tmp_path / "job2").mkdir()
    with pytest.raises(RuntimeError, match="zero labeled tiles"):
        assemble_finetune_dataset(ctx_excluded)
