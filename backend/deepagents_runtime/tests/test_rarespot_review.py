"""RareSpot review contracts between the Go control plane and the worker.

Snapshots here are shaped exactly like Go's prepareTrainingReviewSnapshot
(review-manifest.json, <frame>.JPG and, for labeled frames, <frame>.JPG.xml in
the trainer's gt2 layout). Nothing needs the test-prairie fixtures, so these
run everywhere.
"""

from __future__ import annotations

import json

from PIL import Image
from ultra_deepagents.training.adapters import MaterializeContext
from ultra_deepagents.training.rarespot_adapter import RareSpotAdapter

# -------------------------------------------------------------- label counting


def test_dropped_box_is_neither_a_count_nor_a_background_tile(tmp_path) -> None:
    source = tmp_path / "tiny"
    source.mkdir()
    Image.new("RGB", (512, 512)).save(source / "image.JPG")
    xml = source / "image.JPG.xml"
    xml.write_text(
        '<image name="image.JPG"><gobject name="gt2"><gobject name="prairie_dog">'
        '<rectangle><vertex x="10" y="10"/><vertex x="11" y="28"/></rectangle>'
        "</gobject></gobject></image>"
    )
    ctx = MaterializeContext(
        purpose="sync", params={"frame_source_dir": str(source)}, workdir=tmp_path / "work"
    )
    item = RareSpotAdapter().materialize_dataset(ctx)["items"][0]
    assert item["label_stats"]["box_count"] == 0
    assert item["label_stats"]["skipped_box_count"] == 1
    assert item["metadata"]["blocked_background"] == ["image_0_0"]
    xml.write_text(xml.read_text().replace('x="11"', 'x="12"'))
    valid = RareSpotAdapter().materialize_dataset(ctx)["items"][0]
    assert valid["label_stats"]["box_count"] == valid["label_stats"]["labeled_tile_count"] == 1
    assert not valid["metadata"]["blocked_background"]


def test_tiles_holding_part_of_a_dropped_box_are_not_background(tmp_path) -> None:
    import random

    from PIL import ImageDraw
    from ultra_deepagents.training.adapters import TrainContext

    source = tmp_path / "frames"
    source.mkdir()
    boxes = {"RunA__0001": (100, 100, 120, 120), "RunB__0001": (100, 100, 120, 120)}
    boxes["Tiny__0001"] = (10, 10, 11, 28)  # 1 px wide: dropped, its tile is blocked
    for seed, (stem, (x0, y0, x1, y1)) in enumerate(boxes.items()):
        rng = random.Random(seed)
        image = Image.new("RGB", (512, 512), "white")
        for y in range(0, 512, 64):
            for x in range(0, 512, 64):
                if rng.random() < 0.5:
                    ImageDraw.Draw(image).rectangle((x, y, x + 63, y + 63), fill="gray")
        image.save(source / f"{stem}.JPG", format="JPEG")
        (source / f"{stem}.JPG.xml").write_text(
            f'<image name="{stem}.JPG"><gobject name="gt2"><gobject name="prairie_dog">'
            f'<rectangle><vertex x="{x0}" y="{y0}"/><vertex x="{x1}" y="{y1}"/></rectangle>'
            "</gobject></gobject></image>"
        )
    work = tmp_path / "job"
    work.mkdir()
    ctx = TrainContext(params={"frame_source_dir": str(source)}, workdir=work)
    RareSpotAdapter()._assemble_finetune_dataset(ctx)
    manifest = json.loads((work / "dataset" / "manifest.json").read_text())
    tiles = {row["tile"] for row in manifest["rows"]}
    assert {"RunA__0001_0_0.jpg", "RunB__0001_0_0.jpg"} <= tiles
    assert not any(tile.startswith("Tiny__0001") for tile in tiles)
