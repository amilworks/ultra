"""The RareSpot adapter that the training worker finds in the registry."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.config import RareSpotConfig
from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.training.adapters import MaterializeContext, ModelAdapter, register_adapter
from ultra_deepagents.training.manifests import RARESPOT_MANIFEST
from ultra_deepagents.training.phash import phash64_file
from ultra_deepagents.training.rarespot.evaluate import evaluate, resolve_weights_uri, smoke_test
from ultra_deepagents.training.rarespot.finetune import train
from ultra_deepagents.training.rarespot.frames import sha256_file
from ultra_deepagents.training.rarespot.splits import extra_leakage_checks, review_manifest
from ultra_deepagents.training.rarespot.tiles import materialize_dataset


class RareSpotAdapter(ModelAdapter):
    model_key = RARESPOT_MANIFEST.model_key
    implemented_leakage_checks = ("aerial_geospatial_overlap",)

    materialize_dataset = staticmethod(materialize_dataset)
    extra_leakage_checks = staticmethod(extra_leakage_checks)
    evaluate = staticmethod(evaluate)
    smoke_test = staticmethod(smoke_test)
    train = staticmethod(train)

    def score_reviews(self, ctx: MaterializeContext) -> dict[str, Any]:
        from ultra_deepagents.rarespot.inference import predict_sources

        params = dict(ctx.params)
        rows = review_manifest(params)
        if not 1 <= len(rows) <= 16:
            raise ValueError("Invalid suggestion batch size")
        weights = Path(resolve_weights_uri(params["weights_uri"]))
        if not weights.is_file():
            raise ValueError(
                "RareSpot weights not found. "
                "Place the checkpoint at data/models/yolo/RareSpotWeights.pt."
            )
        digest = sha256_file(weights)
        config = replace(
            RareSpotConfig.from_env(), weights_path=weights, conf=RECIPE.conf, iou=RECIPE.iou
        )
        paths = [Path(params["frame_source_dir"]) / f"{stem}.JPG" for stem in rows]
        with tempfile.TemporaryDirectory(dir=ctx.workdir) as directory:
            predictions, _ = predict_sources(
                image_paths=paths, output_dir=Path(directory), config=config
            )
        if digest != sha256_file(weights):
            raise ValueError("The model changed while suggestions were being prepared.")
        results = []
        count = 0
        for prediction in predictions:
            path = Path(prediction["input_path"])
            frame = rows[path.stem]
            proposals: list[dict[str, Any]] = []
            for box in prediction["boxes"]:
                x, y, right, bottom = box["xyxy"]
                if min(right - x, bottom - y) < 2:
                    continue
                if box.get("class_name") not in RECIPE.class_names:
                    raise ValueError(
                        f"Unsupported RareSpot class {box.get('class_name')!r}. "
                        f"The active model must detect {' and '.join(RECIPE.class_names)}."
                    )
                proposals.append(
                    {
                        "id": f"model_{frame['revision']}_{len(proposals)}",
                        "class_name": box["class_name"],
                        "box": {"x": x, "y": y, "width": right - x, "height": bottom - y},
                        "confidence": box["confidence"],
                        "stability": box.get("stability"),
                    }
                )
            count += len(proposals)
            if count > 10000:
                raise ValueError("Too many suggestions in one batch. Use smaller images.")
            results.append(
                {
                    "frame_id": path.stem,
                    "source_sha256": frame["source_sha256"],
                    "revision": frame["revision"],
                    "phash": phash64_file(path),
                    "proposals": proposals,
                }
            )
        # The same weights give different suggestions under other tiling or
        # stability settings, so the receipt carries the settings too.
        return {
            "weights_sha256": digest,
            "configuration": {
                "conf": config.conf,
                "iou": config.iou,
                "tile_size": config.tile_size,
                "tile_overlap": config.tile_overlap,
                "stability": config.stability,
                "stability_match_iou": config.stability_match_iou,
            },
            "suggestions": results,
        }


register_adapter(RareSpotAdapter())
