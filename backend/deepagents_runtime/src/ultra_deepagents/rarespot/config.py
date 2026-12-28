from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from ultra_deepagents.rarespot.recipe import RECIPE
from ultra_deepagents.rarespot.tiling import tile_stride
from ultra_deepagents.rarespot.weights import NAMED_FILE, WeightsIdentity

_Number = TypeVar("_Number", int, float)


@dataclass(frozen=True)
class RareSpotConfig:
    weights_path: Path
    yolov5_path: Path
    weights: WeightsIdentity = NAMED_FILE
    tile_size: int = RECIPE.tile_size
    tile_overlap: float = RECIPE.tile_overlap
    conf: float = RECIPE.conf
    iou: float = RECIPE.iou
    spectral: bool = True
    # Per-detection stability (perturbation consensus): re-detect under blur/brightness/JPEG
    # perturbations and score each box by how often it survives. The ecologist-facing trust
    # signal; costs one extra detect pass over the tiles.
    stability: bool = True
    stability_match_iou: float = RECIPE.match_iou

    @property
    def stride(self) -> int:
        return tile_stride(self.tile_size, self.tile_overlap)

    @classmethod
    def from_env(cls) -> RareSpotConfig:
        """For training. Read here and not in settings.py, because the code sandbox and the GPU
        host have this package, but not what the settings need."""
        weights = os.getenv("YOLOV5_RARESPOT_WEIGHTS") or "data/models/yolo/RareSpotWeights.pt"
        yolov5 = os.getenv("YOLOV5_RUNTIME_PATH") or "third_party/yolov5"
        return cls(
            weights_path=_resolve_repo_relative(weights),
            yolov5_path=_resolve_repo_relative(yolov5),
            tile_size=number_from_env("PRAIRIE_FIXED_IMGSZ", RECIPE.tile_size),
            tile_overlap=number_from_env("ULTRA_RARESPOT_TILE_OVERLAP", RECIPE.tile_overlap),
            stability=_switch_from_env("ULTRA_RARESPOT_STABILITY", True),
            stability_match_iou=number_from_env(
                "ULTRA_RARESPOT_STABILITY_MATCH_IOU", RECIPE.match_iou
            ),
        )

    @classmethod
    def from_paths(
        cls,
        *,
        weights_path: str | Path,
        yolov5_path: str | Path,
        weights: WeightsIdentity = NAMED_FILE,
        tile_size: int = RECIPE.tile_size,
        tile_overlap: float = RECIPE.tile_overlap,
        conf: float = RECIPE.conf,
        iou: float = RECIPE.iou,
        spectral: bool = True,
        stability: bool = True,
        stability_match_iou: float = RECIPE.match_iou,
    ) -> RareSpotConfig:
        """Construct a config from explicit absolute paths, for environments where
        the repo-relative resolution (``_repo_root`` -> ``parents[5]``) does not
        hold — e.g. the prairie-dog-detection Skill running inside the code sandbox
        with the model/runtime baked at ``/opt/rarespot``."""
        return cls(
            weights_path=Path(weights_path).expanduser().resolve(),
            yolov5_path=Path(yolov5_path).expanduser().resolve(),
            weights=weights,
            tile_size=int(tile_size),
            tile_overlap=float(tile_overlap),
            conf=float(conf),
            iou=float(iou),
            spectral=bool(spectral),
            stability=bool(stability),
            stability_match_iou=float(stability_match_iou),
        )


def number_from_env(name: str, default: _Number) -> _Number:
    text = os.getenv(name, "").strip()
    try:
        return type(default)(text) if text else default
    except ValueError:
        kind = "a whole number" if isinstance(default, int) else "a number"
        raise ValueError(f"{name} has to be {kind}") from None


def _switch_from_env(name: str, default: bool) -> bool:
    text = os.getenv(name, "").strip().lower()
    if text in ("1", "true", "yes", "y", "on"):
        return True
    if text in ("0", "false", "no", "n", "off"):
        return False
    if text:
        raise ValueError(f"{name} has to be true or false")
    return default


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _resolve_repo_relative(value: str) -> Path:
    path = Path(str(value or "").strip()).expanduser()
    if not path.is_absolute():
        path = _repo_root() / path
    return path.resolve()
