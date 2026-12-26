"""The recipe is one place in the code; these tests tie the places outside the
code to it: the contract the control plane reads, the skill's text and the
files the sandbox image copies."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
from ultra_deepagents.rarespot import inference
from ultra_deepagents.rarespot.config import RareSpotConfig
from ultra_deepagents.rarespot.recipe import RECIPE

RUNTIME_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = RUNTIME_ROOT.parents[1]
SKILL_DIR = RUNTIME_ROOT / "skills" / "prairie-dog-detection"
SANDBOX_DOCKERFILE = REPO_ROOT / "deploy" / "docker" / "deepagents-sandbox.Dockerfile"


def test_classes_match_the_contract_of_the_control_plane() -> None:
    contract = REPO_ROOT / "backend" / "contracts" / "training" / "yolov5_rarespot.manifest.json"
    classes = json.loads(contract.read_text(encoding="utf-8"))["manifest"]["classes"]
    assert classes == {str(index): name for index, name in enumerate(RECIPE.class_names)}


def test_skill_text_states_the_recipe() -> None:
    text = " ".join((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split())
    assert set(re.findall(r"(\d+) px", text)) == {str(RECIPE.tile_size)}
    assert f"{RECIPE.tile_size} px tiles at {RECIPE.tile_overlap:.0%} overlap" in text
    assert (
        f"`trusted` (stability ≥ {RECIPE.trusted_stability}), "
        f"`borderline` (≥ {RECIPE.borderline_stability}), "
        f"`unstable` (< {RECIPE.borderline_stability})"
    ) in text


def _run_detect_command(monkeypatch, tmp_path: Path, *options: str) -> dict:
    image = tmp_path / "survey.jpg"
    image.write_bytes(b"not decoded here")
    seen: dict = {}

    def fake_inference(**kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(inference, "run_rarespot_inference", fake_inference)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the command prepends to it
    monkeypatch.setenv("YOLOv5_AUTOINSTALL", "false")
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    spec = importlib.util.spec_from_file_location(
        "detect_command", SKILL_DIR / "rarespot_detect.py"
    )
    assert spec and spec.loader
    command = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(command)
    assert command.main(["--images", str(image), "--out", str(tmp_path / "out"), *options]) == 0
    return seen


def test_detect_command_uses_the_recipe_unless_told_otherwise(monkeypatch, tmp_path) -> None:
    config = _run_detect_command(monkeypatch, tmp_path)["config"]
    assert (config.tile_size, config.tile_overlap, config.conf, config.iou) == (
        RECIPE.tile_size,
        RECIPE.tile_overlap,
        RECIPE.conf,
        RECIPE.iou,
    )
    config = _run_detect_command(monkeypatch, tmp_path, "--conf", "0", "--iou", "0.3")["config"]
    assert (config.conf, config.iou) == (0.0, 0.3)
    assert config.tile_size == RECIPE.tile_size


def _config_from_env(**variables: str) -> RareSpotConfig:
    with mock.patch.dict(os.environ, variables, clear=True):
        return RareSpotConfig.from_env()


def test_training_uses_the_recipe_unless_a_deployment_changes_it() -> None:
    assert _config_from_env(PRAIRIE_FIXED_IMGSZ=" ") == RareSpotConfig(
        weights_path=REPO_ROOT / "data/models/yolo/RareSpotWeights.pt",
        yolov5_path=REPO_ROOT / "third_party/yolov5",
    )
    assert _config_from_env(
        YOLOV5_RARESPOT_WEIGHTS="/models/weights.pt",
        YOLOV5_RUNTIME_PATH="/opt/yolov5",
        PRAIRIE_FIXED_IMGSZ="1280",
        ULTRA_RARESPOT_TILE_OVERLAP="0.5",
        ULTRA_RARESPOT_STABILITY="off",
        ULTRA_RARESPOT_STABILITY_MATCH_IOU="0.4",
    ) == RareSpotConfig(
        weights_path=Path("/models/weights.pt"),
        yolov5_path=Path("/opt/yolov5"),
        tile_size=1280,
        tile_overlap=0.5,
        stability=False,
        stability_match_iou=0.4,
    )


@pytest.mark.parametrize(
    "variable",
    ["PRAIRIE_FIXED_IMGSZ", "ULTRA_RARESPOT_TILE_OVERLAP", "ULTRA_RARESPOT_STABILITY"],
)
def test_a_value_that_cannot_be_read_names_its_variable(variable: str) -> None:
    with pytest.raises(ValueError, match=f"^{variable} has to be "):
        _config_from_env(**{variable: "half"})


def test_detector_imports_with_only_the_files_the_sandbox_image_copies(tmp_path) -> None:
    copied = re.findall(
        r"^COPY (\S+) /opt/rarespot/(ultra_deepagents/\S+)$",
        SANDBOX_DOCKERFILE.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert copied
    (tmp_path / "ultra_deepagents").mkdir()
    (tmp_path / "ultra_deepagents" / "__init__.py").touch()  # the image has an empty one too
    for source, target in copied:
        (tmp_path / target).symlink_to(REPO_ROOT / source)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ultra_deepagents.rarespot.inference as i; print(i.__file__)",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert Path(result.stdout.strip()).is_relative_to(tmp_path)
