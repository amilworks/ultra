"""Which RareSpot weights answer a run: the worker asks for them, checks and
mounts them; the detector command checks them again and names them in its
report; a run that finished on the version of a live trial is counted."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from ultra_deepagents.agent.backends import build_sandbox_backend
from ultra_deepagents.code_execution import docker
from ultra_deepagents.code_execution.docker import DockerSandboxBackend, DockerSandboxConfig
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.rarespot import inference, weights
from ultra_deepagents.rarespot.weights import SERVING_ENV, ServingVersion
from ultra_deepagents.training.serving import RunWeights

RUNTIME_ROOT = Path(__file__).resolve().parents[1]
DETECT_COMMAND = RUNTIME_ROOT / "skills" / "prairie-dog-detection" / "rarespot_detect.py"
YOLOV5 = RUNTIME_ROOT.parents[1] / "third_party" / "yolov5"
MODEL = "yolov5_rarespot"
VERSION = "yolov5_rarespot-v2"


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def trained(tmp_path: Path) -> Path:
    path = tmp_path / "trained.pt"
    path.write_bytes(b"trained")
    return path


class ControlPlane:
    """The two calls of ServingWeightsResolver."""

    def __init__(self, answer: dict | None) -> None:
        self.answer = answer
        self.asked: list[tuple[str, str]] = []
        self.observations: list[tuple[str, dict]] = []
        self.accepts_observations = True

    def resolve(self, model_key: str, run_id: str) -> dict | None:
        self.asked.append((model_key, run_id))
        return self.answer

    def record_canary_observation(self, model_key: str, payload: dict) -> dict | None:
        self.observations.append((model_key, payload))
        return {"observation_id": "obs-1"} if self.accepts_observations else None


def _answer(file: Path | str, **changes) -> dict:
    return {
        "model_key": MODEL,
        "version_id": VERSION,
        "weights_uri": str(file),
        "weights_sha256": _sha256(b"trained"),
        "is_canary": False,
        "is_baked": False,
        **changes,
    }


def _given(docker_command: list[str]) -> ServingVersion:
    """What the detector command reads from the environment of that container."""
    [value] = [arg for arg in docker_command if arg.startswith(f"{SERVING_ENV}=")]
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv(*value.split("=", 1))
        return ServingVersion.from_env()


# ---------------------------------------------------------------- the worker


def test_a_run_asks_only_when_promoted_versions_are_switched_on(monkeypatch, tmp_path) -> None:
    asked: list[tuple[str, str]] = []

    def resolve(_self, model_key: str, run_id: str) -> dict:
        asked.append((model_key, run_id))
        return _answer("data/models/RareSpotWeights.pt", is_baked=True)

    monkeypatch.setattr("ultra_deepagents.training.serving.ServingWeightsResolver.resolve", resolve)
    monkeypatch.setattr(
        "ultra_deepagents.agent.backends.resolve_docker_image_id", lambda _image: ""
    )
    settings = RuntimeSettings(openai_base_url="http://model.test/v1", openai_model="m")

    def docker_command() -> list[str]:
        backend = build_sandbox_backend(settings, workspace_dir=tmp_path / "work", run_id="run_1")
        return backend.build_docker_command("true")

    monkeypatch.delenv("ULTRA_RARESPOT_SERVING_RESOLVER", raising=False)
    assert not any(SERVING_ENV in arg for arg in docker_command())
    assert asked == []

    monkeypatch.setenv("ULTRA_RARESPOT_SERVING_RESOLVER", "true")
    assert _given(docker_command()).version_id == VERSION
    assert asked == [(MODEL, "run_1")]


def test_a_promoted_version_is_mounted_read_only_for_the_whole_run(trained: Path) -> None:
    control = ControlPlane(_answer(trained))
    run = RunWeights(control, "run_1")
    args = run.docker_args()
    assert _given(args) == ServingVersion(VERSION, sha256=_sha256(b"trained"))
    assert args[-2:] == ["--volume", f"{trained.resolve()}:/opt/rarespot/serving.pt:ro"]

    control.answer = None  # whatever the control plane would say now
    assert run.docker_args() == args
    assert control.asked == [(MODEL, "run_1")]


def test_the_version_built_into_the_image_is_named_and_not_mounted(caplog) -> None:
    seed = _answer("data/models/RareSpotWeights.pt", weights_sha256="", is_baked=True)
    args = RunWeights(ControlPlane(seed), "run_1").docker_args()
    assert "--volume" not in args
    assert _given(args) == ServingVersion(VERSION)
    assert caplog.records == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"weights_sha256": ""}, "no SHA-256 is registered for its file"),
        ({"weights_sha256": "0" * 64}, "its file does not have the registered SHA-256"),
        (
            {"weights_uri": "/store/gone.pt"},
            "its file cannot be read on this worker (No such file or directory)",
        ),
        ({"weights_uri": ""}, "its file cannot be read on this worker (Is a directory)"),
        (None, "The control plane named no version for this run."),
    ],
)
def test_in_every_other_case_the_built_in_weights_answer_and_both_sides_say_why(
    trained: Path, caplog, changes: dict | None, problem: str
) -> None:
    answer = None if changes is None else _answer(trained, is_canary=True, **changes)
    args = RunWeights(ControlPlane(answer), "run_1").docker_args()
    assert "--volume" not in args
    given = _given(args)
    assert problem in given.problem
    assert given == ServingVersion(problem=given.problem)

    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "run_1" in record.getMessage() and given.problem in record.getMessage()
    if answer:
        assert VERSION in given.problem
        # Where the file is belongs in the operator's log, not in what the model can read.
        file = str(Path(answer["weights_uri"]).resolve())
        assert file in record.getMessage() and file not in given.problem


class Sandbox:
    """A run's backend; ``detect`` stands for a container in which the detector finished."""

    def __init__(self, monkeypatch, tmp_path: Path, control: ControlPlane) -> None:
        self.workspace = tmp_path / "work"
        self.note: object = {"version_id": VERSION, "metrics": {"image_count": 2}}
        self._backend = DockerSandboxBackend(
            workspace_dir=self.workspace,
            config=DockerSandboxConfig(image="sandbox:test"),
            rarespot=RunWeights(control, "run_1"),
        )
        monkeypatch.setattr(docker, "_run_command_with_progress", self._container)

    @property
    def receipt(self) -> Path:
        given = _given(self._backend.build_docker_command("true"))
        return self.workspace / Path(given.trial_receipt).relative_to("/workspace")

    def run(self, command: str) -> None:
        assert self._backend.execute(command).exit_code == 0

    def _container(self, docker_command: list[str], **_options):
        if docker_command[-1] == "detect":
            self.receipt.write_text(json.dumps(self.note), encoding="utf-8")
        return subprocess.CompletedProcess(docker_command, 0, stdout="", stderr="")


def test_a_trial_run_counts_after_the_detector_finished(monkeypatch, tmp_path, trained) -> None:
    control = ControlPlane(_answer(trained, is_canary=True))
    sandbox = Sandbox(monkeypatch, tmp_path, control)
    sandbox.run("ls")
    assert control.observations == []

    control.accepts_observations = False
    sandbox.run("detect")
    control.accepts_observations = True
    sandbox.run("ls")  # tries again
    sandbox.run("detect")  # is counted already
    observation = {
        "run_id": "run_1",
        "canary_version_id": VERSION,
        "canary_metrics": {"image_count": 2},
    }
    assert control.observations == [(MODEL, observation), (MODEL, observation)]


def test_a_run_outside_the_trial_is_never_counted(monkeypatch, tmp_path, trained: Path) -> None:
    control = ControlPlane(_answer(trained))
    sandbox = Sandbox(monkeypatch, tmp_path, control)
    (tmp_path / "work" / ".tmp" / "rarespot-trial.json").write_text(json.dumps(sandbox.note))
    sandbox.run("ls")
    assert control.observations == []


@pytest.mark.parametrize(
    "note",
    [
        {"version_id": "yolov5_rarespot-v1", "metrics": {}},
        {"version_id": VERSION},
        ["not", "a", "note"],
        {"version_id": VERSION, "metrics": {"padding": "x" * 100_000}},
    ],
)
def test_a_note_the_detector_did_not_write_is_ignored(
    monkeypatch, tmp_path, trained: Path, note: object
) -> None:
    control = ControlPlane(_answer(trained, is_canary=True))
    sandbox = Sandbox(monkeypatch, tmp_path, control)
    sandbox.note = note
    sandbox.run("detect")
    assert control.observations == []


def test_a_note_outside_the_workspace_is_ignored(monkeypatch, tmp_path, trained: Path) -> None:
    control = ControlPlane(_answer(trained, is_canary=True))
    sandbox = Sandbox(monkeypatch, tmp_path, control)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(sandbox.note), encoding="utf-8")
    sandbox.receipt.symlink_to(outside)
    sandbox.run("ls")
    assert control.observations == []


# --------------------------------------------------- the command in the sandbox


class Detector:
    """rarespot_detect.py with YOLOv5 replaced by one box per tile."""

    def __init__(self, monkeypatch, capsys, tmp_path: Path, trained: Path) -> None:
        self.built_in = tmp_path / "built-in.pt"
        self.built_in.write_bytes(b"built in")
        self.receipt = tmp_path / "receipt.json"
        self.out = tmp_path / "out"
        self.used: Path | None = None
        self._capsys = capsys
        self._monkeypatch = monkeypatch
        self._image = tmp_path / "survey.jpg"
        Image.new("RGB", (64, 64)).save(self._image)
        monkeypatch.setattr(weights, "BUILT_IN_WEIGHTS", self.built_in)
        monkeypatch.setattr(weights, "MOUNTED_WEIGHTS", trained)
        monkeypatch.setattr(inference, "run_yolov5_detect", self._yolov5)
        monkeypatch.setattr(sys, "path", list(sys.path))  # the command prepends to it
        monkeypatch.setenv("YOLOv5_AUTOINSTALL", "false")
        monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    def _yolov5(self, *, source_dir: Path, output_dir: Path, config) -> Path:
        self.used = config.weights_path
        labels = output_dir / "labels"
        labels.mkdir(exist_ok=True)
        for tile in source_dir.iterdir():
            (labels / f"{tile.stem}.txt").write_text("0 0.5 0.5 0.5 0.5 0.9\n")
        return labels

    def run(self, given: ServingVersion, *options: str) -> dict:
        self._monkeypatch.setenv(SERVING_ENV, given.to_json())
        spec = importlib.util.spec_from_file_location("detect_command", DETECT_COMMAND)
        assert spec and spec.loader
        command = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(command)
        paths = ["--images", str(self._image), "--out", str(self.out), "--yolov5", str(YOLOV5)]
        assert command.main([*paths, "--no-spectral", "--no-stability", *options]) == 0
        return json.loads(self._capsys.readouterr().out)["weights"]


@pytest.fixture
def detector(monkeypatch, capsys, tmp_path: Path, trained: Path) -> Detector:
    return Detector(monkeypatch, capsys, tmp_path, trained)


BUILT_IN = "built into the sandbox image"


@pytest.mark.parametrize(
    ("given", "options", "used", "expected"),
    [
        (ServingVersion(), (), b"built in", {"source": BUILT_IN}),
        (
            ServingVersion("yolov5_rarespot-v0"),
            (),
            b"built in",
            {"source": BUILT_IN, "version_id": "yolov5_rarespot-v0"},
        ),
        (
            ServingVersion(problem="The control plane named no version for this run."),
            (),
            b"built in",
            {"source": BUILT_IN, "problem": "The control plane named no version for this run."},
        ),
        (
            ServingVersion(VERSION, sha256=_sha256(b"trained")),
            (),
            b"trained",
            {"source": "promoted version", "version_id": VERSION},
        ),
        (
            ServingVersion(VERSION, sha256=_sha256(b"other bytes")),
            (),
            b"built in",
            {
                "source": BUILT_IN,
                "problem": f"Version {VERSION} was not used: "
                "its file does not have the registered SHA-256.",
            },
        ),
        (
            ServingVersion(VERSION, sha256=_sha256(b"trained")),
            ("--weights", "own.pt"),
            b"own",
            {
                "source": "file named by the caller",
                "problem": f"Version {VERSION} was not used: --weights names another file.",
            },
        ),
    ],
)
def test_the_report_names_the_weights_that_made_the_detections(
    detector: Detector, monkeypatch, tmp_path, given, options, used: bytes, expected: dict
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("own.pt").write_bytes(b"own")
    named = detector.run(given, *options)
    assert named == {"version_id": "", "problem": "", "sha256": _sha256(used), **expected}
    assert detector.used is not None and detector.used.read_bytes() == used

    predictions = json.loads((detector.out / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["weights"] == named
    report = (detector.out / "report.md").read_text(encoding="utf-8")
    assert all(text in report for text in named.values())


def test_a_mounted_file_that_cannot_be_read_leaves_the_built_in_weights(
    detector: Detector, trained: Path
) -> None:
    trained.unlink()
    named = detector.run(ServingVersion(VERSION, sha256=_sha256(b"trained")))
    assert named["sha256"] == _sha256(b"built in")
    assert named["problem"] == (
        f"Version {VERSION} was not used: "
        "its file cannot be read in the sandbox (No such file or directory)."
    )


def test_the_detector_notes_a_finished_run_on_the_trial_version_only(
    detector: Detector, trained: Path
) -> None:
    on_trial = ServingVersion(
        VERSION, sha256=_sha256(b"trained"), trial_receipt=str(detector.receipt)
    )
    detector.run(on_trial, "--weights", str(detector.built_in))
    assert not detector.receipt.exists()

    assert detector.run(on_trial)["source"] == "version on a live trial"
    note = json.loads(detector.receipt.read_text(encoding="utf-8"))
    assert note["version_id"] == VERSION
    assert note["metrics"]["image_count"] == 1
    assert note["metrics"]["counts_by_class"] == {
        "prairie_dog": note["metrics"]["total_detections"]
    }

    detector.receipt.unlink()
    trained.write_bytes(b"changed")
    detector.run(on_trial)
    assert not detector.receipt.exists()


def test_an_older_sandbox_image_ignores_what_it_does_not_know(monkeypatch) -> None:
    monkeypatch.setenv(SERVING_ENV, json.dumps({"version_id": VERSION, "added_later": True}))
    assert ServingVersion.from_env() == ServingVersion(VERSION)
