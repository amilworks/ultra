"""Give a run's sandbox the RareSpot version that answers it.

The control plane names the version: the active one, or for a tenth of the runs
the one on a live trial. The worker asks once per run, checks that it can read
the file and that its SHA-256 is the registered one, and mounts it read-only. In
every other case the sandbox keeps the weights built into its image, and both the
worker's log and the detector's report say why.

Off unless ULTRA_RARESPOT_SERVING_RESOLVER is set: a trained file stays in the
training worker's folder (ULTRA_TRAINING_WORKDIR_ROOT) and nothing sends it to
other hosts, so every host with agent workers must have that folder at the same
path.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from ultra_deepagents.code_execution.paths import SANDBOX_ROOT, resolve_workspace_file
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.rarespot.artifacts import sha256_file
from ultra_deepagents.rarespot.config import serves_promoted_versions
from ultra_deepagents.rarespot.weights import MOUNTED_WEIGHTS, SERVING_ENV, ServingVersion
from ultra_deepagents.training.manifests import RARESPOT_MANIFEST
from ultra_deepagents.training.resolver import ServingWeightsResolver

logger = logging.getLogger(__name__)

_TRIAL_RECEIPT = f"{SANDBOX_ROOT}/.tmp/rarespot-trial.json"
_TRIAL_RECEIPT_MAX_BYTES = 64 * 1024


class RunWeights:
    """The RareSpot weights of one run. A promotion in the middle of it changes nothing."""

    def __init__(self, resolver: ServingWeightsResolver, run_id: str) -> None:
        self._resolver = resolver
        self._run_id = run_id
        self._choosing = threading.Lock()
        self._chosen: tuple[ServingVersion, Path | None] | None = None
        self._trial_reported = False

    @classmethod
    def for_run(cls, settings: RuntimeSettings, run_id: str) -> RunWeights | None:
        return cls(ServingWeightsResolver(settings), run_id) if serves_promoted_versions() else None

    def docker_args(self) -> list[str]:
        """What ``docker run`` needs for them. The first call waits for the control plane."""
        with self._choosing:
            if self._chosen is None:
                self._chosen = self._choose()
        version, path = self._chosen
        args = ["--env", f"{SERVING_ENV}={version.to_json()}"]
        if path is not None:
            args += ["--volume", f"{path}:{MOUNTED_WEIGHTS}:ro"]
        return args

    def report_trial(self, workspace_dir: Path) -> None:
        """Count the run for the live trial, once the detector has finished on that version."""
        version = self._chosen[0] if self._chosen else ServingVersion()
        if not version.trial_receipt or self._trial_reported:
            return
        metrics = _trial_metrics(workspace_dir, version.version_id)
        if metrics is None:
            return
        observation = {
            "run_id": self._run_id,
            "canary_version_id": version.version_id,
            "canary_metrics": metrics,
        }
        # Not recorded: the run's next command tries again. The trial counts a run only once.
        self._trial_reported = (
            self._resolver.record_canary_observation(RARESPOT_MANIFEST.model_key, observation)
            is not None
        )

    def _choose(self) -> tuple[ServingVersion, Path | None]:
        answer = self._resolver.resolve(RARESPOT_MANIFEST.model_key, self._run_id)
        if answer is None:
            return self._built_in("The control plane named no version for this run.")
        version_id = str(answer.get("version_id"))
        if answer.get("is_baked"):
            return ServingVersion(version_id), None
        path = Path(str(answer.get("weights_uri"))).resolve()
        sha256 = str(answer.get("weights_sha256") or "")
        problem = _problem(path, sha256)
        if problem:
            return self._built_in(f"Version {version_id} was not used: {problem}.", path)
        logger.info("RareSpot in run %s: version %s.", self._run_id, version_id)
        receipt = _TRIAL_RECEIPT if answer.get("is_canary") else ""
        return ServingVersion(version_id, sha256=sha256, trial_receipt=receipt), path

    def _built_in(self, problem: str, path: Path | None = None) -> tuple[ServingVersion, None]:
        # The path is for the operator only: what the sandbox gets, the model can read.
        logger.warning(
            "RareSpot in run %s: the built-in weights. %s%s",
            self._run_id,
            problem,
            f" Its file: {path}" if path else "",
        )
        return ServingVersion(problem=problem), None


def _problem(path: Path, sha256: str) -> str:
    """Why a run on this worker cannot use the file; empty when it can."""
    if not sha256:
        return "no SHA-256 is registered for its file"
    try:
        if sha256_file(path) == sha256:
            return ""
    except OSError as error:
        return f"its file cannot be read on this worker ({error.strerror})"
    return "its file does not have the registered SHA-256"


def _trial_metrics(workspace_dir: Path, version_id: str) -> dict[str, Any] | None:
    """What the detector noted when it finished on this version. Code in the sandbox can write
    anything there, so the note has to be a small regular file inside the workspace."""
    try:
        path = resolve_workspace_file(workspace_dir, _TRIAL_RECEIPT)
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            receipt = json.loads(handle.read(_TRIAL_RECEIPT_MAX_BYTES))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(receipt, dict) or receipt.get("version_id") != version_id:
        return None
    metrics = receipt.get("metrics")
    return metrics if isinstance(metrics, dict) else None
