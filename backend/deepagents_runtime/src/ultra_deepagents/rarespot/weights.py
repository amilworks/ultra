"""Which weights a detection runs on, and how its report names them.

The sandbox image contains one checkpoint. A worker can give a run another
version (training/serving.py): it mounts the file and describes it in the
environment. Both sides of that hand-over are here.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ultra_deepagents.rarespot.artifacts import sha256_file, write_json

BUILT_IN_WEIGHTS = Path("/opt/rarespot/RareSpotWeights.pt")
MOUNTED_WEIGHTS = Path("/opt/rarespot/serving.pt")
SERVING_ENV = "ULTRA_RARESPOT_SERVING"

BUILT_IN = "built into the sandbox image"
PROMOTED = "promoted version"
ON_TRIAL = "version on a live trial"
NAMED = "file named by the caller"


@dataclass(frozen=True)
class ServingVersion:
    """What a worker tells the sandbox about the version that answers a run."""

    version_id: str = ""
    # Of the mounted file. Empty: nothing is mounted, the built-in weights answer.
    sha256: str = ""
    # Why the built-in weights answer in place of a promoted version.
    problem: str = ""
    # Where to note a finished detection; set while the version is on a live trial.
    trial_receipt: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_env(cls) -> ServingVersion:
        given = json.loads(os.getenv(SERVING_ENV) or "{}")
        # The worker can be of a newer release than the sandbox image.
        return cls(**{field.name: given.get(field.name, "") for field in fields(cls)})


@dataclass(frozen=True)
class WeightsIdentity:
    """What a report says about the weights besides their SHA-256."""

    source: str
    version_id: str = ""
    problem: str = ""


NAMED_FILE = WeightsIdentity(NAMED)


def choose_weights(requested: str | None, given: ServingVersion) -> tuple[Path, WeightsIdentity]:
    """The weights the caller names, else the version this run was given, else the built-in ones."""
    not_used = f"Version {given.version_id} was not used"
    if requested:
        problem = f"{not_used}: --weights names another file." if given.sha256 else ""
        return Path(requested), WeightsIdentity(NAMED, problem=problem)
    if not given.sha256:
        return BUILT_IN_WEIGHTS, WeightsIdentity(BUILT_IN, given.version_id, given.problem)
    try:
        if sha256_file(MOUNTED_WEIGHTS) == given.sha256:
            source = ON_TRIAL if given.trial_receipt else PROMOTED
            return MOUNTED_WEIGHTS, WeightsIdentity(source, given.version_id)
        problem = f"{not_used}: its file does not have the registered SHA-256."
    except OSError as error:
        problem = f"{not_used}: its file cannot be read in the sandbox ({error.strerror})."
    return BUILT_IN_WEIGHTS, WeightsIdentity(BUILT_IN, problem=problem)


def note_trial_run(given: ServingVersion, metrics: dict[str, Any]) -> None:
    """Tell the worker that a detection finished on the version that is on a live trial."""
    with contextlib.suppress(OSError):  # the detection is done, with or without the note
        write_json(Path(given.trial_receipt), {"version_id": given.version_id, "metrics": metrics})
