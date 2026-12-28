"""Every process of the runtime starts with the core packages and those of its own extra."""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

RUNTIME = Path(__file__).parents[1]
PROJECT = tomllib.loads((RUNTIME / "pyproject.toml").read_text(encoding="utf-8"))["project"]
CORE, EXTRAS = PROJECT["dependencies"], PROJECT["optional-dependencies"]

START = """
import importlib, pkgutil, sys
missing, names = set(sys.argv[1].split(",")), sys.argv[2:]

class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in missing:
            raise ModuleNotFoundError(f"{name} is not among the packages of this process")

sys.meta_path.insert(0, Missing())
for name in names:
    module = importlib.import_module(f"ultra_deepagents.{name}")
    for found in pkgutil.walk_packages(getattr(module, "__path__", []), f"{module.__name__}."):
        importlib.import_module(found.name)
"""


def distributions(requirements: list[str]) -> set[str]:
    return {re.split(r"[^\w.-]", line)[0].lower().replace("_", "-") for line in requirements}


@pytest.mark.parametrize(
    ("own", "modules"),
    [
        (CORE, ["training.worker", "training.rarespot", "worker"]),
        (CORE + EXTRAS["ngff"], ["ngff_service", "ngff"]),
        (
            CORE + EXTRAS["imaging"],
            ["image_service", "image_convert_worker", "imaging", "derivatives"],
        ),
        # The compute service copies the source, and has packages and a Python of its own.
        (["numpy", "pillow"], ["training.rarespot.finetune", "training.rarespot.evaluate"]),
    ],
    ids=["training", "ngff", "imaging", "compute service"],
)
def test_a_process_needs_no_package_of_another_one(own: list[str], modules: list[str]) -> None:
    others = distributions(CORE + EXTRAS["agent"] + EXTRAS["imaging"] + EXTRAS["ngff"])
    others -= distributions(own)
    missing = {
        package
        for package, sources in importlib.metadata.packages_distributions().items()
        if others.intersection(source.lower().replace("_", "-") for source in sources)
    }
    assert "deepagents" in missing

    subprocess.run(
        [sys.executable, "-c", START, ",".join(missing), *modules],
        check=True,
        env={**os.environ, "PYTHONPATH": str(RUNTIME / "src")},
    )
