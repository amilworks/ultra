"""One commit always gives the sandbox image the same packages."""

from __future__ import annotations

import itertools
import re
import shlex
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

RECIPE = Path(__file__).resolve().parents[1] / "deploy/docker/deepagents-sandbox.Dockerfile"
CONSTRAINTS = RECIPE.with_suffix(".constraints.txt")


def packages_of(command: str) -> list[tuple[dict[str, str], list[str]]]:
    """The options with a value, and the packages, of each such command in the recipe."""
    text = RECIPE.read_text(encoding="utf-8").replace("\\\n", " ")
    found = []
    for line in re.findall(r"^RUN (.+)$", text, re.MULTILINE):
        words = shlex.shlex(line, posix=True, punctuation_chars=True)
        words.whitespace_split = True
        words.commenters = ""
        for _, group in itertools.groupby(words, lambda word: set(word) <= set("&;|")):
            before, called, arguments = " ".join(group).partition(command)
            if called and not before:
                option = r" (--constraint|--index-url|-p|-c) (\S+)"
                rest = re.sub(option, "", arguments).split()
                packages = [word for word in rest if not word.startswith("-")]
                found.append((dict(re.findall(option, arguments)), packages))
    assert len(found) == text.count(command)
    return found


def test_every_python_package_has_one_version():
    lines = CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    pins = [line.split("==") for line in lines if line and not line.startswith("#")]
    versions = {canonicalize_name(name): version for name, version in pins}
    assert len(versions) == len(pins)

    for options, packages in packages_of("python -m pip install"):
        assert packages
        for package in map(Requirement, packages):
            version = versions[canonicalize_name(package.name)]
            assert package.specifier.contains(version), f"{package} and {version}"
            # pip and torch come before the file, so the recipe itself has their versions.
            assert (
                options.get("--constraint") == "/opt/constraints.txt"
                or str(package.specifier) == f"=={version}"
            ), package


def test_every_package_of_the_conda_environment_has_one_version():
    ((_, packages),) = packages_of("micromamba create")

    assert "graph-tool=2.98" in packages
    for package in packages:
        assert re.fullmatch(r"[a-z-]+=\d+(\.\d+)+", package), package
