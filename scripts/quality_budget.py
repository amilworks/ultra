"""Counts what makes the Go and Python code hard to change, and fails when a count goes up.

  make quality                        check the counts against quality-budget.json
  make quality ARGS="--list mypy"     show every place behind one count
  make quality ARGS=--write           lower the budget to today's counts (it never raises one)

It needs the `dev` extra of the Python runtime. The settings of Ruff and mypy, and which files they
check, are in pyproject.toml.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path, PurePath

ROOT = Path(__file__).resolve().parents[1]
BUDGET = ROOT / "quality-budget.json"
MAX_FILE_LINES = 1000
MAX_FUNCTION_LINES = 100
STRICT_RULES = "B,RUF,SIM,RET"
STRICT_SCOPE = "backend/deepagents_runtime/src"


def run(*command: str) -> tuple[int, str]:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode not in (0, 1):  # Ruff and mypy exit with 1 when they find something.
        sys.exit(f"{' '.join(command)} failed:\n{result.stdout}{result.stderr}")
    return result.returncode, result.stdout


def findings(line_pattern: str, *command: str) -> list[str]:
    found_something, output = run(*command)
    lines = [line for line in output.splitlines() if re.search(line_pattern, line)]
    if found_something and not lines:
        sys.exit(f"Cannot read the output of {command[0]}:\n{output}")
    return lines


def ruff_check(*arguments: str) -> list[str]:
    command = ("ruff", "check", "--no-cache", "--output-format", "concise", *arguments)
    return findings(r":\d+:\d+: ", *command)


def ruff_format() -> list[str]:
    return findings("^Would reformat: ", "ruff", "format", "--no-cache", "--check")


def mypy() -> list[str]:
    # The types of the runtime's packages come from the environment of this Python.
    command = ("mypy", "--cache-dir", os.devnull, "--python-executable", sys.executable)
    return findings(": error: ", *command)


def sources() -> Iterator[tuple[str, str]]:
    """Name and text of every Go and Python file but tests, generated code and third_party."""
    _, names = run("git", "ls-files", "-co", "--exclude-standard", "*.go", "*.py")
    for name in sorted(names.splitlines()):
        folders = PurePath(name).parent.parts
        if "tests" in folders or "third_party" in folders or name.endswith("_test.go"):
            continue
        if not (ROOT / name).exists():  # deleted, but still in the index
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        if not re.search(r"^// Code generated .* DO NOT EDIT\.$", text, re.MULTILINE):
            yield name, text


def functions(name: str, text: str) -> Iterator[tuple[int, int, str]]:
    """First line, last line and name of every function."""
    if name.endswith(".py"):
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                yield node.lineno, node.end_lineno, node.name
        return
    first = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith("func "):
            first, title = number, line.rstrip(" {")
        # gofmt ends a function with a brace alone at the start of a line, or in its only line.
        if first and (line == "}" or (first == number and line.endswith("}"))):
            yield first, number, title
            first = 0


def long_files() -> list[str]:
    lengths = ((name, text.count("\n")) for name, text in sources())
    return [f"{name}: {length} lines" for name, length in lengths if length > MAX_FILE_LINES]


def long_functions() -> list[str]:
    return [
        f"{name}:{first}: {last - first + 1} lines: {function}"
        for name, text in sources()
        for first, last, function in functions(name, text)
        if last - first + 1 > MAX_FUNCTION_LINES
    ]


RULES = {
    "long-file": (f"files over {MAX_FILE_LINES} lines", long_files),
    "long-function": (f"functions over {MAX_FUNCTION_LINES} lines", long_functions),
    "ruff": ("errors that Ruff finds", ruff_check),
    "ruff-strict": (
        f"errors in the Python runtime with the Ruff rules {STRICT_RULES}",
        lambda: ruff_check("--select", STRICT_RULES, STRICT_SCOPE),
    ),
    "unformatted": ("Python files that Ruff would format", ruff_format),
    "mypy": ("type errors in the Python runtime", mypy),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the counts in quality-budget.json.")
    parser.add_argument("--list", choices=RULES, help="show every place behind one count")
    parser.add_argument("--write", action="store_true", help="lower the budget to today's counts")
    options = parser.parse_args()
    if options.list:
        print(*RULES[options.list][1](), sep="\n")
        return 0

    budget = json.loads(BUDGET.read_text(encoding="utf-8")) if BUDGET.exists() else {}
    lowered = {}
    over = []
    for rule, (what, places) in RULES.items():
        count = len(places())
        limit = budget.get(rule, count if options.write else 0)
        lowered[rule] = min(count, limit)
        if count > limit:
            over.append(rule)
            verdict = f"OVER by {count - limit}"
        elif count < limit:
            verdict = f"ok, {limit - count} under"
        else:
            verdict = "ok"
        print(f"{rule:<14}{count:>5}  {verdict:<14}{what}", flush=True)

    if options.write:
        BUDGET.write_text(json.dumps(lowered, indent=2) + "\n", encoding="utf-8")
    elif any(count < budget.get(rule, 0) for rule, count in lowered.items()):
        # GitHub shows a notice on the page of the checks, also when they are green.
        notice = "::notice::" if os.getenv("GITHUB_ACTIONS") else ""
        print(f"{notice}Lower the budget: make quality ARGS=--write, and commit {BUDGET.name}")
    if over:
        print(f'Over the budget. To see every place: make quality ARGS="--list {over[0]}"')
    return bool(over)


if __name__ == "__main__":
    sys.exit(main())
