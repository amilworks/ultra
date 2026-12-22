#!/usr/bin/env python3
"""Check portable Codex guidance without private settings or model calls.

This checks file presence, minimal skill metadata, local Markdown links and their
heading anchors, and protection of the private deployment skill. It does not grade instruction prose
or require a particular model, reasoning level, MCP server, or agent roster.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DOCS = (
    "AGENTS.md",
    "backend/controlplane/AGENTS.md",
    "backend/deepagents_runtime/AGENTS.md",
    "frontend/AGENTS.md",
    ".agents/guidance/codex.md",
    ".agents/guidance/verification.md",
)
REQUIRED_SKILLS = ("go-nats-development", "shadcn-ui")
PRIVATE_SKILLS = {"deploy-ultra-prod"}


# As in CommonMark and on GitHub, a ``` or ~~~ fence closes only with its own character,
# at least as long as it opened and indented at most three spaces, so a ~~~ example can
# show a ``` block. A ``` line whose info string holds a backtick opens no fence, and a
# fence that never closes runs to the end of the document.
CODE_FENCE = re.compile(
    r"(?ms)^(?P<fence>(?P<char>[`~])(?P=char){2,})(?!(?P=char))(?:(?<=~)[^\n]*|[^`\n]*)\n"
    r".*?(?:^ {0,3}(?P=fence)(?P=char)*[ \t]*$|\Z)"
)
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\n]+)\)")


def outside_code_fences(text: str) -> str:
    """Drop fenced blocks and inline code spans; examples there are not links."""
    return re.sub(r"`[^`\n]*`", "", CODE_FENCE.sub("", text))


def heading_anchors(text: str) -> set[str]:
    """GitHub-style heading slugs; repeated headings get -1, -2, ... suffixes.

    Headings inside ``` or ~~~ fences are examples, not anchors, and a fence that
    never closes runs to the end of the document. Known limits, each of which
    reports a valid GitHub anchor as missing:
    - slugs come from the raw heading source, not its rendered text, so a link,
      _emphasis_ or an HTML entity in a heading gives a slug GitHub does not;
    - only ATX headings (``## Title``) starting in column 0 count; setext and
      indented headings do not;
    - HTML ids such as ``<a id="name">`` are not recognised.
    """
    anchors: set[str] = set()
    for heading in re.findall(r"(?m)^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", CODE_FENCE.sub("", text)):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        anchor, repeat = slug, 0
        while anchor in anchors:
            repeat += 1
            anchor = f"{slug}-{repeat}"
        anchors.add(anchor)
    return anchors


def metadata_errors(path: Path, text: str) -> list[str]:
    """Validate the required metadata shape, not the entire YAML specification."""
    match = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", text, re.DOTALL)
    if match is None:
        return ["missing YAML frontmatter"]
    frontmatter = match.group(1)
    names = re.findall(r"^name:\s*([^\n]+)", frontmatter, re.MULTILINE)
    if len(names) != 1 or names[0].strip().strip("\"'") != path.parent.name:
        return ["skill name must occur once and match its directory"]
    descriptions = re.findall(
        r"^description:[ \t]*(.*?)(?=^[A-Za-z_][\w-]*:|\Z)",
        frontmatter,
        re.MULTILINE | re.DOTALL,
    )
    if len(descriptions) != 1:
        return ["description must occur once"]
    description = descriptions[0].strip()
    if description.splitlines()[0:1] in ([">"], [">-"], ["|"], ["|-"]):
        description = "\n".join(description.splitlines()[1:]).strip()
    if not description.strip("\"'").strip():
        return ["description must not be empty"]
    return []


def link_targets(text: str) -> list[str]:
    """Inline link destinations outside code, without a title or angle brackets."""
    return [
        target.strip().split(' "', 1)[0].strip("<>")
        for target in LINK.findall(outside_code_fences(text))
    ]


def local_links(path: Path, text: str) -> list[tuple[str, Path]]:
    """Links to local paths, resolved from the linking file; #fragment-only links name none."""
    links = []
    for target in link_targets(text):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        links.append((target, path.parent / unquote(parsed.path)))
    return links


def local_link_errors(path: Path, text: str) -> list[str]:
    """Report local links whose file, or whose heading anchor, does not exist.

    A fragment-only link ([x](#section)) names a heading of this document. A
    fragment after a query (x.md?plain=1#L1) selects a view, not a heading, so
    only its path is checked.
    """
    errors = []
    for target in link_targets(text):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc:
            continue
        linked = path.parent / unquote(parsed.path) if parsed.path else path
        fragment = "" if parsed.query else unquote(parsed.fragment).lower()
        if not linked.exists():
            errors.append(f"missing local link: {target}")
        elif fragment and linked.suffix == ".md" and linked.is_file():
            anchors = heading_anchors(linked.read_text(encoding="utf-8", errors="replace"))
            if fragment not in anchors:
                errors.append(f"missing anchor: {target}")
    return errors


def ignored_link_errors(root: Path, links: list[tuple[Path, str, Path]]) -> list[str]:
    """A link into ignored or out-of-repo files passes locally but breaks in a clean clone.

    Tracked files exist in every clone, so an ignore rule that matches one is not an error.
    """
    if not (root / ".git").exists():
        return []
    errors: list[str] = []
    inside: dict[str, list[tuple[Path, str]]] = {}
    for label, target, linked in links:
        try:
            relative = linked.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            errors.append(f"{label}: local link leaves the repository: {target}")
            continue
        inside.setdefault(relative, []).append((label, target))
    if inside:
        # -z keeps paths with spaces or non-ASCII bytes unquoted and unsplit.
        result = subprocess.run(
            ["git", "check-ignore", "-z", "--stdin"],
            cwd=root,
            input="\0".join(inside) + "\0",
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            return errors + ["cannot inspect ignore rules for local links"]
        for relative in filter(None, result.stdout.split("\0")):
            errors.extend(
                f"{label}: local link targets an ignored path: {target}"
                for label, target in inside.get(relative, ())
            )
    return errors


def validate(root: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    links: list[tuple[Path, str, Path]] = []
    documents = {root / name for name in REQUIRED_DOCS}
    skills = root / ".agents" / "skills"
    for name in REQUIRED_SKILLS:
        documents.add(skills / name / "SKILL.md")

    if skills.is_dir():
        for folder in sorted(skills.iterdir()):
            if not folder.is_dir() or folder.name in PRIVATE_SKILLS:
                continue
            documents.add(folder / "SKILL.md")
            documents.update(folder.rglob("*.md"))

    for path in sorted(documents):
        label = path.relative_to(root)
        if not path.is_file():
            errors.append(f"{label}: missing required guidance")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{label}: unreadable text ({exc})")
            continue
        if not text.strip():
            errors.append(f"{label}: empty guidance")
            continue
        if path.name == "SKILL.md":
            errors.extend(f"{label}: {error}" for error in metadata_errors(path, text))
        errors.extend(f"{label}: {error}" for error in local_link_errors(path, text))
        links.extend(
            (label, target, linked) for target, linked in local_links(path, text) if linked.exists()
        )
    errors.extend(ignored_link_errors(root, links))
    return errors, len(documents)


def private_skill_errors(root: Path) -> list[str]:
    """Keep operational access out of version control; work in clean CI clones."""
    if not (root / ".git").exists():
        return []
    errors = []
    for name in sorted(PRIVATE_SKILLS):
        relative = f".agents/skills/{name}/SKILL.md"
        tracked = subprocess.run(
            ["git", "ls-files", "--", f".agents/skills/{name}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if tracked.returncode != 0:
            errors.append("cannot inspect private-skill tracking")
        elif tracked.stdout.strip():
            errors.append(f"private skill {name} must not be tracked")
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--", relative],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if ignored.returncode != 0:
            errors.append(f"private skill {name} needs an explicit ignore rule")
    return errors


def portable_ignore_errors(root: Path) -> list[str]:
    """Catch local excludes that would make required guidance disappear in a clone."""
    if not (root / ".git").exists():
        return []
    errors = []
    paths = list(REQUIRED_DOCS) + [f".agents/skills/{name}/SKILL.md" for name in REQUIRED_SKILLS]
    for relative in paths:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", "--", relative],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            errors.append(f"portable guidance is ignored: {relative}")
        elif result.returncode != 1:
            errors.append(f"cannot inspect ignore rules for {relative}")
    return errors


def main() -> int:
    errors, count = validate(ROOT)
    errors.extend(private_skill_errors(ROOT))
    errors.extend(portable_ignore_errors(ROOT))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Codex guidance verified: {count} portable Markdown files; private skill excluded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
