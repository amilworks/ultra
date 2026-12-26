#!/usr/bin/env python3
"""Render the production Caddy configuration from server-side env files."""

from __future__ import annotations

import argparse
from pathlib import Path
from string import Template


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        normalized = value.strip()
        if (normalized.startswith('"') and normalized.endswith('"')) or (
            normalized.startswith("'") and normalized.endswith("'")
        ):
            normalized = normalized[1:-1]
        values[key.strip()] = normalized
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ultra-env", required=True, help="Path to ultra-backend.env")
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        help="Optional additional env file to overlay after ultra-backend.env. Can be passed multiple times.",
    )
    parser.add_argument(
        "--template",
        action="append",
        default=[],
        help="Render only the named template file (for example: Caddyfile.single-host.template). Can be passed multiple times.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the rendered configuration is written",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    env = {}
    env.update(load_env(Path(args.ultra_env).expanduser().resolve()))
    for extra_env in args.extra_env:
        env.update(load_env(Path(extra_env).expanduser().resolve()))
    selected_templates = set(args.template)

    for template_path in sorted((repo_root / "deploy" / "caddy").glob("*.template")):
        if selected_templates and template_path.name not in selected_templates:
            continue
        rendered = Template(template_path.read_text(encoding="utf-8")).substitute(env)
        (output_dir / template_path.stem).write_text(rendered, encoding="utf-8")

    print(f"Rendered the Caddy configuration to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
