"""Behavior checks for the portable instruction validator (standard library only)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "verify_codex_agents", Path(__file__).parents[1] / "scripts/verify_codex_agents.py"
)
assert SPEC is not None and SPEC.loader is not None
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class GuidanceValidationTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        for relative in validator.REQUIRED_DOCS:
            self.put(relative, "# Guidance\n")
        for name in validator.REQUIRED_SKILLS:
            self.put(
                f".agents/skills/{name}/SKILL.md",
                f"---\nname: {name}\ndescription: A focused workflow.\n---\n# Skill\n",
            )

    def put(self, relative, text):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def test_clean_clone_does_not_require_personal_config_or_private_skills(self):
        errors, count = validator.validate(self.root)
        self.assertEqual(errors, [])
        self.assertGreaterEqual(count, len(validator.REQUIRED_DOCS))

    def test_missing_guidance_is_actionable(self):
        (self.root / "frontend/AGENTS.md").unlink()
        errors, _ = validator.validate(self.root)
        self.assertIn("frontend/AGENTS.md: missing required guidance", errors)

    def test_broken_relative_reference_fails(self):
        self.put("AGENTS.md", "Read [workflow](.agents/guidance/missing.md).\n")
        errors, _ = validator.validate(self.root)
        self.assertTrue(any("missing local link" in error for error in errors))

    def test_external_links_and_examples_do_not_require_local_files(self):
        self.put(
            "AGENTS.md",
            "## Section\n[Docs](https://example.com/docs) [Here](#section)\n"
            "```md\n[Example](not-a-real-file.md)\n```\n",
        )
        self.assertEqual(validator.validate(self.root)[0], [])

    def test_inline_code_examples_are_not_links(self):
        self.put("AGENTS.md", "Write `[Example](not-a-real-file.md)` for a link.\n")
        self.assertEqual(validator.validate(self.root)[0], [])

    def test_link_into_ignored_local_files_fails_before_a_clean_clone_does(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        self.put(".gitignore", ".agents/skills/deploy-ultra-prod/\n")
        self.put(".agents/skills/deploy-ultra-prod/SKILL.md", "Local test data.\n")
        self.put("AGENTS.md", "[Deploy](.agents/skills/deploy-ultra-prod/SKILL.md)\n")
        errors, _ = validator.validate(self.root)
        self.assertTrue(any("targets an ignored path" in error for error in errors))
        # A tracked file reaches every clone even when an ignore rule matches it.
        subprocess.run(["git", "add", "--force", "--", "."], cwd=self.root, check=True)
        self.assertEqual(validator.validate(self.root)[0], [])

    def test_link_to_missing_heading_anchor_fails(self):
        self.put(".agents/guidance/codex.md", "# Setup\n\n## Scheduled runs\n")
        self.put("AGENTS.md", "[Runs](.agents/guidance/codex.md#scheduled-runs)\n")
        self.assertEqual(validator.validate(self.root)[0], [])
        self.put("AGENTS.md", "[Runs](.agents/guidance/codex.md#absent)\n")
        errors, _ = validator.validate(self.root)
        self.assertIn("AGENTS.md: missing anchor: .agents/guidance/codex.md#absent", errors)

    def test_heading_anchors_follow_github_slug_rules(self):
        self.put(".agents/guidance/codex.md", "## The `--chart-*` token map\n## A\n## A\n")
        self.put(
            "AGENTS.md",
            "[Map](.agents/guidance/codex.md#the---chart--token-map)\n"
            "[Second A](.agents/guidance/codex.md#a-1)\n",
        )
        self.assertEqual(validator.validate(self.root)[0], [])
        self.put("AGENTS.md", "[Third A](.agents/guidance/codex.md#a-2)\n")
        self.assertIn(
            "AGENTS.md: missing anchor: .agents/guidance/codex.md#a-2",
            validator.validate(self.root)[0],
        )

    def test_fragment_only_link_names_a_heading_of_its_own_document(self):
        self.put(".agents/guidance/codex.md", "## Section\n")
        self.put("AGENTS.md", "# Guidance\n[Here](#section)\n")
        self.assertEqual(validator.validate(self.root)[0], ["AGENTS.md: missing anchor: #section"])
        self.put("AGENTS.md", "# Guidance\n## Section\n[Here](#section)\n")
        self.assertEqual(validator.validate(self.root)[0], [])

    def test_fragment_after_a_query_is_not_a_heading_anchor(self):
        self.put("AGENTS.md", "[Line](.agents/guidance/codex.md?plain=1#L1)\n")
        self.assertEqual(validator.validate(self.root)[0], [])
        self.put("AGENTS.md", "[Line](.agents/guidance/absent.md?plain=1#L1)\n")
        self.assertEqual(
            validator.validate(self.root)[0],
            ["AGENTS.md: missing local link: .agents/guidance/absent.md?plain=1#L1"],
        )

    def test_tilde_fence_holds_examples_not_headings_or_links(self):
        # The ``` block inside the ~~~ example must not end the ~~~ fence early.
        self.put(
            ".agents/guidance/codex.md",
            "# Setup\n~~~md\n```sh\nmake\n```\n## Ghost\n[Example](absent.md)\n~~~\n",
        )
        self.put("AGENTS.md", "[Ghost](.agents/guidance/codex.md#ghost)\n")
        self.assertEqual(
            validator.validate(self.root)[0],
            ["AGENTS.md: missing anchor: .agents/guidance/codex.md#ghost"],
        )

    def test_longer_fence_holds_a_shorter_fence_example(self):
        self.put(
            ".agents/guidance/codex.md",
            "# Setup\n````md\n```sh\nmake\n```\n## Ghost\n[Example](absent.md)\n````\n",
        )
        self.put("AGENTS.md", "[Ghost](.agents/guidance/codex.md#ghost)\n")
        self.assertEqual(
            validator.validate(self.root)[0],
            ["AGENTS.md: missing anchor: .agents/guidance/codex.md#ghost"],
        )

    def test_unclosed_fence_runs_to_the_end_of_the_document(self):
        # The ``` line is too short to close the ```` fence, so the fence never closes.
        self.put(
            ".agents/guidance/codex.md",
            "# Setup\n````\n```\n## Ghost\n[Example](absent.md)\n",
        )
        self.put("AGENTS.md", "[Ghost](.agents/guidance/codex.md#ghost)\n")
        self.assertEqual(
            validator.validate(self.root)[0],
            ["AGENTS.md: missing anchor: .agents/guidance/codex.md#ghost"],
        )

    def test_only_a_bare_fence_at_least_as_long_closes(self):
        # ```sh cannot close a ``` fence; a longer ```` can.
        self.put("AGENTS.md", "```\n```sh\n[Example](absent.md)\n````\n[Missing](missing.md)\n")
        self.assertEqual(
            validator.validate(self.root)[0], ["AGENTS.md: missing local link: missing.md"]
        )

    def test_closing_fence_may_be_indented_up_to_three_spaces(self):
        self.put("AGENTS.md", "```sh\nmake\n   ```\n[Missing](absent.md)\n")
        self.assertEqual(
            validator.validate(self.root)[0], ["AGENTS.md: missing local link: absent.md"]
        )

    def test_backtick_in_a_backtick_info_string_opens_no_fence(self):
        self.put("AGENTS.md", "```` ``` ```` marks a fence.\n[Missing](absent.md)\n")
        self.assertEqual(
            validator.validate(self.root)[0], ["AGENTS.md: missing local link: absent.md"]
        )

    def test_link_leaving_the_repository_fails(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "outside.md"
        target.write_text("# Outside\n", encoding="utf-8")
        relative = os.path.relpath(target, self.root)
        self.put("AGENTS.md", f"[Out]({relative})\n")
        errors, _ = validator.validate(self.root)
        self.assertIn(f"AGENTS.md: local link leaves the repository: {relative}", errors)

    def test_link_after_code_block_is_still_checked(self):
        self.put("AGENTS.md", "```md\nexample\n```\n[Missing](absent.md)\n")
        self.assertTrue(validator.validate(self.root)[0])

    def test_folded_description_is_supported_but_empty_is_not(self):
        relative = ".agents/skills/go-nats-development/SKILL.md"
        self.put(relative, "---\nname: go-nats-development\ndescription: >-\n  Useful.\n---\n")
        self.assertEqual(validator.validate(self.root)[0], [])
        self.put(relative, "---\nname: go-nats-development\ndescription: ''\n---\n")
        self.assertTrue(
            any("description must not be empty" in e for e in validator.validate(self.root)[0])
        )

    def test_wrong_skill_identity_and_dangling_reference_are_detected(self):
        self.put(
            ".agents/skills/go-nats-development/SKILL.md",
            "---\nname: old-name\ndescription: Useful.\n---\n",
        )
        self.put(".agents/skills/go-nats-development/references/extra.md", "[Missing](absent.md)\n")
        errors, _ = validator.validate(self.root)
        self.assertTrue(any("skill name" in error for error in errors))
        self.assertTrue(any("missing local link" in error for error in errors))

    def test_private_skill_needs_ignore_rule_and_must_not_be_tracked(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        self.assertTrue(validator.private_skill_errors(self.root))
        self.put(".gitignore", ".agents/skills/deploy-ultra-prod/\n")
        self.assertEqual(validator.private_skill_errors(self.root), [])
        self.put(".agents/skills/deploy-ultra-prod/SKILL.md", "Local test data.\n")
        subprocess.run(
            ["git", "add", "--force", "--", ".agents/skills/deploy-ultra-prod/SKILL.md"],
            cwd=self.root,
            check=True,
        )
        self.assertTrue(
            any(
                "must not be tracked" in error
                for error in validator.private_skill_errors(self.root)
            )
        )

    def test_local_exclude_cannot_hide_required_portable_guidance(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        self.assertEqual(validator.portable_ignore_errors(self.root), [])
        self.put(".git/info/exclude", ".agents/guidance/\n")
        errors = validator.portable_ignore_errors(self.root)
        self.assertTrue(any(".agents/guidance/codex.md" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
