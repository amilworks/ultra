"""Memory correctness guards.

These cover the parts of the memory contract that previously had no test and
that the live review exercised by hand: app/org-owned files are read-only to the
agent, learned preferences persist and are re-loaded on a later run for the same
user, and org policy memory is shared within an org but isolated across orgs.
"""

from __future__ import annotations

from pathlib import Path

from deepagents.middleware.filesystem import _check_fs_permission
from fake_agent import ScriptedModel
from langchain_core.messages import AIMessage
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.agent.backends import (
    MEMORY_PERMISSIONS,
    resolve_org_policies_root,
    resolve_user_memory_root,
)
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.settings import RuntimeSettings


def _settings(tmp_path: Path) -> RuntimeSettings:
    return RuntimeSettings(
        workspace_root=str(tmp_path / "ws"),
        memory_root=str(tmp_path / "mem"),
        artifact_root=str(tmp_path / "art"),
    )


def _context(
    *, user_id: str, org_id: str, run_id: str, goal: str = "Analyze a dataset."
) -> AgentRunContext:
    return AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id=org_id,
        user_id=user_id,
        project_id="proj",
        thread_id=f"thread-{run_id}",
        run_id=run_id,
        goal=goal,
    )


def _system_prompt(settings: RuntimeSettings, context: AgentRunContext) -> str:
    """The system prompt that the model of a run gets."""
    model = ScriptedModel(answers=[AIMessage(content="ok")])
    agent = build_research_agent(
        settings,
        model=model,
        workspace_dir=Path(settings.workspace_root) / context.run_id,
        context=context,
    )
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context=context)
    [(messages, _tools)] = model.calls
    return messages[0].text


# --- C1: app/org-owned memory is read-only to the agent ----------------------


def test_memory_permissions_deny_app_and_org_owned_writes():
    deny = lambda path: _check_fs_permission(MEMORY_PERMISSIONS, "write", path)  # noqa: E731
    allow = lambda path: _check_fs_permission(MEMORY_PERMISSIONS, "read", path)  # noqa: E731

    # App-owned profile, all org policy files, and developer-owned skills: writes denied.
    assert deny("/memories/user_profile.md") == "deny"
    assert deny("/policies/lab_policy.md") == "deny"
    assert deny("/policies/nested/anything.md") == "deny"
    assert deny("/skills/computational-experiment-rigor/SKILL.md") == "deny"
    assert deny("/skills/scientific-reporting/references/anything.md") == "deny"
    # Agent-owned memory stays writable.
    assert deny("/memories/preferences.md") == "allow"
    assert deny("/memories/research_context/attention.md") == "allow"
    # Reads are never blocked (the agent must load these).
    assert allow("/memories/user_profile.md") == "allow"
    assert allow("/policies/lab_policy.md") == "allow"
    assert allow("/skills/computational-experiment-rigor/SKILL.md") == "allow"


# --- C2: learned preferences persist and reload on a later run ---------------


def test_user_memory_roundtrip_reloads_persisted_preference(tmp_path: Path):
    settings = _settings(tmp_path)
    user_id = "researcher-roundtrip"
    memory_root = resolve_user_memory_root(settings, user_id)
    memory_root.mkdir(parents=True, exist_ok=True)
    preference = "Always report uncertainty as 95% confidence intervals."
    (memory_root / "preferences.md").write_text(
        f"# Preferences\n\n## Uncertainty\n{preference}\n", encoding="utf-8"
    )

    prompt = _system_prompt(settings, _context(user_id=user_id, org_id="org-1", run_id="run-read"))

    assert preference in prompt, "persisted preference not reloaded into prompt"


# --- W3: org policy is shared within an org and isolated across orgs ---------


def test_org_policy_loaded_and_isolated_across_orgs(tmp_path: Path):
    settings = _settings(tmp_path)
    policy_text = "Lab policy: cite primary sources; never disclose raw subject identifiers."
    org_a_root = resolve_org_policies_root(settings, "org-alpha")
    org_a_root.mkdir(parents=True, exist_ok=True)
    (org_a_root / "lab_policy.md").write_text(policy_text, encoding="utf-8")

    # User in org-alpha sees the policy.
    alice = _context(user_id="alice", org_id="org-alpha", run_id="run-a")
    assert policy_text in _system_prompt(settings, alice)

    # User in a different org does not.
    bob = _context(user_id="bob", org_id="org-beta", run_id="run-b")
    assert policy_text not in _system_prompt(settings, bob)
