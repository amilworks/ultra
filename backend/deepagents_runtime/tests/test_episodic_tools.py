"""Episodic memory tool tests."""

from __future__ import annotations

import json
from typing import Any

import pytest
from tool_harness import FakeControlPlane, call_tool
from ultra_deepagents.agent import build_research_agent
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.episodic.tools import build_episodic_tools
from ultra_deepagents.settings import RuntimeSettings

_PATH = "/v2/runs/run-now/episodic-search"


def _settings() -> RuntimeSettings:
    return RuntimeSettings(
        openai_base_url="http://localhost:8001/v1",
        openai_model="deepseek_v4",
        control_base_url="http://control.test",
        control_worker_token="trace-worker-secret",
    )


def _context(*, user_id: str = "user-1") -> AgentRunContext:
    return AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id=user_id,
        project_id="proj",
        thread_id="thread-now",
        run_id="run-now",
        goal="What did we conclude about the prairie dog density last time?",
        run_lease_worker_id="worker-a",
        run_lease_token="lease-secret",
    )


def _search(**arguments: Any) -> dict[str, Any]:
    tools = build_episodic_tools(_settings())
    return json.loads(call_tool(tools, "search_past_research", _context(), **arguments))


def test_the_search_is_made_for_the_run_and_its_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {
        "hits": [
            {
                "run_id": "run-old",
                "thread_id": "thread-old",
                "title": "Prairie dog density 2024",
                "goal": "Compare 2024 burrow density",
                "response_snippet": "Mean burrow density 12.3 per hectare.",
                "completed_at": "2026-05-14T10:00:00Z",
            }
        ]
    }
    control = FakeControlPlane(monkeypatch, {_PATH: found})

    assert _search(query=" prairie dog density ", since_days=30) == {"ok": True, **found}

    assert control.sent == [
        (
            f"http://control.test{_PATH}",
            {"query": "prairie dog density", "limit": 8, "since_days": 30},
        )
    ]
    headers = control.requests[0].headers
    assert {name: value for name, value in headers.items() if name.startswith("x-ultra-")} == {
        "x-ultra-worker-token": "trace-worker-secret",
        "x-ultra-run-id": "run-now",
        "x-ultra-user-id": "user-1",
        "x-ultra-org-id": "org-1",
        "x-ultra-worker-id": "worker-a",
        "x-ultra-run-lease-token": "lease-secret",
    }


def test_without_arguments_the_latest_runs_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    control = FakeControlPlane(monkeypatch, {_PATH: {"hits": []}})

    assert _search() == {"ok": True, "hits": []}
    _search(since_days=-1)

    assert [body for _, body in control.sent] == [{"query": "", "limit": 8}] * 2


def test_a_search_that_failed_does_not_look_like_an_empty_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeControlPlane(monkeypatch, {_PATH: (503, {"error": "the history is not ready"})})

    assert _search(query="x") == {
        "ok": False,
        "error": "unavailable",
        "message": "the history is not ready",
        "retryable": True,
    }


def test_agent_registers_episodic_tool_for_authenticated_user(monkeypatch):
    captured: dict = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    build_research_agent(_settings(), model=object(), backend=object(), context=_context())

    tool_names = {getattr(t, "name", "") for t in captured["tools"]}
    assert "search_past_research" in tool_names
    assert "search_past_research" in captured["system_prompt"]


def test_agent_omits_episodic_tool_for_anonymous_context(monkeypatch):
    captured: dict = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr("ultra_deepagents.agent.build.create_deep_agent", fake_create_deep_agent)
    build_research_agent(
        _settings(), model=object(), backend=object(), context=_context(user_id="")
    )

    tool_names = {getattr(t, "name", "") for t in captured["tools"]}
    assert "search_past_research" not in tool_names
    assert "search_past_research" not in captured["system_prompt"]
