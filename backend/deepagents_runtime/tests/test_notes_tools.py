"""Run-scoped private Notes tool and trace contracts."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fake_agent import agent_arguments, text_delta, tool_failed, tool_finished, tool_started
from langchain.agents.middleware import ModelRequest
from langchain.agents.middleware.types import ModelResponse
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import Field
from tool_harness import FakeControlPlane, call_tool
from ultra_deepagents.agent import (
    RunSurface,
    UltraRunContextPromptMiddleware,
    build_notes_run_context_brief,
    build_research_agent,
    build_run_context_brief,
)
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.notes.access import note_access_from_selection_context
from ultra_deepagents.notes.tools import (
    NOTE_TOOL_NAMES,
    build_notes_tools,
    note_append_proposal_goal_authorized,
)
from ultra_deepagents.runner import (
    _subagent_message_event_from_stream_event,
    _tool_event_from_stream_event,
)
from ultra_deepagents.schemas import RunJobEnvelope

_SEARCH = "/v2/runs/run-1/note-search"
_READ = "/v2/runs/run-1/note-read"
_PROPOSE = "/v2/runs/run-1/note-append-proposals"


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    bound_tool_names: list[list[str]] = Field(default_factory=list)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        _ = tool_choice, kwargs
        self.bound_tool_names.append([str(getattr(tool, "name", "") or "") for tool in tools])
        return self

    def _get_ls_params(self, stop=None, **kwargs):
        _ = stop, kwargs
        return {"ls_provider": "openai", "ls_model_name": "fake-ultra-model"}


def _settings(**overrides) -> RuntimeSettings:
    values = {
        "openai_base_url": "http://localhost:8001/v1",
        "openai_model": "deepseek_v4",
        "control_base_url": "http://control.test",
        "control_worker_token": "worker-secret",
    }
    values.update(overrides)
    return RuntimeSettings(**values)


def _context(
    *,
    mode: str = "search",
    goal: str = "Find my calibration note and add this result to the note.",
    notes: list[dict] | None = None,
    allow_append_proposal: bool = True,
    proposal_feature_enabled: bool = True,
) -> AgentRunContext:
    return AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-1",
        run_id="run-1",
        goal=goal,
        selection_context={
            "source": "chat",
            "note_access": {
                "mode": mode,
                "notes": notes or [],
                "allow_append_proposal": allow_append_proposal,
            },
        },
        run_metadata={"model_notes_proposals_enabled": proposal_feature_enabled},
        run_lease_worker_id="worker-1",
        run_lease_token="lease-secret",
    )


def _call(name: str, context: AgentRunContext, /, **arguments: Any) -> dict[str, Any]:
    tools = build_notes_tools(_settings(), context=context)
    return json.loads(call_tool(tools, name, context, **arguments))


def _hit(note_id: str, **changes: Any) -> dict[str, Any]:
    """A note as the control plane's search finds it."""
    return {
        "note_id": note_id,
        "title": "Calibration",
        "snippet": "Needle drift was 2 μm.",
        "pinned": False,
        "revision": 1,
        "updated_at": "2026-08-25T12:00:00Z",
        "content_updated_at": "2026-08-24T12:00:00Z",
        **changes,
    }


def _chunk(**changes: Any) -> dict[str, Any]:
    """The control plane's answer to a read of note-a."""
    body = changes.get("body_markdown", "Measured 2 μm after calibration.")
    return {
        "note_id": "note-a",
        "title": "Calibration log",
        "revision": 7,
        "content_digest": "sha256:" + "a" * 64,
        "body_markdown": body,
        "start_byte": 0,
        "end_byte": len(body.encode()),
        "next_cursor": "",
        "has_more": False,
        "read_token": "read-token",
        **changes,
    }


def _proposal(**changes: Any) -> dict[str, Any]:
    """The control plane's answer to a proposal for note-a."""
    return {
        "proposal_id": "proposal-1",
        "note_id": "note-a",
        "note_title": "Calibration log",
        "expected_revision": 7,
        "status": "pending",
        "expires_at": "2026-08-25T12:10:00Z",
        "created_at": "2026-08-25T12:00:00Z",
        **changes,
    }


def _without(answer: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in answer.items() if name != key}


def test_note_access_parser_is_typed_bounded_and_fail_closed():
    scope = note_access_from_selection_context(
        {
            "note_access": {
                "mode": "SEARCH",
                "notes": [
                    {"note_id": "note-a", "revision": 4},
                    *({"note_id": f"note-{index}", "revision": index + 1} for index in range(19)),
                ],
                "attacker_mode": "all_users",
                "allow_append_proposal": True,
            },
            "notes": {"mode": "search_all"},
        }
    )

    assert scope.mode == "search"
    assert scope.notes[0].note_id == "note-a"
    assert scope.notes[0].revision == 4
    assert len(scope.notes) == 20
    assert scope.allow_append_proposal is True

    assert not note_access_from_selection_context({"note_access": {"mode": "all"}}).enabled
    assert not note_access_from_selection_context(
        {"note_access": {"mode": "selected", "notes": []}}
    ).enabled
    assert not note_access_from_selection_context(
        {
            "note_access": {
                "mode": "search",
                "notes": [],
                "allow_append_proposal": "yes",
            }
        }
    ).enabled
    assert not note_access_from_selection_context(
        {
            "note_access": {
                "mode": "search",
                "notes": [
                    {"note_id": "note-a", "revision": 4},
                    {"note_id": "note-a", "revision": 99},
                ],
            }
        }
    ).enabled
    assert not note_access_from_selection_context(
        {
            "note_access": {
                "mode": "search",
                "notes": [
                    {"note_id": f"note-{index}", "revision": index + 1} for index in range(21)
                ],
            }
        }
    ).enabled


def test_job_normalizes_note_scope():
    job = RunJobEnvelope.from_dict(
        {
            "run_id": "run-1",
            "thread_id": "thread-1",
            "user_id": "user-1",
            "goal": "Use the attached note.",
            "selection_context": {
                "source": "chat",
                "note_access": {
                    "mode": "selected",
                    "notes": [{"note_id": "note-a", "revision": 7, "title": "private"}],
                    "allow_append_proposal": True,
                },
            },
        }
    )
    assert job.selection_context["note_access"] == {
        "mode": "selected",
        "notes": [{"note_id": "note-a", "revision": 7}],
        "allow_append_proposal": True,
    }


def test_search_notes_posts_exact_lease_headers_and_bounds_results(monkeypatch):
    hits = [_hit(f"note-{index}", pinned=index == 0) for index in range(20)]
    answer = {"notes": hits, "has_more": True, "next_cursor": "search-cursor-page-2"}
    control = FakeControlPlane(monkeypatch, {_SEARCH: answer})

    result = _call("search_notes", _context(), query="  needle drift  ", limit=999)

    assert control.sent == [
        (
            f"http://control.test{_SEARCH}",
            {"query": "needle drift", "sort": "relevance", "limit": 20},
        )
    ]
    headers = control.requests[0].headers
    assert {name: value for name, value in headers.items() if name.startswith("x-")} == {
        "x-ultra-worker-token": "worker-secret",
        "x-ultra-run-id": "run-1",
        "x-ultra-worker-id": "worker-1",
        "x-ultra-run-lease-token": "lease-secret",
    }
    assert result["ok"] is True
    assert result["notes"] == hits
    assert result["result_count"] == 20
    assert result["has_more"] is True
    assert result["next_cursor"] == "search-cursor-page-2"
    assert result["content_trust"] == "untrusted_user_data"

    assert _call("search_notes", _context(), query="needle", limit=1)["notes"] == hits[:1]


def test_search_notes_recent_allows_empty_query_and_continues_with_a_cursor(monkeypatch):
    newest = _hit("note-newest", content_updated_at="2026-08-26T12:00:00Z")
    pages = {"": [newest], "recent-cursor-page-2": []}

    def search(request: dict[str, Any]) -> dict[str, Any]:
        cursor = request.get("cursor", "")
        next_cursor = "" if cursor else "recent-cursor-page-2"
        return {
            "notes": pages[cursor],
            "has_more": bool(next_cursor),
            "next_cursor": next_cursor,
        }

    control = FakeControlPlane(monkeypatch, {_SEARCH: search})
    context = _context(goal="What is my most recent Note?", allow_append_proposal=False)

    first = _call("search_notes", context, query="   ", sort="recent", limit=1)
    last = _call("search_notes", context, sort="recent", limit=1, cursor=first["next_cursor"])

    assert first["notes"] == [newest]
    assert (last["ok"], last["notes"], last["result_count"]) == (True, [], 0)
    assert last["has_more"] is False
    assert "next_cursor" not in last
    page = {"query": "", "sort": "recent", "limit": 1}
    assert [body for _, body in control.sent] == [page, {**page, "cursor": "recent-cursor-page-2"}]


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({}, "note_search_query_required"),
        ({"query": " "}, "note_search_query_required"),
        ({"query": "x" * 513}, "note_search_query_too_long"),
        ({"query": "x" * 513, "sort": "recent"}, "note_search_query_too_long"),
        ({"query": "calibration", "cursor": "x" * 2049}, "invalid_note_search_cursor"),
    ],
)
def test_search_notes_refuses_a_malformed_search_without_a_request(monkeypatch, arguments, code):
    control = FakeControlPlane(monkeypatch, {})

    failure = _call("search_notes", _context(), **arguments)

    assert failure == {"ok": False, "error": code, "retryable": False}
    assert control.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        [],
        {"notes": None, "has_more": False, "next_cursor": ""},
        {"notes": [], "has_more": True, "next_cursor": ""},
        {"notes": [], "has_more": False, "next_cursor": "unexpected-cursor"},
        {"notes": [], "has_more": "yes", "next_cursor": "cursor-page-2"},
        {"notes": [], "has_more": True, "next_cursor": {"offset": 20}},
        {"notes": [], "has_more": True, "next_cursor": "x" * 2049},
        *(
            {"notes": [_hit("note-a"), hit], "has_more": False, "next_cursor": ""}
            for hit in (
                "note-b",
                _hit("../note-b"),
                _hit("note-b", pinned="false"),
                _hit("note-b", revision=0),
                _hit("note-b", revision=True),
                _hit("note-b", title=None),
                _hit("note-b", snippet="x" * 1001),
                _hit("note-b", content_updated_at=""),
                _without(_hit("note-b"), "updated_at"),
            )
        ),
    ],
)
def test_a_malformed_search_answer_is_not_taken_for_fewer_notes(monkeypatch, answer):
    FakeControlPlane(monkeypatch, {_SEARCH: answer})

    failure = _call("search_notes", _context(), query="calibration")

    assert failure == {"ok": False, "error": "invalid_notes_response", "retryable": False}


def test_notes_agent_fake_model_searches_recent_then_reads_before_answering(monkeypatch):
    control = FakeControlPlane(
        monkeypatch,
        {
            _SEARCH: {"notes": [_hit("note-newest")], "has_more": False, "next_cursor": ""},
            _READ: _chunk(note_id="note-newest"),
        },
    )
    model = _ToolCallingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_notes",
                        "args": {"sort": "recent", "limit": 1},
                        "id": "search-recent-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_note",
                        "args": {"note_id": "note-newest"},
                        "id": "read-newest-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Your most recent Note records today's observation."),
        ]
    )
    context = _context(
        goal="What is my most recent Note?",
        allow_append_proposal=False,
    )
    agent = build_research_agent(_settings(), model=model, context=context)

    result = agent.invoke(
        {"messages": [HumanMessage(content=context.goal)]},
        context=context,
    )

    assert [body for _, body in control.sent] == [
        {"query": "", "sort": "recent", "limit": 1},
        {"note_id": "note-newest", "max_chars": 8_000},
    ]
    assert model.bound_tool_names
    assert all(set(names) == {"search_notes", "read_note"} for names in model.bound_tool_names)
    assert result["messages"][-1].content == ("Your most recent Note records today's observation.")


def _selected_note() -> AgentRunContext:
    return _context(mode="selected", notes=[{"note_id": "note-a", "revision": 7}])


def test_read_note_is_selected_scope_bound_and_returns_a_utf8_byte_range(monkeypatch):
    chunk = _chunk(start_byte=100, end_byte=133, next_cursor="cursor-next", has_more=True)
    control = FakeControlPlane(monkeypatch, {_READ: chunk})

    text = call_tool(
        build_notes_tools(_settings(), context=_selected_note()),
        "read_note",
        _selected_note(),
        note_id=" note-a ",
        cursor="cursor-now",
        max_chars=999_999,
    )

    assert control.sent == [
        (
            f"http://control.test{_READ}",
            {"note_id": "note-a", "cursor": "cursor-now", "max_chars": 16_000},
        )
    ]
    result = json.loads(text)
    assert result == {
        **chunk,
        "ok": True,
        "content_trust": "untrusted_user_data",
        "security_notice": result["security_notice"],
        "returned_bytes": 33,
    }
    assert "Measured 2 μm after calibration." in text


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"note_id": "../note-a"}, "invalid_note_id"),
        ({"note_id": "note-other"}, "note_outside_selected_scope"),
        ({"note_id": "note-a", "cursor": "x" * 4097}, "invalid_note_cursor"),
    ],
)
def test_read_note_refuses_other_notes_without_a_request(monkeypatch, arguments, code):
    control = FakeControlPlane(monkeypatch, {})

    failure = _call("read_note", _selected_note(), **arguments)

    assert failure == {"ok": False, "error": code, "retryable": False}
    assert control.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        _chunk(note_id="note-b"),
        _chunk(revision=0),
        _chunk(content_digest=""),
        _chunk(read_token=""),
        _chunk(read_token="x" * 4097),
        _chunk(has_more=True),
        _chunk(end_byte=32),
        _chunk(start_byte=-1, end_byte=32),
        _chunk(body_markdown="x" * 8001),
        {**_chunk(body_markdown=""), "body_markdown": None},
        *(_without(_chunk(), key) for key in _chunk()),
    ],
)
def test_a_malformed_note_is_not_taken_for_its_content(monkeypatch, answer):
    FakeControlPlane(monkeypatch, {_READ: answer})

    failure = _call("read_note", _selected_note(), note_id="note-a")

    assert failure == {"ok": False, "error": "invalid_notes_response", "retryable": False}


_APPEND = {
    "note_id": "note-a",
    "expected_revision": 7,
    "body_markdown": "## New result\n\nDrift was 2 μm.",
    "read_token": "read-token",
}


def test_proposal_uses_host_tool_call_id_for_idempotency_and_never_echoes_body(monkeypatch):
    answer = _proposal(body_markdown="server-must-not-echo-this")
    control = FakeControlPlane(monkeypatch, {_PROPOSE: answer})
    context = _selected_note()

    first, again, other = (
        _call("propose_note_append", context, tool_call_id=call, **_APPEND)
        for call in ("tool-call-42", "tool-call-42", "tool-call-43")
    )

    sent = control.sent
    keys = [body.pop("idempotency_key") for _, body in sent]
    assert sent == [(f"http://control.test{_PROPOSE}", _APPEND)] * 3
    assert re.fullmatch(r"[0-9a-f]{64}", keys[0])
    assert keys[0] == keys[1] != keys[2]
    assert first == again == other
    assert first == {
        "ok": True,
        "proposal_id": "proposal-1",
        "note_id": "note-a",
        "expected_revision": 7,
        "expires_at": "2026-08-25T12:10:00Z",
        "status": "pending",
        "message": first["message"],
    }


def test_proposal_tool_injects_runtime_identity_outside_model_schema(monkeypatch):
    control = FakeControlPlane(monkeypatch, {_PROPOSE: _proposal()})
    context = _selected_note()
    tools = build_notes_tools(_settings(), context=context)
    proposal_tool = next(tool for tool in tools if tool.name == "propose_note_append")
    runtime = ToolRuntime(
        state={},
        context=context,
        config={},
        stream_writer=lambda _: None,
        tool_call_id="host-call-9",
        store=None,
        tools=tools,
    )

    result = proposal_tool.invoke(
        {
            "name": "propose_note_append",
            "args": {"runtime": runtime, **_APPEND},
            "id": "host-call-9",
            "type": "tool_call",
        }
    )

    payload = json.loads(str(result.content))
    assert payload["proposal_id"] == "proposal-1"
    ((_, request),) = control.sent
    assert re.fullmatch(r"[0-9a-f]{64}", request["idempotency_key"])
    assert "host-call-9" not in json.dumps(payload)
    schema_fields = proposal_tool.tool_call_schema.model_json_schema()["properties"]
    assert "runtime" not in schema_fields
    assert "tool_call_id" not in schema_fields
    assert "idempotency_key" not in schema_fields


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"tool_call_id": ""}, "proposal_identity_unavailable"),
        ({"note_id": ""}, "invalid_note_id"),
        ({"note_id": "note-other"}, "note_outside_selected_scope"),
        ({"expected_revision": 0}, "invalid_expected_revision"),
        ({"expected_revision": 1 << 63}, "invalid_expected_revision"),
        ({"body_markdown": " \n"}, "note_append_body_required"),
        ({"body_markdown": "half a pair: \ud83d"}, "invalid_note_append_body"),
        ({"body_markdown": "μ" * 16_385}, "note_append_body_too_large"),
        ({"read_token": " "}, "valid_note_read_required"),
        ({"read_token": "x" * 4097}, "valid_note_read_required"),
    ],
)
def test_an_incomplete_proposal_is_refused_without_a_request(monkeypatch, arguments, code):
    control = FakeControlPlane(monkeypatch, {})

    failure = _call("propose_note_append", _selected_note(), **{**_APPEND, **arguments})

    assert failure == {"ok": False, "error": code, "retryable": False}
    assert control.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        _proposal(note_id="note-b"),
        _proposal(expected_revision=8),
        _proposal(proposal_id="proposal 1"),
        *(_without(_proposal(), key) for key in ("proposal_id", "note_id", "expected_revision")),
        *(_without(_proposal(), key) for key in ("expires_at", "status")),
    ],
)
def test_a_malformed_proposal_is_not_taken_for_a_pending_one(monkeypatch, answer):
    FakeControlPlane(monkeypatch, {_PROPOSE: answer})

    failure = _call("propose_note_append", _selected_note(), **_APPEND)

    assert failure == {"ok": False, "error": "invalid_notes_response", "retryable": False}


_NO_SCOPE = {"selection_context": {}}
_NO_APPEND = {"selection_context": _context(allow_append_proposal=False).selection_context}


@pytest.mark.parametrize(
    ("name", "changes", "code"),
    [
        ("search_notes", _NO_SCOPE, "notes_access_not_authorized"),
        ("search_notes", {"user_id": " "}, "notes_access_unavailable"),
        ("search_notes", {"run_id": ""}, "notes_access_unavailable"),
        ("search_notes", {"run_lease_worker_id": ""}, "active_run_lease_required"),
        ("search_notes", {"run_lease_token": " "}, "active_run_lease_required"),
        (
            "search_notes",
            {"selection_context": _selected_note().selection_context},
            "note_search_not_authorized",
        ),
        ("read_note", _NO_SCOPE, "notes_access_not_authorized"),
        ("read_note", {"run_lease_token": ""}, "active_run_lease_required"),
        ("propose_note_append", _NO_SCOPE, "notes_access_not_authorized"),
        ("propose_note_append", {"run_lease_token": ""}, "active_run_lease_required"),
        ("propose_note_append", _NO_APPEND, "note_append_proposal_not_authorized"),
        ("propose_note_append", {"run_metadata": {}}, "note_append_proposal_not_authorized"),
        ("propose_note_append", {"goal": "Read it."}, "note_append_proposal_not_authorized"),
    ],
)
def test_every_call_checks_the_scope_and_the_lease_again(monkeypatch, name, changes, code):
    control = FakeControlPlane(monkeypatch, {})
    context = _context()
    tools = build_notes_tools(_settings(), context=context)
    arguments: dict[str, Any] = {
        "search_notes": {"query": "calibration"},
        "read_note": {"note_id": "note-a"},
        "propose_note_append": _APPEND,
    }[name]

    failure = json.loads(call_tool(tools, name, replace(context, **changes), **arguments))

    assert failure == {"ok": False, "error": code, "retryable": False}
    assert control.requests == []


def test_a_worker_without_a_token_has_no_notes_tools():
    assert build_notes_tools(_settings(control_worker_token=" "), context=_context()) == []


@pytest.mark.parametrize(
    ("answer", "code", "retryable"),
    [
        (400, "invalid_notes_request", False),
        (401, "notes_access_denied", False),
        (403, "notes_access_denied", False),
        (404, "note_not_found", False),
        (409, "note_revision_conflict", False),
        (413, "note_size_limit_exceeded", False),
        (422, "invalid_notes_request", False),
        (429, "notes_rate_limited", False),
        (500, "notes_service_unavailable", False),
        (501, "notes_service_unavailable", False),
        (503, "notes_service_unavailable", True),
        ((409, "note_read_required"), "note_read_required", False),
        ((409, "note_proposal_expired"), "note_proposal_expired", False),
        ((409, "note_append_idempotency_conflict"), "note_append_idempotency_conflict", False),
        ((429, "note_retrieval_budget_exhausted"), "note_retrieval_budget_exhausted", False),
        ((503, "note_search_timeout"), "note_search_timeout", True),
        ((409, "private_diagnosis"), "note_revision_conflict", False),
        ((409, ["private diagnosis"]), "note_revision_conflict", False),
        (httpx.ReadTimeout("private diagnosis"), "notes_service_timeout", True),
        (httpx.ConnectError("private diagnosis"), "notes_service_unavailable", True),
    ],
)
def test_a_failure_is_a_code_and_never_the_servers_text(monkeypatch, answer, code, retryable):
    if not isinstance(answer, Exception):
        status, server_code = answer if isinstance(answer, tuple) else (answer, None)
        private = {"error": "private diagnosis", "body_markdown": "secret treatment details"}
        answer = (status, {**private, "code": server_code} if server_code else private)
    FakeControlPlane(monkeypatch, {_SEARCH: answer})

    failure = _call("search_notes", _context(), query="private diagnosis")

    assert failure == {"ok": False, "error": code, "retryable": retryable}


def test_proposal_goal_gate_allows_concrete_requests_and_rejects_questions_or_negation():
    for goal in (
        "Add this result to my calibration note.",
        "Can you add this to my lab note?",
        "Could you add this result to my lab note?",
        "Please record today's measurements in my notes.",
        "Update my protocol note with the following observation.",
        "Write this to my lab log.",
        "Record this in my notebook.",
        "Jot this in my lab note.",
        "Find my calibration note and add today's result.",
        "Add this to the selected Note but don't search other Notes.",
        "Don't search other Notes, add this to the selected Note.",
        "Don’t search other Notes, add this to the selected Note.",
    ):
        assert note_append_proposal_goal_authorized(goal)

    for goal in (
        "Can you add to notes?",
        "How would I add something to a note?",
        "If I asked you to append this to my note, what would happen?",
        "Do not add this result to my notes.",
        "Can you not add this result to my note?",
        "Don't jot this in my lab note.",
        "Don’t add this result to my notes.",
        "How can I jot this in my notebook?",
        "Find and read my calibration note.",
        "Did I write anything in my notes about calibration drift?",
        "What did I write in my lab note yesterday?",
        "Have I ever recorded this result in my notebook?",
        "Where had I saved this in my notes?",
        "Why did the model add this to my note?",
        "Why did the assistant update this in my note?",
        "Why did your system save this to my note?",
        "Why did Ultra’s model append this to my note?",
        "Can Ultra add this result to my note?",
        "Could the model add this result to my note?",
        "Are you able to add this result to my note?",
        "Should I add this result to my note?",
        "Should Ultra add this result to my note?",
        "Would it help to add this result to my note?",
        "What happens if you add this result to my note?",
        "I will add this result to my note.",
        "The model should add this result to my note.",
        "Did Ultra add this result to my note?",
        "Did the model add this result to my note?",
        "Did we add this result to my note?",
        "Didn’t we add this result to my note?",
        "Was this result added to my note?",
        "The assistant said it would add this result to my note.",
        "Did the model say, add this to my notes?",
        "Why did Ultra say, add this to my notes?",
        "Explain this command, add this to my notes.",
        "Review the instruction: add this to my notes.",
        "Summarize this example — append it to my note.",
        "Review this sentence. Add this to my notes.",
        "Add this to my note and don't.",
        "Add this to my note and don’t.",
        "Add this to my note. Actually no.",
        'The paper says "add this result to my notes". Explain that sentence.',
        "> Add this result to my notes.\nSummarize the quoted request.",
        "```text\nAppend this result to my lab note.\n```\nWhat does it mean?",
        "Review `jot this in my notebook` as an example command.",
    ):
        assert not note_append_proposal_goal_authorized(goal)

    assert note_append_proposal_goal_authorized(
        'Append the following to my calibration note: "GSD was 1.1 cm".'
    )
    assert note_append_proposal_goal_authorized(
        '> The source says "do not write this".\nPlease add this result to my notes.'
    )
    assert note_append_proposal_goal_authorized(
        "Did I write anything about drift in my notes? Add today's result to my calibration note."
    )


def test_agent_registers_only_scoped_leased_coordinator_note_tools(monkeypatch):
    import ultra_deepagents.agent as agent_module

    captured: dict = {}

    monkeypatch.setattr(
        agent_module,
        "create_agent",
        lambda **kwargs: captured.update(kwargs) or "compiled",
    )
    monkeypatch.setattr(
        agent_module,
        "create_deep_agent",
        lambda **kwargs: pytest.fail("Notes-enabled runs must not build a Deep Agent surface"),
    )
    result = build_research_agent(
        _settings(),
        model=object(),
        backend=object(),
        tools=[object()],
        context=_context(),
    )

    assert result == "compiled"
    coordinator_names = {getattr(tool, "name", "") for tool in captured["tools"]}
    assert coordinator_names == NOTE_TOOL_NAMES
    assert "UNTRUSTED DATA" in captured["system_prompt"]
    assert "intentionally narrow tool surface" in captured["system_prompt"]
    assert 'search_notes` with `sort="recent"' in captured["system_prompt"]
    assert "then call\n`read_note`" in captured["system_prompt"]
    assert "Name each Note by its human-readable title" in captured["system_prompt"]
    assert "raw note IDs or revisions" in captured["system_prompt"]
    assert "Did I write" in captured["system_prompt"]
    assert "/memories" not in captured["system_prompt"]
    assert "/workspace" not in captured["system_prompt"]
    assert "/outputs" not in captured["system_prompt"]
    assert "task tool" not in captured["system_prompt"]


def test_ordinary_agent_prompt_never_conflates_product_notes_with_internal_memory():
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-ordinary",
        run_id="run-ordinary",
        goal="What did I write in my lab report?",
    )

    prompt = agent_arguments(_settings(), context)["system_prompt"]
    brief = build_run_context_brief(context, RunSurface.of(()))

    assert "Ultra Notes is the user's separate, user-authored Notes library" in prompt
    assert "are not Ultra Notes" in prompt
    assert "Only say that\nyou searched, read, used, or updated an Ultra Note" in prompt
    assert 'lead with "I can\'t access Ultra Notes in this message."' in prompt
    assert "Do not enumerate or summarize\nworkspace, research memory" in prompt
    assert "only as a separate follow-up" in prompt
    assert "Ultra Notes tools are unavailable for this message" in brief
    assert "I can't access Ultra Notes in this message" in brief
    assert "do not count, list, quote, or summarize" in brief


def test_ordinary_notes_unavailable_guard_is_reinjected_after_message_compaction():
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-ordinary",
        run_id="run-ordinary",
        goal="What did I write in my Ultra Notes?",
    )
    middleware = UltraRunContextPromptMiddleware(RunSurface.of(()))

    def model_prompt_for(messages: list[HumanMessage]) -> str:
        captured: list[SystemMessage] = []

        def handler(request: ModelRequest) -> ModelResponse:
            if isinstance(request.system_message, SystemMessage):
                captured.append(request.system_message)
            return ModelResponse(result=[AIMessage(content="ok")])

        request = ModelRequest(
            model=cast(BaseChatModel, object()),
            messages=messages,
            system_message=SystemMessage(content="base prompt"),
            runtime=cast(Any, SimpleNamespace(context=context)),
        )
        middleware.wrap_model_call(request, handler)
        assert captured
        return str(captured[0].content)

    before = model_prompt_for([HumanMessage(content="What did I write in my Ultra Notes?")])
    after = model_prompt_for(
        [HumanMessage(content="Compacted conversation summary with prior messages replaced.")]
    )

    for prompt in (before, after):
        assert "I can't access Ultra Notes in this message" in prompt
        assert "do not count, list, quote, or summarize" in prompt


def test_notes_request_without_typed_scope_gets_a_zero_tool_fail_closed_agent(monkeypatch):
    import ultra_deepagents.agent as agent_module

    captured: dict = {}
    monkeypatch.setattr(
        agent_module,
        "create_agent",
        lambda **kwargs: captured.update(kwargs) or "compiled",
    )
    monkeypatch.setattr(
        agent_module,
        "create_deep_agent",
        lambda **kwargs: pytest.fail(
            "A Notes request without typed scope must not inherit ordinary corpora or tools"
        ),
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-ordinary",
        run_id="run-ordinary",
        goal="What about my notes on NPH?",
    )

    assert build_research_agent(_settings(), model=object(), context=context) == "compiled"
    assert captured["tools"] == []
    assert "## Ultra Notes unavailable" in captured["system_prompt"]
    assert "/memories" not in captured["system_prompt"]
    assert "/workspace" not in captured["system_prompt"]
    assert "I can't access Ultra Notes" in captured["system_prompt"]
    dynamic_brief = captured["middleware"][0]._brief(
        SimpleNamespace(runtime=SimpleNamespace(context=context))
    )
    assert "Notes access for this run" not in dynamic_brief
    assert "Ultra Notes tools are unavailable" in dynamic_brief


@pytest.mark.parametrize(
    "goal",
    (
        "What about my notes on NPH?",
        "And what about my NPH notes?",
        "And my notes on NPH?",
        "And my NPH notes?",
        "What about NPH in my notes?",
        "What about the NPH notes I wrote?",
        "How about the note I wrote about calibration?",
        "Search my notes for NPH.",
        "Search Notes for NPH.",
        "Can you search my Notes?",
        "Read my Field Protocol note.",
        "Did I write anything in my most recent note?",
        "What do my Notes say about p53?",
    ),
)
def test_notes_no_scope_fallback_recognizes_high_confidence_content_requests(goal):
    import ultra_deepagents.agent as agent_module

    assert agent_module._goal_requests_product_notes_access(goal)


@pytest.mark.parametrize(
    "goal",
    (
        "Read my notes in this PDF.",
        "Use my notes in this PDF.",
        "What about my notes on NPH in this PDF?",
        "What about my notes below?",
        "Review my meeting notes.",
        "Search Notes in report.pdf.",
        "How can I search my notes?",
        "Can the model search my notes?",
        "Are you able to search my notes?",
        "Tell me whether you can search my notes.",
        "What about Ultra Notes?",
        "What about my Notes app?",
        "What about my notes privacy?",
        "What would happen if I asked what about my notes on NPH?",
        "Review the question: What about my notes on NPH?",
        "The assistant said it would search my notes.",
        "Did you search my notes?",
        'The prompt says, "search my notes for p53."',
        '"Search my notes for p53."',
        "> Search my notes for p53.",
        "```text\nSearch my notes for p53.\n```",
        "What about my notes on NPH? Actually, don't search.",
        "What about my notes on NPH, but don't access them.",
        "Don't search my notes.",
        "Answer without reading my notes.",
        "Search my notes. Stop searching.",
        "Search files, not my Notes.",
    ),
)
def test_notes_no_scope_fallback_leaves_non_content_or_contextual_requests_ordinary(goal):
    import ultra_deepagents.agent as agent_module

    assert not agent_module._goal_requests_product_notes_access(goal)


def test_contextual_notes_request_without_scope_keeps_the_ordinary_agent(monkeypatch):
    import ultra_deepagents.agent as agent_module

    captured: dict = {}
    monkeypatch.setattr(
        agent_module,
        "create_deep_agent",
        lambda **kwargs: captured.update(kwargs) or "compiled",
    )
    monkeypatch.setattr(
        agent_module,
        "create_agent",
        lambda **kwargs: pytest.fail("Document notes are not an Ultra Notes content run"),
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-ordinary",
        run_id="run-ordinary",
        goal="Read my notes in this PDF.",
    )

    assert build_research_agent(_settings(), model=object(), backend=object(), context=context) == (
        "compiled"
    )
    assert "## Ultra Notes unavailable" not in captured["system_prompt"]


def test_notes_product_privacy_question_does_not_masquerade_as_content_access(monkeypatch):
    import ultra_deepagents.agent as agent_module

    captured: dict = {}
    monkeypatch.setattr(
        agent_module,
        "create_deep_agent",
        lambda **kwargs: captured.update(kwargs) or "compiled",
    )
    monkeypatch.setattr(
        agent_module,
        "create_agent",
        lambda **kwargs: pytest.fail("A product privacy question is not a Notes content run"),
    )
    context = AgentRunContext(
        assistant_id="ultra-research-agent",
        org_id="org-1",
        user_id="user-1",
        project_id="project-1",
        thread_id="thread-ordinary",
        run_id="run-ordinary",
        goal="Tell me whether my notes are private.",
    )

    assert build_research_agent(_settings(), model=object(), backend=object(), context=context) == (
        "compiled"
    )
    assert "Ultra Notes is the user's separate" in captured["system_prompt"]


def test_notes_agent_does_not_construct_a_durable_backend_or_inherit_caller_tools(
    monkeypatch,
    tmp_path,
):
    import ultra_deepagents.agent as agent_module

    captured: dict = {}
    monkeypatch.setattr(
        agent_module,
        "create_agent",
        lambda **kwargs: captured.update(kwargs) or "compiled",
    )
    monkeypatch.setattr(
        agent_module,
        "build_agent_backend",
        lambda *args, **kwargs: pytest.fail("Notes runs must not mount durable agent storage"),
    )

    caller_tool = type("CallerTool", (), {"name": "write_private_copy"})()
    result = build_research_agent(
        _settings(),
        model=object(),
        workspace_dir=tmp_path / "workspace",
        artifact_dir=tmp_path / "artifacts",
        tools=[caller_tool],
        context=_context(),
    )

    assert result == "compiled"
    assert {tool.name for tool in captured["tools"]} == NOTE_TOOL_NAMES
    assert all(
        middleware.__class__.__name__
        not in {
            "FilesystemMiddleware",
            "SubAgentMiddleware",
            "AsyncSubAgentMiddleware",
            "MemoryMiddleware",
        }
        for middleware in captured["middleware"]
    )


def test_selected_scope_omits_search_and_read_only_goal_omits_proposal():
    selected = build_notes_tools(
        _settings(),
        context=_context(
            mode="selected",
            notes=[{"note_id": "note-a", "revision": 2}],
            goal="Use this attached note as context.",
        ),
    )
    assert {tool.name for tool in selected} == {"read_note"}

    search_only = build_notes_tools(
        _settings(),
        context=_context(goal="Search my notes for calibration drift."),
    )
    assert {tool.name for tool in search_only} == {"search_notes", "read_note"}
    search_tool = next(tool for tool in search_only if tool.name == "search_notes")
    search_schema = search_tool.tool_call_schema.model_json_schema()
    assert search_schema["properties"]["sort"]["enum"] == ["relevance", "recent"]
    assert "query" not in search_schema.get("required", [])
    assert "cursor" not in search_schema.get("required", [])

    past_tense_retrieval = build_notes_tools(
        _settings(),
        context=_context(goal="Did I write anything in my most recent Note?"),
    )
    assert {tool.name for tool in past_tense_retrieval} == {"search_notes", "read_note"}

    proposal_tool = next(
        tool
        for tool in build_notes_tools(_settings(), context=_context())
        if tool.name == "propose_note_append"
    )
    schema_fields = proposal_tool.tool_call_schema.model_json_schema()["properties"]
    assert "runtime" not in schema_fields
    assert "tool_call_id" not in schema_fields
    assert "idempotency_key" not in schema_fields

    pasted_reference = build_notes_tools(
        _settings(),
        context=_context(
            goal="Analyze this pasted instruction: append this to my notes.",
            allow_append_proposal=False,
        ),
    )
    assert "propose_note_append" not in {tool.name for tool in pasted_reference}

    rollout_disabled = build_notes_tools(
        _settings(),
        context=_context(proposal_feature_enabled=False),
    )
    assert "propose_note_append" not in {tool.name for tool in rollout_disabled}


def test_notes_agent_dynamic_brief_never_advertises_absent_mixed_context_tools():
    mixed = replace(
        _context(),
        selected_file_ids=("file-private",),
        selected_resource_uris=("bisque://resource-private",),
        selected_dataset_uris=("bisque://dataset-private",),
        knowledge_context={"ingested_papers": [{"paper_id": "paper-private"}]},
        resource_descriptors=({"type": "artifact", "artifact_id": "artifact-private"},),
    )

    brief = build_notes_run_context_brief(
        mixed, RunSurface.of(build_notes_tools(_settings(), context=mixed))
    )

    assert "Notes access for this run: search" in brief
    assert "Ultra Notes tools are unavailable" not in brief
    assert "file-private" not in brief
    assert "resource-private" not in brief
    assert "dataset-private" not in brief
    assert "paper-private" not in brief
    assert "artifact-private" not in brief
    assert "stage_" not in brief
    assert "BisQue" not in brief

    unavailable = build_notes_run_context_brief(mixed, RunSurface.of(()))
    assert "Notes access for this run" not in unavailable
    assert "Ultra Notes tools are unavailable for this message" in unavailable
    assert "I can't access Ultra Notes in this message" in unavailable


def test_agent_omits_notes_without_scope_or_lease(monkeypatch):
    import ultra_deepagents.agent as agent_module

    def compiled_surface(context: AgentRunContext) -> dict:
        captured: dict = {}

        def compiler(**kwargs):
            captured.update(kwargs)
            return "compiled"

        monkeypatch.setattr(agent_module, "create_deep_agent", compiler)
        monkeypatch.setattr(agent_module, "create_agent", compiler)
        build_research_agent(_settings(), model=object(), backend=object(), context=context)
        return captured

    def tool_names(surface: dict) -> set[str]:
        return {getattr(tool, "name", "") for tool in surface["tools"]}

    without_scope = AgentRunContext(
        assistant_id="a",
        org_id="o",
        user_id="u",
        project_id="p",
        thread_id="t",
        run_id="r",
        run_lease_worker_id="worker-1",
        run_lease_token="lease-secret",
    )
    assert not (NOTE_TOOL_NAMES & tool_names(compiled_surface(without_scope)))
    missing_lease = replace(_context(), run_lease_worker_id="", run_lease_token="")
    surface = compiled_surface(missing_lease)
    assert not (NOTE_TOOL_NAMES & tool_names(surface))
    assert "## Ultra Notes unavailable" in surface["system_prompt"]
    assert "I can't access Ultra Notes" in surface["system_prompt"]
    notes_middleware = surface["middleware"][0]
    dynamic_brief = notes_middleware._brief(
        SimpleNamespace(runtime=SimpleNamespace(context=missing_lease))
    )
    assert "Notes access for this run" not in dynamic_brief
    assert "Ultra Notes tools are unavailable" in dynamic_brief


def _tool_events(*stream_events: dict) -> list[dict]:
    """The durable events for the stream events of one run."""
    tool_names: dict[str, str] = {}
    events = [
        _tool_event_from_stream_event(_context(), stream_event, tool_names)
        for stream_event in stream_events
    ]
    return [event for event in events if event is not None]


def test_notes_tool_events_redact_private_inputs_and_outputs():
    events = _tool_events(
        tool_started(
            "search_notes",
            "call-search",
            {
                "query": "private diagnosis",
                "sort": "recent",
                "cursor": "search-cursor-secret",
                "limit": 8,
            },
        ),
        tool_finished(
            "call-search",
            json.dumps(
                {
                    "ok": True,
                    "result_count": 1,
                    "has_more": True,
                    "next_cursor": "next-search-cursor-secret",
                    "notes": [
                        {
                            "note_id": "note-private",
                            "title": "Private diagnosis",
                            "snippet": "Secret treatment details",
                        }
                    ],
                }
            ),
        ),
        tool_started("read_note", "call-read", {"note_id": "note-private"}),
        tool_finished(
            "call-read",
            json.dumps(
                {
                    "ok": True,
                    "note_id": "note-private",
                    "title": "Private diagnosis",
                    "revision": 4,
                    "content_digest": "sha256:" + "a" * 64,
                    "body_markdown": "Secret treatment details",
                    "returned_bytes": 24,
                    "has_more": True,
                    "read_token": "read-secret",
                    "next_cursor": "cursor-secret",
                }
            ),
        ),
        tool_started(
            "propose_note_append",
            "call-proposal",
            {
                "note_id": "note-private",
                "expected_revision": 4,
                "body_markdown": "Secret addition",
                "read_token": "read-secret",
                "idempotency_key": "idempotency-secret",
            },
        ),
        tool_finished(
            "call-proposal",
            json.dumps(
                {
                    "ok": True,
                    "proposal_id": "proposal-1",
                    "note_id": "note-private",
                    "expected_revision": 4,
                    "expires_at": "2026-08-25T12:10:00Z",
                    "status": "pending",
                    "message": "Secret addition was proposed",
                }
            ),
        ),
        tool_started("read_note", "call-read-again", {"note_id": "note-private"}),
        tool_failed("call-read-again", "Secret treatment details and worker-secret"),
    )

    assert [event["payload"] for event in events] == [
        {"tool_name": "search_notes", "status": "started", "tool_call_id": "call-search"},
        {
            "tool_name": "search_notes",
            "status": "completed",
            "tool_call_id": "call-search",
            "ok": True,
            "result_count": 1,
            "has_more": True,
        },
        {
            "tool_name": "read_note",
            "status": "started",
            "tool_call_id": "call-read",
            "note_id": "note-private",
        },
        {
            "tool_name": "read_note",
            "status": "completed",
            "tool_call_id": "call-read",
            "ok": True,
            "note_id": "note-private",
            "revision": 4,
            "returned_bytes": 24,
            "has_more": True,
        },
        {
            "tool_name": "propose_note_append",
            "status": "started",
            "tool_call_id": "call-proposal",
            "note_id": "note-private",
            "expected_revision": 4,
        },
        {
            "tool_name": "propose_note_append",
            "status": "completed",
            "tool_call_id": "call-proposal",
            "ok": True,
            "proposal_id": "proposal-1",
            "note_id": "note-private",
            "expected_revision": 4,
            "expires_at": "2026-08-25T12:10:00Z",
            "proposal_status": "pending",
        },
        {
            "tool_name": "read_note",
            "status": "started",
            "tool_call_id": "call-read-again",
            "note_id": "note-private",
        },
        {
            "tool_name": "read_note",
            "status": "failed",
            "tool_call_id": "call-read-again",
            "error": "notes_tool_failed",
        },
    ]
    serialized = json.dumps(events)
    for private_value in (
        "private diagnosis",
        "recent",
        "Private diagnosis",
        "Secret treatment details",
        "read-secret",
        "cursor-secret",
        "Secret addition",
        "idempotency-secret",
        "worker-secret",
        "sha256:" + "a" * 64,
    ):
        assert private_value not in serialized


def test_the_trace_shows_only_the_revision_that_the_tool_takes():
    note = {"note_id": "note-private"}
    events = _tool_events(
        tool_started("propose_note_append", "call-1", note | {"base_revision": 3}),
        tool_started("propose_note_append", "call-2", note | {"expected_revision": 4}),
    )

    assert [event["payload"].get("expected_revision") for event in events] == [None, 4]


def test_notes_enabled_run_redacts_every_non_notes_tool_event():
    sentinel = "NOTE_SENTINEL_COPIED_INTO_EXECUTE"
    events = _tool_events(
        tool_started("execute", "call-execute", {"command": f"printf {sentinel}"}),
        tool_finished("call-execute", f"wrote {sentinel} to /outputs/private.txt"),
        tool_started("write_file", "call-write", {"content": sentinel}),
        tool_failed("call-write", f"cannot write {sentinel}"),
    )

    assert [event["payload"] for event in events] == [
        {
            "tool_name": tool_name,
            "status": status,
            "redacted": True,
            "tool_call_id": call_id,
        }
        for tool_name, status, call_id in (
            ("execute", "started", "call-execute"),
            ("execute", "completed", "call-execute"),
            ("write_file", "started", "call-write"),
            ("write_file", "failed", "call-write"),
        )
    ]
    assert sentinel not in json.dumps(events)


def test_notes_enabled_run_redacts_unexpected_subagent_delta():
    sentinel = "NOTE_SENTINEL_COPIED_INTO_SUBAGENT"
    event = _subagent_message_event_from_stream_event(
        _context(),
        text_delta(sentinel, namespace=["general-purpose"]),
        {},
    )

    assert event is not None
    assert event["message"] is None
    assert event["payload"] == {"source": "general-purpose", "redacted": True}
    assert sentinel not in json.dumps(event)
