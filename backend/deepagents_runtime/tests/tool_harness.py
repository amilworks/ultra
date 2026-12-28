"""What the tests of the agent's tools share: the servers they ask, and a call as the agent makes it."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import httpx
import pytest
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.model import build_vision_chat_model
from ultra_deepagents.settings import RuntimeSettings


class FakeControlPlane:
    """Takes every request to the control plane, and gives the answers that the test has prepared.

    ``answers`` maps a path to a JSON value, to ``(status, JSON value)``, to an exception of the
    network, or to a function that gets the request's JSON body and returns one of these.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.requests: list[httpx.Request] = []
        client = httpx.Client(transport=httpx.MockTransport(self._answer))
        monkeypatch.setattr("ultra_deepagents.control_plane._http", lambda: client)

    @property
    def sent(self) -> list[tuple[str, Any]]:
        """The address and the JSON body of every request."""
        return [(str(request.url), json.loads(request.content)) for request in self.requests]

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers[request.url.path]
        if callable(answer):
            answer = answer(json.loads(request.content))
        return _response(answer)


def fake_vision_endpoint(monkeypatch: pytest.MonkeyPatch, *answers: Any) -> list[httpx.Request]:
    """Let the real client of the vision model get ``answers``, the last of them again and again.

    An answer is ``(status, JSON value)`` or an exception of the network. Returns the list of the
    requests, which grows with each call.
    """
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(answers[min(len(requests), len(answers)) - 1])

    def build(settings: RuntimeSettings) -> ChatOpenAI:
        model = build_vision_chat_model(settings)
        model.root_client._client = httpx.Client(
            transport=httpx.MockTransport(answer), base_url=settings.qwen_vlm_base_url
        )
        return model

    monkeypatch.setattr("ultra_deepagents.vision.client.build_vision_chat_model", build)
    return requests


def _response(answer: Any) -> httpx.Response:
    if isinstance(answer, Exception):
        raise answer
    status, body = answer if isinstance(answer, tuple) else (200, answer)
    return httpx.Response(status, json=body)


def call_tool(
    tools: Iterable[BaseTool],
    name: str,
    context: AgentRunContext,
    /,
    *,
    tool_call_id: str = "call-1",
    **arguments: Any,
) -> str:
    """The text that the model reads after it called one of ``tools``."""
    runtime = ToolRuntime(
        state={},
        context=context,
        config={},
        stream_writer=lambda _: None,
        tool_call_id=tool_call_id,
        store=None,
        tools=[],
    )
    tool = next(tool for tool in tools if tool.name == name)
    return tool.invoke({**arguments, "runtime": runtime})
