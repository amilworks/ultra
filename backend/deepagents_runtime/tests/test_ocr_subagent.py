"""ocr-reader subagent: registration, routing tokens, and the transcription
contract. The subagent exists because OCR and visual reasoning are
contradictory prompts — these tests pin the separation."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from deepagents.backends import StateBackend
from langchain_core.messages import ToolMessage
from ultra_deepagents.agent import (
    OCR_DELEGATION_GUIDANCE,
    OCR_READER,
    VISION_REASONER,
    _should_register_vision_subagent,
    build_research_agent,
    build_subagents,
    build_system_prompt,
)
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.subagent_resilience import SubagentFailureIsolationMiddleware


class _NamedTool:
    def __init__(self, name: str) -> None:
        self.name = name


def _vision_settings(**overrides) -> RuntimeSettings:
    return replace(
        RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="test-model",
            qwen_vlm_enabled=True,
            qwen_vlm_base_url="http://vlm.example.test/v1",
            qwen_vlm_api_key="test-key",
        ),
        **overrides,
    )


def _context(goal: str):
    return RunJobEnvelope(
        run_id="run-ocr-test",
        thread_id="thread-1",
        user_id="user-1",
        goal=goal,
    ).to_context(artifact_root="/tmp/art", workspace_root="/tmp/ws")


def _captured_agent(monkeypatch: pytest.MonkeyPatch, goal: str, settings: RuntimeSettings) -> dict:
    captured: dict = {}
    monkeypatch.setattr(
        "ultra_deepagents.agent.create_deep_agent", lambda **kwargs: captured.update(kwargs)
    )
    build_research_agent(settings, model=object(), backend=StateBackend(), context=_context(goal))
    return captured


def test_ocr_reader_registers_alongside_vision_reasoner():
    tools = [_NamedTool("inspect_images"), _NamedTool("screen_images")]
    vision, ocr = build_subagents(
        [VISION_REASONER, OCR_READER],
        _vision_settings(),
        tools={"vision": tools},
        backend=StateBackend(),
    )
    assert vision["name"] == "vision-reasoner"
    assert ocr["name"] == "ocr-reader"
    assert [tool.name for tool in ocr["tools"]] == ["inspect_images", "screen_images"]
    # Registration must deep-copy the response format (one run's mutation must never
    # leak into the next).
    assert ocr["response_format"] is not vision["response_format"]


def test_ocr_reader_absent_without_a_vision_model(monkeypatch):
    goal = "Transcribe the text in this screenshot for me"
    names = {
        enabled: [
            subagent["name"]
            for subagent in _captured_agent(
                monkeypatch, goal, _vision_settings(qwen_vlm_enabled=enabled)
            )["subagents"]
        ]
        for enabled in (True, False)
    }
    assert names == {True: ["vision-reasoner", "ocr-reader"], False: []}


def test_helpers_with_bounded_work_are_stopped_at_the_deadline(monkeypatch):
    settings = _vision_settings(subagent_task_timeout_seconds=0.05)
    captured = _captured_agent(
        monkeypatch, "Write a script that runs OCR on the scanned pages", settings
    )
    [isolation] = [
        item
        for item in captured["middleware"]
        if isinstance(item, SubagentFailureIsolationMiddleware)
    ]

    async def slow(_request) -> ToolMessage:
        await asyncio.sleep(0.2)
        return ToolMessage("done", tool_call_id="call-1")

    async def delegate(name: str) -> str:
        call = {"name": "task", "args": {"subagent_type": name}, "id": "call-1"}
        message = await isolation.awrap_tool_call(SimpleNamespace(tool_call=call), slow)
        return "deadline" if "wall-clock deadline" in message.content else message.content

    outcome = {
        subagent["name"]: asyncio.run(delegate(subagent["name"]))
        for subagent in captured["subagents"]
    }

    assert outcome == {
        "vision-reasoner": "deadline",
        "ocr-reader": "deadline",
        "code-runner": "done",
        "qwen-code-runner": "done",
    }


def test_ocr_goal_tokens_register_the_vision_stack():
    settings = _vision_settings()
    for goal in (
        "Transcribe the text in this screenshot for me",
        "Run OCR on the scanned lab notebook pages",
        "Extract text from the whiteboard photo",
        "Get the subtitles text out of the recorded talk",
    ):
        assert _should_register_vision_subagent(_context(goal), settings), goal


def test_transcription_contract_pins_the_key_clauses():
    prompt = OCR_READER.system_prompt
    for marker in (
        "[illegible]",
        "never complete truncated words",
        "tesseract",
        "Agreement between engine and VLM",
        "never silently pick one",
        "/outputs/ocr/",
        "/workspace/crops/",
        "ffmpeg",
        "timeout",
        "paper tools",
    ):
        assert marker in prompt, f"transcription contract lost clause: {marker}"
    # Routing separation stays explicit in both descriptions.
    assert "vision-reasoner" in OCR_READER.description
    assert "ocr" not in VISION_REASONER.description.lower().replace("ocr-reader", "")


def test_system_prompt_advertises_ocr_reader_for_ocr_goals():
    settings = _vision_settings()
    prompt = build_system_prompt(settings, _context("OCR the attached scanned invoice"))
    assert "ocr-reader" in prompt
    assert OCR_DELEGATION_GUIDANCE.strip().splitlines()[0] in prompt


def test_generic_text_goals_do_not_pay_for_ocr_guidance():
    settings = replace(_vision_settings(), qwen_vlm_enabled=False)
    prompt = build_system_prompt(settings, _context("Summarize the CSV results"))
    assert "ocr-reader" not in prompt


def test_bare_run_manifest_never_contradicts_map_task():
    """Regression for run_69c0e07d (2026-08-04): a run with zero registered
    specialist subagents shipped a manifest saying available_subagents: []
    while map_task sat in the tool list — the model wasted reasoning chasing
    the contradiction. The manifest must always list the general-purpose
    target that task and map_task can really reach."""
    from ultra_deepagents.context_tools import build_tool_capability_manifest
    from ultra_deepagents.map_task import (
        GENERAL_PURPOSE_SUBAGENT_SPEC,
        build_map_task_tool,
    )

    map_tool = build_map_task_tool([dict(GENERAL_PURPOSE_SUBAGENT_SPEC)], workspace_dir=None)
    manifest = build_tool_capability_manifest(
        [map_tool],
        available_subagents=[dict(GENERAL_PURPOSE_SUBAGENT_SPEC)],
    )
    assert "map_task" in manifest["registered_tools"]
    names = [entry["name"] for entry in manifest["available_subagents"]]
    assert names == ["general-purpose"]
    assert "task" in {tool["name"] for tool in manifest["deepagents_builtin_tools"]}
    # And the tool's own description carries the always-available guarantee.
    assert "ALWAYS available" in map_tool.description
