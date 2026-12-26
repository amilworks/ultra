"""ocr-reader subagent: registration, routing tokens, and the transcription
contract. The subagent exists because OCR and visual reasoning are
contradictory prompts — these tests pin the separation."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

from deepagents.backends import StateBackend
from fake_agent import agent_arguments
from langchain_core.messages import ToolMessage
from ultra_deepagents.agent.prompts import OCR_DELEGATION_GUIDANCE
from ultra_deepagents.agent.routing import select_subagents
from ultra_deepagents.agent.subagents import OCR_READER, VISION_REASONER, build_subagents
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


def test_ocr_reader_absent_without_a_vision_model():
    context = _context("Transcribe the text in this screenshot for me")
    names = {
        enabled: [
            subagent["name"]
            for subagent in agent_arguments(_vision_settings(qwen_vlm_enabled=enabled), context)[
                "subagents"
            ]
        ]
        for enabled in (True, False)
    }
    assert names == {True: ["vision-reasoner", "ocr-reader"], False: []}


def test_helpers_with_bounded_work_are_stopped_at_the_deadline():
    agent = agent_arguments(
        _vision_settings(subagent_task_timeout_seconds=0.05),
        _context("Write a script that runs OCR on the scanned pages"),
    )
    [isolation] = [
        item for item in agent["middleware"] if isinstance(item, SubagentFailureIsolationMiddleware)
    ]

    async def slow(_request) -> ToolMessage:
        await asyncio.sleep(0.2)
        return ToolMessage("done", tool_call_id="call-1")

    async def delegate(name: str) -> str:
        call = {"name": "task", "args": {"subagent_type": name}, "id": "call-1"}
        message = await isolation.awrap_tool_call(SimpleNamespace(tool_call=call), slow)
        return "deadline" if "wall-clock deadline" in message.content else message.content

    outcome = {
        subagent["name"]: asyncio.run(delegate(subagent["name"])) for subagent in agent["subagents"]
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
        assert OCR_READER in select_subagents(_context(goal), settings), goal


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
    context = _context("OCR the attached scanned invoice")
    prompt = agent_arguments(_vision_settings(), context)["system_prompt"]
    assert "ocr-reader" in prompt
    assert OCR_DELEGATION_GUIDANCE.strip().splitlines()[0] in prompt


def test_generic_text_goals_do_not_pay_for_ocr_guidance():
    context = _context("Summarize the CSV results")
    prompt = agent_arguments(_vision_settings(qwen_vlm_enabled=False), context)["system_prompt"]
    assert "ocr-reader" not in prompt
