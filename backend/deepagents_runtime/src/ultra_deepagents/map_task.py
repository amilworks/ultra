"""map_task: deterministic batched subagent dispatch.

The one capability the interpreter's dynamic subagents would add that Ultra
actually needs — fanning N similar delegations out under code control — built
on the NORMAL subagent path instead of an eval bridge, so everything the
runtime guarantees for `task` holds per dispatch: streamed events with correct
namespaces (guards see it, steering interleaves, the UI renders it), usage
accounting with valid dedup keys, cancellation propagation, and Tier-1
harness testability.

Contract highlights:
- results aggregate IN ORDER; one failed item becomes an error entry, never a
  failed run;
- each call offloads its full outputs to a file of its own in
  ``<workspace>/map_task/`` and only compact previews enter the transcript (the
  context-economics point of the tool);
- concurrency is semaphore-bounded and item counts are capped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from deepagents import SubAgent
from deepagents.middleware.subagents import create_sub_agent
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ultra_deepagents.context import AgentRunContext

logger = logging.getLogger(__name__)

MAP_TASK_MAX_ITEMS = 64
MAP_TASK_MAX_CONCURRENCY = 8
MAP_TASK_DEFAULT_CONCURRENCY = 4

# map_task can always use this helper, so that a run without any other can still work through a
# batch. ``task`` does not know it.
GENERAL_PURPOSE_SUBAGENT = "general-purpose"
_GENERAL_PURPOSE_PROMPT = (
    "You are a capable general-purpose analyst subagent. Complete the "
    "single delegated item you are given and reply with the result, "
    "nothing else."
)
_PREVIEW_CHARS = 240
_RESULT_MARKER = "map_task result"


class MapTaskSchema(BaseModel):
    subagent_type: str = Field(description="Which configured subagent runs every item.")
    items: list[str] = Field(
        description=(
            "One self-contained delegation prompt per item (each runs in an "
            "isolated subagent with no shared context)."
        )
    )
    max_concurrency: int = Field(
        default=MAP_TASK_DEFAULT_CONCURRENCY,
        description=f"Simultaneous dispatches, 1..{MAP_TASK_MAX_CONCURRENCY}.",
    )
    item_timeout_seconds: float = Field(
        default=0.0,
        description="Per-item wall-clock bound; 0 inherits no per-item bound.",
    )


def _compile_subagent_graphs(
    subagents: Sequence[dict[str, Any]], model: BaseChatModel
) -> dict[str, Any]:
    """name -> runnable for subagent specs, mirroring the task tool.

    Specs compile through deepagents' own ``create_sub_agent`` so map_task and
    task can never drift in how a subagent is materialized. It wants the model in
    every spec, which ``create_deep_agent`` fills in for ``task``.
    """
    general_purpose = {
        "name": GENERAL_PURPOSE_SUBAGENT,
        "system_prompt": _GENERAL_PURPOSE_PROMPT,
        "tools": [],
    }
    return {
        spec["name"]: create_sub_agent(cast(SubAgent, {"model": model} | spec))
        for spec in (*subagents, general_purpose)
    }


def _result_text(result: dict[str, Any]) -> str:
    """What the subagent answered; empty when it ended without an answer."""
    structured = result.get("structured_response")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, default=str)
    for message in reversed(result["messages"]):
        if isinstance(message, AIMessage) and message.text.strip():
            return message.text
    return ""


def _safe_call_slug(tool_call_id: str | None) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]", "", tool_call_id or "")[:40]
    return slug or "call"


def build_map_task_tool(
    subagents: Sequence[dict[str, Any]],
    *,
    model: BaseChatModel,
    workspace_dir: str | Path | None,
) -> BaseTool:
    targets = ", ".join(
        f"`{name}`" for name in (*(spec["name"] for spec in subagents), GENERAL_PURPOSE_SUBAGENT)
    )
    graphs_cache: dict[str, Any] = {}

    def _graphs() -> dict[str, Any]:
        # Lazy: compiling shares the run's first map_task call, and runs that
        # never map pay nothing.
        if not graphs_cache:
            graphs_cache.update(_compile_subagent_graphs(subagents, model))
        return graphs_cache

    # LangChain hands the runtime in, and keeps it out of the call's trace, by its type.
    async def amap_task(
        runtime: ToolRuntime[AgentRunContext],
        subagent_type: str,
        items: list[str],
        max_concurrency: int = MAP_TASK_DEFAULT_CONCURRENCY,
        item_timeout_seconds: float = 0.0,
    ) -> str:
        graphs = _graphs()
        if subagent_type not in graphs:
            allowed = ", ".join(f"`{name}`" for name in sorted(graphs))
            return (
                f"We cannot map over subagent {subagent_type} because it does not "
                f"exist, the only allowed types are {allowed}"
            )
        cleaned = [str(item) for item in (items or []) if str(item).strip()]
        if not cleaned:
            return "map_task requires at least one non-empty item."
        if len(cleaned) > MAP_TASK_MAX_ITEMS:
            return (
                f"map_task accepts at most {MAP_TASK_MAX_ITEMS} items per call "
                f"(got {len(cleaned)}); chunk the batch and call again."
            )
        concurrency = max(1, min(int(max_concurrency or 1), MAP_TASK_MAX_CONCURRENCY))
        timeout = float(item_timeout_seconds or 0.0)

        graph = graphs[subagent_type]
        semaphore = asyncio.Semaphore(concurrency)

        async def dispatch(index: int, description: str) -> dict[str, Any]:
            async with semaphore:
                subagent_state = {"messages": [HumanMessage(content=description)]}
                config = {"configurable": {"ls_agent_type": "subagent"}}
                try:
                    invocation = graph.ainvoke(subagent_state, config)
                    result = (
                        await asyncio.wait_for(invocation, timeout=timeout)
                        if timeout > 0
                        else await invocation
                    )
                except Exception as exc:  # noqa: BLE001 - one item must never fail the batch
                    logger.warning(
                        "An item of a map_task batch failed.",
                        extra={
                            "run_id": runtime.context.run_id,
                            "subagent": subagent_type,
                            "item": index,
                        },
                        exc_info=True,
                    )
                    error = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc, TimeoutError) and timeout > 0:
                        error = f"item timed out after {timeout:g}s"
                    return {"index": index, "status": "error", "error": error}
                text = _result_text(result)
                if not text:
                    return {"index": index, "status": "error", "error": "no answer"}
                return {"index": index, "status": "ok", "text": text}

        results = await asyncio.gather(
            *(dispatch(position + 1, item) for position, item in enumerate(cleaned))
        )

        jsonl_note = ""
        if workspace_dir is not None:
            try:
                out_dir = Path(workspace_dir) / "map_task"
                out_dir.mkdir(parents=True, exist_ok=True)
                name = f"{subagent_type}_{_safe_call_slug(runtime.tool_call_id)}.jsonl"
                with (out_dir / name).open("w", encoding="utf-8") as handle:
                    for entry in results:
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                jsonl_note = f"/workspace/map_task/{name}"
            except OSError:  # offload is best-effort; previews still return
                logger.warning(
                    "The full results of a map_task batch could not be written.",
                    extra={"run_id": runtime.context.run_id},
                    exc_info=True,
                )

        ok_count = sum(1 for entry in results if entry["status"] == "ok")
        compact = [
            {
                "index": entry["index"],
                "status": entry["status"],
                **(
                    {"preview": entry["text"][:_PREVIEW_CHARS]}
                    if entry["status"] == "ok"
                    else {"error": entry["error"]}
                ),
            }
            for entry in results
        ]
        payload = {
            "subagent_type": subagent_type,
            "items": len(cleaned),
            "ok": ok_count,
            "errors": len(cleaned) - ok_count,
            "results_jsonl": jsonl_note,
            "entries": compact,
        }
        return (
            f"{_RESULT_MARKER} ({ok_count}/{len(cleaned)} ok; full outputs in "
            f"{jsonl_note or 'previews below — offload unavailable'}):\n"
            + json.dumps(payload, ensure_ascii=False, indent=1)
        )

    return StructuredTool.from_function(
        name="map_task",
        coroutine=amap_task,
        description=(
            "Deterministically fan one subagent out over MANY independent items "
            "and get one aggregated, order-preserving result. Use this instead "
            "of delegating one by one whenever you have three or more similar, "
            "independent delegations (per-paper review, per-claim verification, "
            "per-image reads): it dispatches concurrently under a cap, isolates "
            "per-item failures as error entries, writes full outputs to a "
            "workspace JSONL, and returns only compact previews so the batch "
            f"never floods your context. Subagent types in this run: {targets}. "
            f"`{GENERAL_PURPOSE_SUBAGENT}` is ALWAYS available; it has no tools and sees "
            "only the text of its item. Items must be self-contained prompts — "
            "subagents share no state. Not for a single delegation, or for steps "
            "that depend on each other's outputs."
        ),
        args_schema=MapTaskSchema,
        infer_schema=False,
    )
