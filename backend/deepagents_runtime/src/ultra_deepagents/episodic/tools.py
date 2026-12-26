"""Episodic memory: a tool to search the user's own past Ultra conversations.

The control plane finds the owner of the run and searches this user's history, never another's.
"""

from __future__ import annotations

from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.control_plane import ControlPlane
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.tool_support import tool_result

_MAX_HITS = 8


class EpisodicTools:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings

    @tool_result
    def search_past_research(
        self,
        runtime: ToolRuntime[AgentRunContext],
        query: str = "",
        since_days: int = 0,
    ) -> dict[str, Any]:
        """Search THIS researcher's own past Ultra conversations and runs for prior work.

        Use for follow-ups that depend on earlier sessions: "what did we conclude about this
        dataset last month?", "the parameters from my last RareSpot run", "compare my 2024
        and 2026 results". Matches the query against past run goals, final answers, and
        conversation titles, most recent first. Leave query empty to list the most recent
        runs. since_days optionally restricts to the last N days. Returns dated summaries with
        thread/run ids and a response snippet — cite recalled findings by date, and never
        invent a prior conclusion that is not in the results.
        """
        body: dict[str, Any] = {"query": query.strip(), "limit": _MAX_HITS}
        if since_days > 0:
            body["since_days"] = since_days
        control = ControlPlane.for_run(self._settings, runtime.context)
        path = f"/v2/runs/{runtime.context.run_id}/episodic-search"
        return {"ok": True, **control.request("POST", path, body)}


def build_episodic_tools(settings: RuntimeSettings) -> list[BaseTool]:
    return [StructuredTool.from_function(EpisodicTools(settings).search_past_research)]
