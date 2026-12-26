"""Catalog-resource discovery + staging tools for the research agent.

These give the agent the autonomy loop scientists need: DISCOVER their own
prior data (``search_resources``), then PULL it into the sandbox to analyze
(``stage_resource_for_analysis``) — e.g. "find the CT scans with 'norm' in the
name and plot the middle slice of each", or "count the prairie dogs in the
images I uploaded last week". Both tools are run-anchored: the control plane resolves the
run OWNER server-side from the worker token and scopes every query to that owner's
READABLE catalog — the owner's own resources plus any shared with them (the same
set they see in their Resources page), never another user's private resources.
The agent acts as the owner, so it has exactly the owner's access and never more.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import _public_stage_result, stage_catalog_resources
from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.tool_support import ToolFailure, string_list, tool_result

_MAX_RESULTS = 100


class ResourceTools:
    def __init__(self, settings: RuntimeSettings, upload_roots: Iterable[str]) -> None:
        self._settings = settings
        self._upload_roots = tuple(upload_roots)

    @tool_result
    def search_resources(
        self,
        runtime: ToolRuntime[AgentRunContext],
        query: str = "",
        kind: str = "",
        source: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Search YOUR Resources library (the Resources tab) — the user's uploaded datasets, images, and prior results — by keyword. Use this to find data to analyze that was NOT attached to this chat, e.g. "the CT scans with 'norm' in the name", "the NPM1 image we looked at before", "my segmentation outputs". query matches resource names; kind filters by type (image, dataset, document, table, model); source filters origin (upload, bisque_import). Returns each match's resource_id, original_name, kind, size, metadata, and lens_url — the in-app link that opens that file in the Lens viewer; cite it verbatim as the file name's markdown link. ok=false never means the user owns nothing: error "catalog_unavailable" means the catalog could not be reached (transient — a retry is reasonable), while "catalog_refused" means the catalog answered but refused this run (configuration or permissions — do not retry; tell the user what happened). Then call stage_resource_for_analysis with the resource_id(s) to pull the file(s) into /workspace and analyze them with execute()."""
        body: dict[str, Any] = {
            "query": query.strip(),
            "limit": max(1, min(limit or 50, _MAX_RESULTS)),
        }
        if kind.strip():
            body["kind"] = kind.strip()
        if source.strip():
            body["source"] = source.strip()
        return {"ok": True, **self._ask_catalog(runtime.context, "resource-search", body)}

    @tool_result
    def stage_resource_for_analysis(
        self,
        runtime: ToolRuntime[AgentRunContext],
        resource_ids: list[str] | str,
    ) -> dict[str, Any]:
        """Copy one or more resources from YOUR library into /workspace/staged_resources/ so execute() code can read and analyze them. Pass resource_id values from search_resources (a single id, a comma-separated list, or a JSON array). Returns each staged file's sandbox_path (a /workspace path) to read in code. Use this to act on data you found with search_resources — plot it, run RareSpot detection, compute PCA features, train a model, etc. Resources you cannot access come back under "missing"; resources with no locally stored file come back under "unavailable"."""
        ids = string_list(resource_ids, separator=",")
        if not ids:
            raise ToolFailure("no_resource_ids")
        readable = self._ask_catalog(runtime.context, "resource-resolve", {"resource_ids": ids})
        result = _public_stage_result(
            stage_catalog_resources(
                runtime.context,
                upload_roots=self._upload_roots,
                resources=readable["resources"],
            )
        )
        # Resources the owner cannot read are reported separately from ones that
        # are owned but have no locally stageable file.
        result["missing"] = readable["missing"]
        # Carry each hit's viewer link onto its staged record so the model can cite
        # the file it is analysing without a second search. The staged record's
        # sandbox_path is for compute; lens_url is for the answer, never for I/O.
        lens_urls = {hit["resource_id"]: hit["lens_url"] for hit in readable["resources"]}
        for staged in result["staged_resources"]:
            staged["lens_url"] = lens_urls[staged["resource_id"]]
        return result

    def _ask_catalog(
        self, context: AgentRunContext, action: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        control = ControlPlane.for_run(self._settings, context)
        try:
            answer: dict[str, Any] = control.request(
                "POST", f"/v2/runs/{context.run_id}/{action}", body
            )
        except ControlPlaneError as error:
            # The prompt explains these two codes: neither means that the user owns nothing. 501 is
            # a control plane without a catalog, which asking again does not change.
            refused = error.status is not None and (error.status < 500 or error.status == 501)
            raise ToolFailure(
                "catalog_refused" if refused else "catalog_unavailable",
                error.reason,
                retryable=not refused,
            ) from None
        return answer


def build_resource_tools(
    settings: RuntimeSettings, *, upload_roots: Iterable[str] = ()
) -> list[BaseTool]:
    """Discover + stage tools over the run owner's Resources catalog."""
    tools = ResourceTools(settings, upload_roots)
    return [
        StructuredTool.from_function(tools.search_resources),
        StructuredTool.from_function(tools.stage_resource_for_analysis),
    ]
