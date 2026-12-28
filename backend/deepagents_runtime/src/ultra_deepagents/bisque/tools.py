"""Tools for the BisQue account that the user has linked to Ultra.

The control plane holds the account and talks to BisQue. A tool sends it what the model wants, together
with the run and its lease.
"""

from __future__ import annotations

import contextlib
import json
import mimetypes
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError
from ultra_deepagents.tool_support import RunPaths, ToolFailure, tool_result

_UPLOAD = "bisque.upload"
_CREATE_DATASET = "bisque.create_dataset"


class BisqueTools:
    """Every tool for BisQue. ``build_bisque_tools`` picks the ones that a run may use."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings

    @tool_result
    def bisque_search_resources(
        self,
        runtime: ToolRuntime[AgentRunContext],
        resource_type: str = "image",
        tag_query: str = "",
        tag_order: str = "",
        query: str = "",
        name_contains: str = "",
        extensions: list[str] | str | None = None,
        metadata_filters: list[dict[str, Any]] | str | None = None,
        scope: str = "",
        sort: str = "",
        limit: int = 25,
        offset: int = 0,
        count_all: bool = False,
    ) -> dict[str, Any]:
        """Search or count linked BisQue resources (images, datasets, files, tables).

        Set resource_type to "image", "dataset", "file", or "table" — e.g. answer
        "do I have any datasets on BisQue?" with resource_type="dataset". Use
        scope="owner" for the user's own resources, sort="recent" for newest-first
        results, name_contains for filename fragments, and extensions such as ["png"]
        or ["nii", "nii.gz"] for file-type searches. Set count_all=True only when the
        user asks for an inventory count or total.

        Do NOT use this to count images IN a specific dataset or to find images
        with annotations — a scoped image search counts the whole owner+shared
        pool, not a dataset's members, and there is no "annotation" resource type.
        For "how many images are in dataset X" use bisque_dataset_members; for
        "how many images have annotations" use bisque_dataset_annotation_summary;
        for one image's annotations use bisque_image_annotations. Use this tool
        first only to locate the dataset's resource_uniq (resource_type="dataset").

        For NUMERIC metadata tag comparisons (age, slice count, dose, year, etc.) use
        metadata_filters, NOT tag_query — BisQue compares numeric tags lexically, so
        tag_query='age:>50' wrongly returns age 7 and drops age 100. metadata_filters
        is a list of {"tag","op","value"} where op is one of eq, ne, gt, gte, lt, lte,
        contains; relational ops require a numeric value and are evaluated correctly.
        Example: "CT scans above age 50" ->
        tag_query='modality:CT', metadata_filters=[{"tag":"age","op":"gt","value":"50"}].
        Combine string-equality filters (e.g. modality:CT) in tag_query for server-side
        narrowing with metadata_filters for the numeric part. For string filename
        filtering, tag_query supports wildcards and boolean keywords on tag values, e.g.
        tag_query='filename:*.nii or filename:*.nii.gz'.
        """
        return self._search(
            runtime.context,
            resource_type=resource_type.strip() or "image",
            limit=limit,
            tag_query=tag_query.strip(),
            query=query.strip(),
            tag_order=tag_order.strip(),
            name_contains=name_contains.strip(),
            extensions=_string_list(extensions),
            metadata_filters=_metadata_filter_list(metadata_filters),
            scope=scope.strip(),
            sort=sort.strip(),
            offset=max(0, offset),
            count_all=count_all,
        )

    @tool_result
    def bisque_dataset_members(
        self,
        runtime: ToolRuntime[AgentRunContext],
        dataset_uniq: str = "",
        limit: int = 0,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Count and list the member images of a BisQue dataset.

        Use this to answer "how many images are in dataset X" — it reads the
        dataset's own membership, so it is correct even for a shared dataset.
        Do NOT answer dataset size with bisque_search_resources(resource_type=
        "image", count_all=True): that counts every image visible to the user
        (their own + everything shared with them), not this dataset's members.

        Pass dataset_uniq (the dataset's resource_uniq, e.g. 00-38LMdmudw4LFsFRQ39XFSc,
        obtainable from bisque_search_resources(resource_type="dataset")).
        Returns member_count plus a page of members (use limit/offset to page).
        """
        body: dict[str, Any] = {"dataset_uniq": _required(dataset_uniq, "dataset_uniq_required")}
        if limit > 0:
            body["limit"] = limit
        if offset > 0:
            body["offset"] = offset
        return {"ok": True, **self._post(runtime.context, "/v2/bisque/dataset-members", body)}

    @tool_result
    def bisque_image_annotations(
        self,
        runtime: ToolRuntime[AgentRunContext],
        image_uniq: str = "",
    ) -> dict[str, Any]:
        """Count the graphical (gobject) annotations on one BisQue image.

        Use this to determine whether an image has annotations and how many.
        BisQue graphical annotations are gobjects attached to the image (the
        overlay layers shown in the viewer), and they are NESTED — shapes sit
        under class groups (e.g. gt2 -> burrow -> many rectangles). This tool
        walks the full tree and counts the actual shapes. There is no top-level
        "annotation" resource — do NOT search resource_type="annotation" (it is
        not a real BisQue type). Pass the image's resource_uniq. Returns
        annotation_count (total shapes) and label_counts (shapes per class,
        e.g. {"burrow": 29, "prairie_dog": 9}).
        """
        body = {"image_uniq": _required(image_uniq, "image_uniq_required")}
        return {"ok": True, **self._post(runtime.context, "/v2/bisque/image-annotations", body)}

    @tool_result
    def bisque_dataset_annotation_summary(
        self,
        runtime: ToolRuntime[AgentRunContext],
        dataset_uniq: str = "",
        max_images: int = 0,
    ) -> dict[str, Any]:
        """Summarize a BisQue dataset's graphical (gobject) annotations, INCLUDING per-class totals.

        This is the ONE correct tool for dataset-scoped annotation questions —
        "how many annotations do I have for each class", "annotation counts by
        class/label", "how many burrows vs prairie_dogs", AND "how many images
        have annotations". In a SINGLE call it scans every member image and
        returns member_count, images_with_annotations, total_annotations,
        label_totals (annotation shapes PER CLASS across the whole dataset, e.g.
        {"burrow": 118, "prairie_dog": 30, "prairie_dog_in_burrow": 15}), and the
        per-image annotated list (each with its own label_counts). Report the
        label_totals when the user asks per-class. PREFER this single scoped call
        over iterating bisque_image_annotations image-by-image — one call is
        correct and scales to thousand-member datasets. Pass the dataset's
        resource_uniq (resolve the dataset name first with
        bisque_search_resources(resource_type="dataset")). May take up to a minute
        on a large dataset.
        """
        body: dict[str, Any] = {"dataset_uniq": _required(dataset_uniq, "dataset_uniq_required")}
        if max_images > 0:
            body["max_images"] = max_images
        # The control plane looks at every image of the dataset, which can be thousands.
        answer = self._post(runtime.context, "/v2/bisque/dataset-annotations", body, timeout=600.0)
        return {"ok": True, **answer}

    @tool_result
    def bisque_download_resource(
        self,
        runtime: ToolRuntime[AgentRunContext],
        resource_uri: str = "",
        resource_uris: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Download BisQue resources into the local upload store and return file_ids for analysis."""
        wanted = _string_list([resource_uri, *_string_list(resource_uris)])
        resources = list(dict.fromkeys(wanted)) or list(runtime.context.selected_resource_uris)
        if not resources:
            raise ToolFailure("no_resources")
        uploaded: list[dict[str, Any]] = []
        imports: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        # One by one, so that a resource that cannot be read does not hold back the others.
        for resource in resources:
            try:
                answer = self._post(
                    runtime.context, "/v2/bisque/download", {"resources": [resource]}
                )
            except ToolFailure as failure:
                results.append({"resource_uri": resource, "status": "failed", **failure.as_dict()})
                continue
            uploaded += answer["uploaded"]
            imports += answer["imports"]
            results.append(
                {
                    "resource_uri": resource,
                    "ok": True,
                    "status": "imported",
                    "file_ids": [file["file_id"] for file in answer["uploaded"]],
                    "response": answer,
                }
            )
        return {
            "ok": bool(uploaded),
            "file_count": len(uploaded),
            "uploaded": uploaded,
            "imports": imports,
            "results": results,
            "failed_count": sum(not result["ok"] for result in results),
        }

    @tool_result
    def bisque_module_runs(
        self,
        runtime: ToolRuntime[AgentRunContext],
        mex_uri: str = "",
        scope: str = "owner",
        sort: str = "recent",
        limit: int = 25,
        status: str = "",
    ) -> dict[str, Any]:
        """List BisQue module-execution (MEX) runs, or inspect one run's results.

        Answer "what modules have I run recently on BisQue?" by calling with no
        mex_uri: returns each run's module_name, status (FINISHED/RUNNING/FAILED),
        created_at, and mex_uri. Pass status="FINISHED" to filter.

        To pull a result from a run (e.g. a segmentation mask), pass mex_uri (the run's
        resource_uri or resource_uniq): returns the run's structured inputs and outputs.
        Each resource-typed output carries resource_uri (feed to bisque_download_resource
        to materialize it into Ultra for analysis) and client_view_url (report to the user
        to view it on BisQue).
        """
        if mex := mex_uri.strip():
            body = {"mex_uri" if "/" in mex else "mex_uniq": mex}
            run = self._post(runtime.context, "/v2/bisque/module-run", body)
            return {"ok": bool(run["resource_uri"]), **run}
        found = self._search(
            runtime.context,
            resource_type="mex",
            limit=limit,
            scope=scope.strip() or "owner",
            sort=sort.strip() or "recent",
        )
        wanted = status.strip().upper()
        runs = [
            {
                "mex_uri": run.get("resource_uri", ""),
                "mex_uniq": run.get("resource_uniq", ""),
                "module_name": run.get("module_name") or run.get("name", ""),
                "status": run.get("status", ""),
                "created_at": run.get("created_at", ""),
                "client_view_url": run.get("client_view_url", ""),
            }
            for run in found["results"]
            if not wanted or run.get("status", "").upper() == wanted
        ]
        return {"ok": True, "count": found["count"], "runs": runs}

    @tool_result
    def bisque_upload_files(
        self,
        runtime: ToolRuntime[AgentRunContext],
        file_ids: list[str] | str | None = None,
        artifact_ids: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Upload local V2 upload file_ids or durable artifact_ids to the linked BisQue account.

        Each returned upload includes client_view_url — the canonical BisQue link that
        opens the resource in the web viewer. Report that URL to the user, not the bare
        resource_uri (the data_service API URL).
        """
        _require_grant(runtime.context, _UPLOAD)
        return self._push(
            runtime.context,
            file_ids=_string_list(file_ids) or list(runtime.context.selected_file_ids),
            artifact_ids=_string_list(artifact_ids),
        )

    @tool_result
    def bisque_upload_workspace_files(
        self,
        runtime: ToolRuntime[AgentRunContext],
        paths: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Push generated output files to the linked BisQue account.

        Accepts current-run output paths (e.g. /workspace/outputs/figure.png or
        /outputs/figure.png) AND figures produced in an earlier turn: pass the
        durable artifact path (e.g. outputs/ct_scan_visualization.png), its basename,
        or its artifact_id from artifact_manifest. Files from a prior run live only as
        durable artifacts — this tool resolves them automatically and pushes them by
        artifact_id, so "push these resulting images to BisQue" works across turns.
        """
        context = runtime.context
        _require_grant(context, _UPLOAD)
        run_paths = RunPaths.of_run(context)
        files, artifact_ids, missing = _upload_targets(context, run_paths, _string_list(paths))
        if not files and not artifact_ids:
            raise ToolFailure(
                "no_resolvable_paths",
                "None of these paths is a file of this run or an artifact of an earlier one. Pass a "
                "generated output path (e.g. /workspace/outputs/figure.png) or, for a figure "
                "produced in an earlier turn, its durable artifact path or artifact_id from "
                "artifact_manifest.",
            )

        pushed: list[dict[str, Any]] = []
        errors: list[str] = []
        result: dict[str, Any] = {"pushed": pushed, "missing_paths": missing}

        def push(name: str, via: str, **ids: list[str]) -> None:
            """Push, or note the failure: the model must learn what went well before it."""
            try:
                result[name] = self._push(context, **ids)
                pushed.extend(_pushed(result[name], via))
            except ToolFailure as failure:
                result[name] = failure.as_dict()
                errors.append(failure.code)

        if files:
            # BisQue takes files from the user's upload store only.
            stored = self._store(context, run_paths, files)
            file_ids = [file["file_id"] for file in stored["uploaded"]]
            result["control_upload"] = stored
            result["uploaded_file_ids"] = file_ids
            push("bisque_upload_files", "workspace_file", file_ids=file_ids, artifact_ids=[])
        if artifact_ids:
            result["artifact_ids"] = artifact_ids
            push(
                "bisque_upload_artifacts",
                "durable_artifact",
                file_ids=[],
                artifact_ids=artifact_ids,
            )
        if missing:
            errors.append("unresolved_paths")
        if errors:
            result["error"] = errors[0]
            result["errors"] = errors
        result["ok"] = bool(pushed) and not errors
        return result

    @tool_result
    def bisque_create_dataset(
        self,
        runtime: ToolRuntime[AgentRunContext],
        name: str,
        resource_uris: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Create a BisQue dataset that groups already-uploaded BisQue resources.

        Pass the BisQue resource_uri values returned by bisque_upload_files,
        bisque_upload_workspace_files, or bisque_search_resources. Use this after
        uploading multiple related outputs so they appear as one dataset in BisQue.
        """
        _require_grant(runtime.context, _CREATE_DATASET)
        name = _required(name, "dataset_name_required")
        members = _string_list(resource_uris)
        if not members:
            raise ToolFailure("no_member_resource_uris")
        body = {"name": name, "resource_uris": members}
        dataset = self._post(runtime.context, "/v2/bisque/datasets", body)
        return {"ok": bool(dataset["resource_uri"]), **dataset}

    def _search(
        self, context: AgentRunContext, *, resource_type: str, limit: int, **filters: Any
    ) -> dict[str, Any]:
        body = {
            "resource_type": resource_type,
            "tag_query": "",
            "query": "",
            "limit": max(1, min(limit or 25, 100)),
            **{name: value for name, value in filters.items() if value},
        }
        return self._post(context, "/v2/bisque/search", body)

    def _push(
        self, context: AgentRunContext, *, file_ids: list[str], artifact_ids: list[str]
    ) -> dict[str, Any]:
        body = {"file_ids": file_ids, "artifact_ids": artifact_ids}
        return self._post(context, "/v2/bisque/upload", body)

    def _store(
        self, context: AgentRunContext, run_paths: RunPaths, files: list[Path]
    ) -> dict[str, Any]:
        """Put files of the run into the user's upload store."""
        with contextlib.ExitStack() as handles:
            form = [
                (
                    "files",
                    (
                        file.name,
                        handles.enter_context(run_paths.open(file)),
                        mimetypes.guess_type(file.name)[0] or "application/octet-stream",
                    ),
                )
                for file in files
            ]
            return self._post(context, "/v2/uploads", files=form, timeout=120.0)

    def _post(
        self,
        context: AgentRunContext,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        files: Any = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        session = str(context.run_metadata.get("bisque_session_id") or "").strip()
        headers = {"X-Ultra-Bisque-Session-Id": session} if session else None
        control = ControlPlane.for_run(self._settings, context)
        try:
            answer: dict[str, Any] = control.request(
                "POST", path, body, files=files, timeout=timeout, headers=headers
            )
        except ControlPlaneError as error:
            # Every failure of BisQue itself comes as 502. A refusal, such as 404, is no reason to
            # ask again, unless BisQue was only too slow (408) or too busy (429).
            upstream = error.body.get("upstream_status", 0)
            if 400 <= upstream < 500 and upstream not in (408, 429):
                raise ToolFailure("bisque_refused", error.reason) from None
            raise ToolFailure.of(error) from None
        return answer


def build_bisque_tools(
    settings: RuntimeSettings,
    *,
    context: AgentRunContext | None = None,
) -> list[BaseTool]:
    """The tools for reading, and those for the changes in BisQue that this run was granted."""
    tools = BisqueTools(settings)
    granted = context.remote_mutation_intents if context else ()
    methods: list[Callable[..., str]] = [
        tools.bisque_search_resources,
        tools.bisque_dataset_members,
        tools.bisque_image_annotations,
        tools.bisque_dataset_annotation_summary,
        tools.bisque_download_resource,
        tools.bisque_module_runs,
    ]
    if _UPLOAD in granted:
        methods += [tools.bisque_upload_files, tools.bisque_upload_workspace_files]
    if _CREATE_DATASET in granted:
        methods.append(tools.bisque_create_dataset)
    return [StructuredTool.from_function(method) for method in methods]


def _require_grant(context: AgentRunContext, intent: str) -> None:
    """A change in BisQue needs the exact grant that the control plane gave when it made the run."""
    if intent not in context.remote_mutation_intents:
        raise ToolFailure(
            "explicit_user_request_required",
            "This mutating BisQue action is outside the immutable capability granted when "
            "the current run was created. Local /outputs artifacts are collected automatically.",
        )


def _required(value: str, code: str) -> str:
    if not value.strip():
        raise ToolFailure(code)
    return value.strip()


def _upload_targets(
    context: AgentRunContext, run_paths: RunPaths, paths: list[str]
) -> tuple[list[Path], list[str], list[str]]:
    """Files of this run, ids of artifacts of earlier runs, and paths that are neither.

    A figure from an earlier turn is not among the files of this run any more. It is an artifact, which
    is pushed by its id: the control plane has the file, and checks that the user owns it.
    """
    files: list[Path] = []
    artifact_ids: list[str] = []
    missing: list[str] = []
    for path in paths:
        try:
            files.append(run_paths.find(path))
        except ToolFailure:
            artifact_id = _prior_artifact_id(context, path)
            if artifact_id:
                artifact_ids.append(artifact_id)
            else:
                missing.append(path)
    return list(dict.fromkeys(files)), list(dict.fromkeys(artifact_ids)), missing


def _prior_artifact_id(context: AgentRunContext, path: str) -> str:
    """The artifact with this id or path, or else one with this name. The newest come first."""
    forms = {
        path,
        path.lstrip("/"),
        path.removeprefix("/workspace/"),
        path.removeprefix("/outputs/"),
    }
    same_name = ""
    for descriptor in context.resource_descriptors:
        if descriptor.get("type") != "artifact":
            continue
        names = {
            str(descriptor[key]).removeprefix("file://")
            for key in ("artifact_id", "path", "source_path", "storage_uri")
            if descriptor.get(key)
        }
        if forms & names:
            return str(descriptor["artifact_id"])
        if not same_name and Path(path).name in {Path(name).name for name in names}:
            same_name = str(descriptor["artifact_id"])
    return same_name


def _pushed(answer: dict[str, Any], via: str) -> list[dict[str, Any]]:
    """What the model needs to know of each upload that BisQue has confirmed with an address."""
    return [
        {
            "via": via,
            # The page that shows the resource. The model gives this link to the user, and not
            # resource_uri, which is the address of the API.
            "client_view_url": upload.get("client_view_url", ""),
            "resource_uri": upload["resource_uri"],
            "name": upload.get("name", ""),
            "resource_uniq": upload.get("resource_uniq", ""),
            "file_id": upload.get("file_id", ""),
            "artifact_id": upload.get("artifact_id", ""),
        }
        for upload in answer["uploads"]
        if upload["resource_uri"]
    ]


def _string_list(value: list[str] | str | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            except json.JSONDecodeError:
                pass
        return [text]
    return [str(item).strip() for item in value if str(item).strip()]


def _metadata_filter_list(
    value: list[dict[str, Any]] | dict[str, Any] | str | None,
) -> list[dict[str, str]]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    filters: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("tag") or item.get("name") or "").strip()
        if not tag:
            continue
        op = str(item.get("op") or item.get("operator") or "eq").strip().lower() or "eq"
        filter_value = item.get("value")
        filters.append(
            {
                "tag": tag,
                "op": op,
                "value": "" if filter_value is None else str(filter_value).strip(),
            }
        )
    return filters
