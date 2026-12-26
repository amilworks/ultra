"""What a request adds to the system prompt: the brief about the run, and the elapsed time."""

from __future__ import annotations

from ultra_deepagents.agent.prompts import DYNAMICAL_SYSTEMS_RESULTS_CONTRACT_GUIDANCE
from ultra_deepagents.agent.rigor import is_rigor_intelligence, looks_dynamical_system_rigor_goal
from ultra_deepagents.agent.routing import has_bisque_account
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.notes.access import note_access_from_selection_context


def _first_names(names: tuple[str, ...], limit: int) -> str:
    return ", ".join(names[:limit]) + (", ..." if len(names) > limit else "")


def build_run_context_brief(
    context: AgentRunContext, surface: RunSurface, *, max_artifacts: int = 8
) -> str:
    lines = [
        "Active run context:",
        f"- run_id: {context.run_id}",
        f"- thread_id: {context.thread_id}",
    ]
    if context.goal.strip():
        lines.append(f"- goal: {context.goal.strip()}")
    lines.append(
        "- Ultra Notes tools are unavailable for this message. If the user asks about "
        "their Notes, say 'I can't access Ultra Notes in this message' before anything else; "
        "do not count, list, quote, or summarize "
        "memory files, research context, resources, or artifacts as Ultra Notes."
    )
    if context.runtime_facts:
        lines.append("Runtime facts:")
        for key in (
            "current_datetime_utc",
            "current_date_utc",
            "user_timezone",
            "local_datetime",
            "run_started_at",
            "product_name",
            "app_name",
            "app_version",
            "deployment_environment",
            "public_url",
        ):
            value = str(context.runtime_facts.get(key) or "").strip()
            if value:
                lines.append(f"- {key}: {value}")
        lines.append(
            "- Use these runtime facts for today, tomorrow, yesterday, current time, "
            "timezone, product/deployment identity, and public URL. Do not infer "
            "current dates from model knowledge."
        )
    runtime_budget_lines = _run_context_runtime_budget_lines(context)
    if runtime_budget_lines:
        lines.append("Runtime budgets:")
        lines.extend(runtime_budget_lines)
    if context.selected_file_ids:
        file_ids = ", ".join(context.selected_file_ids)
        lines.append(
            f"- selected uploaded file ids: {file_ids} | use stage_uploaded_files_for_analysis"
        )
    if "search_resources" in surface.tools:
        lines.append(
            "- your Ultra Resources library (the Resources tab) is searchable with "
            "search_resources; every hit carries a lens_url — cite it verbatim as the "
            "file name's link"
        )
    if has_bisque_account(context):
        mutation_tools = [
            name
            for name in (
                "bisque_upload_files",
                "bisque_upload_workspace_files",
                "bisque_create_dataset",
            )
            if name in surface.tools
        ]
        mutation_note = (
            f"; authorized remote mutation tools for this run: {', '.join(mutation_tools)}"
            if mutation_tools
            else "; no remote mutation capability is authorized for this run"
        )
        lines.append(
            "- linked BisQue account available: use bisque_search_resources, "
            "bisque_download_resource, and bisque_module_runs through the control plane"
            f"{mutation_note}; "
            "use scope='owner' for the user's own BisQue resources, sort='recent' for newest-first "
            "queries, extensions=['png'] or extensions=['nii','nii.gz','nifti'] for file-type "
            "searches, resource_type='dataset' for dataset questions, and count_all=True for totals"
        )
    if context.selected_resource_uris:
        resource_uris = ", ".join(context.selected_resource_uris[:8])
        lines.append(
            f"- selected BisQue resource URIs: {resource_uris} | use bisque_download_resource"
        )
    if context.selected_dataset_uris:
        dataset_uris = ", ".join(context.selected_dataset_uris[:8])
        lines.append(
            f"- selected BisQue dataset URIs: {dataset_uris} | use BisQue tools before analysis"
        )
    ingested_papers = context.knowledge_context.get("ingested_papers")
    if isinstance(ingested_papers, list) and ingested_papers:
        lines.append(
            "- ingested papers available through paper_manifest/search_paper/read_paper_pages:"
        )
        for paper in ingested_papers[:max_artifacts]:
            if not isinstance(paper, dict):
                continue
            paper_id = str(paper.get("paper_id") or "").strip()
            source = str(paper.get("source") or "").strip()
            page_count = paper.get("page_count")
            status = str(paper.get("extraction_status") or "unknown").strip()
            lines.append(
                f"  - {paper_id or '(no paper_id)'} | pages={page_count} | "
                f"status={status} | source={source or '(cached)'}"
            )
        if len(ingested_papers) > max_artifacts:
            lines.append(
                f"  - ... {len(ingested_papers) - max_artifacts} more; call paper_manifest"
            )
    if context.arxiv_papers_not_loaded:
        lines.append(
            f"- {len(context.arxiv_papers_not_loaded)} more arXiv papers were named but not "
            f"loaded: {_first_names(context.arxiv_papers_not_loaded, max_artifacts)} | load the "
            "ones the answer needs with ingest_arxiv_paper"
        )
    if context.arxiv_papers_not_read:
        lines.append(
            f"- arXiv papers that could not be loaded: {', '.join(context.arxiv_papers_not_read)}"
            " | try again with ingest_arxiv_paper, and tell the user if that fails too"
        )
    if context.uploads_not_read:
        lines.append(
            "- uploaded files that could not be read: "
            f"{_first_names(context.uploads_not_read, max_artifacts)} | tell the user"
        )
    artifacts = [
        descriptor
        for descriptor in context.resource_descriptors
        if str(descriptor.get("type") or "artifact") == "artifact"
    ]
    if artifacts:
        lines.append("- prior durable artifacts available:")
        for descriptor in artifacts[:max_artifacts]:
            artifact_id = str(descriptor.get("artifact_id") or "").strip()
            path = str(descriptor.get("path") or descriptor.get("relative_path") or "").strip()
            title = str(descriptor.get("title") or path or artifact_id).strip()
            kind = str(descriptor.get("kind") or "artifact").strip()
            lines.append(
                f"  - {artifact_id or '(no artifact_id)'} | {kind} | {title} | "
                f"{path or '(no path)'} | use stage_artifact_for_analysis"
            )
        if len(artifacts) > max_artifacts:
            lines.append(f"  - ... {len(artifacts) - max_artifacts} more; call artifact_manifest")
    return "\n".join(lines)


def build_notes_run_context_brief(context: AgentRunContext, surface: RunSurface) -> str:
    """Build the request suffix for the deliberately Notes-only agent.

    A Notes run cannot inherit filesystem, resource, BisQue, paper, memory, or
    delegation tools. Reusing the general brief would advertise those absent
    capabilities whenever a legacy or malformed mixed-context job reached the
    worker. The control plane rejects new mixed requests; this narrow suffix is
    the worker-side fail-safe and keeps the model instructions truthful.
    """

    lines = [
        "Active run context:",
        f"- run_id: {context.run_id}",
        f"- thread_id: {context.thread_id}",
    ]
    if context.goal.strip():
        lines.append(f"- goal: {context.goal.strip()}")
    note_scope = note_access_from_selection_context(context.selection_context)
    if note_scope.enabled and "read_note" in surface.tools:
        lines.append(f"- Notes access for this run: {note_scope.mode}")
        if note_scope.notes:
            references = ", ".join(
                (
                    f"{reference.note_id}@revision-{reference.revision}"
                    if reference.revision is not None
                    else reference.note_id
                )
                for reference in note_scope.notes
            )
            lines.append(f"- selected Notes: {references} | use read_note to access content")
    else:
        lines.append(
            "- Ultra Notes tools are unavailable for this message. Say 'I can't access Ultra "
            "Notes in this message' before anything else; do not claim to have searched or read "
            "Notes and do not substitute memory, Resources, artifacts, files, or model knowledge."
        )
    if context.runtime_facts:
        lines.append("Runtime facts:")
        for key in (
            "current_datetime_utc",
            "current_date_utc",
            "user_timezone",
            "local_datetime",
            "run_started_at",
            "product_name",
            "app_name",
            "app_version",
            "deployment_environment",
            "public_url",
        ):
            value = str(context.runtime_facts.get(key) or "").strip()
            if value:
                lines.append(f"- {key}: {value}")
        lines.append(
            "- Use these runtime facts for today, tomorrow, yesterday, current time, "
            "timezone, product/deployment identity, and public URL. Do not infer "
            "current dates from model knowledge."
        )
    runtime_budget_lines = _run_context_runtime_budget_lines(context)
    if runtime_budget_lines:
        lines.append("Runtime budgets:")
        lines.extend(runtime_budget_lines)
    return "\n".join(lines)


def _run_context_runtime_budget_lines(context: AgentRunContext) -> list[str]:
    lines: list[str] = []
    for prefix, data in (("budget", context.budget), ("benchmark", context.benchmark)):
        if not isinstance(data, dict):
            continue
        value = data.get("max_runtime_seconds")
        if isinstance(value, int | float) and value > 0:
            lines.append(f"- {prefix}.max_runtime_seconds: {value:g}")
    return lines


def run_prompt_sections(context: AgentRunContext, surface: RunSurface) -> dict[str, str]:
    """The named sections that a request adds to the system prompt."""
    sections = {"run_context": build_run_context_brief(context, surface)}
    if is_rigor_intelligence(context) and looks_dynamical_system_rigor_goal(context.goal):
        sections["results_contract"] = DYNAMICAL_SYSTEMS_RESULTS_CONTRACT_GUIDANCE.strip()
    return sections


def build_runtime_prompt_suffix(
    context: AgentRunContext | None,
    surface: RunSurface,
    *,
    elapsed_seconds: float | None = None,
) -> str:
    """Request-dependent system-prompt suffix: run brief, contract, wall-clock.

    Pure helper so the middleware stays trivially testable. The wall-clock line
    exists because the model cannot see session time and otherwise mislabels
    inner sandbox compute as the study's wall-clock time.
    """
    if context is None:
        return ""
    sections = list(run_prompt_sections(context, surface).values())
    # Keep the only value that changes on every model call at the very end. This
    # maximizes the reusable request prefix for provider KV/prompt caches.
    if elapsed_seconds is not None and elapsed_seconds >= 0:
        minutes, seconds = divmod(int(elapsed_seconds), 60)
        sections.append(
            f"Elapsed wall-clock for this run so far: {minutes}m{seconds:02d}s. "
            "When reporting runtimes, report this wall-clock time and any inner "
            "compute time as separate labeled numbers."
        )
    return "\n\n".join(sections)
