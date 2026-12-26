"""What a request adds to the system prompt: the brief about the run, a contract for the results of
some studies, and the time that the run has taken so far."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ultra_deepagents.agent.prompts import DYNAMICAL_SYSTEMS_RESULTS_CONTRACT_GUIDANCE
from ultra_deepagents.agent.rigor import is_rigor_intelligence, looks_dynamical_system_rigor_goal
from ultra_deepagents.agent.routing import has_bisque_account
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.notes.access import note_access_from_selection_context

# How many papers, files or artifacts the brief names before it says "more".
_MAX_NAMED = 8
_RUNTIME_FACTS = (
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
)


def run_prompt_sections(context: AgentRunContext, surface: RunSurface) -> dict[str, str]:
    """The named sections that a request adds to the system prompt."""
    sections = {"run_context": build_run_context_brief(context, surface)}
    if is_rigor_intelligence(context) and looks_dynamical_system_rigor_goal(context.goal):
        sections["results_contract"] = DYNAMICAL_SYSTEMS_RESULTS_CONTRACT_GUIDANCE.strip()
    return sections


def build_runtime_prompt_suffix(
    context: AgentRunContext, surface: RunSurface, *, elapsed_seconds: float
) -> str:
    """The sections of the request, then the elapsed time.

    The time is the only text that changes from one model call to the next. It comes last, so that a
    provider can reuse everything before it. The model cannot see a clock, and would otherwise report
    the compute time of a script as the duration of the study.
    """
    return "\n\n".join(
        [
            *run_prompt_sections(context, surface).values(),
            _elapsed_line(elapsed_seconds)
            + " When reporting runtimes, report this wall-clock time and any inner "
            "compute time as separate labeled numbers.",
        ]
    )


def build_notes_prompt_suffix(
    context: AgentRunContext, surface: RunSurface, *, elapsed_seconds: float
) -> str:
    brief = build_notes_run_context_brief(context, surface)
    return f"{brief}\n\n{_elapsed_line(elapsed_seconds)}"


def _elapsed_line(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"Elapsed wall-clock for this run so far: {minutes}m{seconds:02d}s."


def build_run_context_brief(context: AgentRunContext, surface: RunSurface) -> str:
    return "\n".join(
        [
            *_run_lines(context),
            "- Ultra Notes tools are unavailable for this message. If the user asks about "
            "their Notes, say 'I can't access Ultra Notes in this message' before anything else; "
            "do not count, list, quote, or summarize "
            "memory files, research context, resources, or artifacts as Ultra Notes.",
            *_runtime_lines(context),
            *_resource_lines(context, surface),
            *_bisque_lines(context, surface),
            *_paper_lines(context),
            *_unread_upload_lines(context),
            *_artifact_lines(context),
        ]
    )


def build_notes_run_context_brief(context: AgentRunContext, surface: RunSurface) -> str:
    """The brief of a run that has the Notes tools and nothing else.

    The general brief would speak of resources, BisQue, papers and artifacts that such a run cannot
    reach. The control plane refuses a request that mixes them with Notes. Should one arrive all the
    same, for example from an older server, the model is not told about them.
    """
    return "\n".join(
        [*_run_lines(context), *_note_lines(context, surface), *_runtime_lines(context)]
    )


def _run_lines(context: AgentRunContext) -> list[str]:
    lines = [
        "Active run context:",
        f"- run_id: {context.run_id}",
        f"- thread_id: {context.thread_id}",
    ]
    if context.goal.strip():
        lines.append(f"- goal: {context.goal.strip()}")
    return lines


def _note_lines(context: AgentRunContext, surface: RunSurface) -> list[str]:
    access = note_access_from_selection_context(context.selection_context)
    if not access.enabled or "read_note" not in surface.tools:
        return [
            "- Ultra Notes tools are unavailable for this message. Say 'I can't access Ultra "
            "Notes in this message' before anything else; do not claim to have searched or read "
            "Notes and do not substitute memory, Resources, artifacts, files, or model knowledge."
        ]
    lines = [f"- Notes access for this run: {access.mode}"]
    if access.notes:
        references = ", ".join(
            note.note_id if note.revision is None else f"{note.note_id}@revision-{note.revision}"
            for note in access.notes
        )
        lines.append(f"- selected Notes: {references} | use read_note to access content")
    return lines


def _runtime_lines(context: AgentRunContext) -> list[str]:
    """The date, the product and the time limits of the run."""
    lines: list[str] = []
    if context.runtime_facts:
        lines.append("Runtime facts:")
        for name in _RUNTIME_FACTS:
            value = str(context.runtime_facts.get(name) or "").strip()
            if value:
                lines.append(f"- {name}: {value}")
        lines.append(
            "- Use these runtime facts for today, tomorrow, yesterday, current time, "
            "timezone, product/deployment identity, and public URL. Do not infer "
            "current dates from model knowledge."
        )
    limits = [
        f"- {name}.max_runtime_seconds: {seconds:g}"
        for name, data in (("budget", context.budget), ("benchmark", context.benchmark))
        if isinstance(seconds := data.get("max_runtime_seconds"), int | float) and seconds > 0
    ]
    if limits:
        lines += ["Runtime budgets:", *limits]
    return lines


def _resource_lines(context: AgentRunContext, surface: RunSurface) -> list[str]:
    lines: list[str] = []
    if context.selected_file_ids:
        lines.append(
            f"- selected uploaded file ids: {', '.join(context.selected_file_ids)} "
            "| use stage_uploaded_files_for_analysis"
        )
    if "search_resources" in surface.tools:
        lines.append(
            "- your Ultra Resources library (the Resources tab) is searchable with "
            "search_resources; every hit carries a lens_url — cite it verbatim as the "
            "file name's link"
        )
    return lines


def _bisque_lines(context: AgentRunContext, surface: RunSurface) -> list[str]:
    lines: list[str] = []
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
            f"authorized remote mutation tools for this run: {', '.join(mutation_tools)}"
            if mutation_tools
            else "no remote mutation capability is authorized for this run"
        )
        lines.append(
            "- linked BisQue account available: use bisque_search_resources, "
            "bisque_download_resource, and bisque_module_runs through the control plane; "
            f"{mutation_note}; "
            "use scope='owner' for the user's own BisQue resources, sort='recent' for newest-first "
            "queries, extensions=['png'] or extensions=['nii','nii.gz','nifti'] for file-type "
            "searches, resource_type='dataset' for dataset questions, and count_all=True for totals"
        )
    if context.selected_resource_uris:
        resource_uris = ", ".join(context.selected_resource_uris[:_MAX_NAMED])
        lines.append(
            f"- selected BisQue resource URIs: {resource_uris} | use bisque_download_resource"
        )
    if context.selected_dataset_uris:
        dataset_uris = ", ".join(context.selected_dataset_uris[:_MAX_NAMED])
        lines.append(
            f"- selected BisQue dataset URIs: {dataset_uris} | use BisQue tools before analysis"
        )
    return lines


def _paper_lines(context: AgentRunContext) -> list[str]:
    lines: list[str] = []
    ingested = context.knowledge_context.get("ingested_papers")
    if isinstance(ingested, list) and ingested:
        lines.append(
            "- ingested papers available through paper_manifest/search_paper/read_paper_pages:"
        )
        lines += [_paper_line(paper) for paper in ingested[:_MAX_NAMED] if isinstance(paper, dict)]
        if len(ingested) > _MAX_NAMED:
            lines.append(f"  - ... {len(ingested) - _MAX_NAMED} more; call paper_manifest")
    if context.arxiv_papers_not_loaded:
        lines.append(
            f"- {len(context.arxiv_papers_not_loaded)} more arXiv papers were named but not "
            f"loaded: {_first_names(context.arxiv_papers_not_loaded)} | load the "
            "ones the answer needs with ingest_arxiv_paper"
        )
    if context.arxiv_papers_not_read:
        lines.append(
            f"- arXiv papers that could not be loaded: {', '.join(context.arxiv_papers_not_read)}"
            " | try again with ingest_arxiv_paper, and tell the user if that fails too"
        )
    return lines


def _paper_line(paper: dict[str, Any]) -> str:
    paper_id = str(paper.get("paper_id") or "").strip() or "(no paper_id)"
    status = str(paper.get("extraction_status") or "unknown").strip()
    source = str(paper.get("source") or "").strip() or "(cached)"
    return f"  - {paper_id} | pages={paper.get('page_count')} | status={status} | source={source}"


def _unread_upload_lines(context: AgentRunContext) -> list[str]:
    if not context.uploads_not_read:
        return []
    names = _first_names(context.uploads_not_read)
    return [f"- uploaded files that could not be read: {names} | tell the user"]


def _artifact_lines(context: AgentRunContext) -> list[str]:
    artifacts = [
        descriptor
        for descriptor in context.resource_descriptors
        if str(descriptor.get("type") or "artifact") == "artifact"
    ]
    if not artifacts:
        return []
    lines = [
        "- prior durable artifacts available:",
        *(_artifact_line(artifact) for artifact in artifacts[:_MAX_NAMED]),
    ]
    if len(artifacts) > _MAX_NAMED:
        lines.append(f"  - ... {len(artifacts) - _MAX_NAMED} more; call artifact_manifest")
    return lines


def _artifact_line(artifact: dict[str, Any]) -> str:
    artifact_id = str(artifact.get("artifact_id") or "").strip()
    path = str(artifact.get("path") or artifact.get("relative_path") or "").strip()
    title = str(artifact.get("title") or path or artifact_id).strip()
    kind = str(artifact.get("kind") or "artifact").strip()
    return (
        f"  - {artifact_id or '(no artifact_id)'} | {kind} | {title} | "
        f"{path or '(no path)'} | use stage_artifact_for_analysis"
    )


def _first_names(names: Sequence[str]) -> str:
    return ", ".join(names[:_MAX_NAMED]) + (", ..." if len(names) > _MAX_NAMED else "")
