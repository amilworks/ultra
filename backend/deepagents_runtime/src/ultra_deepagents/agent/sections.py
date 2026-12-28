"""Where the system prompt of a run is put together.

It is a list of named sections, each with a condition on what the run has: a run is told about its own
tools and helpers and about no others. The trace of a run gives the names of its sections.

What every run is told comes first, so that providers can reuse it from one run to the next. What
depends on the request or on the time is in ``run_context``: middleware adds it to each model call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ultra_deepagents.agent import prompts
from ultra_deepagents.agent.subagents import (
    CODE_RUNNER,
    OCR_READER,
    QWEN_CODE_RUNNER,
    VISION_REASONER,
    SubagentSpec,
)
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.settings import RuntimeSettings

Condition = Callable[[RunSurface], bool]


def _always(_run: RunSurface) -> bool:
    return True


def _has(tool: str) -> Condition:
    return lambda run: tool in run.tools


def _lacks(tool: str) -> Condition:
    return lambda run: tool not in run.tools


def _has_helper(helper: SubagentSpec) -> Condition:
    return lambda run: helper.name in run.subagents


def _reads_paper_tables(run: RunSurface) -> bool:
    return "extract_paper_table_evidence" in run.subagents.get(VISION_REASONER.name, ())


@dataclass(frozen=True, slots=True)
class Section:
    name: str
    # Where the text depends on the deployment, the function that writes it.
    text: str | Callable[[RuntimeSettings], str]
    when: Condition = _always


RESEARCH_SECTIONS = (
    Section("core", prompts.SYSTEM_PROMPT),
    Section("writing", prompts.WRITING_GUIDANCE),
    Section("math", prompts.MATH_FORMATTING_GUIDANCE),
    Section("plots", prompts.PLOT_WORKFLOW_GUIDANCE),
    Section("sandbox", prompts.SANDBOX_RUNTIME_GUIDANCE),
    Section("sandbox_resources", prompts.build_sandbox_resources_guidance),
    Section(
        "text_only_model",
        prompts.TEXT_ONLY_ARTIFACT_GUIDANCE,
        when=lambda run: not run.model_sees_images,
    ),
    Section("prior_artifacts", prompts.PRIOR_ARTIFACT_GUIDANCE),
    Section("uploads", prompts.UPLOADED_FILE_GUIDANCE),
    Section("papers", prompts.PAPER_REVIEW_GUIDANCE, when=_has("ingest_arxiv_paper")),
    Section("resources", prompts.ULTRA_RESOURCE_GUIDANCE, when=_has("search_resources")),
    Section("bisque", prompts.BISQUE_GUIDANCE, when=_has("bisque_search_resources")),
    Section("bisque_upload", prompts.BISQUE_UPLOAD_GUIDANCE, when=_has("bisque_upload_files")),
    Section("bisque_dataset", prompts.BISQUE_DATASET_GUIDANCE, when=_has("bisque_create_dataset")),
    Section(
        "bisque_unlinked", prompts.BISQUE_UNLINKED_HINT, when=_lacks("bisque_search_resources")
    ),
    Section("past_research", prompts.EPISODIC_GUIDANCE, when=_has("search_past_research")),
    Section("code_delegation", prompts.CODE_DELEGATION_GUIDANCE, when=_has_helper(CODE_RUNNER)),
    Section(
        "vision_delegation", prompts.VISION_DELEGATION_GUIDANCE, when=_has_helper(VISION_REASONER)
    ),
    Section(
        "paper_table_delegation", prompts.PAPER_TABLE_DELEGATION_GUIDANCE, when=_reads_paper_tables
    ),
    Section("ocr_delegation", prompts.OCR_DELEGATION_GUIDANCE, when=_has_helper(OCR_READER)),
    Section(
        "qwen_code_delegation",
        prompts.QWEN_CODE_DELEGATION_GUIDANCE,
        when=_has_helper(QWEN_CODE_RUNNER),
    ),
)

NOTES_SECTIONS = (
    Section("core", prompts.ROLE),
    Section("grounding", prompts.GROUNDING_GUIDANCE),
    Section("product_identity", prompts.PRODUCT_IDENTITY_GUIDANCE),
    Section("writing", prompts.WRITING_GUIDANCE),
    Section("math", prompts.MATH_FORMATTING_GUIDANCE),
    Section("notes_boundary", prompts.NOTES_BOUNDARY_GUIDANCE),
    Section("notes_unavailable", prompts.NOTES_UNAVAILABLE_GUIDANCE, when=_lacks("read_note")),
    Section("notes", prompts.NOTES_GUIDANCE, when=_has("read_note")),
    Section("notes_search", prompts.NOTES_SEARCH_GUIDANCE, when=_has("search_notes")),
    Section("notes_append", prompts.NOTES_APPEND_GUIDANCE, when=_has("propose_note_append")),
)


def compose(
    sections: Iterable[Section], surface: RunSurface, settings: RuntimeSettings
) -> tuple[str, list[str]]:
    """The system prompt of a run, and the names of the sections in it."""
    chosen = [section for section in sections if section.when(surface)]
    texts = [
        section.text if isinstance(section.text, str) else section.text(settings)
        for section in chosen
    ]
    return "\n\n".join(text.strip() for text in texts) + "\n", [section.name for section in chosen]
