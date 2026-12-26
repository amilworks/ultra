"""Where the system prompt of a run is put together: its named sections, in order."""

from __future__ import annotations

from collections.abc import Mapping

from ultra_deepagents.agent.prompts import (
    BISQUE_DATASET_GUIDANCE,
    BISQUE_GUIDANCE,
    BISQUE_UNLINKED_HINT,
    BISQUE_UPLOAD_GUIDANCE,
    CODE_DELEGATION_GUIDANCE,
    EPISODIC_GUIDANCE,
    GROUNDING_GUIDANCE,
    MATH_FORMATTING_GUIDANCE,
    NOTES_APPEND_GUIDANCE,
    NOTES_BOUNDARY_GUIDANCE,
    NOTES_GUIDANCE,
    NOTES_SEARCH_GUIDANCE,
    NOTES_UNAVAILABLE_GUIDANCE,
    OCR_DELEGATION_GUIDANCE,
    PAPER_REVIEW_GUIDANCE,
    PAPER_TABLE_DELEGATION_GUIDANCE,
    PLOT_WORKFLOW_GUIDANCE,
    PRIOR_ARTIFACT_GUIDANCE,
    PRODUCT_IDENTITY_GUIDANCE,
    QWEN_CODE_DELEGATION_GUIDANCE,
    SANDBOX_RUNTIME_GUIDANCE,
    SYSTEM_PROMPT,
    TEXT_ONLY_ARTIFACT_GUIDANCE,
    ULTRA_RESOURCE_GUIDANCE,
    UPLOADED_FILE_GUIDANCE,
    VISION_DELEGATION_GUIDANCE,
    WRITING_GUIDANCE,
    build_sandbox_resources_guidance,
)
from ultra_deepagents.agent.subagents import (
    CODE_RUNNER,
    OCR_READER,
    QWEN_CODE_RUNNER,
    VISION_REASONER,
)
from ultra_deepagents.agent.surface import RunSurface
from ultra_deepagents.config import RuntimeSettings


def system_prompt_sections(settings: RuntimeSettings, surface: RunSurface) -> dict[str, str]:
    """The system prompt of a run by section, in order.

    What every run is told comes first, so that providers can cache it across runs. What depends
    on the request or on the time is not here: middleware appends it to each model call.
    """
    sections = {
        "core": SYSTEM_PROMPT,
        "writing": WRITING_GUIDANCE,
        "math": MATH_FORMATTING_GUIDANCE,
        "plots": PLOT_WORKFLOW_GUIDANCE,
        "sandbox": SANDBOX_RUNTIME_GUIDANCE,
        "sandbox_resources": build_sandbox_resources_guidance(settings),
    }
    if not settings.model_supports_multimodal:
        sections["text_only_model"] = TEXT_ONLY_ARTIFACT_GUIDANCE
    sections["prior_artifacts"] = PRIOR_ARTIFACT_GUIDANCE
    sections["uploads"] = UPLOADED_FILE_GUIDANCE

    if "ingest_arxiv_paper" in surface.tools:
        sections["papers"] = PAPER_REVIEW_GUIDANCE
    if "search_resources" in surface.tools:
        sections["resources"] = ULTRA_RESOURCE_GUIDANCE
    if "bisque_search_resources" in surface.tools:
        sections["bisque"] = BISQUE_GUIDANCE
        if "bisque_upload_files" in surface.tools:
            sections["bisque_upload"] = BISQUE_UPLOAD_GUIDANCE
        if "bisque_create_dataset" in surface.tools:
            sections["bisque_dataset"] = BISQUE_DATASET_GUIDANCE
    else:
        sections["bisque_unlinked"] = BISQUE_UNLINKED_HINT
    if "search_past_research" in surface.tools:
        sections["past_research"] = EPISODIC_GUIDANCE

    if CODE_RUNNER.name in surface.subagents:
        sections["code_delegation"] = CODE_DELEGATION_GUIDANCE
    if VISION_REASONER.name in surface.subagents:
        sections["vision_delegation"] = VISION_DELEGATION_GUIDANCE
        if "extract_paper_table_evidence" in surface.subagents[VISION_REASONER.name]:
            sections["paper_table_delegation"] = PAPER_TABLE_DELEGATION_GUIDANCE
    if OCR_READER.name in surface.subagents:
        sections["ocr_delegation"] = OCR_DELEGATION_GUIDANCE
    if QWEN_CODE_RUNNER.name in surface.subagents:
        sections["qwen_code_delegation"] = QWEN_CODE_DELEGATION_GUIDANCE
    return sections


def join_sections(sections: Mapping[str, str]) -> str:
    return "\n\n".join(section.strip() for section in sections.values()) + "\n"


def notes_system_prompt_sections(surface: RunSurface) -> dict[str, str]:
    """The system prompt of a Notes run by section, in order."""
    sections = {
        "core": "You are Ultra Research Agent, a careful scientific collaborator for expert users.",
        "grounding": GROUNDING_GUIDANCE,
        "product_identity": PRODUCT_IDENTITY_GUIDANCE,
        "writing": WRITING_GUIDANCE,
        "math": MATH_FORMATTING_GUIDANCE,
        "notes_boundary": NOTES_BOUNDARY_GUIDANCE,
    }
    if "read_note" not in surface.tools:
        return sections | {"notes_unavailable": NOTES_UNAVAILABLE_GUIDANCE}
    sections["notes"] = NOTES_GUIDANCE
    if "search_notes" in surface.tools:
        sections["notes_search"] = NOTES_SEARCH_GUIDANCE
    if "propose_note_append" in surface.tools:
        sections["notes_append"] = NOTES_APPEND_GUIDANCE
    return sections
