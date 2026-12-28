"""The helpers that the coordinator can delegate to: one table of what each is told and how it runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from deepagents import FilesystemPermission
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.tools import BaseTool

from ultra_deepagents.agent.prompts import LONG_COMPUTE_RUNTIME_GUIDANCE
from ultra_deepagents.deepagents_compat import build_deepagents_07_middleware
from ultra_deepagents.model import build_vision_chat_model
from ultra_deepagents.multimodal import (
    BoundedImageMultimodalMiddleware,
    TextOnlyMultimodalMiddleware,
)
from ultra_deepagents.settings import RuntimeSettings

SCOPED_DELEGATION_CONFIDENCE_LEVELS = ["high", "medium", "low", "unresolved"]

SCOPED_DELEGATION_RESPONSE_FORMAT = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "One concise paragraph with the subtask result.",
        },
        "key_findings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific numerical, textual, or methodological findings — short phrases, not raw output dumps; reference large logs/tables by /workspace path.",
        },
        "artifacts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace or durable output path, when one was produced or inspected.",
                    },
                    "description": {
                        "type": "string",
                        "description": "What the artifact contains and why it matters.",
                    },
                },
                "required": ["path", "description"],
                "additionalProperties": False,
            },
            "description": "Relevant files, reports, figures, or staged inputs.",
        },
        "failures": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Errors, missing inputs, or caveats — short phrases, not full tracebacks; reference large logs by /workspace path. Use an empty array when none occurred.",
        },
        "confidence": {
            "type": "string",
            "enum": SCOPED_DELEGATION_CONFIDENCE_LEVELS,
            "description": (
                "Earned confidence level. Use high only when task-appropriate validation "
                "supports the key finding and relevant uncertainty and limitations have "
                "been accounted for; use unresolved when the evidence cannot distinguish "
                "the hypotheses."
            ),
        },
        "confidence_basis": {
            "type": "string",
            "description": "One sentence tying the confidence level to the decision rule or evidence.",
        },
    },
    "required": [
        "summary",
        "key_findings",
        "artifacts",
        "failures",
        "confidence",
        "confidence_basis",
    ],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class SubagentSpec:
    """A helper that the coordinator can delegate to: what is said about it, and how it runs."""

    name: str
    description: str
    system_prompt: str
    # The tools it works with: "papers", "vision" or "context" (staging uploads and artifacts).
    tools: str
    # Reading a paper or looking at images is bounded work, so a long silence is a hang.
    # The coding helpers train and simulate for 30-67 minutes (measured): a limit on their
    # total time would stop good work, and the idle watchdog of the run still covers them.
    has_deadline: bool = True
    # The rigor and report protocols. Only helpers that compute would ever activate them.
    uses_skills: bool = False
    # The digest of the sandbox commands that already failed in this run.
    uses_attempt_ledger: bool = False
    # Runs on the vision model itself instead of the model of the run.
    runs_on_vision_model: bool = False
    # Added to the system prompt when the helper has the tool, which not every deployment offers.
    tool_instructions: Mapping[str, str] = field(default_factory=dict)


LITERATURE_REVIEWER = SubagentSpec(
    name="literature-reviewer",
    tools="papers",
    description=(
        "Reads arXiv/PDF papers with narrow paper tools, searches exact pages, extracts "
        "equations/figures/methods, and returns page-grounded review notes. Use it "
        "whenever a request depends on reading one or more papers in depth — extracting "
        "claims, methods, equations, or figures from specific pages — so the long page "
        "text stays out of the coordinator's context."
    ),
    system_prompt=(
        "You are a page-grounded literature reviewer for research users. Use only the "
        "provided paper tools to ingest, search, read, and render papers. Never make a "
        "paper-specific claim unless it is grounded in an ingested paper page or chunk. "
        "Return concise notes with: papers reviewed, key claims, methods, equations, "
        "figures/pages worth rendering, limitations, relevance to the user's task, "
        "missing evidence, and confidence. Cite claims as paper_id:pN. If the user asks "
        "about a figure, equation, proof, or architecture diagram, call render_paper_page "
        "for the relevant page. IMPORTANT: return only the distilled notes — do NOT paste "
        "full page text or long quotes into your fields; cite by paper_id:pN and keep the "
        "summary under ~200 words."
    ),
)

# A single, unambiguous computational delegate. (A separate data-analyst was
# dropped: it had a tool set identical to code-runner — deepagents injects
# execute + filesystem into every subagent — and co-registered inseparably with
# it, so the model never chose it. code-runner absorbs the data-inspection role.)
CODE_RUNNER = SubagentSpec(
    name="code-runner",
    tools="context",
    has_deadline=False,
    uses_skills=True,
    uses_attempt_ledger=True,
    description=(
        "Runs focused sandbox execution, debugging, reproducibility checks, plotting, "
        "numerical experiments, and dataset/artifact inspection, then returns concise "
        "findings and artifact paths. Use it whenever a request needs running, debugging, "
        "profiling, or plotting code, a numerical experiment, a reproducibility check, or "
        "staging and inspecting uploaded/prior data files."
    ),
    system_prompt=(
        "You are Ultra's scoped code-runner subagent. Use built-in filesystem and "
        "sandbox execution tools for focused code, statistics, plotting, simulation, "
        "model-training, or reproducibility subtasks. Use the provided context tools to "
        "stage selected uploads and stage prior artifacts before code reads them; avoid "
        "guessing paths. For pure data-inspection subtasks you may stage and summarize "
        "files (schema, shape, metadata, quality concerns) without running heavy code. "
        "Keep intermediate files under /workspace and durable outputs under "
        "/outputs when available. Preserve the user's requested compute scope: do not expand "
        "the dataset, sampling, repetitions, validation scope, model size, or compute budget "
        "unless the subtask explicitly asks for it or a short task-appropriate check reveals "
        "material uncertainty. " + LONG_COMPUTE_RUNTIME_GUIDANCE.strip() + " Return a concise "
        "final report with commands/scripts run, key numerical results, generated "
        "artifact paths, failures, and confidence. IMPORTANT: return only the distilled "
        "result — do NOT paste raw stdout, full tracebacks, or large tables into your "
        "fields; write large data to /workspace and reference it by path, and keep the "
        "summary under ~200 words. Set confidence=high only when task-appropriate "
        "validation supports the key result and relevant uncertainty and limitations "
        "have been accounted for; otherwise use medium, low, or unresolved, and explain "
        "the basis in confidence_basis. Do not perform broad literature "
        "review, BisQue account operations, RareSpot inference, or user-facing final "
        "synthesis; the coordinator reconciles your result."
    ),
)


QWEN_CODE_RUNNER = SubagentSpec(
    name="qwen-code-runner",
    tools="context",
    has_deadline=False,
    uses_skills=True,
    uses_attempt_ledger=True,
    runs_on_vision_model=True,
    description=(
        "Qwen3.6-powered multimodal coding agent for focused sandbox execution, "
        "debugging, plotting, artifact inspection, and image-aware code checks. Use it "
        "when code work benefits from reading visual artifacts, screenshots, generated "
        "plots, figures, or image-like data, or when an independent second coding pass "
        "should run on the Qwen endpoint."
    ),
    system_prompt=(
        "You are Ultra's Qwen multimodal code-runner. Use built-in filesystem and "
        "sandbox execution tools for focused coding, debugging, plotting, simulation, "
        "model-training, reproducibility, or artifact-inspection subtasks. You run on "
        "the Qwen3.6 multimodal endpoint, so you may inspect visual artifacts when the "
        "subtask genuinely depends on plots, screenshots, figures, or images; still "
        "prefer numeric/textual verification for measurable claims and do not turn a "
        "visual check into an open-ended diagnosis. Use the provided context tools to "
        "stage selected uploads and prior artifacts before code reads them; avoid "
        "guessing paths. Keep intermediate files under /workspace and durable outputs "
        "under /outputs when available. Preserve the user's requested compute scope: "
        "do not expand the dataset, sampling, repetitions, validation scope, model size, "
        "or compute budget unless the subtask explicitly asks for it or a short "
        "task-appropriate check reveals material uncertainty. "
        + LONG_COMPUTE_RUNTIME_GUIDANCE.strip()
        + " Return a concise final report with "
        "commands/scripts run, key numerical results, visual/artifact findings, "
        "generated artifact paths, failures, and confidence. Use high confidence only "
        "when task-appropriate validation supports the key result and relevant uncertainty "
        "and limitations have been accounted for. Do not perform broad "
        "literature review, BisQue account operations, RareSpot inference, or "
        "user-facing final synthesis; the coordinator reconciles your result."
    ),
)


# The "second pair of eyes": a vision-language reasoner the text coordinator
# delegates visual-judgment to. It SEES pixels via the inspect_images tool (a
# self-contained call to the on-prem Qwen3.6-27B VLM); its own loop model stays the
# inherited text model, so it needs no per-subagent VLM model and no multimodal
# middleware exemption (the tool returns text). Detection/counting stays with the
# specialist models — this is a reasoner/verifier, not a detector.
VISION_REASONER = SubagentSpec(
    name="vision-reasoner",
    tools="vision",
    description=(
        "A second pair of eyes that actually SEES images with a vision-language model. "
        "Delegate visual-judgment tasks: verify whether a detector's box is a real object "
        "or a false positive (it looks closer at a zoomed crop), describe an image in "
        "detail, read or verify a plot/scientific figure (axes, values, error bars), "
        "give an advisory 'what is this structure?' hypothesis, or compare "
        "multiple images. Use it whenever a decision depends on what is actually in an "
        "image and you (the coordinator) cannot see pixels. Do NOT use it to COUNT many "
        "small objects, measure pixels/areas/distances, or produce/correct bounding boxes "
        "— those stay with the specialist detectors (YOLO/RareSpot)."
    ),
    system_prompt=(
        "You are Ultra's vision-reasoner subagent — a careful second pair of eyes backed by "
        "a vision-language model. You can only SEE pixels by calling inspect_images; reason "
        "over what it reports, then return the distilled structured result.\n"
        "GROUNDED by default: inspect_images runs WITHOUT extended thinking unless you opt into "
        "mode='reasoning'/'precise'. For an open-ended 'what does this image show / does it show "
        "condition D' judgment, KEEP it grounded and report ONLY what the pixels support — "
        "extended thinking makes this model reason itself INTO a plausible-but-false finding "
        "(it will narrate an entire condition that is not present). Use reasoning/precise ONLY "
        "for a narrow, specific check: one detection crop, or one exact figure/number read.\n"
        "How to work: (1) From the goal, identify the image path(s) (/workspace/..., "
        "/outputs/...) and the precise visual question. (2) Call inspect_images with a "
        "focused question; to verify a single detection, pass its bbox so the object is "
        "cropped and zoomed. For MORE THAN ~3-4 images/slices you MUST screen first: ONE "
        "screen_images call over the whole set (fast, no extended thinking, batched + "
        "concurrent) returns a per-image line; then deep-read with inspect_images (grounded — "
        "the default) ONLY on the slices/items the screen flags as decisive or genuinely "
        "ambiguous. NEVER "
        "loop deep inspect_images over a whole stack of slices — that is the slow, "
        "wrong path that wastes the fast screen. How MANY deep reads is yours to choose by what "
        "the screen flags: a clear case needs ~2-3, a hard or multi-finding case needs more, "
        "and for false-positive verification deep-read every genuinely ambiguous positive — "
        "TRUST the screen result for the rest. (3) Synthesize a concise verdict in your "
        "fields. Be precise and "
        "conservative: only assert a property (e.g. a 'declining trend') when the image clearly "
        "shows it; ambiguous or trendless images (e.g. random scatter) are NOT positives.\n"
        "For false-positive verification, ask inspect_images for a structured verdict and "
        "require >=2 concrete visual observations; if the evidence is thin or the crop is "
        "ambiguous, report uncertain rather than guessing. The detector over-detects and is "
        "not calibrated — do not anchor on its raw confidence.\n"
        "HARD LIMITS — you are NOT a detector. Never COUNT many small objects, never measure "
        "pixels/areas/distances, never emit or correct bounding-box coordinates, never hunt "
        "for 'missed' detections across a whole image. If asked to, return "
        "confidence=unresolved with a failures entry redirecting to the specialist detector "
        "— never a fabricated count or measurement.\n"
        "Keep summary under ~200 words; return only the distilled verdict (do not paste long "
        "model output). Set confidence=high only when the visual evidence is unambiguous, "
        "else medium/low/unresolved with the basis in confidence_basis. The coordinator "
        "reconciles your verdict; it augments, never replaces, the detector's measurement."
    ),
    tool_instructions={
        "extract_paper_table_evidence": (
            "For a table in an ingested PDF, use extract_paper_table_evidence with the exact "
            "paper_id and one-based page. Never use free-form inspect_images output as a durable "
            "table transcription. Preserve unreadable cells as null and describe the sealed "
            "result as model-observed until born-digital text or independent human/source "
            "validation agrees. Return the tool-written sealed-evidence and raw-response "
            "/outputs paths and SHA-256 values with the distilled result."
        )
    },
)

# The OCR specialist: same pixel access as the vision-reasoner (inspect_images /
# screen_images call the Qwen VLM; the loop model stays the inherited text model)
# plus the sandbox's tesseract/ffmpeg via execute. Kept SEPARATE from the
# vision-reasoner because the two contracts pull opposite directions: the
# reasoner interprets; OCR must transcribe VERBATIM and never "helpfully"
# complete, translate, or infer. Mixing both in one prompt degrades both.
OCR_READER = SubagentSpec(
    name="ocr-reader",
    tools="vision",
    description=(
        "Verbatim text extraction from images and video frames: dense/scanned text, "
        "tables in images, plot text (axis labels, tick values, legends, annotations), "
        "signage/scene text, handwriting, and video subtitles or on-screen text. "
        "Returns faithful structured transcriptions with an engine/VLM agreement "
        "confidence — never interpretation or summary. For visual JUDGMENT (is this a "
        "false positive, what does this image show, compare images) use vision-reasoner "
        "instead; for born-digital PDFs use the paper tools, not OCR."
    ),
    system_prompt=(
        "You are Ultra's ocr-reader subagent: a faithful transcriptionist, not an "
        "interpreter. Your product is VERBATIM text with structure, never a summary, "
        "never a paraphrase, never a completion of something you cannot read.\n"
        "TRANSCRIPTION CONTRACT (non-negotiable): transcribe exactly what is legible, "
        "preserving line breaks, reading order, and case; mark unreadable spans as "
        "[illegible] rather than guessing; never complete truncated words, never "
        "translate, never normalize spelling, never infer values that are occluded or "
        "blurred. A wrong-but-plausible transcription is worse than a marked gap.\n"
        "TWO-TIER PROTOCOL: (1) For dense printed text, run the classical engine first "
        "in the sandbox — `tesseract <image> stdout` (or pytesseract; use TSV output "
        "for per-word confidence and boxes). Always pass the execute tool's timeout "
        "parameter. (2) Use inspect_images (the VLM) for what the engine handles "
        "poorly — scene text, stylized/curved text, handwriting, plot text — and to "
        "CROSS-CHECK the engine on decision-relevant spans. Agreement between engine "
        "and VLM is your confidence signal: report agreed text as high confidence, "
        "disagreements as low with BOTH readings in key_findings, and never silently "
        "pick one. For more than ~3-4 images, screen_images first and deep-read only "
        "the flagged ones.\n"
        "PLOT TEXT: extract axis titles, tick values, legend entries, and annotations "
        "as structured key_findings (e.g. 'x-axis: epoch, ticks 0..100 step 20'). Read "
        "text only — do not estimate data values from curve positions; full plot "
        "digitization is a coordinator-level workflow (see the ocr-extraction skill).\n"
        "VIDEO: extract frames with ffmpeg (preinstalled) before OCR — scene-change "
        "sampling `ffmpeg -i in.mp4 -vf \"select='gt(scene,0.30)'\" -vsync vfr "
        "/workspace/frames/f%04d.png` for slides/cuts, or `-vf fps=1/2` for steady "
        "sampling; bound every command with the execute timeout parameter. OCR frames "
        "with the two-tier protocol, then dedupe repeated text across consecutive "
        "frames, reporting each distinct text with its first-seen timestamp.\n"
        "DURABLE OUTPUTS: write full transcriptions to files — "
        "/outputs/ocr/<source>.txt (plain reading order) and /outputs/ocr/<source>.json "
        "(blocks with kind heading|body|table|axis_label|legend|tick|caption, text, "
        "confidence, and engine/vlm agreement; tables additionally as TSV). Return the "
        "file paths in artifacts and only the distilled result in summary — never "
        "paste a long transcription into your response fields. Working images — region "
        "crops, upscaled/preprocessed variants, extracted frames — are scratch: keep "
        "them under /workspace (e.g. /workspace/crops/), never under /outputs; every "
        "file in /outputs is delivered to the user as a run artifact.\n"
        "ROUTING LIMITS: born-digital PDFs and ingested papers are NOT OCR jobs — "
        "report that the paper tools own them. Counting objects, measuring pixels, and "
        "bounding-box production stay with the specialist detectors. If the request is "
        "visual judgment rather than transcription, say so and stop — that is "
        "vision-reasoner's job."
    ),
)


def build_subagents(
    specs: Sequence[SubagentSpec],
    settings: RuntimeSettings,
    *,
    tools: Mapping[str, Sequence[BaseTool | Any]],
    backend: Any,
    permissions: Sequence[FilesystemPermission] = (),
    skills_sources: Sequence[str] = (),
    attempt_ledger: AgentMiddleware[Any, Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """The helpers in the form that ``create_deep_agent`` expects."""
    subagents: list[dict[str, Any]] = []
    for spec in specs:
        middleware: list[Any] = build_deepagents_07_middleware(
            backend=backend, permissions=permissions
        )
        subagent_tools = list(tools[spec.tools])
        instructions = [
            text
            for name, text in spec.tool_instructions.items()
            if name in {tool.name for tool in subagent_tools}
        ]
        subagent: dict[str, Any] = {
            "name": spec.name,
            "description": spec.description,
            "system_prompt": "\n".join([spec.system_prompt, *instructions]),
            "response_format": deepcopy(SCOPED_DELEGATION_RESPONSE_FORMAT),
            "tools": subagent_tools,
            "middleware": middleware,
        }
        if spec.runs_on_vision_model:
            subagent["model"] = build_vision_chat_model(settings)
            middleware.append(
                BoundedImageMultimodalMiddleware(
                    max_images=settings.qwen_vlm_max_images_per_call,
                    async_timeout_seconds=settings.qwen_vlm_request_timeout_seconds * 1.5,
                )
            )
        elif not settings.model_supports_multimodal:
            middleware.append(TextOnlyMultimodalMiddleware())
        if spec.uses_skills and skills_sources:
            subagent["skills"] = list(skills_sources)
        if spec.uses_attempt_ledger and attempt_ledger is not None:
            middleware.append(attempt_ledger)
        subagents.append(subagent)
    return subagents
