"""The vision-reasoner's tools: look at a few pictures, screen many, read a table of a paper.

The vision-reasoner works with the run's own text model and never gets a pixel itself. It decides
what to look at, calls these tools for the seeing, and concludes from the text they give back.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import BaseTool, StructuredTool

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.papers.table_evidence import canonical_json_bytes
from ultra_deepagents.papers.table_extraction import PaperTableExtractionSpec, extract_table
from ultra_deepagents.settings import RuntimeSettings
from ultra_deepagents.tool_support import RunPaths, ToolFailure, tool_result
from ultra_deepagents.vision.client import VisionClient
from ultra_deepagents.vision.images import load_picture

_MAX_SCREENED_IMAGES = 500
# A run that looked at 28 slices one by one filled the helper's context until its conclusion hung.
# From here on each answer carries a note that steers back to screening. It never blocks, so a
# check of many crops still completes.
_DEEP_READS_WITHOUT_NOTE = 12
_MAX_REASONING_CHARS = 1200
_MAX_REASONS = 10


class VisionTools:
    def __init__(
        self, settings: RuntimeSettings, files: RunPaths, context: AgentRunContext | None
    ) -> None:
        self.context = context
        self._settings = settings
        self._files = files
        self._client = VisionClient(settings)
        self._deep_reads = itertools.count(1)

    @tool_result
    def inspect_images(
        self,
        question: str,
        image_paths: list[str],
        bbox: list[float] | None = None,
        mode: str = "grounded",
    ) -> str:
        """Carefully look at ONE image (or a few, <=4) with the vision-language model.

        Use for DEEP, careful judgment of a SINGLE thing: describe one image in detail, judge
        what a structure/region shows, verify whether a detector's box is a real object or a
        false positive (pass its bbox), read/verify one plot or scientific figure, OCR labels,
        or compare 2-4 images side by side. >>> For screening/classifying MANY images (more
        than ~4), DO NOT loop this — use screen_images instead (far faster). <<<

        DEFAULT mode is 'grounded' (thinking OFF) — for any open-ended "what does this image
        show / does it show condition D" judgment, KEEP it grounded: extended-thinking modes
        make this VLM reason itself INTO a plausible-but-false finding (it confabulated a full
        disease pattern on a normal scan; grounded read it correctly). Only pass
        mode='reasoning'/'precise' for a NARROW, specific check (one detection crop, one exact
        figure/number) where a verifiable target backstops the extra thinking.

        Args:
            question: A precise instruction or question. For verification, ask for a
                structured verdict (e.g. "Is the centered object a real <class> or a
                false positive? Cite >=2 visual observations. End with: VERDICT:
                <real|false_positive|uncertain> CONFIDENCE: <0-1>").
            image_paths: image paths (/workspace/..., /outputs/..., or an upload path).
                At most a few per call (the server caps images per prompt); for more,
                call inspect_images multiple times.
            bbox: Optional [x1,y1,x2,y2] in source-image pixels; crops a zoomed,
                context-padded region of the FIRST image (use for single-detection
                verification so the object is large and legible).
            mode: "grounded" (DEFAULT; NO extended thinking, full budget — the right mode for
                describing or judging what an image shows, including diagnostic gestalt; stays
                anchored to the pixels), "precise" (thinking on, low temp — exact figure/number/
                OCR reads), "reasoning" (thinking on — step-by-step check of ONE specific
                hypothesis on a crop; do NOT use for open-ended "what condition is this"), or
                "fast" (NO thinking, 768-token — triage of MANY images via screen_images).

        Returns the model's analysis, a reasoning excerpt, and token usage. NOTE: this
        model cannot reliably COUNT many small objects or measure pixels — never ask it
        to enumerate, measure, or produce/correct coordinates; that stays with the
        specialist detectors.
        """
        if not image_paths:
            raise _no_images()
        most = self._settings.qwen_vlm_max_images_per_call
        if len(image_paths) > most:  # leaving some of them out would be a silent wrong answer
            raise ToolFailure(
                "too_many_images",
                f"These are too many images for one call ({len(image_paths)} > {most}). "
                f"Call inspect_images multiple times with at most {most} images each.",
            )
        urls, sizes = [], []
        for index, path in enumerate(image_paths):
            url, (width, height) = self._picture(path, bbox if index == 0 else None)
            urls.append(url)
            sizes.append(f"{Path(path).name}={width}x{height}")

        reply = self._client.ask(urls, question or "Describe these images.", mode)
        parts = [f"[inspected {len(urls)} image(s): {', '.join(sizes)}]", reply.text.strip()]
        if reply.reasoning:
            excerpt = reply.reasoning[:_MAX_REASONING_CHARS]
            parts.append(f"\n--- model reasoning (excerpt) ---\n{excerpt}")
        if reply.usage:
            parts.append(
                f"\n(vlm tokens: prompt={reply.usage.get('input_tokens')} "
                f"completion={reply.usage.get('output_tokens')}; finish={reply.finish_reason})"
            )
        reads = next(self._deep_reads)
        if reads > _DEEP_READS_WITHOUT_NOTE:
            parts.append(
                f"\n[NOTE: this is your {reads}th inspect_images deep-read this run. You are "
                "deep-reading many images one-by-one — that bloats your context and risks stalling "
                "your synthesis. Use screen_images ONCE for bulk triage; otherwise CONCLUDE NOW "
                "from what you have already seen. Do not keep looping inspect_images.]"
            )
        return "\n".join(parts)

    @tool_result
    def extract_paper_table_evidence(
        self, paper_id: str, extraction_spec: PaperTableExtractionSpec
    ) -> str:
        """Extract one paper table under a closed, provenance-sealed scientific contract.

        Use only after the paper has been ingested. The tool re-renders the exact
        cached PDF page, observes either an explicit crop or a resolution-qualified
        full page, and emits ``ultra.paper-table-evidence.v2``. Production extraction
        fails closed unless a separately mounted canonical deployment attestation is
        pinned by SHA-256 and the endpoint reports the attested model identity.

        This is model-observed evidence, not ground truth. Unreadable cells remain
        null. For a born-digital table, separately compare extracted text or source
        spans before upgrading a scientific claim.

        Args:
            paper_id: Ingested paper identifier from paper_manifest.
            extraction_spec: Closed request declaring page, stable table ID/label,
                row/column bounds, expected header IDs/labels/units, optional expected
                row identities, and an optional full-render crop. Use identity_mode
                ``specified`` for scientifically identified tables. Use
                ``generic_unverified`` only when identities are unknown; resulting
                scientific identity is explicitly sealed as unverified.
        """
        assert self.context is not None  # without a run this tool is not offered
        evidence = extract_table(
            self._client, self._settings, self.context, self._files, paper_id, extraction_spec
        )
        return canonical_json_bytes(evidence).decode()

    @tool_result
    def screen_images(self, question: str, image_paths: list[str]) -> str:
        """USE THIS FIRST for ANY task over MORE THAN ~4 images — fast bulk screening, one call.

        Whenever you have many images and the same per-image question (triage, classification,
        screening, "which images show X", "classify each plot", "flag images containing Y"),
        call screen_images ONCE with the full list — never loop inspect_images over many
        images (that is slow and the wrong tool). It batches the images internally (a few per
        VLM prompt), runs the batches concurrently with NO extended thinking (fast), and
        returns one line per image. This is THE way to handle 10-500 images efficiently.
        For the careful FINAL judgment of the few flagged items, follow up with inspect_images
        (grounded default; add a bbox if verifying a single detection crop).

        Args:
            question: the SAME question to ask about every image. Ask for a short, structured
                per-image answer (e.g. "reply 'yes' or 'no': does this image contain X?").
            image_paths: the full list of image paths (/workspace/..., /outputs/..., uploads).

        Returns a per-image table ("<filename>: <answer>"). NOT for counting many small
        objects or measuring — that stays with the specialist detectors.
        """
        if not image_paths:
            raise _no_images()
        if len(image_paths) > _MAX_SCREENED_IMAGES:
            raise ToolFailure(
                "too_many_images",
                f"These are too many images ({len(image_paths)} > {_MAX_SCREENED_IMAGES}). "
                "Split into smaller screenings.",
            )
        pictures: list[tuple[str, str]] = []
        unreadable: list[str] = []
        for path in image_paths:
            name = Path(path).name
            try:
                pictures.append((name, self._picture(path)[0]))
            except ToolFailure as failure:
                unreadable.append(f"{name}: UNREADABLE ({failure})")
        if not pictures:
            raise ToolFailure(
                "no_readable_images",
                f"None of the {len(image_paths)} image(s) can be read. "
                + "; ".join(unreadable[:_MAX_REASONS]),
            )

        failures: list[ToolFailure] = []

        def screen(batch: Sequence[tuple[str, str]]) -> str:
            names = [name for name, _ in batch]
            try:
                reply = self._client.ask(
                    [url for _, url in batch], _screening_question(question, names), "fast"
                )
            except ToolFailure as failure:
                failures.append(failure)
                return "\n".join(f"{name}: ERROR ({failure.code})" for name in names)
            return reply.text.strip()

        most = self._settings.qwen_vlm_max_images_per_call
        batches = [pictures[first : first + most] for first in range(0, len(pictures), most)]
        most_at_once = self._settings.qwen_vlm_max_concurrency
        with ContextThreadPoolExecutor(max_workers=most_at_once) as pool:
            answers = list(pool.map(screen, batches))
        if len(failures) == len(batches):
            raise failures[0]
        if unreadable:
            answers.append("\n[unreadable images]\n" + "\n".join(unreadable))
        return "\n".join(
            [
                f"[screened {len(pictures)} image(s) in {len(batches)} fast batch(es) of <= {most}]",
                *answers,
            ]
        )

    def _picture(
        self, path: str, bbox: Sequence[float] | None = None
    ) -> tuple[str, tuple[int, int]]:
        max_edge = self._settings.qwen_vlm_client_max_edge
        return load_picture(self._files, path, bbox=bbox, max_edge=max_edge)


def build_vision_tools(
    settings: RuntimeSettings,
    *,
    workspace_dir: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    upload_roots: Iterable[str] = (),
    paper_context: AgentRunContext | None = None,
) -> list[BaseTool]:
    """Build the vision-reasoner's tools for the run whose folders these are."""
    tools = VisionTools(
        settings, RunPaths(workspace_dir, artifact_dir, upload_roots), paper_context
    )
    methods: list[Callable[..., str]] = [tools.inspect_images, tools.screen_images]
    # Only an attested deployment can seal a table. Without one the tool would refuse every call.
    if (
        paper_context
        and settings.qwen_vlm_deployment_attestation_path
        and settings.qwen_vlm_deployment_attestation_sha256
    ):
        methods.insert(1, tools.extract_paper_table_evidence)
    return [StructuredTool.from_function(method) for method in methods]


def _no_images() -> ToolFailure:
    return ToolFailure("no_images", "No image_paths were provided.")


def _screening_question(question: str, names: Sequence[str]) -> str:
    return (
        f"You are given {len(names)} images, named (in this order): {', '.join(names)}.\n"
        f"{question}\n"
        "Answer with EXACTLY one line per image, formatted as '<filename>: <answer>'. "
        "Be concise and precise; only assert a property when the image clearly shows it."
    )
