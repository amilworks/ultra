"""``inspect_images`` — the vision-reasoner's host-side bridge to the Qwen VLM.

Self-contained: it resolves a sandbox/host image path (guarded to known roots — no
SSRF, no traversal), crops to an optional bbox (zoomed so small objects are legible),
resizes the longest edge below the V100-safe cap, base64-encodes, and calls the
on-prem Qwen3.6-27B VLM with thinking on, returning the analysis + a reasoning excerpt.

Design: the api key + endpoint live only here (host side); the network-none code
sandbox never sees them. The vision-reasoner subagent uses the INHERITED text model
to orchestrate (decide which images/crops to look at, loop, synthesize) and calls
this tool for the actual seeing — so no per-subagent VLM model or multimodal
middleware exemption is needed (the subagent's model only ever receives text).
"""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from langchain.tools import tool

from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.papers.table_extraction import PaperTableExtractionSpec, extract_table
from ultra_deepagents.vision.client import VisionClient
from ultra_deepagents.vision.images import IMAGE_SUFFIXES, MAX_IMAGE_BYTES, prepare_image


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return path == root


def build_vision_tools(
    settings: RuntimeSettings,
    *,
    workspace_dir: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    upload_roots: tuple[str, ...] = (),
    paper_context: Any | None = None,
) -> list[Any]:
    """Build the vision-reasoner's tool surface, closing over the VLM + the host
    roots the subagent's sandbox paths (``/workspace``, ``/outputs``) map to."""
    client = VisionClient(settings)
    max_edge = int(settings.qwen_vlm_client_max_edge)
    max_images = max(
        1, int(settings.qwen_vlm_max_images_per_call)
    )  # the server's hard per-prompt cap
    # Soft cap on per-run deep reads: looping inspect_images over a whole slice stack bloats
    # the (vision) subagent's own context and stalled its final synthesis on a live run (a
    # 28-deep-read NPH workup hung). screen_images is the right tool for bulk; past this count
    # we append a nudge to steer back to screen-then-conclude. It NUDGES, never blocks, so a
    # legitimate many-crop verification still completes. next() on itertools.count is atomic.
    inspect_call_counter = itertools.count(1)
    inspect_soft_cap = 12

    ws = Path(workspace_dir).resolve() if workspace_dir else None
    art = Path(artifact_dir).resolve() if artifact_dir else None
    allowed_roots = [p for p in (ws, art, *[Path(r).resolve() for r in upload_roots if r]) if p]

    def _resolve(raw: str) -> Path:
        p = str(raw or "").strip()
        if not p:
            raise ValueError("empty image path")
        if p.startswith("/workspace/") and ws is not None:
            cand = ws / p[len("/workspace/") :]
        elif p == "/workspace" and ws is not None:
            cand = ws
        elif p.startswith("/outputs/") and art is not None:
            cand = art / p[len("/outputs/") :]
        elif p == "/outputs" and art is not None:
            cand = art
        else:
            cand = Path(p).expanduser()
        cand = cand.resolve(strict=False)  # resolves symlinks too, so the guard can't be escaped
        # SECURITY: never skip the containment check. With no roots configured the only
        # safe action is to refuse (an empty allowed_roots must NOT mean "allow anything").
        if not allowed_roots:
            raise ValueError(
                f"vision tool has no allowed image roots configured; cannot safely read: {raw}"
            )
        if not any(_is_under(cand, r) for r in allowed_roots):
            raise ValueError(
                f"image path is outside the allowed roots (/workspace, /outputs, uploads): {raw}"
            )
        if cand.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"not a recognized image file: {raw}")
        if not cand.is_file():
            raise FileNotFoundError(f"image not found: {raw} -> {cand}")
        if cand.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"image file too large ({cand.stat().st_size} bytes): {raw}")
        return cand

    @tool
    def inspect_images(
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
            return "ERROR: no image_paths provided."
        if len(image_paths) > max_images:
            # never silently drop images — the agent must batch correctly (the server
            # hard-rejects more than max_images per prompt with a 400).
            return (
                f"ERROR: too many images for one call ({len(image_paths)} > {max_images}). "
                f"Call inspect_images multiple times with at most {max_images} images each."
            )
        paths = list(image_paths)
        images: list[str] = []
        sizes: list[str] = []
        for idx, raw in enumerate(paths):
            try:
                url, size = prepare_image(
                    _resolve(raw), bbox if idx == 0 else None, max_edge=max_edge
                )
            except (ValueError, FileNotFoundError, OSError) as exc:
                return f"ERROR resolving/loading image {raw!r}: {exc}"
            images.append(url)
            sizes.append(f"{Path(raw).name}={size[0]}x{size[1]}")

        res = client.ask(images, str(question or "Describe these images."), mode)
        if res.get("error"):
            return str(res["error"])
        content = res["content"]
        if not content:
            return (
                f"ERROR: vision model returned no answer (finish_reason={res['finish'] or 'unknown'}, "
                f"tokens in={res['usage'].get('input_tokens')}/out={res['usage'].get('output_tokens')}, "
                f"budget={res['budget']}). Treat as uncertain; retry with a tighter question or fewer/smaller images."
            )
        parts = [f"[inspected {len(paths)} image(s): {', '.join(sizes)}]", content]
        if res["reasoning"]:
            parts.append(f"\n--- model reasoning (excerpt) ---\n{res['reasoning'][:1200]}")
        if res["usage"]:
            parts.append(
                f"\n(vlm tokens: prompt={res['usage'].get('input_tokens')} "
                f"completion={res['usage'].get('output_tokens')}; finish={res['finish']})"
            )
        n_deep = next(inspect_call_counter)
        if n_deep > inspect_soft_cap:
            parts.append(
                f"\n[NOTE: this is your {n_deep}th inspect_images deep-read this run. You are "
                "deep-reading many images one-by-one — that bloats your context and risks stalling "
                "your synthesis. Use screen_images ONCE for bulk triage; otherwise CONCLUDE NOW "
                "from what you have already seen. Do not keep looping inspect_images.]"
            )
        return "\n".join(parts)

    @tool
    def extract_paper_table_evidence(
        paper_id: str,
        extraction_spec: PaperTableExtractionSpec,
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

        if paper_context is None:
            return "ERROR: paper-table extraction has no run context."
        if art is None:
            return "ERROR: durable paper-table extraction requires an artifact directory."
        return extract_table(
            client, settings, paper_context, art, str(paper_id or ""), extraction_spec
        )

    @tool
    def screen_images(question: str, image_paths: list[str]) -> str:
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
            return "ERROR: no image_paths provided."
        if len(image_paths) > 500:
            return (
                f"ERROR: too many images ({len(image_paths)} > 500). Split into smaller screenings."
            )
        prepped: list[tuple[str, str]] = []
        errors: list[str] = []
        for raw in image_paths:
            try:
                url, _ = prepare_image(_resolve(raw), None, max_edge=max_edge)
                prepped.append((Path(raw).name, url))
            except (ValueError, FileNotFoundError, OSError) as exc:
                errors.append(f"{Path(raw).name}: UNREADABLE ({exc})")
        if not prepped:
            return "ERROR: no readable images.\n" + "\n".join(errors)
        chunks = [prepped[i : i + max_images] for i in range(0, len(prepped), max_images)]

        def _run_chunk(chunk: list[tuple[str, str]]) -> str:
            names = [n for n, _ in chunk]
            text = (
                f"You are given {len(chunk)} images, named (in this order): {', '.join(names)}.\n"
                f"{question}\n"
                "Answer with EXACTLY one line per image, formatted as '<filename>: <answer>'. "
                "Be concise and precise; only assert a property when the image clearly shows it."
            )
            res = client.ask([u for _, u in chunk], text, "fast")
            if res.get("error"):
                return "\n".join(f"{n}: ERROR ({res['error'][:80]})" for n in names)
            return res["content"] or "\n".join(f"{n}: (no answer)" for n in names)

        workers = max(1, int(settings.qwen_vlm_max_concurrency))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            chunk_results = list(pool.map(_run_chunk, chunks))
        report = "\n".join(chunk_results)
        if errors:
            report += "\n\n[unreadable images]\n" + "\n".join(errors)
        return (
            f"[screened {len(prepped)} image(s) in {len(chunks)} fast batch(es) of <= {max_images}]\n"
            + report
        )

    tools = [inspect_images, screen_images]
    # Only an attested deployment can seal a table. Without one the tool would refuse every call.
    if (
        settings.qwen_vlm_deployment_attestation_path
        and settings.qwen_vlm_deployment_attestation_sha256
    ):
        tools.insert(1, extract_paper_table_evidence)
    return tools
