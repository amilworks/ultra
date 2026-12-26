"""What a run's code leaves behind: the files that become artifacts, and proofs about pages."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import logging
import mimetypes
import os
import re
from io import BufferedReader
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from PIL import Image

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run.events import normalize_artifact_created
from ultra_deepagents.run_folders import RunFolder, copy_open_file, errors_about

logger = logging.getLogger(__name__)

_ANIMATION_FRAME_RE = re.compile(
    r"(^|[_-])frames?[_-]?\d+\.(?:png|jpe?g|webp)$|^frame[_-]?\d+\.(?:png|jpe?g|webp)$",
    re.IGNORECASE,
)
# OCR/vision runs write working region crops (crop_350_450.png, crop_x5.png,
# crops/quote.png) while deciphering fine print — sandbox scratch, not
# deliverables. Promoting them buries the real figures under card noise in chat
# (same failure class as the RareSpot tiles below). "crop" must sit at a word
# boundary followed by a separator/digit/end so agriculture names (cropland_yield)
# stay collectable; a matched image is still collected when the answer or a
# report references it by name — a referenced crop is a deliberate figure.
_SCRATCH_CROP_RE = re.compile(r"(^|[_-])crop(?:s|ped)?(?=$|[_.\-\d])", re.IGNORECASE)
_SKIP_OUTPUT_DIRS = {
    ".cache",
    ".deepagents",
    "__pycache__",
    "diagnostics",
    "frames",
    "animation_frames",
    "tmp_frames",
    # RareSpot detector scratch — the CLI writes hundreds of intermediate crops/tiles under
    # the run dir (e.g. 704 stability_tiles + 176 tiles); these must NOT be registered as
    # durable Resources (they polluted the user's catalog). The deliverables — detections.csv,
    # predictions.json, report.md, the survey map, and overlays/ — live at the run root.
    "tiles",
    "stability_tiles",
    "stability_yolov5",
    "prediction_xml",
    "yolov5",
}
# Earlier workers left "lease.json" and "run.lock" in workspaces that a resumed run can still have.
_SKIP_OUTPUT_FILES = {"lease.json", "run.lock", "matplotlibrc"}
_CODE_SUFFIXES = {".py", ".ipynb", ".r", ".R", ".js", ".ts", ".tsx", ".jsx", ".jl", ".m", ".sh"}
_TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".jsonl"}
_REPORT_SUFFIXES = {".md", ".txt", ".pdf", ".html"}
_MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
_MINIMUM_FIGURE_PPI = 300
_DPI_CAPABLE_FIGURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# Vector graphics are figures too. .svg/.eps are unambiguous plots; a .pdf is
# ambiguous (a matplotlib savefig OR a written report/memo), so it only counts as
# a figure when the path itself looks plot-like — otherwise it stays a "report".
# Without this, a run that saves its plots as PDF (common for publication-quality
# vector output) has zero "figure" artifacts, so a requested "figure" is deemed
# perpetually missing and the completion guard re-prompts until it hits the cap.
_VECTOR_FIGURE_SUFFIXES = {".svg", ".eps"}
_FIGURE_PATH_HINTS = ("fig", "plot", "chart", "diagram", "panel")
_MIME_TYPES_BY_SUFFIX = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".py": "text/x-python",
    ".r": "text/x-r",
    ".sh": "text/x-shellscript",
}
# Bounded scan: render proofs live in known spots, never a full workspace walk.
_RENDER_PROOF_GLOBS = (
    "diagnostics/report_preview/*.console.json",
    "diagnostics/*browser_verify*.json",
    "*browser_verify*.json",
    "*render_verify*.json",
)
_RENDER_PROOF_MTIME_SLACK_SECONDS = 2.0
_MAX_TEXT_BYTES = 16 * 1024 * 1024


class _Contents(NamedTuple):
    """What an artifact's event says about its bytes."""

    size: int
    sha256: str
    figure_quality: dict[str, Any] | None


def collect_output_artifacts(
    context: AgentRunContext,
    workspace_dir: Path,
    artifact_dir: Path,
    *,
    answer_text: str = "",
) -> list[dict[str, Any]]:
    """Copy the results in the workspace to the run's outputs, and announce every output once.

    ``answer_text`` is what the model wrote. A file that looks like scratch is collected only when
    the answer or a written report names it.
    """
    workspace, outputs = RunFolder(workspace_dir), RunFolder(artifact_dir)
    reference_text = answer_text + "\n" + _text_of_reports(workspace)
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_hashes: set[str] = set()
    skipped: list[str] = []
    with errors_about("outputs"), outputs.private() as private:
        copy = private / "copy"
        for folder, start in ((workspace, "outputs"), (workspace, ""), (outputs, "")):
            # The top-level workspace sweep exists to rescue final files the model
            # left outside /outputs; unreferenced scripts there are debugging
            # scratch, and promoting them buries the real deliverables. Scripts
            # under /outputs (model-curated) and non-script files are unaffected.
            top_level = folder is workspace and not start
            found = folder.scan(start, recursive=not top_level, enter=_is_output_folder)
            skipped += [
                name for name in found.others if _is_output(name, top_level, reference_text)
            ]
            for name in found.files:
                if name in seen or not _is_output(name, top_level, reference_text):
                    continue
                try:
                    source = folder.open(name)
                except OSError:
                    skipped.append(name)
                    continue
                copied = folder is workspace
                with source:
                    if copied:
                        copy_open_file(source, copy)
                    with copy.open("rb") if copied else source as kept:
                        contents = _read_contents(kept, name)
                seen.add(name)
                if contents.sha256 in seen_hashes:
                    continue
                if copied:
                    try:
                        outputs.put(copy, name)
                    except OSError:
                        skipped.append(name)
                        continue
                seen_hashes.add(contents.sha256)
                events.append(_artifact_event(context, outputs.path / name, name, contents))
    if skipped:
        logger.warning(
            "Some of a run's files were not collected: they are links, are no regular files, or "
            "are closed to the worker.",
            extra={"run_id": context.run_id, "count": len(skipped), "example": skipped[0]},
        )
    return events


def has_render_proof(workspace_dir: Path, artifact_dir: Path, html_paths: list[str]) -> bool:
    """Whether a browser has shown the pages without an error since they were last changed."""
    folders = (RunFolder(workspace_dir), RunFolder(artifact_dir))
    pages = {PurePosixPath(path).name for path in html_paths}
    newest_page = 0.0
    for folder in folders:
        for name in folder.scan(recursive=True).files:
            if PurePosixPath(name).name in pages:
                with contextlib.suppress(OSError), folder.open(name) as page:
                    newest_page = max(newest_page, os.fstat(page.fileno()).st_mtime)
    return any(
        fnmatch.fnmatchcase(name, pattern) and _is_render_proof(folder, name, newest_page)
        for folder in folders
        for pattern in _RENDER_PROOF_GLOBS
        for name in folder.scan(os.path.dirname(pattern)).files
    )


def _is_render_proof(folder: RunFolder, name: str, newest_page: float) -> bool:
    try:
        with folder.open(name) as proof:
            if os.fstat(proof.fileno()).st_mtime + _RENDER_PROOF_MTIME_SLACK_SECONDS < newest_page:
                return False  # proof predates the page's current build
            payload = json.loads(proof.read(_MAX_TEXT_BYTES))
    except (OSError, ValueError, RecursionError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("console_errors") == []
        and payload.get("page_errors") == []
    )


def _text_of_reports(workspace: RunFolder) -> str:
    texts: list[str] = []
    bytes_left = _MAX_TEXT_BYTES
    for start in ("outputs", ""):
        for name in workspace.scan(start).files:
            if name.endswith(".md"):
                with contextlib.suppress(OSError), workspace.open(name) as report:
                    text = report.read(bytes_left)
                    bytes_left -= len(text)
                    texts.append(text.decode(errors="replace"))
    return "\n".join(texts)


def _is_output_folder(name: str) -> bool:
    return not name.startswith(".") and name.lower() not in _SKIP_OUTPUT_DIRS


def _is_output(name: str, top_level: bool, reference_text: str) -> bool:
    path = PurePosixPath(name)
    if (
        path.name.startswith(".")
        or path.name in _SKIP_OUTPUT_DIRS
        or path.name in _SKIP_OUTPUT_FILES
        or _ANIMATION_FRAME_RE.search(path.name)
    ):
        return False
    scratch = (top_level and path.suffix.lower() in _CODE_SUFFIXES) or _looks_like_scratch_crop(
        path
    )
    return not scratch or path.name in reference_text


def _looks_like_scratch_crop(path: PurePosixPath) -> bool:
    if not _artifact_mime_type(path).startswith("image/"):
        return False
    return any(_SCRATCH_CROP_RE.search(part) for part in (path.stem, *path.parts[:-1]))


def _read_contents(stream: BufferedReader, name: str) -> _Contents:
    sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    size = stream.tell()
    stream.seek(0)
    return _Contents(size, sha256, _publication_figure_quality(stream, PurePosixPath(name)))


def _artifact_event(
    context: AgentRunContext, path: Path, name: str, contents: _Contents
) -> dict[str, Any]:
    relative_path = PurePosixPath(name)
    mime_type = _artifact_mime_type(relative_path)
    kind = _artifact_kind(relative_path, mime_type)
    path_digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    safe_run_id = re.sub(r"[^A-Za-z0-9_]+", "_", context.run_id).strip("_") or "run"
    payload: dict[str, Any] = {
        "output_id": f"output_{safe_run_id}_{path_digest}",
        "kind": kind,
        "relative_path": name,
        "source_path": str(path),
        "storage_uri": path.as_uri(),
        "mime_type": mime_type,
        "size_bytes": contents.size,
        "sha256": contents.sha256,
        "tool_name": "outputs_collector",
    }
    if kind == "figure" and contents.figure_quality is not None:
        payload["metadata"] = {"figure_quality": contents.figure_quality}
    return normalize_artifact_created(
        context,
        artifact_id=f"artifact_{safe_run_id}_{path_digest}",
        path=name,
        title=_title_from_path(relative_path),
        payload=payload,
    )


def _publication_figure_quality(
    stream: BufferedReader, path: PurePosixPath
) -> dict[str, Any] | None:
    """Inspect publication metadata without changing authored artifact bytes.

    Artifacts are durable, hash-addressed outputs. Re-encoding an image here to
    add DPI metadata invalidates manifests and makes an annotated-image archive
    disagree with the separately downloadable files. Figure-generation prompts
    and the sandbox matplotlib configuration request publication DPI upstream;
    collection only reports whether the authored file met that requirement.
    """

    if path.suffix.lower() not in _DPI_CAPABLE_FIGURE_SUFFIXES:
        return None
    if not _artifact_mime_type(path).startswith("image/"):
        return None
    try:
        with Image.open(stream) as image:
            original_ppi = _image_ppi(image)
    except Exception:  # what Pillow raises for a damaged or a huge picture differs by format
        return None
    return _figure_quality_metadata(
        original_ppi=original_ppi,
        final_ppi=original_ppi,
        normalized=False,
    )


def _image_ppi(image: Image.Image) -> tuple[float, float] | None:
    value = image.info.get("dpi")
    if isinstance(value, int | float):
        ppi = float(value)
        return (ppi, ppi)
    if isinstance(value, tuple | list) and len(value) >= 2:
        try:
            return (float(value[0]), float(value[1]))
        except (TypeError, ValueError):
            return None
    return None


def _ppi_meets_minimum(ppi: tuple[float, float] | None) -> bool:
    if ppi is None:
        return False
    return min(ppi) >= _MINIMUM_FIGURE_PPI - 0.5


def _figure_quality_metadata(
    *,
    original_ppi: tuple[float, float] | None,
    final_ppi: tuple[float, float] | None,
    normalized: bool,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "minimum_ppi": _MINIMUM_FIGURE_PPI,
        "dpi_metadata_normalized": normalized,
        "meets_minimum_ppi": _ppi_meets_minimum(final_ppi),
    }
    if original_ppi is not None:
        metadata["original_ppi"] = [round(original_ppi[0], 3), round(original_ppi[1], 3)]
    if final_ppi is not None:
        metadata["final_ppi"] = [round(final_ppi[0], 3), round(final_ppi[1], 3)]
    return metadata


def _artifact_mime_type(path: PurePosixPath) -> str:
    return (
        _MIME_TYPES_BY_SUFFIX.get(path.suffix.lower())
        or mimetypes.guess_type(path.name)[0]
        or "application/octet-stream"
    )


def _looks_like_figure_path(path: PurePosixPath) -> bool:
    """A .pdf/.svg saved plot vs a written report — decide by the path.

    A matplotlib ``savefig("figures/fig3.pdf")`` is a figure; ``report.pdf`` or
    ``research_memo.pdf`` is not. Match a figure-ish filename hint or a plot
    directory so the disambiguation does not depend on MIME type alone.
    """
    name = path.name.lower()
    if any(hint in name for hint in _FIGURE_PATH_HINTS):
        return True
    return any(part.lower() in ("figure", "figures", "figs", "plots") for part in path.parts)


def _artifact_kind(path: PurePosixPath, mime_type: str) -> str:
    suffix = path.suffix
    suffix_lower = suffix.lower()
    if mime_type.startswith("image/"):
        return "figure"
    if suffix in _CODE_SUFFIXES:
        return "code"
    if suffix_lower in _MODEL_SUFFIXES:
        return "model"
    if suffix_lower in _TABLE_SUFFIXES:
        return "table"
    # Vector graphics count as figures. .svg/.eps are unambiguous; a .pdf is a
    # figure only when the path looks plot-like, so a report/memo PDF stays a report.
    if suffix_lower in _VECTOR_FIGURE_SUFFIXES:
        return "figure"
    if suffix_lower == ".pdf" and _looks_like_figure_path(path):
        return "figure"
    if suffix_lower in _REPORT_SUFFIXES:
        return "report"
    return "artifact"


def _title_from_path(path: PurePosixPath) -> str:
    title = re.sub(r"[_-]+", " ", path.stem).strip()
    return title.title() if title else path.name
