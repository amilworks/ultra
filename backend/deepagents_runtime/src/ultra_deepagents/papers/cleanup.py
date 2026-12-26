"""A paper leaves the library with the upload that it was read from."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path

from ultra_deepagents.context_tools import resolved_upload_roots
from ultra_deepagents.derivatives.locks import has_tombstone
from ultra_deepagents.run_folders import RunFolder

logger = logging.getLogger(__name__)


def remove_papers_of_deleted_uploads(library: Path, upload_roots: Iterable[str | Path]) -> int:
    """Remove the papers whose upload is deleted for good. Returns how many they were.

    The control plane leaves a tombstone for such an upload. Only that counts, and not that the file
    is missing: every file is, while its folder is not mounted, or if this worker does not know it.

    Uploads with the same name and content are one paper, which names the one that was attached last.
    It goes with that one, and is indexed again when another of them is attached.

    Several workers do this at the same time, while runs add papers. A paper that cannot be checked
    stays, and is logged, once for all of them.
    """
    roots = resolved_upload_roots(upload_roots)
    removed = 0
    failed: list[str] = []
    # Papers that are not finished yet are in a folder whose name begins with a dot.
    for manifest in library.glob("[!.]*/*/*/manifest.json"):
        paper = manifest.parent
        try:
            kind, _, upload_id = json.loads(manifest.read_text())["source_url"].partition(":")
            if kind == "upload" and any(
                has_tombstone(root, upload_id, "permanent") for root in roots
            ):
                with RunFolder(paper.parents[1]).private() as private:
                    os.rename(paper, private / "paper")
                removed += 1
        except FileNotFoundError:  # Another worker was faster.
            continue
        except Exception as error:
            failed.append(f"{paper}: {error!r}")
    if failed:
        logger.warning(
            "Papers could not be checked for their upload.",
            extra={"count": len(failed), "example": failed[0]},
        )
    return removed
