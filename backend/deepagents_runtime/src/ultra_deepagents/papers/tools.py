"""The paper tools of the agent: load a PDF, search and read it, quote it exactly, show a page."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.context_tools import _public_stage_result, stage_uploaded_files
from ultra_deepagents.papers.library import (
    bind_paper_text_literal_from_cache,
    ingest_arxiv_pdf,
    ingest_pdf_file,
    paper_manifest_cache,
    read_paper_pages_from_cache,
    render_paper_page_from_cache,
    search_paper_cache,
)
from ultra_deepagents.papers.text import PaperError
from ultra_deepagents.tool_support import ToolFailure, tool_result


class PaperTools:
    def __init__(self, upload_roots: Iterable[str | Path], cache_root: str | Path) -> None:
        self._upload_roots = tuple(upload_roots)
        self._cache_root = cache_root

    @tool_result
    def ingest_arxiv_paper(
        self, runtime: ToolRuntime[AgentRunContext], arxiv_id_or_url: str
    ) -> dict[str, Any]:
        """Fetch an arXiv PDF, extract page text/chunks, and cache it for page-grounded review."""
        return ingest_arxiv_pdf(runtime.context, arxiv_id_or_url, cache_root=self._cache_root)

    @tool_result
    def ingest_pdf_resource(
        self,
        runtime: ToolRuntime[AgentRunContext],
        path_or_uri: str = "",
        file_ids: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Index a selected/uploaded/local PDF for paper review. Omit path_or_uri to ingest selected PDF uploads."""
        context = runtime.context
        path = path_or_uri.strip()
        if path.startswith(("http://", "https://")):
            raise PaperError(
                "unsupported_url",
                "Only arXiv links may be fetched from the network; use ingest_arxiv_paper.",
            )
        if path and not path.startswith("file_"):
            if path.startswith("file://"):
                path = unquote(path.removeprefix("file://"))
            return ingest_pdf_file(context, path, cache_root=self._cache_root)

        staged = _public_stage_result(
            stage_uploaded_files(
                context,
                upload_roots=self._upload_roots,
                file_ids=file_ids if file_ids is not None else path or None,
            )
        )
        files = [Path(file["sandbox_path"]) for file in staged["staged_files"]]
        pdfs = [file for file in files if file.suffix.lower() == ".pdf"]
        if not pdfs:
            raise PaperError("no_selected_pdf_uploads", _why_no_pdf(staged))
        ingested: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for pdf in pdfs:
            try:
                paper = ingest_pdf_file(context, pdf, cache_root=self._cache_root)
            except ToolFailure as failure:
                failed.append({"path": str(pdf), **failure.as_dict()})
            else:
                ingested.append(paper)
        return {
            "ok": bool(ingested),
            "ingested": ingested,
            "failed": failed,
            "staged": staged,
            "error": "" if ingested else "no_pdf_ingested",
        }

    @tool_result
    def paper_manifest(self, runtime: ToolRuntime[AgentRunContext]) -> dict[str, Any]:
        """List the papers this user has ingested, in this run or an earlier one, with paper_id, title, page count, and extraction status. Different papers can have the same title."""
        return paper_manifest_cache(runtime.context, cache_root=self._cache_root)

    @tool_result
    def search_paper(
        self,
        runtime: ToolRuntime[AgentRunContext],
        paper_id: str,
        query: str,
        max_chunks: int = 8,
    ) -> dict[str, Any]:
        """Search an ingested paper by lexical query and return compact page-grounded chunks."""
        return search_paper_cache(
            runtime.context,
            paper_id=paper_id,
            query=query,
            max_chunks=max_chunks,
            cache_root=self._cache_root,
        )

    @tool_result
    def read_paper_pages(
        self, runtime: ToolRuntime[AgentRunContext], paper_id: str, pages: str
    ) -> dict[str, Any]:
        """Read exact extracted text for paper pages such as "1", "2-4", or "2,5-6"."""
        return read_paper_pages_from_cache(
            runtime.context, paper_id=paper_id, pages=pages, cache_root=self._cache_root
        )

    @tool_result
    def read_paper_section(
        self,
        runtime: ToolRuntime[AgentRunContext],
        paper_id: str,
        section_query: str,
        max_chunks: int = 6,
    ) -> dict[str, Any]:
        """Find a paper section or topic and return relevant page-grounded chunks."""
        found = search_paper_cache(
            runtime.context,
            paper_id=paper_id,
            query=section_query,
            max_chunks=max_chunks,
            cache_root=self._cache_root,
        )
        return {**found, "section_query": section_query}

    @tool_result
    def bind_paper_text_literal(
        self,
        runtime: ToolRuntime[AgentRunContext],
        paper_id: str,
        page: int,
        exact_text: str,
        numeric_binding: bool = False,
        exact_prefix: str = "",
        exact_suffix: str = "",
        row_id: str = "",
        column_id: str = "",
    ) -> dict[str, Any]:
        """Bind one exact born-digital PDF substring to its page-text hash and character span. Matching is case/whitespace-sensitive and fails if missing or ambiguous. Set numeric_binding=true only for one exact numeric literal; ranges, inequalities, uncertainty, and approximations are refused. Prefix/suffix are bounded exact disambiguation anchors. Optional row_id+column_id return a born_digital_cross_check fragment."""
        return bind_paper_text_literal_from_cache(
            runtime.context,
            paper_id=paper_id,
            page=page,
            exact_text=exact_text,
            numeric_binding=numeric_binding,
            exact_prefix=exact_prefix,
            exact_suffix=exact_suffix,
            row_id=row_id,
            column_id=column_id,
            cache_root=self._cache_root,
        )

    @tool_result
    def render_paper_page(
        self, runtime: ToolRuntime[AgentRunContext], paper_id: str, page: int
    ) -> dict[str, Any]:
        """Render one PDF page into /outputs/paper_pages so the UI can show it inline as a figure artifact."""
        return render_paper_page_from_cache(
            runtime.context, paper_id=paper_id, page=page, cache_root=self._cache_root
        )


def build_paper_tools(
    upload_roots: Iterable[str | Path] = (),
    *,
    cache_root: str | Path,
) -> list[BaseTool]:
    tools = PaperTools(upload_roots, cache_root)
    methods: list[Callable[..., str]] = [
        tools.ingest_arxiv_paper,
        tools.ingest_pdf_resource,
        tools.paper_manifest,
        tools.search_paper,
        tools.read_paper_pages,
        tools.read_paper_section,
        tools.bind_paper_text_literal,
        tools.render_paper_page,
    ]
    return [StructuredTool.from_function(method) for method in methods]


def _why_no_pdf(staged: dict[str, Any]) -> str:
    uploads = {
        "not a PDF": [file["file_id"] for file in staged["staged_files"]],
        "not selected for this run": staged["rejected_file_ids"],
        "no longer in the upload store": staged["missing_file_ids"],
    }
    reasons = [f"{reason}: {', '.join(ids)}" for reason, ids in uploads.items() if ids]
    return "; ".join(reasons) or "No upload is selected."
