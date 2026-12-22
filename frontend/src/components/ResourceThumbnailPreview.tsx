import { useEffect, useMemo, useRef, useState, type ComponentType } from "react";

import { getCachedResourcePreview, getResourcePreview } from "@/lib/resourcePreviewCache";
import { parseCsv, sniffDelimiter } from "@/lib/csv";
import { extensionOf, type TextResourceKind } from "@/lib/textFormat";
import { highlightLine } from "@/components/viewer/text-highlight";
import { cn } from "@/lib/utils";
import type { ResourceRecord, ResourceTextHead } from "@/types";

const SNIPPET_LINES = 8;
const GRID_ROWS = 4;
const GRID_COLS = 4;

/** The text starts under the checkbox and runs out at the edge instead of stopping at it. */
const SNIPPET_FRAME = "absolute inset-0 overflow-hidden px-3 pt-10 pb-3 text-left";
const FADES_OUT = "mask-r-from-75%";

type Props = {
  resource: ResourceRecord;
  kind: TextResourceKind;
  fetchHead: (fileId: string, maxBytes: number) => Promise<ResourceTextHead>;
  fallbackIcon: ComponentType<{ className?: string; "aria-hidden"?: boolean }>;
  fallbackLabel: string;
};

// A calm, content-aware card thumbnail for text/data resources. It fetches a tiny
// head only once the card scrolls into view (IntersectionObserver), funneled
// through the shared concurrency-bounded cache, then renders a format-tailored
// preview. Until then (and on failure) it shows the muted kind icon, so the grid
// never blocks on the network and degrades gracefully.
export function ResourceThumbnailPreview({ resource, kind, fetchHead, fallbackIcon: FallbackIcon, fallbackLabel }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const startedRef = useRef(false);
  const [head, setHead] = useState<ResourceTextHead | null>(() => getCachedResourcePreview(resource.file_id) ?? null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (head || failed) {
      return;
    }
    const node = containerRef.current;
    if (!node) {
      return;
    }
    let cancelled = false;
    const begin = () => {
      if (startedRef.current) {
        return;
      }
      startedRef.current = true;
      getResourcePreview(resource.file_id, fetchHead)
        .then((result) => {
          if (!cancelled) {
            setHead(result);
          }
        })
        .catch(() => {
          if (!cancelled) {
            setFailed(true);
          }
        });
    };
    if (typeof IntersectionObserver === "undefined") {
      begin();
      return () => {
        cancelled = true;
      };
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          begin();
          observer.disconnect();
        }
      },
      { rootMargin: "300px" }
    );
    observer.observe(node);
    return () => {
      cancelled = true;
      observer.disconnect();
    };
  }, [resource.file_id, fetchHead, head, failed]);

  return (
    <div data-slot="resource-text-preview" className="absolute inset-0" ref={containerRef}>
      {head && !failed ? (
        <PreviewBody kind={kind} head={head} name={resource.original_name} />
      ) : (
        <div className="flex size-full flex-col items-center justify-center gap-2 text-caption text-muted-foreground">
          <FallbackIcon className="size-6" aria-hidden={true} />
          <span>{fallbackLabel}</span>
        </div>
      )}
    </div>
  );
}

function PreviewBody({ kind, head, name }: { kind: TextResourceKind; head: ResourceTextHead; name: string }) {
  if (kind === "csv") {
    return <CsvGridPreview text={head.text} name={name} />;
  }
  if (kind === "markdown") {
    return <MarkdownMiniPreview text={head.text} />;
  }
  return <CodeSnippetPreview text={head.text} kind={kind} />;
}

function CodeSnippetPreview({ text, kind }: { text: string; kind: TextResourceKind }) {
  const lines = useMemo(() => text.split("\n").slice(0, SNIPPET_LINES), [text]);
  return (
    <pre
      data-preview-kind="snippet"
      aria-hidden="true"
      className={cn(SNIPPET_FRAME, FADES_OUT, "font-mono text-micro whitespace-pre text-ink-secondary")}
    >
      {lines.map((line, index) => (
        <div key={index}>{highlightLine(line, kind) || " "}</div>
      ))}
    </pre>
  );
}

function CsvGridPreview({ text, name }: { text: string; name: string }) {
  const grid = useMemo(() => {
    const delimiter = extensionOf(name) === "tsv" ? "\t" : sniffDelimiter(text);
    const { rows } = parseCsv(text, delimiter, true);
    const header = rows.length > 0 ? rows[0].slice(0, GRID_COLS) : [];
    const body = rows.slice(1, GRID_ROWS + 1).map((row) => row.slice(0, GRID_COLS));
    return { header, body };
  }, [text, name]);

  if (grid.header.length === 0) {
    return <CodeSnippetPreview text={text.slice(0, 240)} kind="text" />;
  }
  return (
    <div className={cn(SNIPPET_FRAME, FADES_OUT)}>
      <table
        data-preview-kind="table"
        aria-hidden="true"
        className="border-collapse text-micro whitespace-nowrap text-ink-secondary tabular-nums"
      >
        <tbody>
          <tr className="border-b border-line-strong font-medium text-foreground">
            {grid.header.map((cell, index) => (
              <td key={index} className="max-w-24 truncate py-1 pr-3">
                {cell}
              </td>
            ))}
          </tr>
          {grid.body.map((row, rowIndex) => (
            <tr key={rowIndex} className="border-b border-line">
              {grid.header.map((_, colIndex) => (
                <td key={colIndex} className="max-w-24 truncate py-1 pr-3">
                  {row[colIndex] ?? ""}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// A lightweight Markdown "rendered mini" — first heading + first lines, extracted
// with cheap regex (NOT the full markdown renderer, which would be far too heavy
// across a 50-card grid).
function MarkdownMiniPreview({ text }: { text: string }) {
  const mini = useMemo(() => {
    let title = "";
    const body: string[] = [];
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) {
        continue;
      }
      const heading = /^#{1,6}\s+(.*)$/.exec(line);
      if (heading) {
        if (!title) {
          title = heading[1].trim();
        }
        continue;
      }
      if (line.startsWith("```") || line.startsWith("---")) {
        continue;
      }
      body.push(line.replace(/[*_`>]/g, "").replace(/^[-+]\s+/, "• ").trim());
      if (body.length >= 3) {
        break;
      }
    }
    return { title, body };
  }, [text]);

  return (
    <div
      data-preview-kind="markdown"
      aria-hidden="true"
      className={cn(SNIPPET_FRAME, "grid content-start gap-1.5")}
    >
      {mini.title ? (
        <div className="line-clamp-2 text-small font-medium text-foreground">{mini.title}</div>
      ) : null}
      {mini.body.map((line, index) => (
        <div key={index} className="line-clamp-2 text-micro text-ink-secondary">
          {line}
        </div>
      ))}
    </div>
  );
}
