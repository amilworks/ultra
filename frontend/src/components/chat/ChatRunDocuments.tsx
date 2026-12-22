import { ChevronRight, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Tip } from "@/components/ui/tooltip";
import {
  runReportPathKey,
  type RunDocumentKind,
} from "@/features/chat/run-artifact-hydration";
import { formatBytes } from "@/lib/format";

export type ChatRunDocument = {
  path: string;
  title: string;
  downloadUrl: string;
  kind: RunDocumentKind;
  mimeType?: string;
  sizeBytes?: number;
};

export type ChatRunDocumentsProps = {
  documents: ChatRunDocument[];
  /* Version counts and the open path key are facts about the whole conversation, so they arrive from
     above. */
  openReportPathKey?: string | null;
  reportVersionCounts?: Record<string, number>;
  onOpenReport?: (document: ChatRunDocument) => void;
};

const KIND_LABEL: Record<RunDocumentKind, string> = {
  report: "Report",
  code: "Code",
  data: "Data",
  document: "Document",
};

function DocumentRow({
  document,
  version,
  open,
  onOpen,
}: {
  document: ChatRunDocument;
  version: number;
  open: boolean;
  onOpen?: (document: ChatRunDocument) => void;
}) {
  const words = (
    <span className="min-w-0 flex-1">
      <MiddleTruncate className="text-action">{document.title}</MiddleTruncate>
      <span className="block truncate text-caption text-muted-foreground tabular-nums">
        {[
          KIND_LABEL[document.kind] ?? KIND_LABEL.document,
          version > 1 ? `v${version}` : null,
          document.sizeBytes && document.sizeBytes > 0 ? formatBytes(document.sizeBytes) : null,
          open ? "open beside the chat" : null,
        ]
          .filter(Boolean)
          .join(" · ")}
      </span>
    </span>
  );

  // Without an open handler (canvas unavailable) the row degrades to the one thing that always works:
  // downloading the artifact.
  if (!onOpen) {
    return (
      <a href={document.downloadUrl} download className="chat-document-open">
        {words}
        <Download className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      </a>
    );
  }
  return (
    <>
      <button
        type="button"
        className="chat-document-open"
        data-open={open ? "true" : undefined}
        aria-label={`Preview ${document.title}`}
        aria-expanded={open}
        aria-controls="report-canvas"
        onClick={() => onOpen(document)}
      >
        {words}
        <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      </button>
      <Tip label="Download">
        <Button asChild variant="ghost" size="icon">
          <a href={document.downloadUrl} download aria-label={`Download ${document.title}`}>
            <Download aria-hidden="true" />
          </a>
        </Button>
      </Tip>
    </>
  );
}

/* What the run wrote, reports first: one surface, one row each. A row opens the document beside the chat
   rather than inside the answer. */
export function ChatRunDocuments({
  documents,
  openReportPathKey = null,
  reportVersionCounts,
  onOpenReport,
}: ChatRunDocumentsProps) {
  if (!Array.isArray(documents) || documents.length === 0) {
    return null;
  }
  const reports = documents.filter((document) => document.kind === "report");
  const files = documents.filter((document) => document.kind !== "report");

  return (
    <ul className="chat-answer-extra chat-documents">
      {[...reports, ...files].map((document) => {
        const pathKey = runReportPathKey(document.path);
        return (
          <li key={document.path}>
            <DocumentRow
              document={document}
              version={document.kind === "report" ? reportVersionCounts?.[pathKey] ?? 1 : 1}
              open={Boolean(pathKey) && openReportPathKey === pathKey}
              onOpen={onOpenReport}
            />
          </li>
        );
      })}
    </ul>
  );
}

export default ChatRunDocuments;
