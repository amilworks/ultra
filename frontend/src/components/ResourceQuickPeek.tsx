import { useState, type MouseEvent } from "react";
import { Eye } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { LoadingWords } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ReadoutButton } from "@/components/ui/readout";
import { Skeleton } from "@/components/ui/skeleton";
import { resourceNameTail } from "@/features/resources/presentation";
import { classifyTextResource, formatChipLabel } from "@/lib/textFormat";
import { cn } from "@/lib/utils";
import type { ResourceRecord, ResourceTextHead } from "@/types";

const PEEK_BYTES = 8192;
const PEEK_LINES = 14;

type Props = {
  resource: ResourceRecord;
  fetchHead: (fileId: string, maxBytes: number) => Promise<ResourceTextHead>;
  /** Where the button sits on the tile, and when it shows. */
  className?: string;
};

// The first lines of a text file without opening it. Nothing is fetched until it opens, and then only a
// small head. Renders nothing for a file that is not text.
export function ResourceQuickPeek({ resource, fetchHead, className }: Props) {
  const kind = classifyTextResource(resource);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const [head, setHead] = useState<ResourceTextHead | null>(null);

  if (!kind) {
    return null;
  }

  const handleOpenChange = (next: boolean) => {
    setOpen(next);
    if (next && !head && !loading) {
      setLoading(true);
      setFailed(false);
      fetchHead(resource.file_id, PEEK_BYTES)
        .then((result) => setHead(result))
        .catch(() => setFailed(true))
        .finally(() => setLoading(false));
    }
  };

  const stop = (event: MouseEvent) => event.stopPropagation();
  const lines = head ? head.text.split("\n").slice(0, PEEK_LINES) : [];

  return (
    <Popover open={open} onOpenChange={handleOpenChange}>
      <PopoverTrigger asChild>
        <ReadoutButton
          // The shared button turns pale while it is open; on a picture it has to stay glass.
          className={cn("bg-glass [&[aria-haspopup][aria-expanded=true]]:bg-glass", className)}
          aria-label={`Quick look at ${resource.original_name}`}
          onClick={stop}
          onDoubleClick={stop}
        >
          <Eye aria-hidden="true" />
        </ReadoutButton>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        collisionPadding={16}
        side="bottom"
        aria-label={`First lines of ${resource.original_name}`}
        className="w-[min(30rem,88vw)] overflow-hidden p-0"
        onClick={stop}
        onDoubleClick={stop}
      >
        <div className="flex min-h-(--control-lg) items-center gap-3 border-b border-line px-4 py-2">
          <MiddleTruncate className="flex-1 text-action" tail={resourceNameTail(resource.original_name)}>
            {resource.original_name}
          </MiddleTruncate>
          <Badge>{formatChipLabel(kind, resource.original_name)}</Badge>
        </div>
        {loading ? (
          <div aria-busy="true" className="grid gap-3 p-4">
            <Skeleton className="h-3 w-4/5" />
            <Skeleton className="h-3 w-3/5" />
            <Skeleton className="h-3 w-2/5" />
            <LoadingWords>Loading the first lines</LoadingWords>
          </div>
        ) : failed ? (
          <p role="alert" className="p-4 text-body text-ink-secondary">
            The first lines didn’t load. Open the file to read it.
          </p>
        ) : (
          <pre className="max-h-64 overflow-auto p-4 font-mono text-code whitespace-pre">
            {lines.join("\n")}
            {head?.truncated ? "\n…" : ""}
          </pre>
        )}
      </PopoverContent>
    </Popover>
  );
}
