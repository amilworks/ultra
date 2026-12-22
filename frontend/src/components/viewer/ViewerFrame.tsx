import type { ComponentProps, ReactNode } from "react";

import { LoadingWords } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { cn } from "@/lib/utils";

/* What every viewer is made of: its own controls, which the workspace sets on the line with the file's name,
   and the panes that fill the rest of the screen. The workspace is the grid, so this element has no box. */
export function ViewerFrame({
  toolbar,
  panel = false,
  className,
  children,
  ...props
}: ComponentProps<"section"> & {
  toolbar?: ReactNode;
  /** The picture has a panel beside it. */
  panel?: boolean;
}) {
  return (
    <section className={cn("viewer-shell", className)} {...props}>
      {toolbar ? <div className="viewer-surface-toolbar">{toolbar}</div> : null}
      <div className="viewer-panes" data-viewer-panel={panel ? "true" : undefined}>
        {children}
      </div>
    </section>
  );
}

/** What the header of the page says, for full screen, which covers it: the file's name, and its size. */
export function ViewerFullscreenName({ name, context }: { name: string; context?: string | null }) {
  return (
    <p className="viewer-fullscreen-name">
      <MiddleTruncate>{name}</MiddleTruncate>
      {context ? <span className="shrink-0 text-body text-muted-foreground tabular-nums">{context}</span> : null}
    </p>
  );
}

/** The place where the picture will be, under the line its controls will take, with words only if the wait
    gets long. */
export function ViewerWait({ label }: { label: string }) {
  return (
    <>
      <div className="viewer-surface-toolbar" aria-hidden="true">
        <span className="h-(--control)" />
      </div>
      <div className="viewer-panes" aria-busy="true">
        <div className="viewer-stage viewer-stage-message">
          <LoadingWords>{label}</LoadingWords>
        </div>
      </div>
    </>
  );
}
