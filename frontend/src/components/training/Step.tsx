import type { ReactNode } from "react";
import { Status } from "@/components/ui/status";

/** What comes next: one statement, a sentence about it, and the button that does it. The buttons stand at the
    end of the row, or under the words where the view is narrow. */
export function Step({
  title,
  running = false,
  children,
  actions,
}: {
  title: string;
  /** Ultra is doing this now, so the brass point stands beside it. */
  running?: boolean;
  children?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="grid gap-4 @4xl:flex @4xl:items-center @4xl:justify-between @4xl:gap-12">
      {/* Read out when it changes. It is the only part of the tab that is. */}
      <div aria-live="polite" className="grid max-w-(--frame-reading) gap-1">
        <h3 className="text-heading text-foreground">
          {running ? (
            <Status tone="live" className="text-heading whitespace-normal text-foreground">
              {title}
            </Status>
          ) : (
            title
          )}
        </h3>
        {children ? (
          <div className="grid gap-1 text-body text-pretty text-ink-secondary">{children}</div>
        ) : null}
      </div>
      {actions ? (
        <div className="flex shrink-0 flex-wrap items-center gap-2 max-md:*:flex-1 md:@max-4xl:[&>[data-variant=ghost]:first-child]:-ml-3">
          {actions}
        </div>
      ) : null}
    </div>
  );
}

/** Something true that changes how far the result above it can be trusted. */
export function Caveat({ title, children }: { title: string; children: string }) {
  return (
    <div className="grid max-w-(--frame-reading) gap-1">
      <Status tone="warn">{title}</Status>
      <p className="text-body text-pretty text-ink-secondary">{children}</p>
    </div>
  );
}
