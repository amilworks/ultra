import type { ComponentProps, ReactNode } from "react";

import { cn } from "@/lib/utils";

/* What a file says about itself: groups under a small heading, each fact on one line. The same rows for an
   image, a dataset and a brain map. */

/** The scrolling page the groups are on. They stand side by side where there is room. */
export function ViewerMetadata({ className, children, ...props }: ComponentProps<"div">) {
  return (
    <div className={cn("viewer-metadata", className)} {...props}>
      <div className="viewer-metadata-groups">{children}</div>
    </div>
  );
}

export function ViewerMetadataGroup({
  title,
  headingLevel: Heading = "h3",
  children,
  ...props
}: Omit<ComponentProps<"section">, "title"> & { title: string; headingLevel?: "h3" | "h4" }) {
  return (
    <section {...props}>
      <Heading className="viewer-metadata-title">{title}</Heading>
      {children}
    </section>
  );
}

export type ViewerMetadataFact = { label: string; value: ReactNode };

/** A fact without a value is left out, so a caller can list what it might know. */
export function ViewerMetadataFacts({ rows }: { rows: ReadonlyArray<ViewerMetadataFact | null | false> }) {
  return (
    <dl>
      {rows.map((row, index) =>
        row ? (
          <div key={`${row.label}:${index}`} className="viewer-metadata-row">
            <dt>{row.label}</dt>
            <dd>{row.value}</dd>
          </div>
        ) : null
      )}
    </dl>
  );
}
