import { useState, type ReactNode } from "react";
import { FileImage } from "lucide-react";

import { MiddleTruncate } from "@/components/ui/middle-truncate";

type PreviewFigureProps = {
  name: string;
  /** One quiet line under the name. */
  caption?: string | null;
  /** Addresses for the same picture, best first. The next one is tried when one fails to load. */
  sources: Array<string | null | undefined>;
  actions?: ReactNode;
};

/* A picture in an answer: the image, its name, one line about it and what you can do with it. */
export function PreviewFigure({ name, caption, sources, actions }: PreviewFigureProps) {
  const candidates = Array.from(
    new Set(sources.map((value) => String(value ?? "").trim()).filter(Boolean))
  );
  const key = candidates.join("\u0000");
  const [failed, setFailed] = useState({ key, count: 0 });
  const source = candidates[failed.key === key ? failed.count : 0];

  return (
    <figure className="flex max-w-96 min-w-0 flex-col gap-2">
      <div className="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-sunk text-muted-foreground">
        {source ? (
          <img
            src={source}
            alt={name}
            loading="lazy"
            className="size-full object-cover"
            onError={() =>
              setFailed((current) => ({
                key,
                count: current.key === key ? current.count + 1 : 1,
              }))
            }
          />
        ) : (
          <FileImage className="size-6" aria-hidden="true" />
        )}
      </div>
      <figcaption className="flex flex-col gap-1">
        <MiddleTruncate className="text-action">{name}</MiddleTruncate>
        {caption ? <span className="text-caption text-muted-foreground">{caption}</span> : null}
        {actions ? <span className="-mx-2 flex flex-wrap items-center">{actions}</span> : null}
      </figcaption>
    </figure>
  );
}

/** More than one picture stand side by side once the column is wide enough. */
export const previewGridClass = (count: number): string =>
  count === 1
    ? "grid grid-cols-1"
    : "grid grid-cols-[repeat(auto-fill,minmax(min(100%,16rem),1fr))] gap-x-4 gap-y-6";
