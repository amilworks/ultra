import type { ReactNode } from "react";
import { FileImage } from "lucide-react";

import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { useFirstPicture } from "@/hooks/use-first-picture";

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
  const { src, onError } = useFirstPicture(sources);

  return (
    <figure className="flex max-w-96 min-w-0 flex-col gap-2">
      <div className="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-sunk text-muted-foreground">
        {src ? (
          <img
            src={src}
            alt={name}
            loading="lazy"
            className="size-full object-cover"
            onError={onError}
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
