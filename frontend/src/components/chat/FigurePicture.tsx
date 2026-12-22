import { useState, type ComponentProps } from "react";
import { ImageIcon } from "lucide-react";

/** Stands where a picture would: there is none to show, or it did not load. */
export function NoPicture({ failed = false }: { failed?: boolean }) {
  return (
    <div className="flex h-40 flex-col items-center justify-center gap-2 rounded-card bg-sunk text-caption text-muted-foreground">
      <ImageIcon className="size-5" aria-hidden="true" />
      {failed ? "Couldn’t load this picture" : "No preview"}
    </div>
  );
}

/** A picture a run made, which opens large. One that does not load says so, and there is nothing to open. */
export function FigurePicture({
  src,
  title,
  onOpen,
  ...props
}: Omit<ComponentProps<"img">, "src" | "alt" | "title" | "onError"> & {
  src: string;
  title: string;
  onOpen: () => void;
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  if (failedSrc === src) {
    return <NoPicture failed />;
  }
  return (
    <button
      type="button"
      className="chat-figure-button"
      aria-label={`View ${title}`}
      onClick={onOpen}
    >
      <img src={src} alt={title} loading="lazy" onError={() => setFailedSrc(src)} {...props} />
    </button>
  );
}
