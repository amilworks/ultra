import { Button } from "@/components/ui/button";

/** Uploads carry on while you are on another screen. This says so, and takes you back to them. */
export function UploadFlightChip({
  inFlightCount,
  onOpen,
}: {
  inFlightCount: number;
  onOpen: () => void;
}) {
  if (inFlightCount <= 0) {
    return null;
  }
  const words = `Uploading ${inFlightCount.toLocaleString()} ${inFlightCount === 1 ? "file" : "files"}`;
  return (
    // Where toasts come in, so it covers neither your account nor the message you are writing. A phone has
    // the composer down there, so it goes under the top bar. The surface is its own, because a tonal button
    // is see-through and this one floats over the page.
    <div className="fixed right-6 bottom-6 z-(--layer-toast) rounded-(--corner) border border-raised-edge bg-raised bg-clip-padding shadow-(--shadow) max-md:top-[calc(var(--head)+env(safe-area-inset-top,0px)+var(--space-12))] max-md:right-1/2 max-md:bottom-auto max-md:translate-x-1/2">
      <Button type="button" variant="ghost" onClick={onOpen} aria-label={`${words}. Open Resources.`}>
        {words}…
      </Button>
    </div>
  );
}
