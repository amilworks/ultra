/** The list of keys. */
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { ViewerMetadataFacts, type ViewerMetadataFact } from "@/components/viewer/ViewerMetadata";
import { fieldsWith } from "../model/plate";
import type { LensFile } from "../model/source";
import { useLens } from "./context";

/** What the keys do in this file, whose picture with this path is open. Those that do nothing in it
 * are not listed. */
const keysOf = (file: LensFile, picture: string): (ViewerMetadataFact | false)[] => {
  const { hasDepth, isRgb, hasContrast, plate } = file;
  const { times, channels } = file.opened.info;
  const hasPictures = file.opened.images.length > 1;
  const hasFields = plate !== null && fieldsWith(plate, picture).length > 1;
  const hasTime = times > 1;
  return [
    hasDepth && { label: hasTime ? "↑ ↓" : "↑ ↓ ← →", value: "One slice" },
    hasDepth && { label: "Page Up, Page Down", value: "Ten slices" },
    hasDepth && { label: "Home, End", value: "First and last slice" },
    hasTime && { label: "← →", value: "One time point" },
    (hasDepth || hasTime) && { label: "Space", value: "Play and pause" },
    plate !== null && { label: "N, P", value: "Next and previous well" },
    hasFields && { label: "Shift + N, P", value: "Next and previous field" },
    hasPictures && { label: "N, P", value: "Next and previous picture" },
    hasDepth && { label: "Arrows", value: "In Volume: turn it" },
    { label: "Shift + arrows", value: "Move the picture" },
    { label: "+ −", value: "Zoom in and out" },
    { label: "0", value: "Fit" },
    channels.length > 1 && !isRgb && { label: "1 to 9", value: "Show or hide a channel" },
    hasContrast && { label: "Hold C and drag", value: "Contrast" },
    { label: "Enter", value: "Put the crosshair in the middle" },
    { label: "M", value: "Measure" },
    { label: "F", value: "Full screen" },
    { label: "Esc", value: "End measuring, the crosshair, full screen" },
    { label: "?", value: "This list" },
  ];
};

export function KeysDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const { session, picture } = useLens();
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="lens-keys" aria-describedby={undefined}>
        <DialogHeader>
          <DialogTitle>Keys</DialogTitle>
        </DialogHeader>
        <ViewerMetadataFacts rows={keysOf(session.file, picture)} />
      </DialogContent>
    </Dialog>
  );
}
