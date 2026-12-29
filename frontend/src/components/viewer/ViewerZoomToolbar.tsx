import { Maximize, ZoomIn, ZoomOut } from "lucide-react";

import { Readout, ReadoutButton, ReadoutText } from "@/components/ui/readout";
import { Tip } from "@/components/ui/tooltip";

type ViewerZoomToolbarProps = {
  /** Zoom readout text ("Fit" / "73%" / "150%"), already formatted. Left out where there is room
      for the buttons only. */
  readout?: string;
  onZoomOut: () => void;
  onZoomIn: () => void;
  onFit: () => void;
};

// The single source of truth for the 2D viewer's on-canvas controls, so the
// direct-plane and deep-zoom surfaces present identical affordances and labels:
// the zoom readout, then Zoom out / Zoom in / Fit.
// Marked data-viewer-image-control so the canvases ignore pointerdowns on it.
export function ViewerZoomToolbar({ readout, onZoomOut, onZoomIn, onFit }: ViewerZoomToolbarProps) {
  return (
    <Readout className="viewer-zoom-toolbar" data-viewer-image-control="true">
      {readout ? <ReadoutText data-testid="viewer-zoom-readout">{readout}</ReadoutText> : null}
      <Tip label="Zoom out" side="bottom">
        <ReadoutButton aria-label="Zoom out" onClick={onZoomOut}>
          <ZoomOut aria-hidden="true" />
        </ReadoutButton>
      </Tip>
      <Tip label="Zoom in" side="bottom">
        <ReadoutButton aria-label="Zoom in" onClick={onZoomIn}>
          <ZoomIn aria-hidden="true" />
        </ReadoutButton>
      </Tip>
      <Tip label="Fit image to view" side="bottom">
        <ReadoutButton aria-label="Fit image to view" onClick={onFit}>
          <Maximize aria-hidden="true" />
        </ReadoutButton>
      </Tip>
    </Readout>
  );
}
