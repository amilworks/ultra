/** How large the picture is shown, and the scale. In Slices there is one of each for all. */
import { useEffect, useRef } from "react";
import { ViewerZoomToolbar } from "@/components/viewer/ViewerZoomToolbar";
import { formatZoomReadout } from "@/components/viewer/viewerZoom";
import { ZOOM_STEP } from "../../model/input";
import { middleOf } from "../../model/layout";
import { viewportOf } from "../../model/overlay";
import { fit, zoomBy } from "../../session/commands";
import type { LensSession } from "../../session/session";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";
import { useIsPhone } from "../fullscreen";

/** In a narrower tile there is no room for the number beside the name of the tile. In a lower one
 * the zoom is halfway down, and the number would lie on the middle of the slice. */
const ROOM_FOR_NUMBER = { width: 300, height: 112 };

export function Zoom({ session }: { session: LensSession }) {
  const isPhone = useIsPhone();
  const tiles = useWhole(session.tiles);
  // All slices share one zoom, so the first tile speaks for them.
  const [tile] = tiles;
  const readout = useStore(session.report, (report) => {
    const viewport = tile && viewportOf(report, tile.id);
    return viewport ? formatZoomReadout(viewport.zoom, viewport.fitted) : null;
  });
  useSpokenZoom(readout);
  // Two fingers zoom there.
  if (!tile || (isPhone && tiles.length > 1)) return null;
  const hasRoom = tile.width >= ROOM_FOR_NUMBER.width && tile.height >= ROOM_FOR_NUMBER.height;
  const zoom = (factor: number) =>
    zoomBy(session, factor, session.pointIn(tile) ?? middleOf(tile));
  return (
    <ViewerZoomToolbar
      readout={hasRoom ? (readout ?? "Fit") : undefined}
      onZoomOut={() => zoom(1 / ZOOM_STEP)}
      onZoomIn={() => zoom(ZOOM_STEP)}
      onFit={() => tiles.forEach((each) => fit(session, each))}
    />
  );
}

/** Says how large the picture is once somebody has changed that. In another view nothing has been
 * drawn at first, and what it begins with is not said. */
const useSpokenZoom = (readout: string | null) => {
  const { say } = useLens();
  const last = useRef(readout);
  useEffect(() => {
    const before = last.current;
    last.current = readout;
    if (readout && before && readout !== before) say(readout, true);
  }, [readout, say]);
};

export function Scale({ session }: { session: LensSession }) {
  const id = useStore(session.tiles, ([tile]) => tile?.id);
  const scale = useStore(session.report, (report) =>
    id === undefined ? null : (viewportOf(report, id)?.scaleBar ?? null),
  );
  if (!scale) return null;
  return (
    <div data-in-picture className="viewer-scale-bar">
      <span className="viewer-scale-bar-line" style={{ width: scale.pixels }} />
      <span>{scale.label}</span>
    </div>
  );
}
