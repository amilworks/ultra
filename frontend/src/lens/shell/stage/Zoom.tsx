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

/** In a narrower tile there is no room for the number beside the name of the tile. */
const ROOM_FOR_NUMBER = 300;
/** In a lower tile the buttons would lie on the middle of the slice, or on the axes of a volume:
 * 12 px from the edge they are 44 px high, and so far from the other edge are the axes, which take
 * 64. */
const ROOM = { slice: 112, volume: 132 };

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
  // Without them two fingers, the wheel and the keys zoom.
  if (!tile || (isPhone && tiles.length > 1)) return null;
  if (tile.height < (tile.look === "volume" ? ROOM.volume : ROOM.slice)) return null;
  const zoom = (factor: number) =>
    zoomBy(session, factor, session.pointIn(tile) ?? middleOf(tile));
  return (
    <ViewerZoomToolbar
      readout={tile.width >= ROOM_FOR_NUMBER ? (readout ?? "Fit") : undefined}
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
