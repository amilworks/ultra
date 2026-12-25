/** What somebody has marked in a slice: the point in 2D, and the line that is measured. */
import type { Vec2 } from "../../engine/protocol";
import { axisOf, type Tile } from "../../model/layout";
import { isOnTile, pixelOf } from "../../model/overlay";
import { measuredText } from "../../model/position";
import { distance } from "../../model/source";
import type { LensSession } from "../../session/session";
import { useStore } from "../../store";
import { crossPath, labelPlace, measurePath } from "./shapes";

interface MarksProps {
  session: LensSession;
  tile: Tile;
}

/** Follows both what has been set and what is on screen. */
const useOnScreen = <T,>({ state, report }: LensSession, select: () => T): T => {
  useStore(state, select);
  return useStore(report, select);
};

const inTile = ({ x, y }: Tile, pixel: Vec2): Vec2 => [pixel[0] - x, pixel[1] - y];

/** A line of the stage: light, with a dark edge that keeps it in sight on a bright picture. */
export function Mark({ path, kind }: { path: string; kind: "point" | "focus" | "measure" }) {
  return (
    <svg className="lens-mark" data-kind={kind} aria-hidden="true">
      <path className="lens-mark-edge" d={path} />
      <path d={path} />
    </svg>
  );
}

/** In Slices the engine draws the point, as the crosshair. */
export function PointMark({ session, tile }: MarksProps) {
  const at = useOnScreen(session, () => {
    const pixel = session.state.get().view === "2d" ? session.pointIn(tile) : null;
    return pixel && inTile(tile, pixel);
  });
  return at && <Mark kind="point" path={crossPath(at, { free: 5, arm: 8 })} />;
}

/** The measured line shows only in the slice and at the time where it was drawn. */
const lineIn = (session: LensSession, tile: Tile) => {
  const { file, state, report } = session;
  const { line } = state.get();
  const seen = report.get();
  const plane = session.planeOf(tile);
  if (!line || !seen || !plane || line.across !== axisOf(tile)) return null;
  if (line.time !== seen.shown.time || line.slice !== seen.shown.slices[line.across]) return null;
  const [from, to] = [line.from, line.to].map((place) => pixelOf(plane.frame, place));
  const isPoint = distance(file, line.from, line.to) === 0;
  return {
    from: inTile(tile, from),
    to: inTile(tile, to),
    label: !isPoint && isOnTile(tile, to) ? measuredText(file, line) : null,
  };
};

export function MeasureMark({ session, tile }: MarksProps) {
  const line = useOnScreen(session, () => lineIn(session, tile));
  if (!line) return null;
  const { from, to, label } = line;
  const [left, top] = label ? labelPlace(from, to, label, tile) : to;
  return (
    <div data-in-picture>
      <Mark kind="measure" path={measurePath(from, to)} />
      {label ? (
        <span className="viewer-orientation-label lens-length" style={{ left, top }}>
          {label}
        </span>
      ) : null}
    </div>
  );
}
