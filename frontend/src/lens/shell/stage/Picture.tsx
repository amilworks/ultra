/** One picture on the stage: a stop for the Tab key, with what is written on it. */
import { axisOf, type Tile } from "../../model/layout";
import { viewportOf } from "../../model/overlay";
import { placeName } from "../../model/plate";
import { tileName, timeText } from "../../model/position";
import { directionAcross } from "../../model/source";
import type { LensSession } from "../../session/session";
import { useStore } from "../../store";
import { useLens } from "../context";
import { Axes } from "./Axes";
import { Mark, MeasureMark, PointMark } from "./Marks";
import { crossPath } from "./shapes";

interface PictureProps {
  session: LensSession;
  tile: Tile;
  /** Whether it is the first one on the stage. */
  isFirst: boolean;
  /** Whether the focus came to it by keyboard. */
  isFocused: boolean;
  /** Whether the panel with the numbers of the slice and of the time is on screen. */
  showsPanel: boolean;
  onFocus: () => void;
  onBlur: () => void;
}

export function Picture(props: PictureProps) {
  const { session, tile, isFirst, isFocused, showsPanel, onFocus, onBlur } = props;
  const { file } = session;
  const { id, x, y, width, height } = tile;
  const axis = axisOf(tile);
  const isPlaying = useStore(session.player.playing, (course) => course !== null && course === axis);
  const name = useStore(session.state, (state) => {
    if (axis === null) return "Volume";
    // A flat picture has no slices to tell apart.
    if (!file.hasDepth) return "Picture";
    return tileName(file, directionAcross(file, axis), state, isPlaying);
  });
  return (
    <div
      data-tile={id}
      role="application"
      tabIndex={0}
      aria-label={name}
      className="lens-tile"
      style={{ left: x, top: y, width, height }}
      onFocus={onFocus}
      onBlur={onBlur}
    >
      {axis === null ? (
        <Axes session={session} id={id} />
      ) : (
        <>
          <PointMark session={session} tile={tile} />
          <MeasureMark session={session} tile={tile} />
          {isFocused ? (
            <Mark kind="focus" path={crossPath([width / 2, height / 2], { free: 4, arm: 6 })} />
          ) : null}
          <Letters session={session} id={id} />
        </>
      )}
      <Label session={session} tile={tile} isFirst={isFirst} showsPanel={showsPanel} />
    </div>
  );
}

type LabelProps = Pick<PictureProps, "session" | "tile" | "isFirst" | "showsPanel">;

/** Which slice it is: `Axial`. Where no panel has the numbers they stand here: `Axial 43/96`, and
 * on the first tile what holds for all of them: in a plate `A3, field 2`, and the time, `Time 4/20
 * · 2.4 s`. */
function Label({ session, tile, isFirst, showsPanel }: LabelProps) {
  const { picture } = useLens();
  const { file } = session;
  const place = !showsPanel && isFirst && file.plate ? placeName(file.plate, picture) : null;
  const { times } = file.opened.info;
  const axis = axisOf(tile);
  const slice = useStore(session.state, ({ view, point }) => {
    if (axis === null || !file.hasDepth) return null;
    const { slice: name } = directionAcross(file, axis);
    if (!showsPanel) return `${name} ${point[axis] + 1}/${file.size[axis]}`;
    return view === "2d" ? null : name;
  });
  const time = useStore(session.state, (state) => {
    if (showsPanel || !isFirst || times < 2) return null;
    const since = timeText(file, state.time);
    return `Time ${state.time + 1}/${times}${since ? ` · ${since}` : ""}`;
  });
  if (!place && !slice && !time) return null;
  return (
    <span data-in-picture aria-hidden="true" className="viewer-stage-label lens-label">
      {place ? <span>{place}</span> : null}
      {slice ? <span>{slice}</span> : null}
      {time ? <span>{time}</span> : null}
    </span>
  );
}

/** What lies at the right and at the lower edge of a patient. */
function Letters({ session, id }: { session: LensSession; id: number }) {
  const edges = useStore(session.report, (report) => viewportOf(report, id)?.plane?.edges ?? null);
  if (!edges) return null;
  const [, right, , bottom] = edges;
  return (
    <div data-in-picture aria-hidden="true">
      <span className="viewer-orientation-label viewer-orientation-label-right">{right}</span>
      <span className="viewer-orientation-label viewer-orientation-label-bottom">{bottom}</span>
    </div>
  );
}
