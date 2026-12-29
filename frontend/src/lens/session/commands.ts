/**
 * What a person can do with the picture. Keys, buttons, the menu and the pointer all come
 * here, so that the same thing is the same thing.
 *
 * Each function answers with what has come of it, for somebody who does not see the screen.
 * That may be no words at all. `null` means that there was nothing to do.
 */
import type { Vec2 } from "../engine/protocol";
import { coursesIn, stepIn, stepSpoken, type Course } from "../model/course";
import type { Command } from "../model/input";
import { axisOf, middleOf, tileAt, type Tile } from "../model/layout";
import { isInside, isNear, REACH } from "../model/overlay";
import { measuredText, sliceSpoken, timeSpoken } from "../model/position";
import { positionText } from "../model/reading";
import { channelName, nearestSample } from "../model/source";
import {
  dropPoint,
  MOST_CHANNELS,
  putPoint,
  setEnd,
  setMeasuring,
  setSlice,
  stepSlice,
  stepTime,
  toggleChannel,
  type Edit,
} from "../model/state";
import type { LensSession } from "./session";

export type Outcome = string | null;

const DONE: Outcome = "";
const NOT_MEASURING: Outcome = "Measuring is off";
/** With more channels than this, not every one has a line in the panel. */
const MOST_LINES = 8;

/** Zooms at a pixel of the stage. Without one the point stays where it is, if it is in sight,
 * and else the middle of the tile. */
export const zoomBy = (session: LensSession, factor: number, at?: Vec2): Outcome => {
  const tile = at ? tileAt(session.tiles.get(), ...at) : session.activeTile();
  if (!tile) return null;
  const [x, y] = at ?? session.pointIn(tile) ?? middleOf(tile);
  session.gesture(tile.id, { kind: "zoom", factor, x, y });
  return DONE;
};

/** Shows everything. The angle of a volume stays. */
export const fit = (session: LensSession, tile = session.activeTile()): Outcome => {
  if (!tile) return null;
  session.gesture(tile.id, { kind: "fit" });
  return DONE;
};

/** Goes along a course by hand, which does not play any more then. */
export const goByHand = (session: LensSession, course: Course, edit: Edit): void => {
  session.player.onHand(course);
  session.apply(edit);
};

/** Goes through the slices of a tile. */
export const stepSlices = (session: LensSession, tile: Tile, steps: number): Outcome => {
  const { file } = session;
  const axis = axisOf(tile);
  if (axis === null || file.size[axis] < 2 || session.isClosed) return null;
  goByHand(session, axis, stepSlice(axis, steps));
  return sliceSpoken(file, axis, session.state.get().point[axis]);
};

/** What the key for it plays, and what a video goes through at first: what plays already, else
 * time, else the slices of the tile that has the focus. */
export const courseNow = (session: LensSession): Course | null => {
  const { file, player, state } = session;
  const tile = session.activeTile();
  const courses = coursesIn(file, state.get());
  const isHere = (one: Course | null): one is Course => one !== null && courses.includes(one);
  return [player.playing.get(), "time" as const, tile ? axisOf(tile) : null].find(isHere) ?? null;
};

/** Plays what a slider stands for, or stops it. */
export const play = (session: LensSession, course: Course): Outcome => {
  const { file, player } = session;
  if (player.playing.get() !== course) {
    player.play(course);
    return "Playing";
  }
  player.pause();
  return `Paused. ${stepSpoken(file, course, stepIn(session.state.get(), course))}`;
};

/** What a click does at a pixel of the stage: it puts the point there, or takes it away, or
 * sets an end of a measured line. `reach` is how near a click has to be to the point. */
export const actAt = (session: LensSession, pixel: Vec2, reach: number): Outcome => {
  const { file } = session;
  const tile = tileAt(session.tiles.get(), ...pixel);
  const spot = tile && session.spotIn(tile, pixel);
  if (!tile || !spot || !isInside(file, spot.place)) return null;
  const { isMeasuring, view, isPointSet } = session.state.get();
  // What is measured, and a point, belong to the slice that is seen.
  if (isMeasuring || session.player.playing.get() !== "time") session.player.pause();
  if (isMeasuring) {
    session.apply(setEnd(spot));
    const { line } = session.state.get();
    return line?.isDone ? measuredText(file, line) : "First end";
  }
  const point = view === "2d" && isPointSet ? session.pointIn(tile) : null;
  if (point && isNear(point, pixel, reach)) {
    session.apply(dropPoint());
    return DONE;
  }
  session.apply(putPoint(spot.place));
  return positionText(file, nearestSample(file, spot.place));
};

/** Ends one thing: the measuring, else the point in 2D. */
const endOne = (session: LensSession): Outcome => {
  const { isMeasuring, view, isPointSet } = session.state.get();
  if (isMeasuring) {
    session.apply(setMeasuring(false));
    return NOT_MEASURING;
  }
  if (view !== "2d" || !isPointSet) return null;
  session.apply(dropPoint());
  return DONE;
};

/** Puts a channel into the picture or takes it out. One stays, and there is room for so many. */
const switchChannel = (session: LensSession, channel: number): Outcome => {
  const before = session.state.get().shown;
  session.apply(toggleChannel(channel));
  const { shown } = session.state.get();
  const name = channelName(session.file, channel);
  const isOn = shown.includes(channel);
  if (shown === before) return isOn ? `${name} stays on` : `${MOST_CHANNELS} at most`;
  return `${name} ${isOn ? "on" : "off"}`;
};

/** Does what a key stands for. `full-screen` and `keys` are not about the picture. */
export const run = (session: LensSession, command: Command): Outcome => {
  const { file } = session;
  const tile = session.activeTile();
  if (!tile || session.isClosed) return null;
  const axis = axisOf(tile);
  switch (command.kind) {
    case "slice":
      return stepSlices(session, tile, command.steps);
    case "slice-end":
      if (axis === null || file.size[axis] < 2) return null;
      goByHand(session, axis, setSlice(axis, command.end === "first" ? 0 : file.size[axis] - 1));
      return sliceSpoken(file, axis, session.state.get().point[axis]);
    case "time":
      goByHand(session, "time", stepTime(command.steps));
      return timeSpoken(file, session.state.get().time);
    case "pan":
    case "orbit":
      session.gesture(tile.id, { kind: command.kind, dx: command.dx, dy: command.dy });
      return DONE;
    case "zoom":
      return zoomBy(session, command.factor);
    case "fit":
      return fit(session);
    case "channel": {
      const channel = channelInLine(session, command.line);
      return channel === undefined ? null : switchChannel(session, channel);
    }
    case "act":
      return actAt(session, middleOf(tile), REACH.mouse);
    case "play": {
      const course = courseNow(session);
      return course === null ? null : play(session, course);
    }
    case "measure":
      if (session.state.get().view === "volume") return null;
      session.apply((state) => setMeasuring(!state.isMeasuring)(state, file));
      return session.state.get().isMeasuring ? "Measuring" : NOT_MEASURING;
    case "back":
      return endOne(session);
    case "picture":
    case "full-screen":
    case "keys":
      return null;
  }
};

/** The channels that have a line in the panel: all of them, or those that are or were in the
 * picture if there are many. */
export const channelLines = ({ file, state }: LensSession): number[] => {
  const { length } = file.opened.info.channels;
  return length > MOST_LINES ? state.get().tried : Array.from({ length }, (_, channel) => channel);
};

const channelInLine = (session: LensSession, line: number): number | undefined =>
  session.file.opened.info.channels.length > 1 && !session.file.isRgb
    ? channelLines(session)[line]
    : undefined;
