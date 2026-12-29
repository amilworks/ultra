/**
 * What a person has set for a file, and everything that changes it.
 *
 * `LensState` is plain data. The engine's `View` is worked out from it (`view.ts`), and so is
 * every control. A change is an `Edit`: `setTime(3)` makes one, and the session applies it.
 * Cameras are not in here, because the engine moves them itself.
 */
import type {
  ChannelView,
  DisplayWindow,
  Projection,
  Vec2,
  Vec3,
  View,
  VolumeMode,
} from "../engine/protocol";
import type { SavedMask } from "./savedMasks";
import {
  AXES,
  isSameGrid,
  isSameShape,
  nearestSample,
  sampleAt,
  type Axis,
  type LensFile,
} from "./source";

/** The ways to look at the data. */
export type LensView = "2d" | "slices" | "volume";

/** What can cover the pictures: what else is in the file, or what the file says about itself. */
export type Cover = "data" | "metadata";

/** How a channel looks, whether it is part of the picture or not. */
export interface ChannelLook {
  /** The values shown darkest and brightest. `null` as long as nothing is known about them. */
  window: DisplayWindow | null;
  /** Whether the window only stands in for the one that is being looked for. */
  isProvisional: boolean;
  /** Whether somebody has chosen it. */
  isChosen: boolean;
  gamma: number;
  invert: boolean;
  color: ChannelView["color"];
  /** Whether it is seen as a mask: only what lies above the threshold, all of it equally bright. */
  isMask: boolean;
  /** That of the mask, a value of the file. It stays when somebody goes back to all values. "saved"
   * follows what is saved with the file. `null` until there is one. */
  threshold: number | "saved" | null;
}

/** From which brightness on something is there, in a volume. */
export type Threshold =
  /** A value of the file. It stays when the contrast changes. */
  | { channel: number; value: number }
  /** A part of the way from the darkest to the brightest value. */
  | { part: number };

export interface VolumeLook {
  mode: VolumeMode;
  density: number;
  floor: Threshold;
  surface: Threshold;
  light: number;
  /** The first and the last sample that is left along x, y and z. */
  cut: [Vec2, Vec2, Vec2];
  /** Also of the slices that a phone would show coarser to load less. */
  isFullDetail: boolean;
}

export interface MeasuredLine {
  /** Places in the data. They may lie between samples. */
  from: Vec3;
  to: Vec3;
  /** Whether both ends have been set. Until then the second one follows the pointer. */
  isDone: boolean;
  /** Where it was drawn. Only there does it show. */
  across: Axis;
  slice: number;
  time: number;
}

export interface LensState {
  view: LensView;
  /** What covers the pictures. `null` while they can be seen. */
  cover: Cover | null;
  /** The axis across the slice in 2D. */
  across: Axis;
  time: number;
  /** The sample that all slices pass through. */
  point: Vec3;
  /** Whether somebody has put the point where it is. Then it has a cross in 2D as well. */
  isPointSet: boolean;
  /** One for every channel of the file. */
  channels: ChannelLook[];
  /** The channels in the picture, in the order of the file. There is always one. */
  shown: number[];
  /** Those that are or were in the picture, in the order of the file. */
  tried: number[];
  /** The channel whose contrast is set. */
  active: number;
  mixing: NonNullable<View["mixing"]>;
  isSmooth: boolean;
  /** How much of the data one slice shows, in the unit of the file. 0 is a single slice. */
  thickness: number;
  projection: Projection;
  hasCrosshair: boolean;
  /** Whether slices mark the values of the active channel that are outside of its window. */
  hasMarks: boolean;
  volume: VolumeLook;
  isMeasuring: boolean;
  line: MeasuredLine | null;
  /** What is saved with the file about masks. */
  saved: SavedMask[];
  /** How many steps in a second are played. `null` as long as nobody has chosen. */
  speed: number | null;
}

/** A place that somebody points at in a slice. */
export interface Spot {
  /** It may lie between samples, or beside the data. */
  place: Vec3;
  /** The axis across the slice. */
  across: Axis;
  time: number;
}

export type Edit = (state: LensState, file: LensFile) => LensState;

/** So many channels can be in the picture at once. */
export const MOST_CHANNELS = 8;

const clamp = (value: number, low: number, high: number) =>
  Math.min(Math.max(value, low), high);
const inOrder = (channels: number[]) => [...new Set(channels)].sort((a, b) => a - b);
const isSamePlace = (a: Vec3, b: Vec3) => AXES.every((axis) => a[axis] === b[axis]);

/** Applies edits one after the other. */
export const all =
  (...edits: Edit[]): Edit =>
  (state, file) =>
    edits.reduce((present, edit) => edit(present, file), state);

// --- Where one looks ---

export const chooseView =
  (view: LensView | Cover): Edit =>
  (state, { hasDepth, hasMore }) => {
    if (view === "metadata") return { ...state, cover: view };
    if (view === "data") return hasMore ? { ...state, cover: view } : state;
    if (view !== "2d" && !hasDepth) return state;
    return { ...state, view, cover: null };
  };

/** Shows the slices across an axis in 2D. */
export const chooseDirection =
  (across: Axis): Edit =>
  (state, { hasDepth }) =>
    hasDepth ? { ...state, across } : state;

export const setTime =
  (time: number): Edit =>
  (state, { opened }) => {
    const wanted = clamp(Math.round(time), 0, opened.info.times - 1);
    return wanted === state.time ? state : { ...state, time: wanted };
  };

export const stepTime =
  (steps: number): Edit =>
  (state, file) =>
    setTime(state.time + steps)(state, file);

/** Moves the point to a place in the data. */
const movePoint =
  (place: Vec3): Edit =>
  (state, file) => {
    const point = nearestSample(file, place);
    return isSamePlace(point, state.point) ? state : { ...state, point };
  };

/** Chooses the slice across an axis. */
export const setSlice =
  (axis: Axis, slice: number): Edit =>
  (state, file) => {
    const point: Vec3 = [...state.point];
    point[axis] = slice;
    return movePoint(point)(state, file);
  };

export const stepSlice =
  (axis: Axis, steps: number): Edit =>
  (state, file) =>
    setSlice(axis, state.point[axis] + steps)(state, file);

/** Puts the point where somebody has clicked. */
export const putPoint =
  (place: Vec3): Edit =>
  (state, file) => ({ ...movePoint(place)(state, file), isPointSet: true });

/** Takes the cross away. The slices stay. */
export const dropPoint = (): Edit => (state) => ({ ...state, isPointSet: false });

// --- Channels ---

/** Of labels one channel is shown at a time. Otherwise there are at most eight, and the last
 * one stays. */
export const toggleChannel =
  (channel: number): Edit =>
  (state, file) => {
    const { shown, active, tried } = state;
    if (file.isRgb || !state.channels[channel]) return state;
    if (shown.includes(channel)) {
      if (shown.length === 1) return state;
      const left = shown.filter((other) => other !== channel);
      return { ...state, shown: left, active: active === channel ? left[0] : active };
    }
    const withIt = { ...state, tried: inOrder([...tried, channel]) };
    if (file.isLabels) return { ...withIt, shown: [channel], active: channel };
    if (shown.length >= MOST_CHANNELS) return state;
    return {
      ...withIt,
      shown: inOrder([...shown, channel]),
      active: tried.includes(channel) ? active : channel,
    };
  };

/** Forgets which channels were in the picture. For the moment in which the list of all channels
 * opens. */
export const tidyChannels = (): Edit => (state) => ({ ...state, tried: state.shown });

export const chooseActive =
  (channel: number): Edit =>
  (state) =>
    state.shown.includes(channel) ? { ...state, active: channel } : state;

export const setLook =
  (channel: number, look: Partial<ChannelLook>): Edit =>
  (state) => ({
    ...state,
    channels: state.channels.map((present, number) =>
      number === channel ? { ...present, ...look } : present,
    ),
  });

/** Gives a channel a window. The colours of a picture share one. */
const giveWindow =
  (channel: number, look: Pick<ChannelLook, "window" | "isProvisional" | "isChosen">): Edit =>
  (state, file) => {
    const changed = file.isRgb ? state.channels.keys() : [channel];
    return all(...[...changed].map((one) => setLook(one, look)))(state, file);
  };

/** Sets a window by hand. It stays, whatever is found out later. */
export const setWindow = (channel: number, window: DisplayWindow): Edit =>
  giveWindow(channel, { window, isProvisional: false, isChosen: true });

/** Gives a channel a window that nobody has chosen, and that may change again. */
export const followWindow = (
  channel: number,
  window: DisplayWindow | null,
  isProvisional = false,
): Edit => giveWindow(channel, { window, isProvisional, isChosen: false });

/** Whether a channel waits for a window from its samples. */
export const awaitsWindow = ({ channels }: LensState, channel: number): boolean => {
  const look = channels[channel];
  return look !== undefined && (look.window === null || look.isProvisional);
};

/** Gives a channel the window that was found, unless somebody was faster. */
export const findWindow =
  (channel: number, window: DisplayWindow, isProvisional = false): Edit =>
  (state, file) =>
    awaitsWindow(state, channel)
      ? giveWindow(channel, { window, isProvisional, isChosen: false })(state, file)
      : state;

// --- How it is drawn ---

type Drawing = Pick<
  LensState,
  "mixing" | "isSmooth" | "thickness" | "projection" | "hasCrosshair" | "hasMarks"
>;

export const setDrawing =
  (drawing: Partial<Drawing>): Edit =>
  (state) => ({ ...state, ...drawing });

export const setVolume =
  (look: Partial<VolumeLook>): Edit =>
  (state) => ({ ...state, volume: { ...state.volume, ...look } });

export const wholeCut = ({ size }: LensFile): VolumeLook["cut"] =>
  AXES.map((axis): Vec2 => [0, size[axis] - 1]) as VolumeLook["cut"];

export const isCut = ({ volume }: LensState, { size }: LensFile): boolean =>
  volume.cut.some(([first, last], axis) => first > 0 || last < size[axis] - 1);

/** Leaves the samples from one to another, whichever is the first. */
export const setCut =
  (axis: Axis, [one, other]: Vec2): Edit =>
  (state, file) => {
    const within = (sample: number) => clamp(Math.round(sample), 0, file.size[axis] - 1);
    const range: Vec2 = [within(Math.min(one, other)), within(Math.max(one, other))];
    const cut = state.volume.cut.map((present, number) =>
      number === axis ? range : present,
    ) as VolumeLook["cut"];
    return setVolume({ cut })(state, file);
  };

export const resetCut = (): Edit => (state, file) =>
  setVolume({ cut: wholeCut(file) })(state, file);

export const setSpeed =
  (speed: number): Edit =>
  (state) => ({ ...state, speed });

// --- Measuring ---

/** Switching it off takes the line away. */
export const setMeasuring =
  (isMeasuring: boolean): Edit =>
  (state) => ({ ...state, isMeasuring, line: isMeasuring ? state.line : null });

/** Whether a line has one end in the slice of a spot, at its time, and waits for the other. */
export const isBegunAt = (
  line: MeasuredLine | null,
  { place, across, time }: Spot,
): line is MeasuredLine =>
  line !== null &&
  !line.isDone &&
  line.across === across &&
  line.slice === sampleAt(place[across]) &&
  line.time === time;

/** Sets one end of a line, then the other. A complete line makes way for a new one, and so does
 * one that was begun in another slice. */
export const setEnd =
  (spot: Spot): Edit =>
  (state) => {
    const { line } = state;
    const { place, across, time } = spot;
    return {
      ...state,
      line: isBegunAt(line, spot)
        ? { ...line, to: place, isDone: true }
        : { from: place, to: place, isDone: false, across, slice: sampleAt(place[across]), time },
    };
  };

/** Moves the end that has not been set. */
export const moveEnd =
  (spot: Spot): Edit =>
  (state) =>
    isBegunAt(state.line, spot) ? { ...state, line: { ...state.line, to: spot.place } } : state;

// --- From file to file ---

/** Whether everything that was set for one file can be used for the other. */
export const isSameKind = (a: LensFile, b: LensFile): boolean =>
  isSameGrid(a, b) &&
  a.isLabels === b.isLabels &&
  a.isRgb === b.isRgb &&
  a.opened.info.times === b.opened.info.times &&
  a.opened.info.channels.length === b.opened.info.channels.length;

/** What two files with their samples at the same places have in common: what is looked at, and
 * from where. A file without time, such as a segmentation, leaves the time of the next one. */
export const continueFrom =
  (before: { state: LensState; file: LensFile }): Edit =>
  (state, file) => {
    if (!isSameGrid(before.file, file)) return state;
    const { view, cover, across, point, isPointSet, volume } = before.state;
    const time = before.file.opened.info.times > 1 ? before.state.time : state.time;
    const seen = { ...state, view, cover: null, across, point, isPointSet };
    // Not every file has more than pictures.
    const covering = cover === null ? [] : [chooseView(cover)];
    return all(setTime(time), setVolume({ cut: volume.cut }), ...covering)(seen, file);
  };

/** The next picture of a plate is seen as the last one: with its channels, their colors and
 * windows, and at the same place, if its samples lie in the same way. What was measured stays in
 * its well. */
export const continueInPlate =
  (before: { state: LensState; file: LensFile }): Edit =>
  (first, file) => {
    const last = before.state;
    const { across, point, isPointSet, volume } = isSameShape(before.file, file) ? last : first;
    const seen: LensState = {
      ...last,
      view: file.hasDepth ? last.view : "2d",
      across,
      point,
      isPointSet,
      volume: { ...last.volume, cut: volume.cut },
      line: null,
    };
    return setTime(last.time)(seen, file);
  };
