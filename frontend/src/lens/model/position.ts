/** Where one is in the data: slices, time and thickness, and what they are called. */
import type { Vec2, Vec3 } from "../engine/protocol";
import { digitsFor, fixed, plain } from "./numbers";
import { placeName } from "./plate";
import {
  AXES,
  distance,
  sampleAt,
  type Axis,
  type LensFile,
  type SliceDirection,
} from "./source";
import type { LensState, MeasuredLine } from "./state";
import { slicesIn } from "./view";

/** The directions in which one can go through the slices in the present view. */
export const steppable = (
  { directions, size }: LensFile,
  { view, across }: LensState,
): SliceDirection[] => {
  if (view === "volume") return [];
  return directions.filter(({ axis }) => size[axis] > 1 && (view === "slices" || axis === across));
};

/** The slices that a picture stands for, counted from 1: `41–48`. Nothing if it is one. */
export const slicesText = ([first, count]: Vec2): string | null =>
  count > 1 ? `${first + 1}–${first + count}` : null;

/** The time since the first time point: `8.8 s`, or `1:08.80` in a video of more than a minute. */
export const timeText = ({ opened }: LensFile, time: number): string | null => {
  const { info, moments, units } = opened;
  if (!info.timeAxis || !units.time) return null;
  const { step } = info.timeAxis;
  const since = moments ? moments[time] - moments[0] : time * step;
  const least = digitsFor(step);
  if (info.isFilm) {
    // `step` may be the mean of very different ones.
    const digits = Math.max(least, 2);
    // Rounded first, or there would be a second 60.
    const rounded = Number(since.toFixed(digits));
    const minutes = Math.floor(rounded / 60);
    const seconds = fixed(rounded - minutes * 60, digits);
    return minutes ? `${minutes}:${seconds.padStart(digits + 3, "0")}` : `${seconds} ${units.time}`;
  }
  // The digits that the step has itself, but at most two more than tell two points apart.
  const written = step.toFixed(least + 2).replace(/0+$/, "");
  const digits = written.length - written.indexOf(".") - 1;
  return `${fixed(since, digits)} ${units.time}`;
};

/** The words that stand in for a unit have a plural. */
const SINGLE = new Map([
  ["voxels", "voxel"],
  ["units", "unit"],
]);

export const lengthText = ({ opened }: LensFile, length: number): string => {
  const { length: unit } = opened.units;
  const number = plain(length, 4);
  return `${number} ${number === "1" ? (SINGLE.get(unit) ?? unit) : unit}`;
};

/** The length of a measured line. From one plane to another nobody knows it, if the file does not
 * say how far apart they are. */
export const measuredText = (
  file: LensFile,
  { from, to }: Pick<MeasuredLine, "from" | "to">,
): string => {
  const end: Vec3 = [...to];
  for (const axis of file.guessed) {
    if (sampleAt(from[axis]) !== sampleAt(to[axis])) return "Unknown length";
    end[axis] = from[axis];
  }
  return lengthText(file, distance(file, from, end));
};

/** How many slices of the file are shown as one. With three directions on the stage this is the
 * number in the one where they are closest. */
const slicesInOne = (file: LensFile, state: LensState): number => {
  const slices = slicesIn(file, state.thickness);
  return Math.max(1, ...steppable(file, state).map(({ axis }) => slices[axis]));
};

/** One slice, a length, or a number of slices where lengths have no meaning. */
export const thicknessText = (file: LensFile, state: LensState): string => {
  const count = slicesInOne(file, state);
  if (count === 1) return "1 slice";
  const hasLength = file.isCalibrated && file.guessed.length === 0;
  return hasLength ? lengthText(file, state.thickness) : `${count} slices`;
};

/** The line on which the thickness is chosen: one step for every slice in 2D, and for the
 * closest slices where three directions are on the stage. */
export const thicknessLine = (
  { size, spacing }: LensFile,
  { view, across }: LensState,
): { step: number; steps: number } => {
  if (view === "2d") return { step: spacing[across], steps: size[across] };
  const step = Math.min(...spacing);
  const longest = Math.max(...AXES.map((axis) => size[axis] * spacing[axis]));
  return { step, steps: Math.round(longest / step) };
};

/** Whether slices of this thickness are made of several slices of the file. */
export const isThick = (file: LensFile, state: LensState): boolean => slicesInOne(file, state) > 1;

/** The name of a tile for a screen reader: `Axial, slice 43 of 96`. While its slices are played there
 * is no number, or each of them would be said. */
export const tileName = (
  file: LensFile,
  { slice, axis }: SliceDirection,
  { point }: LensState,
  isPlaying = false,
): string => {
  if (file.size[axis] < 2) return slice;
  if (isPlaying) return `${slice}, playing`;
  return `${slice}, slice ${point[axis] + 1} of ${file.size[axis]}`;
};

/** Tells a saved picture from the others of the file: `axial-43-time-4`, or `a3-field-2` in a
 * plate. `image` is the path of the one that is open in a store that holds several. A video goes
 * through some `steps` of time or of an axis, and these take the place of the one. */
export const pictureName = (
  file: LensFile,
  state: LensState,
  image: string,
  moving?: { course: "time" | Axis; steps: string },
): string => {
  const { view, point, time } = state;
  const at = (course: "time" | Axis, step: number) =>
    course === moving?.course ? moving.steps : String(step + 1);
  const { images, info } = file.opened;
  const parts = steppable(file, state).map(({ axis, slice }) => `${slice}-${at(axis, point[axis])}`);
  // Several may have the same name, or none.
  const number = images.findIndex(({ path }) => path === image) + 1;
  if (images.length > 1 && number > 0) parts.unshift(`picture-${number}`);
  if (file.plate) parts.unshift(placeName(file.plate, image).replace(/[^\p{L}\p{N}]+/gu, "-"));
  if (view === "volume") parts.push("volume");
  if (info.times > 1) parts.push(`time-${at("time", time)}`);
  return parts.join("-").toLowerCase() || "view";
};

/** What is said after a key has moved a slice. */
export const sliceSpoken = ({ size }: LensFile, axis: Axis, slice: number): string =>
  `Slice ${slice + 1} of ${size[axis]}`;
export const timeSpoken = ({ opened }: LensFile, time: number): string =>
  `Time ${time + 1} of ${opened.info.times}`;
