/** What a picture can go through step by step: the time points, or the slices across an axis. The
 * stage plays it, and a video is made of it. */
import type { Report } from "../engine/protocol";
import { sliceSpoken, steppable, timeSpoken } from "./position";
import type { Axis, LensFile } from "./source";
import { setSlice, setTime, type Edit, type LensState } from "./state";

export type Course = "time" | Axis;

/** Those of the present view, in the order of their sliders. */
export const coursesIn = (file: LensFile, state: LensState): Course[] => [
  ...steppable(file, state).map(({ axis }) => axis),
  ...(file.opened.info.times > 1 ? (["time"] as const) : []),
];

/** How many steps there are along one. */
export const stepsAlong = ({ size, opened }: LensFile, course: Course): number =>
  course === "time" ? opened.info.times : size[course];

/** The step that has been chosen. */
export const stepIn = ({ time, point }: LensState, course: Course): number =>
  course === "time" ? time : point[course];

/** The step that is on screen. */
export const stepOn = ({ time, slices }: Report["shown"], course: Course): number =>
  course === "time" ? time : slices[course];

export const goTo = (course: Course, step: number): Edit =>
  course === "time" ? setTime(step) : setSlice(course, step);

export const stepSpoken = (file: LensFile, course: Course, step: number): string =>
  course === "time" ? timeSpoken(file, step) : sliceSpoken(file, course, step);

// --- How fast ---

/** Steps in a second. */
const SPEEDS = [2, 5, 10, 20, 30];
/** Until somebody chooses, no more than this, */
const FIRST = 10;
/** and so slow that a few steps last at least this long. */
const SHORTEST_S = 2;
/** What a file says about time counts if so many of its steps were taken in a second. Fewer are no
 * movement, and more are not seen. */
const WATCHABLE = [5, 30];
/** A video is meant to be watched. */
const FILMED = [1, 60];
/** The units in which files give a step in time, in seconds. */
const SECONDS: Record<string, number> = { µs: 1e-6, ms: 1e-3, s: 1, min: 60 };

/** How many steps were taken in a second, if that can be watched. */
export const realSpeed = ({ opened }: LensFile, course: Course): number | null => {
  const { timeAxis } = opened.info;
  const unit = SECONDS[opened.units.time ?? ""];
  if (course !== "time" || !timeAxis || !unit) return null;
  const speed = 1 / (timeAxis.step * unit);
  const [slowest, fastest] = opened.info.isFilm ? FILMED : WATCHABLE;
  // A step of 0.0333 s is meant to be one of 30 in a second.
  return speed >= slowest * 0.99 && speed <= fastest * 1.01 ? speed : null;
};

/** The speed that somebody has chosen, or else the one of the file, or one that suits the number of
 * steps. */
export const speedOf = (file: LensFile, { speed }: LensState, course: Course): number => {
  const suiting = Math.min(FIRST, Math.max(stepsAlong(file, course) / SHORTEST_S, SPEEDS[0]));
  return (
    speed ??
    realSpeed(file, course) ??
    Math.max(...SPEEDS.filter((each) => each <= suiting))
  );
};

/** How long a step stays on screen, in milliseconds. In real time that is what the file says, also if
 * its steps are not all alike. After the last one the time begins again, so nobody knows. */
export const pauseAfter = (
  file: LensFile,
  state: LensState,
  course: Course,
  step: number,
): number => {
  const { moments, units } = file.opened;
  const speed = speedOf(file, state, course);
  const next = moments?.[step + 1];
  if (!moments || next === undefined || speed !== realSpeed(file, course)) return 1000 / speed;
  return (next - moments[step]) * (SECONDS[units.time ?? ""] ?? 1) * 1000;
};

/** Those on offer, from slow to fast. */
export const speedsFor = (file: LensFile, state: LensState, course: Course): number[] => {
  const real = realSpeed(file, course);
  const present = speedOf(file, state, course);
  const special = real ? [real, present] : [present];
  // Two that nobody can tell apart are one. Chosen as real time, 30.03 per second is the speed of
  // the slices, too, and it is written like 30.
  const others = SPEEDS.filter((each) => special.every((one) => Math.abs(each / one - 1) > 0.02));
  return [...new Set([...others, ...special])].sort((a, b) => a - b);
};

export const speedText = (file: LensFile, course: Course, speed: number): string =>
  speed === realSpeed(file, course) ? "Real time" : `${Number(speed.toPrecision(3))} per second`;
