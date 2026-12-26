/** What a video can show, how long it lasts, and what it is called. */
import { speedOf, stepsAlong, type Course } from "./course";
import { grouped } from "./numbers";
import { pictureName, steppable } from "./position";
import type { LensFile } from "./source";
import type { LensState } from "./state";
import { TURN } from "./turn";

/** What goes on in a video: the steps along a course, or one turn of a volume. */
export interface Plan {
  course: Course | "turn";
  /** Both are in the video. Counted from 0. */
  first: number;
  last: number;
  /** Pictures in a second. */
  rate: number;
  label: string;
}

/** One for everything that can move in the present view, from its beginning to its end. */
export const plansFor = (file: LensFile, state: LensState): Plan[] => {
  const along = (course: Course, label: string): Plan => ({
    course,
    first: 0,
    last: stepsAlong(file, course) - 1,
    rate: speedOf(file, state, course),
    label,
  });
  const { view } = state;
  const turn: Plan = {
    course: "turn",
    first: 0,
    last: TURN.pictures - 1,
    rate: TURN.rate,
    label: "Turn",
  };
  return [
    ...steppable(file, state).map(({ axis, slider }) =>
      along(axis, view === "2d" ? "Slice" : slider),
    ),
    ...(file.opened.info.times > 1 ? [along("time", "Time")] : []),
    ...(view === "volume" ? [turn] : []),
  ];
};

export const countOf = ({ first, last }: Plan): number => last - first + 1;

/** `9.6 s`, `2 min 5 s`. */
const lasting = (seconds: number): string => {
  if (seconds < 10) return `${Number(seconds.toFixed(1))} s`;
  const whole = Math.round(seconds);
  const [minutes, rest] = [Math.floor(whole / 60), whole % 60];
  return [minutes > 0 && `${minutes} min`, rest > 0 && `${rest} s`].filter(Boolean).join(" ");
};

/** `96 slices · 9.6 s`. */
export const planText = (plan: Plan): string => {
  const count = countOf(plan);
  const seconds = lasting(count / plan.rate);
  if (plan.course === "turn") return `One turn · ${seconds}`;
  const step = plan.course === "time" ? "time point" : "slice";
  return `${grouped(count)} ${step}${count === 1 ? "" : "s"} · ${seconds}`;
};

/** `done` pictures are in the video, and the next one is being made. */
export const progressText = (plan: Plan, done: number): string => {
  const count = countOf(plan);
  return `Picture ${grouped(Math.min(done + 1, count))} of ${grouped(count)}`;
};

/** Tells a saved video from the others of the file: `axial-1-96-time-4`. */
export const videoName = (
  file: LensFile,
  state: LensState,
  image: string,
  { course, first, last }: Plan,
): string =>
  course === "turn"
    ? `${pictureName(file, state, image)}-turn`
    : pictureName(file, state, image, { course, steps: `${first + 1}-${last + 1}` });
