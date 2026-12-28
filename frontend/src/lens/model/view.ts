/** What the engine is asked to show. */
import type { Vec2, Vec3, View } from "../engine/protocol";
import type { Course } from "./course";
import { AXES, type LensFile } from "./source";
import { hasNoWidth, thresholdIn } from "./contrast";
import { asDrawn, hasMask } from "./mask";
import type { LensState } from "./state";

export type Convention = NonNullable<View["convention"]>;

/** How many slices across x, y and z are shown as one. The length is the same in all
 * directions, and there is always at least one slice. A half goes up, whatever rounding makes
 * of it: 0.7 / 0.2 is 3.4999999999999996. */
export const slicesIn = ({ size, spacing }: LensFile, thickness: number): Vec3 =>
  AXES.map((axis) =>
    Math.min(Math.max(Math.round(thickness / spacing[axis] + 1e-6), 1), size[axis]),
  ) as Vec3;

/** What is gone through step by step at the moment, and how long each step is meant to be seen. A
 * video has no such time: it takes every picture in full, however long that needs. */
export interface Going {
  course: Course;
  stepMs: number | null;
}

export const toView = (
  file: LensFile,
  wanted: LensState,
  convention: Convention,
  going: Going | null = null,
): View => {
  const { size, isRgb, opened } = file;
  const { course, stepMs } = going ?? { course: null, stepMs: null };
  const state = asDrawn(file, wanted);
  const { channels, shown, active, volume } = state;
  const hasMarks = state.hasMarks && !hasNoWidth(channels[active].window);
  /** One channel at a time: nobody could tell of two of them whose marks they are. */
  const marksOf = (channel: number) =>
    hasMarks && (isRgb || channel === active) ? { marks: true } : {};
  return {
    time: state.time,
    focus: state.point,
    channels: isRgb
      ? opened.view.channels.map((color) => ({
          ...color,
          window: channels[color.channel].window,
          ...marksOf(color.channel),
        }))
      : shown.map((channel) => {
          const { window, gamma, invert, color } = channels[channel];
          return { channel, window, gamma, invert, color, ...marksOf(channel) };
        }),
    mixing: state.mixing,
    interpolation: state.isSmooth ? "linear" : "nearest",
    convention,
    slab: { slices: slicesIn(file, state.thickness), projection: state.projection },
    sliceDetail: volume.isFullDetail ? "full" : "screen",
    volume: {
      mode: volume.mode,
      density: volume.density,
      floor: thresholdIn(state, "composite"),
      surface: thresholdIn(state, "surface"),
      lighting: volume.light,
      clip: volume.cut.map(
        ([first, last], axis): Vec2 => [first / size[axis], (last + 1) / size[axis]],
      ) as [Vec2, Vec2, Vec2],
      cutFaces: true,
      // The small volume beside three slices does not load as much as a large one.
      detail: state.view === "volume" && volume.isFullDetail ? "full" : "screen",
      interpolation: hasMask(state) ? "nearest" : "linear",
    },
    crosshair: state.view === "slices" && state.hasCrosshair,
    playing: course === null || course === "time" ? course : (["x", "y", "z"] as const)[course],
    stepMs,
  };
};
