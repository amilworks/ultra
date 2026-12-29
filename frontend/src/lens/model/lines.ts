/** How the lines of the panel lie on values: sliders, and the histogram. */
import type { DisplayWindow } from "../engine/protocol";
import { partOf, thresholdChannel, valueWith, widthOf, windowStep } from "./contrast";
import { roundStep, toStep } from "./numbers";
import { isWhole, type LensFile } from "./source";
import type { LensState, Threshold } from "./state";

export interface ValueLine {
  min: number;
  max: number;
  step: number;
}

/** A line over values of a channel. Its steps are round, too small to be seen, and whole where
 * the file has whole numbers. Both ends are steps, too, so that the ones between them are round. */
export const lineOver = (file: LensFile, channel: number, range: DisplayWindow): ValueLine => {
  const step = Math.max(windowStep(file, channel, range), roundStep(widthOf(range), 200));
  return {
    min: toStep(Math.floor(range.low / step) * step, step),
    max: toStep(Math.ceil(range.high / step) * step, step),
    step,
  };
};

/** The bars for samples that were counted in equal parts of a range. Whole numbers do not spread
 * evenly over such parts, which would look like a comb. So a bar is as high as one number counts
 * on average, and where the parts are finer than numbers each number has a bar of its own. */
export const barsOver = (
  file: LensFile,
  channel: number,
  { low, high }: DisplayWindow,
  counts: number[],
): { counts: number[]; from: number; to: number } | null => {
  if (!isWhole(file, channel)) return { counts, from: low, to: high };
  const parts = counts.length;
  const [first, last] = [Math.ceil(low), Math.floor(high)];
  // Between two whole numbers there are no samples.
  if (first > last) return null;
  if (high - low < parts) {
    const countOf = (value: number) =>
      counts[Math.min(Math.floor(((value - low) / (high - low)) * parts), parts - 1)];
    const bars = Array.from({ length: last - first + 1 }, (_, n) => countOf(first + n));
    return { counts: bars, from: first - 0.5, to: last + 0.5 };
  }
  /** The first whole number of a part. The last part has the last one as well. */
  const start = (part: number) =>
    part === parts ? last + 1 : Math.ceil(low + ((high - low) * part) / parts);
  const bars = counts.map((count, part) => count / (start(part + 1) - start(part)));
  return { counts: bars, from: low, to: high };
};

/** From one power of ten to the next. */
const FACTOR_STEPS = 20;

/** The factor at a step of a line on which twice as much is as far as half as much. Step 0 is
 * once. */
export const factorAt = (step: number): number =>
  Number((10 ** (step / FACTOR_STEPS)).toPrecision(2));

/** The step nearest to a factor. */
export const stepOf = (factor: number): number => Math.round(Math.log10(factor) * FACTOR_STEPS);

/** The line on which a threshold is set, and where on it the threshold is. While one channel is
 * shown it runs over the window in the values of the file, and else over the brightness. */
export const thresholdLine = (
  file: LensFile,
  state: LensState,
  threshold: Threshold,
): ValueLine & { channel: number | null; value: number } => {
  const channel = thresholdChannel(file, state);
  const part = partOf(state, threshold);
  const look = channel === null ? undefined : state.channels[channel];
  if (channel === null || !look?.window) {
    return { channel: null, value: part, min: 0, max: 1, step: 0.01 };
  }
  const isItsOwn = "channel" in threshold && threshold.channel === channel;
  const { low, high } = look.window;
  // Beyond the window all values look like its end. So that is where the threshold is.
  const value = isItsOwn
    ? Math.min(Math.max(threshold.value, low), high)
    : valueWith(look, part);
  return {
    channel,
    value: isWhole(file, channel) ? Math.round(value) : value,
    ...lineOver(file, channel, look.window),
  };
};
