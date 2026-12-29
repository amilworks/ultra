/** Windows: which values are shown darkest and brightest. Everything here is in the values of
 * the file. */
import type { ChannelReport, Contrast, DisplayWindow, Vec2 } from "../engine/protocol";
import type { ChannelLook, LensState, Threshold } from "./state";
import { roundStep, toStep } from "./numbers";
import { EDGE, isWhole, type LensFile } from "./source";

/** What has been found out about the samples of a channel. */
export interface ChannelFindings {
  /** The window that a look at samples from the whole file gave. */
  auto: DisplayWindow | null;
  /** The smallest and the largest sample seen so far. */
  seen: DisplayWindow | null;
  /** Whether that look has found no difference. Then `auto` is what was seen so far, and grows with
   * it. As long as that has no difference either, it is the whole range of the type. */
  isFlat: boolean;
  /** Where that look has found something, and what is at the outer faces of the data. `null` until
   * it is over. */
  places: Pick<Contrast, "middle" | "outside"> | null;
  /** Whether the samples look like labels. `null` until such a look has told it. */
  looksLikeLabels: boolean | null;
  /** Only in a plate: the smallest window that holds those of all pictures that have been open. */
  wells: DisplayWindow | null;
}

export const NOTHING_FOUND: ChannelFindings = {
  auto: null,
  seen: null,
  isFlat: false,
  places: null,
  looksLikeLabels: null,
  wells: null,
};

const ofLevel = (level: number, width: number): DisplayWindow => ({
  low: level - width / 2,
  high: level + width / 2,
});

/** The windows in which CT is read. */
export const CT_WINDOWS = [
  { name: "Brain", window: ofLevel(40, 80) },
  { name: "Subdural", window: ofLevel(80, 200) },
  { name: "Stroke", window: ofLevel(35, 8) },
  { name: "Soft tissue", window: ofLevel(40, 400) },
  { name: "Posterior fossa", window: ofLevel(40, 120) },
  { name: "Bone", window: ofLevel(600, 2800) },
  { name: "Lung", window: ofLevel(-600, 1500) },
] as const;

export const BRAIN: DisplayWindow = CT_WINDOWS[0].window;

/** Whether the lowest sample is where CT has it: air at −1000, or what a scanner writes outside
 * of its circle, down to −3024. Functional MR often goes down to −500, and the phases of MR to
 * −4096. */
const isAirOfCt = (low: number): boolean => low >= -3100 && low <= -900;

export const offersCtWindows = (file: LensFile, { seen }: ChannelFindings): boolean =>
  file.isPatient && seen !== null && isAirOfCt(seen.low);

/** Whether samples can only come from CT. This chooses the first window and nothing else. A scan
 * that was resampled has broken numbers. So have many pictures of functional MR, and some of their
 * samples may lie as low. But only in CT there is so much air that the window begins there. */
export const isSurelyCt = (
  file: LensFile,
  channel: number,
  [low, high]: Vec2,
  found: DisplayWindow | null,
): boolean =>
  file.isPatient &&
  isAirOfCt(low) &&
  high >= 300 &&
  high <= 32_000 &&
  (isWhole(file, channel) || (found !== null && isAirOfCt(found.low)));

/** The smallest range that holds both. */
export const hullOf = (one: DisplayWindow, other: DisplayWindow): DisplayWindow =>
  other.low >= one.low && other.high <= one.high
    ? one
    : { low: Math.min(one.low, other.low), high: Math.max(one.high, other.high) };

/** The same, where one of them may not be known. */
export const widened = (
  seen: DisplayWindow | null,
  range: DisplayWindow | null,
): DisplayWindow | null => (seen && range ? hullOf(seen, range) : (seen ?? range));

/** The window that the colours of a picture share. It holds the windows of all three, and is not
 * known before they are. */
export const commonWindow = (windows: (DisplayWindow | null)[]): DisplayWindow | null =>
  windows.reduce((common, window) => common && window && hullOf(common, window));

/** The smallest and the largest number that a type can hold. Of floats that would be no use. By
 * custom they run from 0 to 1. */
export const limitsOf = (dataType: string): Vec2 => {
  const [, unsigned, bits] = /^(u?)int(\d+)$/.exec(dataType) ?? [];
  if (!bits) return [0, 1];
  return unsigned ? [0, 2 ** +bits - 1] : [-(2 ** (+bits - 1)), 2 ** (+bits - 1) - 1];
};

/** A window for samples without any difference: the whole range of their type. */
export const wholeRange = ({ opened }: LensFile, channel: number): DisplayWindow => {
  const { slope, intercept } = opened.info.channels[channel].scale;
  const [one, other] = limitsOf(opened.dataType).map((code) => slope * code + intercept);
  return { low: Math.min(one, other), high: Math.max(one, other) };
};

export type NamedWindow = {
  name: string;
  /** `null` if it has to be found first. */
  window: DisplayWindow | null;
};

/** The window that the file names. Colours of 8 bits without one are stored the way they are meant
 * to be seen, and other programs show them so: with all that 8 bits hold. The engine gives this
 * window to channels that are such a picture. */
const windowInFile = (file: LensFile, channel: number): DisplayWindow | null => {
  const { info, channels, view } = file.opened;
  if (!file.isRgb) return channels[channel].window;
  const named = commonWindow(view.channels.map((color) => info.channels[color.channel].window));
  return named ?? (info.voxel === "u8" ? wholeRange(file, channel) : null);
};

/** Whether what is on screen can give a window. The windows of CT say the same for every scan, so
 * CT has those instead. Before anything of a scan was seen, nobody knows whether it is CT. */
const offersInView = (file: LensFile, found: ChannelFindings): boolean =>
  !file.isPatient || (found.seen !== null && !offersCtWindows(file, found));

/** The window that all wells of a plate have for as long as nobody has chosen another one. */
export const ALL_WELLS = "All wells";

/** The windows on offer. */
export const namedWindows = (
  file: LensFile,
  channel: number,
  found: ChannelFindings,
  /** What the samples on screen have given, if somebody has asked. */
  inView: DisplayWindow | null,
): NamedWindow[] => {
  const inFile = windowInFile(file, channel);
  return [
    ...(found.wells ? [{ name: ALL_WELLS, window: found.wells }] : []),
    { name: "Auto", window: found.auto },
    { name: "Full", window: found.seen },
    ...(offersInView(file, found) ? [{ name: "In view", window: inView }] : []),
    ...(inFile ? [{ name: "As in the file", window: inFile }] : []),
    ...(offersCtWindows(file, found) ? CT_WINDOWS : []),
  ];
};

/** Such a window is a threshold: what is below it is dark, and what is above it bright. */
export const hasNoWidth = (window: DisplayWindow | null): boolean =>
  window !== null && window.low === window.high;

/** Whether two windows show the same. */
export const isSameWindow = (a: DisplayWindow | null, b: DisplayWindow | null): boolean => {
  if (!a || !b) return false;
  const nearly = 1e-6 * widthOf(a);
  return Math.abs(a.low - b.low) <= nearly && Math.abs(a.high - b.high) <= nearly;
};

/** Moves one end of a window. If it is moved past the other end, the other one goes along. */
export const withDarkest = ({ high }: DisplayWindow, low: number): DisplayWindow => ({
  low,
  high: Math.max(low, high),
});
export const withBrightest = ({ low }: DisplayWindow, high: number): DisplayWindow => ({
  low: Math.min(low, high),
  high,
});

export const levelOf = ({ low, high }: DisplayWindow): number => (low + high) / 2;
export const widthOf = ({ low, high }: DisplayWindow): number => high - low;
export const withLevel = (window: DisplayWindow, level: number): DisplayWindow =>
  ofLevel(level, widthOf(window));
export const withWidth = (window: DisplayWindow, width: number): DisplayWindow =>
  ofLevel(levelOf(window), Math.max(width, 0));

/** The steps in which a window is set by hand: 1 where the file has whole numbers, else a round
 * part of the window, or of its value if it has no width. */
export const windowStep = (file: LensFile, channel: number, window: DisplayWindow): number =>
  isWhole(file, channel) ? 1 : roundStep(widthOf(window) || Math.abs(window.low), 200);

/** The nearest window that could be set by hand. */
export const inSteps = (file: LensFile, channel: number, window: DisplayWindow): DisplayWindow => {
  const step = windowStep(file, channel, window);
  return { low: toStep(window.low, step), high: toStep(window.high, step) };
};

/** By how much a drag of one pixel changes a window, as a part of its width. */
const DRAG = 1 / 200;
/** The least width that a drag takes as its measure, as a part of all values seen. Without it a
 * very narrow window could not be opened again. */
const LEAST = 1 / 500;

/** What a drag over the picture makes of a window: right is wider, up is brighter. */
export const draggedWindow = (
  window: DisplayWindow,
  seen: DisplayWindow | null,
  { right, up }: { right: number; up: number },
): DisplayWindow => {
  const all = (seen && widthOf(seen)) || Math.abs(levelOf(window)) || 1;
  const least = all * LEAST;
  const measure = Math.max(widthOf(window), least);
  const width = Math.max(measure * Math.exp(right * DRAG), least);
  // Brighter means that a lower value is already bright.
  return ofLevel(levelOf(window) - up * measure * DRAG, width);
};

/** The values the line of the histogram reaches over: the window and half its width on either
 * side, as far as there are samples. */
export const lineAround = (window: DisplayWindow, seen: DisplayWindow | null): DisplayWindow => {
  const room = widthOf(window) / 2 || (seen && widthOf(seen) / 2) || 0.5;
  const wanted = { low: window.low - room, high: window.high + room };
  if (!seen) return wanted;
  const line = {
    low: Math.min(window.low, Math.max(wanted.low, seen.low)),
    high: Math.max(window.high, Math.min(wanted.high, seen.high)),
  };
  // Where all samples have one value there would be no line.
  return widthOf(line) > 0 ? line : wanted;
};

// --- Thresholds of a volume ---

/** The ways to draw a volume that have a threshold, and what the panel calls it. */
export const THRESHOLDS = {
  composite: { of: "floor", label: "Hide below" },
  surface: { of: "surface", label: "Surface at" },
} as const;

/** The brightness of a value, from 0 to 1. `docs/picture.md`, Tone. */
export const brightness = ({ window, gamma, invert }: ChannelLook, value: number): number => {
  if (!window) return 0;
  const { low, high } = window;
  const part = high > low ? Math.min(Math.max((value - low) / (high - low), 0), 1) : +(value > low);
  const toned = part ** (1 / gamma);
  return invert ? 1 - toned : toned;
};

/** The value with a certain brightness. */
export const valueWith = ({ window, gamma, invert }: ChannelLook, part: number): number => {
  if (!window) return 0;
  const toned = invert ? 1 - part : part;
  return window.low + widthOf(window) * toned ** gamma;
};

/** The channel whose values a threshold is set in. The three colours of a picture count as one,
 * because they share a window. With several channels, or a negative one, there is none: then it is
 * a part of the brightness. */
export const thresholdChannel = (
  { isRgb }: LensFile,
  { shown, channels }: LensState,
): number | null => {
  const [channel] = shown;
  const { window, invert } = channels[channel];
  return (isRgb || shown.length === 1) && window && !invert ? channel : null;
};

/** A threshold as a part of the way from the darkest to the brightest value. */
export const partOf = ({ channels }: LensState, threshold: Threshold): number =>
  "part" in threshold
    ? threshold.part
    : brightness(channels[threshold.channel], threshold.value);

/** The engine hides nothing that is brighter than this. `engine/docs/picture.md`, Settings. */
const HIDDEN = 0.999;

/** The threshold of a volume as the engine takes it, from 0 to 1. A surface always lies a little
 * above 0: whatever is darker than the window has that brightness, too, and would be part of it. */
export const thresholdIn = (state: LensState, mode: keyof typeof THRESHOLDS): number => {
  const part = partOf(state, state.volume[THRESHOLDS[mode].of]);
  return mode === "surface" ? Math.max(part, 2 * EDGE) : Math.min(part, HIDDEN);
};

/** The brightness that no sample goes beyond, by the smallest and the largest value of each
 * channel. `null` as long as it is not known. */
export const mostBrightness = (
  { channels }: LensState,
  parts: ChannelReport[],
): number | null => {
  const ends = parts.flatMap(({ channel, range }) =>
    (range ?? []).map((value) => ({ look: channels[channel], value })),
  );
  if (ends.length === 0 || ends.some(({ look }) => !look.window)) return null;
  return Math.max(...ends.map(({ look, value }) => brightness(look, value)));
};
