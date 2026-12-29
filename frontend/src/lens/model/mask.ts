/** Masks: a channel of which only what lies above a threshold is seen, all of it equally bright. */
import type { DisplayWindow } from "../engine/protocol";
import { limitsOf } from "./contrast";
import { savedFor, type SavedMask } from "./savedMasks";
import type { LensFile } from "./source";
import { setLook, type ChannelLook, type Edit, type LensState } from "./state";

/** Whether a channel can be a mask. Stored numbers are compared, and where values fall while those
 * rise, above would be below. */
export const canBeMask = ({ opened, hasContrast, isRgb }: LensFile, channel: number): boolean =>
  hasContrast && !isRgb && opened.info.channels[channel].scale.slope > 0;

const isFloat = ({ opened }: LensFile): boolean => opened.dataType.startsWith("float");

/** The stored number that a threshold stands for: the largest one that is not above it. For whole
 * numbers it may be one less than the type has. Then everything belongs to the mask. */
export const codeOf = (file: LensFile, channel: number, value: number): number => {
  const { slope, intercept } = file.opened.info.channels[channel].scale;
  const code = (value - intercept) / slope;
  if (isFloat(file)) return file.opened.dataType === "float64" ? code : Math.fround(code);
  // From a stored number to its value and back, the last digits may be lost.
  const near = Math.round(code);
  const isNear = Math.abs(code - near) <= Math.max(1e-6, Math.abs(code) * 1e-12);
  const [least, most] = limitsOf(file.opened.dataType);
  const lowest = Math.max(least - 1, Number.MIN_SAFE_INTEGER);
  const highest = Math.min(most, Number.MAX_SAFE_INTEGER);
  return Math.min(Math.max(isNear ? near : Math.floor(code), lowest), highest);
};

export const valueOf = ({ opened }: LensFile, channel: number, code: number): number => {
  const { slope, intercept } = opened.info.channels[channel].scale;
  return slope * code + intercept;
};

/** The window that shows a mask. The engine takes one without width for a threshold:
 * `engine/docs/picture.md`, Thresholds. It lies between a stored number and the next one, so that
 * rounding does not decide about the samples that have this number. */
export const maskWindow = (file: LensFile, channel: number, threshold: number): DisplayWindow => {
  const code = codeOf(file, channel, threshold);
  const drawn = Math.fround(code);
  const edge = isFloat(file) ? drawn + Math.abs(drawn) * 2 ** -26 : code + 0.5;
  const value = valueOf(file, channel, edge);
  return { low: value, high: value };
};

/** The threshold of a channel, as a value. `null` if it never had one. */
export const thresholdOf = (file: LensFile, state: LensState, channel: number): number | null => {
  const { threshold } = state.channels[channel];
  if (threshold !== "saved") return threshold;
  const entry = savedFor(state.saved, channel, state.time);
  return entry && valueOf(file, channel, entry.threshold_value);
};

/** The look of a channel with its threshold as a number, which means the same in another file. */
export const lookWithThreshold = (
  file: LensFile,
  state: LensState,
  channel: number,
): ChannelLook => ({
  ...state.channels[channel],
  threshold: thresholdOf(file, state, channel),
});

/** What is saved for a channel, as a value, and whether that is the threshold it has. */
export const savedValue = (
  file: LensFile,
  state: LensState,
  channel: number,
): { value: number; isInUse: boolean } | null => {
  const entry = savedFor(state.saved, channel, state.time);
  if (!entry) return null;
  const threshold = thresholdOf(file, state, channel);
  const isInUse = threshold !== null && codeOf(file, channel, threshold) === entry.threshold_value;
  return { value: valueOf(file, channel, entry.threshold_value), isInUse };
};

export const hasMask = ({ shown, channels }: LensState): boolean =>
  shown.some((channel) => channels[channel].isMask);

/** Whether nothing but masks is shown. */
export const isAllMasks = ({ shown, channels }: LensState): boolean =>
  shown.length > 0 && shown.every((channel) => channels[channel].isMask);

// --- What changes it ---

/** Shows a channel as a mask. */
export const setThreshold =
  (channel: number, value: number): Edit =>
  (state, file) => {
    const threshold = valueOf(file, channel, codeOf(file, channel, value));
    return setLook(channel, { isMask: true, threshold })(state, file);
  };

/** Shows it with what is saved, at every time point. */
export const followSaved = (channel: number): Edit =>
  setLook(channel, { isMask: true, threshold: "saved" });

/** Shows all of its values again. The threshold is remembered. */
export const leaveMask = (channel: number): Edit => setLook(channel, { isMask: false });

/** Learns what is saved now. A channel keeps its threshold, whoever has saved another one. */
export const takeSaved =
  (channel: number, saved: SavedMask[]): Edit =>
  (state, file) => {
    const threshold = thresholdOf(file, state, channel);
    const own = { ...setLook(channel, { threshold })(state, file), saved };
    const isIt = savedValue(file, own, channel)?.isInUse && own.channels[channel].isMask;
    return isIt ? followSaved(channel)(own, file) : own;
  };

/** Opens a file with the masks that are saved with it. Who has set a threshold in it already, or
 * has gone back to all values, finds it that way again. */
export const openSaved =
  (saved: SavedMask[]): Edit =>
  (state, file) => {
    const channels = state.channels.map((look, channel) => {
      const isSaved = savedFor(saved, channel, 0) !== null && canBeMask(file, channel);
      if (look.threshold === "saved" && !isSaved) {
        return { ...look, isMask: false, threshold: null };
      }
      if (look.threshold !== null || !isSaved) return look;
      return { ...look, isMask: true, threshold: "saved" as const };
    });
    return { ...state, channels, saved };
  };

// --- What is drawn ---

/** The state with every mask as the window that shows it. Beside a mask nothing is smoothed,
 * because no sample has a value between inside and outside. A volume of nothing but masks shows
 * their surface. */
export const asDrawn = (file: LensFile, state: LensState): LensState => {
  if (!hasMask(state)) return state;
  const { channels, volume } = state;
  return {
    ...state,
    channels: channels.map((look, channel) => {
      const threshold = look.isMask ? thresholdOf(file, state, channel) : null;
      if (threshold === null) return look;
      const window = maskWindow(file, channel, threshold);
      return { ...look, window, isProvisional: false, gamma: 1, invert: false };
    }),
    isSmooth: false,
    volume: isAllMasks(state) ? { ...volume, mode: "surface", surface: { part: 0.5 } } : volume,
  };
};
