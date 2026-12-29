/** What is said about something that is missing, and about the file. */
import type { ChannelReport, Failure, Report, ViewportReport } from "../engine/protocol";
import { mostBrightness, THRESHOLDS, thresholdChannel, thresholdIn } from "./contrast";
import { VOLUME } from "./layout";
import { asDrawn, hasMask, isAllMasks } from "./mask";
import { fullValue, shortValue } from "./reading";
import { channelName, EDGE, isWhole, type Axis, type LensFile } from "./source";
import { isCut as isCutOpen, type LensState } from "./state";
import { slicesIn } from "./view";

export interface Notice {
  text: string;
  /** What can be done about it. */
  action: "open-again" | "sign-in" | "retry" | "full-detail" | null;
  /** Whether it is about something that has not arrived, but still may. */
  isWaiting: boolean;
  /** What a screen reader says instead, if the text changes all the time. */
  spoken?: string;
}

/** The words of an action. */
export const ACTIONS: Record<NonNullable<Notice["action"]>, string> = {
  "open-again": "Open again",
  "sign-in": "Sign in again",
  retry: "Try again",
  "full-detail": "Full detail",
};

const say = (text: string, action: Notice["action"] = null, isWaiting = false): Notice => ({
  text,
  action,
  isWaiting,
});
const wait = (text: string, action: Notice["action"] = null): Notice => say(text, action, true);

/** Those that make it useless to wait. */
const ENDS: Partial<Record<Failure, Notice>> = {
  changed: say("This view is out of date", "open-again"),
  "signed-out": wait("Your session has ended", "sign-in"),
  "not-allowed": say("You no longer have access to this file"),
};

/** Whether nothing more can be loaded after that, until somebody does something. */
export const isEnd = (failure: Failure): boolean => failure in ENDS;

const offline = (hasNetwork: boolean): Notice =>
  wait(
    hasNetwork
      ? "The server doesn’t answer. Parts that were loaded stay visible"
      : "You’re offline. Parts that were loaded stay visible",
  );

/** So long the picture may be empty, or coarser than it should be, before that is said. */
export const PATIENCE_MS = 2000;

/** Whether some of the picture has nothing to show. */
export const isEmpty = (report: Report | null): boolean =>
  report === null || report.viewports.some(({ state }) => state === "loading");

/** Whether all of the picture has arrived, and nothing keeps the rest of the file from it. */
export const isComplete = (report: Report | null): boolean =>
  report !== null &&
  !report.problem &&
  report.viewports.every(({ state }) => state === "complete");

/** Whether something coarser stands in for some of the picture. */
export const isCoarse = (report: Report | null): boolean =>
  report !== null && report.viewports.some(({ state }) => state === "preview");

/** Whether a picture shows the largest or the smallest of samples that each stand for several of
 * the file, mostly for their average. */
const mayMissSpots = (
  file: LensFile,
  state: LensState,
  { id, detail }: ViewportReport,
): boolean => {
  const { volume, thickness, projection } = state;
  if (file.isLabels || file.isRgb || detail.level === 0) return false;
  // The average of a spot and what is around it may lie below the threshold.
  if (hasMask(state)) return detail.reduction !== "maximum";
  if (id === VOLUME) return volume.mode === "maximum" && detail.reduction !== "maximum";
  if (slicesIn(file, thickness)[id as Axis] === 1 || projection === "mean") return false;
  return projection !== detail.reduction;
};

/** The channels of which something could not be loaded, by their names. `null` if it is not one of
 * them that is to blame. */
const failedIn = (file: LensFile, parts: ChannelReport[]): string | null => {
  const all = [...new Set(parts.map(({ channel }) => channel))];
  const failed = all.filter((number) =>
    parts.some(({ channel, failed: count }) => channel === number && count > 0),
  );
  if (file.isRgb || failed.length === 0 || failed.length === all.length) return null;
  if (failed.length > 2) return `${failed.length} channels`;
  return failed.map((channel) => channelName(file, channel)).join(" and ");
};

/** Whether nothing of a channel is in the picture, and will not be before something changes. As
 * long as the engine still tries, it is on its way. */
export const isMissing = (report: Report | null, channel: number): boolean => {
  const parts = (report?.viewports ?? []).flatMap(({ channels }) => channels);
  const own = parts.filter((part) => part.channel === channel);
  if (!report || own.length === 0) return false;
  const hasNothing = own.every(({ range }) => range === null);
  // Without a connection it tries for ever. What has arrived may be too little to be shown.
  if (report.problem === "offline") return hasNothing || !report.channels.includes(channel);
  return hasNothing && own.some(({ failed }) => failed > 0);
};

/** Whether everything in sight of a channel has one value, or of all channels (`null`). A volume
 * beside slices does not count. */
export const isEvenIn = (report: Report | null, channel: number | null): boolean => {
  const all = report?.viewports ?? [];
  const slices = all.filter(({ plane }) => plane !== null);
  return (slices.length > 0 ? slices : all)
    .flatMap(({ channels }) => channels)
    .filter((part) => channel === null || part.channel === channel)
    .every(({ range }) => range === null || range[0] === range[1]);
};

/** Whether the file has nothing for any part in sight: no sample has a value, or it lacks the
 * parts. It may lack only some of their samples, and then there is more than the one value that
 * stands in for them. */
const isAbsent = (parts: ChannelReport[]): boolean =>
  parts.length > 0 &&
  parts.every(
    ({ wanted, absent, range }) =>
      wanted > 0 && (!range || (absent === wanted && range[0] === range[1])),
  );

/** Whether a slice may be gray in some places because no channel has a value there. A gap may lie
 * a little beyond the picture. In a volume one looks through it. */
const hasGaps = (pictures: ViewportReport[]): boolean =>
  pictures.some(
    ({ id, channels }) =>
      id !== VOLUME && channels.length > 0 && channels.every(({ gaps }) => gaps),
  );

/** Whether something in sight does not fit into the memory of the GPU. */
const isCut = (parts: ChannelReport[]): boolean => parts.some(({ leftOut }) => leftOut > 0);

/** The value of all samples in sight, if there is only one. The engine has them with 32 bits, in
 * which numbers of 64 that lie close together are one. Whole ones are exact up to 2²⁴. */
const onlyValue = (file: LensFile, parts: ChannelReport[]): string | null => {
  if (parts.length === 0 || parts.some(({ gaps }) => gaps)) return null;
  const [{ channel, range }] = parts;
  const [value = null] = range ?? [];
  const isOne = parts.every((part) => part.range?.[0] === value && part.range?.[1] === value);
  if (value === null || !isOne) return null;
  // A label of 32 bits below 0 is one from 2³¹ up in the engine, and one of 64 bits may have
  // another number.
  const isOwn = !file.isLabels || value === 0 || (file.opened.info.exact && value < 2 ** 31);
  if (!isOwn) return null;
  const isExact = file.opened.info.exact || (isWhole(file, channel) && Math.abs(value) < 2 ** 24);
  return `${isExact ? "" : "about "}${fullValue(file, channel, value)}`;
};

/** What is said about a volume that is empty because nothing in it reaches the threshold. The
 * report also counts samples a little beyond the picture, so there may be less than it says, but
 * never more. */
const unreached = (
  file: LensFile,
  state: LensState,
  { state: progress, channels: parts }: ViewportReport,
  place: string,
): string | null => {
  const { mode } = state.volume;
  if (progress !== "complete" || file.isLabels) return null;
  if (mode !== "composite" && mode !== "surface") return null;
  // Where something solid is cut, its slice is seen, however dark it is.
  if (mode === "composite" && isCutOpen(state, file)) return null;
  const { label } = THRESHOLDS[mode];
  const most = mostBrightness(state, parts);
  if (most === null) return null;
  // A surface lies at its threshold, but what is solid begins above it.
  const threshold = thresholdIn(state, mode);
  if (mode === "composite" ? most > threshold : most >= threshold - EDGE) return null;
  if (onlyValue(file, parts)) return null;
  const channel = thresholdChannel(file, state);
  const values = parts.flatMap(({ range }) => range ?? []);
  const largest = channel === null ? null : shortValue(file, channel, Math.max(...values));
  if (isAllMasks(state)) {
    return `Nothing ${place} is above ${largest ?? "its threshold"}. Lower “Threshold”`;
  }
  const limit =
    largest === null ? `brighter than ${Math.ceil(most * 100 - 1e-6)}%` : `above ${largest}`;
  // The threshold cannot go below the window. If all values do, only another window helps.
  const advice = most > 0 ? `Lower “${label}”` : "Change the contrast";
  return `Nothing ${place} is ${limit}. ${advice}`;
};

/** As a part of the file, the coarsest of these pictures. */
const detailText = (pictures: ViewportReport[]): string => {
  const part = Math.round(Math.max(...pictures.flatMap(({ detail }) => detail.factor)));
  return part > 1 ? `Shown at 1/${part} detail` : "Shown at less than full detail";
};

/** What a notice needs to know that is not in the report. */
export interface Circumstances {
  /** So long the picture has been empty, and coarser than it should be. */
  emptyMs: number;
  coarseMs: number;
  hasNetwork: boolean;
  /** Is there while the server still unpacks the file: how far it is, or `null` if it does not say
   * so. */
  preparing: { progress: number | null } | null;
}

/** The one thing to say about the picture now, if there is any. Two of them are only said once
 * it has been empty, or coarser than it should be, for long enough. */
export const noticeAbout = (
  file: LensFile,
  wanted: LensState,
  report: Report | null,
  { emptyMs, coarseMs, hasNetwork, preparing }: Circumstances,
): Notice | null => {
  const state = asDrawn(file, wanted);
  const viewports = report?.viewports ?? [];
  const parts = viewports.flatMap(({ channels }) => channels);
  const problem = report?.problem;
  const end = problem && ENDS[problem];
  if (end) return end;
  if (problem === "offline") return offline(hasNetwork);
  const failed = failedIn(file, parts);
  if (problem === "damaged") return say(`Some parts of ${failed ?? "this file"} are damaged`);
  // The rest is asked for again when it is there.
  if (preparing) {
    return { ...wait(preparingText(preparing.progress)), spoken: preparingText(null) };
  }
  // As long as the engine still tries, nothing is said.
  if (parts.some((part) => part.failed > 0)) {
    return wait(`Some parts ${failed ? `of ${failed} ` : ""}couldn’t be loaded`, "retry");
  }
  if (isEmpty(report)) return emptyMs >= PATIENCE_MS ? wait("Loading") : null;
  if (isCoarse(report) && coarseMs >= PATIENCE_MS) return wait("Loading detail");
  // The small volume beside three slices is nearly always coarser than they are. But the words
  // would lie on a slice, which misses nothing.
  const pictures = viewports.filter(({ id }) => id !== VOLUME || viewports.length === 1);
  const seen = pictures.flatMap(({ channels }) => channels);
  if (isCut(seen)) return say("Only the middle is shown. The rest doesn’t fit into memory");
  // A coarser level has averages, or the most frequent labels. In the file there may be more: small
  // things, larger values, or values where most samples have none.
  const isFinest = pictures.every(({ detail }) => detail.level === 0);
  const place = isFinest ? "here" : "at this detail";
  const canHelp = !isFinest && state.view === "volume" && !state.volume.isFullDetail;
  const more = canHelp ? "full-detail" : null;
  const volume = pictures.find(({ id }) => id === VOLUME);
  const empty = volume && unreached(file, state, volume, place);
  if (empty) return say(empty);
  const saving = pictures.filter(({ detail }) => detail.saving === "on");
  if (saving.length > 0) return say(`${detailText(saving)} to save data`, "full-detail");
  const played = pictures.filter(({ detail }) => detail.keepsPace);
  if (played.length > 0) return say(`${detailText(played)} while it plays`);
  const limited = pictures.filter(({ detail }) => detail.limited);
  if (limited.length > 0) return say(detailText(limited));
  if (pictures.some((viewport) => mayMissSpots(file, state, viewport))) {
    return say("Small spots may be missing", more);
  }
  if (pictures.some(({ state: progress }) => progress !== "complete")) return null;
  if (isAbsent(seen)) return say(`The file has no data ${place}`, more);
  if (hasGaps(pictures)) return say(`Flat gray areas have no data${isFinest ? "" : ` ${place}`}`);
  const value = onlyValue(file, seen);
  if (value) return say(`${isFinest ? "Every sample" : "Everything"} ${place} is ${value}`, more);
  return isCut(parts)
    ? say("Only the middle of the volume is shown. The rest doesn’t fit into memory")
    : null;
};

/** Why one of several pictures cannot be opened, by the codes of the server.
 * `engine/docs/wire.md`, section 1 */
const CAUSES: Record<string, string> = {
  "not-found": "It is no longer in this file",
  "no-field": "It has no picture",
  format: "Its format isn’t supported",
  data_type: "Its data type isn’t supported",
  no_coarse_level: "It is too large and has no coarser levels",
  damaged: "It is damaged",
  metadata: "Its metadata is missing or not valid",
  too_large: "Its metadata is too large",
};

const refused = (what: string, reason: string | null): Notice => {
  const cause = reason && CAUSES[reason];
  return say(`${what} couldn’t be opened${cause ? `. ${cause}` : ""}`);
};

/** Said beside the picture from before, which is shown again. */
export const refusedPicture = (name: string, reason: string | null): Notice =>
  refused(`Picture “${name}”`, reason);

/** The same in a plate: `Well A2 couldn’t be opened. It is damaged`. */
export const refusedField = (name: string, reason: string | null): Notice =>
  refused(name, reason === "not-found" ? "no-field" : reason);

/** While the server unpacks a file. Only what is finished is 100%, and 0.29 · 100 is
 * 28.999999999999996. */
export const preparingText = (progress: number | null): string => {
  if (progress === null) return "Preparing this file";
  const percent = Math.floor(Math.min(Math.max(progress, 0), 1) * 100 + 1e-6);
  return `Preparing this file · ${percent}%`;
};

// --- Notes about a file. `engine/docs/wire.md`, section 4 ---

const NOTES: Record<string, string> = {
  "space:sform": "The orientation comes from the sform of the file.",
  "space:qform": "The orientation comes from the qform of the file.",
  "space:pixdim": "The file has no orientation. Which side is left is not known.",
  "space:none": "No unit of length was found in this file.",
  "space:ignored":
    "The file gives distances in a way that is not read, so sizes may be missing.",
  "levels:assumed":
    "The file does not say where its coarser levels lie. They are taken to cover the same area.",
  "levels:unknown":
    "Nobody knows how the coarser levels of these labels were made. From afar, labels may appear that the file does not have.",
  "values:converted":
    "The picture is drawn with values rounded to 32 bits. Copied values have all digits.",
  "values:calibration-ignored":
    "The file says what its values stand for in a way that is not read. They are shown as stored.",
  "axis:as-channels": "An axis without a known meaning is shown as channels.",
  "axis:as-depth": "What the file calls channels is shown as depth.",
  "levels:averages":
    "The coarser levels are averages, and an average of labels is no label. Only full detail is used.",
  "metadata:ignored":
    "The description in the file contradicts its pages, or has an axis that is not read. " +
    "It was left out, as a whole or in part, so names and sizes may be missing.",
  "planes:elsewhere": "Some planes are in other files. They are shown as 0.",
  "planes:missing": "The file does not say where some planes are. They are shown as 0.",
  "pages:ignored":
    "Some pages or pictures of the file were left out. They cannot be read, are too large or too " +
    "many, or only say where others are transparent.",
  "photometric:palette-ignored": "The file has colors for its values, which are not used here.",
  "channel:alpha-ignored": "The file says how opaque each pixel is, which is not shown.",
  "orientation:ignored":
    "The file is meant to be turned or mirrored. It is shown the way it is stored.",
  "alpha:over-white": "Where this picture is transparent, white is shown.",
  "file:converted": "A converted copy of the file is shown. Its stored values are the same.",
  "file:damaged": "The file itself is damaged. Parts of it may be missing in this copy.",
};

/** What the distance along an axis lies between, and what is wrong if it is not the true one. */
const DISTANCES: Record<string, string> = {
  z: "between planes, so depth may be drawn too thick or too thin.",
  y: "between rows, so the picture may be drawn too high or too low.",
  x: "between columns, so the picture may be drawn too wide or too narrow.",
};

/** A note as a sentence. A code that is not known is shown as it is. */
export const noteText = (code: string): string => {
  const [, transform] = /^transform:ignored:(.+)$/.exec(code) ?? [];
  if (transform) return `A transformation of the kind “${transform}” is not applied.`;
  // `engine/docs/wire.md` allows 16, so number 16 stands for all that follow.
  if (code === "level:ignored:16") return "The file has more than 16 levels. The first 16 are used.";
  const [, level] = /^level:ignored:(\d+)$/.exec(code) ?? [];
  if (level) {
    return `Level ${level} is missing or does not fit the others. Loading is slower without it.`;
  }
  const [, axis] = /^space:assumed:([xyz])$/.exec(code) ?? [];
  if (axis) return `The file gives no unit for the distance ${DISTANCES[axis]}`;
  const [, scene, count] = /^scene:(\d+)\/(\d+)$/.exec(code) ?? [];
  if (scene) return `The file holds ${count} pictures. This is number ${scene}.`;
  return NOTES[code] ?? code;
};
