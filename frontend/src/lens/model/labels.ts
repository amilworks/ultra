/** Labels that do not say so: the numbers of cells that a program has found, or of the parts of a
 * brain, in a file that could as well be a picture. Whether they look so says the engine:
 * `engine/crates/lens-data/src/labels.rs`. */
import type { Contrast } from "../engine/protocol";
import { firstState } from "./first";
import type { LensFile } from "./source";
import type { LensState } from "./state";

/** What programs and people call such files: `_cp_masks`, `man_seg001`, `_dseg`, `aparc+aseg`,
 * `LblImg_`, `Object Identities`. Something `masked` is a picture of which a part was left out, and
 * something `labeled` may be stained. */
const WORDS = [
  /^((multi)?labels?|labelmaps?|lbls?|masks?)$/,
  /^(\w*segs?|segments|segmented|segmentations?)$/,
  /^(parcels|(a|wm)?parc|parcellations?)$/,
  /^(instances?|objects|identities)$/,
];

/** Letters of one case, or with a capital at the beginning. Everything else is between words. */
const wordsOf = (name: string): string[] => name.match(/\p{Lu}?\p{Ll}+|\p{Lu}+(?!\p{Ll})/gu) ?? [];

/** Whether a name says that numbers stand for objects. That alone proves nothing: CellMask is a
 * dye. */
export const namesLabels = (name: string): boolean =>
  wordsOf(name).some((word) => WORDS.some((one) => one.test(word.toLowerCase())));

/** How far white is from black in the files that programs write: with one bit, or with all that
 * 8 or 16 bits hold. */
const WHITE = [1, 255, 65_535];

/** Whether a file is black and white, going by the smallest and the largest number that was seen.
 * There may be others, but nearly always this is a mask of a single thing. */
export const isBlackAndWhite = ({ opened }: LensFile, { range }: Contrast): boolean =>
  WHITE.includes((range.high - range.low) / Math.abs(opened.info.channels[0].scale.slope));

/** The most samples that are loaded at full detail to show a whole slice. With 4 bytes each, these
 * are 64 MiB, for which a phone has room as well. */
const MOST_AT_FULL_DETAIL = 4096 * 4096;

/** Whether all of a slice of labels can be seen at once. Averages of labels are no labels, so where
 * the coarser levels of a file are averages, only full detail is left. */
export const canBeSeenWhole = ({ opened, size }: LensFile): boolean => {
  const [, middle, longest] = [...size].sort((one, other) => one - other);
  return !opened.notes.includes("levels:averages") || middle * longest <= MOST_AT_FULL_DETAIL;
};

/** Whether nobody has said what the numbers of a file are, and nobody has changed how they look
 * either. */
export const isOpenToLabels = (file: LensFile, { channels, hasMarks }: LensState): boolean => {
  if (!file.mayBeLabels || hasMarks) return false;
  const [now, first] = [channels, firstState(file).channels].map(([look]) =>
    // The window may be one that was found.
    JSON.stringify({ ...look, window: null, isProvisional: false }),
  );
  return now === first;
};
