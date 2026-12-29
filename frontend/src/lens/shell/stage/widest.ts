/** The widest words that can stand in the parts of a reading. Each part keeps room for them:
 * otherwise all that comes after it would move with every step of the pointer. */
import type { ChannelReport, Vec2 } from "../../engine/protocol";
import { positionText, valueText } from "../../model/reading";
import { isWhole, type LensFile } from "../../model/source";
import type { Place } from "../../session/readings";

/** One part of a position for each axis: `128.4,` and `75.0 µm`, or `L 12.3`. */
export const partsOf = (position: string): string[] => position.replace(/, /g, ",  ").split("  ");

/** For each part of a position the words at the corners of the data: nowhere are they longer. */
export const widestPosition = (file: LensFile): string[][] => {
  const [x, y, z] = file.size.map((samples) => [0, samples - 1]);
  const corners = x.flatMap((i) =>
    y.flatMap((j) => z.map((k) => partsOf(positionText(file, [i, j, k])))),
  );
  return corners[0].map((_, part) => [...new Set(corners.map((corner) => corner[part]))]);
};

/** Values that are not whole have six digits, and zeros before them if all of them are small. */
const unevenLike = ([low, high]: Vec2): number => {
  const largest = Math.max(Math.abs(low), Math.abs(high)) || 1;
  const exponent = Math.min(Math.floor(Math.log10(largest)), -1);
  return Number(`${low < 0 ? "-" : ""}1.23456e${exponent}`);
};

/** The smallest and the largest of the values in sight, in a thick slice with the last slice, and
 * that there is none if the file can say so. */
export const widestValues = (
  file: LensFile,
  { channel, range }: ChannelReport,
  { across, thick }: Pick<Place, "across" | "thick">,
): string[] => {
  if (!range) return [];
  const isAverage = thick?.projection === "mean";
  const values = isWhole(file, channel) && !isAverage ? range : [unevenLike(range)];
  const slice = thick && !isAverage ? file.size[across] - 1 : undefined;
  const texts = values.map((value) =>
    valueText(file, channel, { code: String(value), physical: value }, slice),
  );
  if (file.opened.info.noData !== null) {
    texts.push(valueText(file, channel, { code: null, physical: null }));
  }
  return [...new Set(texts)];
};
