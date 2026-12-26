/** How wide a field for a value has to be. */
import { shortValue } from "../../model/reading";
import { isWhole, type LensFile } from "../../model/source";

/** Most fractions are written with as many characters, as in -1.97132. */
const FRACTION = 8;

/** Enough for each of these values, and for any fraction where the file has some. */
export const digitsOf = (file: LensFile, channel: number, values: number[]): number =>
  Math.max(
    isWhole(file, channel) ? 0 : FRACTION,
    ...values.map((value) => shortValue(file, channel, value).length),
  );
