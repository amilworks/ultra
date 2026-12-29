/** Numbers as text. */

const powerOfTen = (exponent: number): number => Number(`1e${exponent}`);

/** Digits after the point that tell two neighbours apart that are `step` away from each other.
 * A file that holds its numbers in 32 bits says 0.00999999978 for 0.01. */
export const digitsFor = (step: number): number =>
  step > 0 ? Math.min(Math.max(Math.ceil(-Math.log10(step) - 1e-7), 0), 12) : 0;

/** With a fixed number of digits, and never as minus zero. What is almost a half goes up like a
 * half: if the noise of floating point decided, two neighbours could read the same. */
export const fixed = (value: number, digits: number): string => {
  const text = (value + 1e-3 * powerOfTen(-digits)).toFixed(digits);
  return Number(text) === 0 ? (0).toFixed(digits) : text;
};

/** With all digits that count, but without those that only come from calculating. Those before
 * the point always count. */
export const plain = (value: number, digits = 12): string => {
  if (Math.abs(value) >= powerOfTen(digits)) return String(Math.round(value));
  const written = Number(value.toPrecision(digits));
  if (written === value || digits < 9) return String(written);
  // A file that holds its numbers in 32 bits says 0.370000004768 for 0.37.
  const meant = [7, 8, 9]
    .map((few) => Number(value.toPrecision(few)))
    .find((shorter) => Math.fround(shorter) === value);
  return String(meant ?? written);
};

/** A whole number as it is, any other one with six digits. */
export const short = (value: number): string => plain(value, 6);

/** `1,024`, whatever the browser writes elsewhere: with German habits 1.024 pixels would look like
 * one. */
export const grouped = (count: number): string => count.toLocaleString("en-US");

/** A round step, a power of ten, that divides `range` into at least `parts` parts. */
export const roundStep = (range: number, parts: number): number =>
  range > 0 && Number.isFinite(range)
    ? powerOfTen(Math.floor(Math.log10(range / parts)))
    : 1;

/** The multiple of `step` nearest to a value, without the noise of floating point. */
export const toStep = (value: number, step: number): number =>
  Number(plain(Math.round(value / step) * step));

/** Hyphens, dashes and the minus sign. */
const MINUS = /[\u2010-\u2013\u2212]/g;
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i;

/** Whole groups of three digits, as in 3,000 or 1 200 000. What begins with 0 has none: 0,500. */
const THOUSANDS = /^[+-]?[1-9]\d{0,2}([,\s])\d{3}(\1\d{3})*(?!\1|\d)/;

/** What somebody has typed. A comma before three digits separates thousands, as everywhere on the
 * screen, and any other one decimals. Every kind of minus counts. `null` if it is not a number. */
export const parseNumber = (text: string): number | null => {
  const written = text
    .trim()
    .replace(MINUS, "-")
    .replace(THOUSANDS, (digits) => digits.replace(/[,\s]/g, ""))
    .replace(",", ".");
  const value = NUMBER.test(written) ? Number(written) : Number.NaN;
  return Number.isFinite(value) ? value : null;
};
