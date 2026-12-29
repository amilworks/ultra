/** Values and positions as text. */
import type { Projection, SampleValue, Vec3 } from "../engine/protocol";
import { digitsFor, fixed, plain, roundStep, short, toStep } from "./numbers";
import { placeName } from "./plate";
import {
  axesOf,
  channelName,
  columnOf,
  directionAcross,
  isWhole,
  toWorld,
  type Axis,
  type LensFile,
} from "./source";

/** The two ends of each axis of a patient. */
const ENDS = [
  ["R", "L"],
  ["A", "P"],
  ["S", "I"],
] as const;

/** Whether a sample has a place in space, and not only a number. */
const hasPlaces = ({ isCalibrated, isPatient }: LensFile): boolean => isCalibrated || isPatient;

/** As many digits as tell the places of two neighbours apart. An axis may lie askew. Then each
 * part of the place changes by less than the distance between the two. */
const digitsOf = (file: LensFile): number => {
  const steps = axesOf(file).map((axis) => columnOf(file.opened, axis).map(Math.abs));
  return digitsFor(Math.min(...steps.map((step) => Math.max(...step))));
};

const positionWith = (file: LensFile, sample: Vec3, write: (value: number) => string): string => {
  const unit = file.opened.units.length;
  const place = hasPlaces(file) ? toWorld(file, sample) : sample;
  if (file.isPatient) {
    const parts = place.map((value, axis) => {
      const text = write(Math.abs(value));
      return `${ENDS[axis][value < 0 && Number(text) !== 0 ? 1 : 0]} ${text}`;
    });
    return `${parts.join("  ")} ${unit}`;
  }
  const known = axesOf(file).filter((axis) => !file.guessed.includes(axis));
  return `${known.map((axis) => write(place[axis])).join(", ")} ${unit}`;
};

/** Where a sample is: `128.4, 75.0 µm`, `L 12.3  P 45.1  S 20.0 mm` or `512, 300 px`. If the file
 * does not say how far apart its planes are, the plane is counted as beside its slider:
 * `128.4, 75.0 µm, Z 43`. */
export const positionText = (file: LensFile, sample: Vec3): string => {
  const digits = digitsOf(file);
  const position = positionWith(file, sample, (value) => fixed(value, digits));
  const planes = file.guessed.map(
    (axis) => `${directionAcross(file, axis).slider} ${sample[axis] + 1}`,
  );
  return [position, ...planes].join(", ");
};

/** The same with all digits that count, and with no fewer than on the screen. Planes are left out:
 * the line has all samples already. */
const positionInFull = (file: LensFile, sample: Vec3): string => {
  const digits = digitsOf(file);
  return positionWith(file, sample, (value) => {
    const [onScreen, all] = [fixed(value, digits), plain(value)];
    return Number(onScreen) === Number(all) ? onScreen : all;
  });
};

/** A value without what only comes from calculating. A file that adds something to its numbers,
 * such as −273.15, leaves 3e-14 where it means 0. */
const cleaned = ({ opened }: LensFile, channel: number, value: number): number => {
  const { intercept } = opened.info.channels[channel].scale;
  return intercept === 0 ? value : toStep(value, roundStep(Math.abs(intercept), 1e12));
};

/** A value of a channel with six digits. */
export const shortValue = (file: LensFile, channel: number, value: number): string =>
  short(cleaned(file, channel, value));

/** The same with all digits that count. */
export const fullValue = (file: LensFile, channel: number, value: number): string =>
  plain(cleaned(file, channel, value));

const valueWith = (
  file: LensFile,
  channel: number,
  { code, physical }: SampleValue,
  isInFull: boolean,
): string => {
  if (code === null || physical === null) return "No data";
  const { scale, unit } = file.opened.info.channels[channel];
  // Where nothing is done to the stored number it is written as it is: it may have more digits
  // than a number of the browser.
  const isStored =
    scale.slope === 1 && scale.intercept === 0 && (isInFull || isWhole(file, channel));
  const number = isStored ? code : (isInFull ? fullValue : shortValue)(file, channel, physical);
  if (file.isLabels) return `Label ${number}`;
  return unit ? `${number} ${unit}` : number;
};

/** What a channel holds in a sample: `37`, `37 HU`, `Label 17` or `No data`. In a thick slice the
 * largest and the smallest value also say where they are: `310, slice 46`. */
export const valueText = (
  file: LensFile,
  channel: number,
  value: SampleValue,
  slice?: number,
): string => {
  const text = valueWith(file, channel, value, false);
  return slice === undefined ? text : `${text}, slice ${slice + 1}`;
};

/** What was read in one place. */
interface Read {
  sample: Vec3;
  time: number;
  /** The axis across the slice. */
  across: Axis;
  /** The slices of the file that are shown as one. */
  thick?: { first: number; count: number; projection: Projection };
  values: {
    channel: number;
    /** Nothing or `null` if it could not be read. */
    value?: SampleValue | null;
    /** Where the largest or the smallest value of a thick slice is. */
    slice?: number;
  }[];
}

const NAMES = ["x", "y", "z"];

/** One line for a notebook, with all digits, and with the samples counted from 0. `picture` is the
 * path of the open one in a store that holds several. */
export const copiedText = (
  file: LensFile,
  { sample, time, across, thick, values }: Read,
  picture = "",
): string => {
  const { times, channels } = file.opened.info;
  const average =
    thick?.projection === "mean"
      ? `average of ${NAMES[across]} ${thick.first} to ${thick.first + thick.count - 1}`
      : null;
  const valueInFull = (channel: number, value: SampleValue): string => {
    const code = average && value.physical !== null ? plain(value.physical) : value.code;
    return valueWith(file, channel, { ...value, code }, true);
  };

  const places = axesOf(file).map((axis) => `${NAMES[axis]} ${sample[axis]}`);
  if (times > 1) places.push(`t ${time}`);
  const parts = [`${places.join(", ")} (from 0)`];
  if (file.plate) parts.unshift(placeName(file.plate, picture));
  if (hasPlaces(file)) parts.push(positionInFull(file, sample));
  for (const { channel, value, slice } of values) {
    const name = channels.length > 1 ? `${channelName(file, channel)} (c ${channel}) ` : "";
    if (!value) {
      parts.push(`${name}not loaded`);
      continue;
    }
    const origin = slice === undefined ? average : `${NAMES[across]} ${slice}`;
    parts.push(`${name}${valueInFull(channel, value)}${origin ? ` (${origin})` : ""}`);
  }
  return parts.join(" · ");
};
