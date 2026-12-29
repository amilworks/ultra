/** What a volume looks like, calculated from what a file holds by the rules of
 * `engine/docs/picture.md`: of each channel the brightest value on the way through the volume, or
 * the average. Of something solid it only knows a side that is cut. All is seen in parallel, as at
 * first. */
import { LENS } from "../../../design-system/tokens.mjs";
import { colourLine, partsOf, rounded } from "./paint.mjs";
import { EDGE, pixelsOf, scaleOf } from "./sight.mjs";

/** One pixel in so many is calculated, to the right and down. */
const STRIDE = 8;
/** A ray is looked at where it goes through the layers of samples, and between two layers. An
 * average does not need what is between them. */
const STEPS = { maximum: 0.5, mean: 1 };

/** The axis along which a ray gets on best. */
const mainAxis = (ray) =>
  ray.reduce((best, d, axis) => (Math.abs(d) > 1.001 * Math.abs(ray[best]) ? axis : best), 0);

/** The places where a ray is looked at, and how much of the way each of them stands for. */
const placesOn = (from, ray, cut, mode) => {
  const ends = ray.map((d, axis) => {
    const sides = cut[axis].map((slice, side) => (slice + side - 0.5 - from[axis]) / d);
    if (d !== 0) return sides.sort((a, b) => a - b);
    const isBetween = from[axis] >= cut[axis][0] - 0.5 && from[axis] < cut[axis][1] + 0.5;
    return isBetween ? [-Infinity, Infinity] : [Infinity, -Infinity];
  });
  const [start, end] = [Math.max(...ends.map(([a]) => a)), Math.min(...ends.map(([, b]) => b))];
  if (start >= end) return [];
  const placeAt = (t) => from.map((at, axis) => at + t * ray[axis]);
  // A cut shows its slice.
  if (mode === "composite") return [{ place: placeAt(start), length: 1 }];
  const main = mainAxis(ray);
  const [low, high] = [start, end]
    .map((t) => from[main] + t * ray[main])
    .sort((a, b) => a - b);
  const step = STEPS[mode];
  const places = [];
  for (let k = Math.floor(low / step); k <= Math.ceil(high / step); k += 1) {
    const cell = [(k - 0.5) * step, (k + 0.5) * step];
    const length = Math.min(cell[1], high) - Math.max(cell[0], low);
    if (length <= EDGE) continue;
    places.push({ place: placeAt((k * step - from[main]) / ray[main]), length });
  }
  return places;
};

/** What a channel has between its samples. Beyond the last one that is left it goes on. */
const valueAt = (codes, [width, height], cut, place) => {
  const [one, other, part] = [[], [], []];
  place.forEach((at, axis) => {
    const first = Math.floor(at);
    const within = (sample) => Math.min(Math.max(sample, cut[axis][0]), cut[axis][1]);
    one.push(within(first));
    other.push(within(first + 1));
    part.push(at - first);
  });
  const line = (y, z) => {
    const row = width * (y + height * z);
    return codes[row + one[0]] + (codes[row + other[0]] - codes[row + one[0]]) * part[0];
  };
  const layer = (z) => line(one[1], z) + (line(other[1], z) - line(one[1], z)) * part[1];
  return layer(one[2]) + (layer(other[2]) - layer(one[2])) * part[2];
};

/** What is seen of the values on a ray, one for each of its places. */
const seenOf = (values, places, mode) => {
  if (mode !== "mean") return Math.max(0, ...values);
  const way = places.reduce((sum, { length }) => sum + length, 0);
  return values.reduce((sum, value, i) => sum + value * places[i].length, 0) / way;
};

/** Paints a part of the pixels of a volume over a screen, in the place of its tile. */
export const paintVolume = (sight, tile, stage, { pixels, width }) => {
  const { file, turn, cut, center, time, shown, mode } = sight;
  const ground = partsOf(LENS.volume);
  const [columns, rows, layers] = file.size;
  const codes = shown.map((channel) =>
    Float64Array.from({ length: columns * rows * layers }, (_, i) => {
      const [line, z] = [Math.floor(i / columns), Math.floor(i / columns / rows)];
      return file.codeAt([i % columns, line % rows, z], channel, time);
    }),
  );
  const { first, room } = pixelsOf(tile, stage);
  const [left, top] = first;
  const perPixel = scaleOf(sight, stage) / stage.ratio;
  const ray = turn.map((row, axis) => row[2] / file.spacing[axis]);
  const across = Array.from({ length: Math.floor(room[0] / STRIDE) }, (_, i) => i * STRIDE);
  for (let y = 0; y < room[1]; y += STRIDE) {
    const down = (y + 0.5 - room[1] / 2) * perPixel;
    const ways = across.map((x) => {
      const right = (x + 0.5 - room[0] / 2) * perPixel;
      const from = center.map(
        (at, axis) => at + (turn[axis][0] * right + turn[axis][1] * down) / file.spacing[axis],
      );
      return placesOn(from, ray, cut, mode);
    });
    const codesOf = (channel) => {
      const all = codes[shown.indexOf(channel)];
      const valuesOn = (places) => places.map(({ place }) => valueAt(all, file.size, cut, place));
      return ways.map((places) => seenOf(valuesOn(places), places, mode));
    };
    const colours = colourLine(
      // A pixel stands for many samples here, so nothing is marked.
      { ...sight, marked: [] },
      codesOf,
      ways.map((places, i) => (places.length > 0 ? [i, i, 0] : null)),
    );
    across.forEach((x, column) => {
      const at = 4 * ((top + y) * width + left + x);
      const isInside = ways[column].length > 0;
      for (let i = 0; i < 3; i += 1) {
        pixels[at + i] = isInside ? rounded(colours[3 * column + i]) : ground[i];
      }
    });
  }
};
