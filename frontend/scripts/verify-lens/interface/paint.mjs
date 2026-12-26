/** What slices look like, calculated from what a file holds by the rules of
 * `engine/docs/picture.md`. This is a third way beside the two renderers. It knows samples that are
 * larger than a pixel. */
import { LENS } from "../../../design-system/tokens.mjs";
import { channelsIn, EDGE, frameOf, isIn, pixelsOf, sampleAt, shownAt } from "./sight.mjs";

export const partsOf = (colour) => [1, 3, 5].map((at) => parseInt(colour.slice(at, at + 2), 16));
export const rounded = (value) => Math.floor(Math.min(Math.max(value, 0), 255) + 0.5 + EDGE);

/** The two samples that a place lies between, and how far it is from the first one to the other.
 * What is not smooth has only one. */
const between = (at, edge, isSmooth) => {
  if (!isSmooth) return [sampleAt(at), sampleAt(at), 0];
  const first = Math.floor(at);
  const [low, high] = [first, first + 1].map((one) => Math.min(Math.max(one, 0), edge - 1));
  return [low, high, at - first];
};

/** The colours of label 0 and the next twelve. No file here has more. The engine has them in
 * `lens-core/src/color/tables.rs`. */
const LABELS = [
  ...["#000000", "#ff4b3c", "#00ffff", "#00b400", "#ff87ff", "#0078e1", "#ffd24b"],
  ...["#00ff5a", "#d200c3", "#877869", "#f0e1f0", "#ff8787", "#965aff"],
].map(partsOf);

/** What stands for a value below the window of a marked channel, and above it. */
const MARKS = ["#55bbff", "#ff4488"].map(partsOf);
/** So far outside, as a part of the window, it is only rounding. */
const ROUNDING = 1e-5;

/** The colours along a line: those of the channels, each as bright as its window says. They are
 * added, or the brightest wins. A mark takes the place of all of them. `codesOf` has what a channel
 * holds along the line, and `columns` between which two of them a pixel is, or `null` beside the
 * picture. Where no channel has a value there is no colour either, but `NaN`. Of labels, each has
 * its own. */
export const colourLine = (sight, codesOf, columns) => {
  const colours = new Float64Array(3 * columns.length).fill(NaN);
  if (sight.isLabels) {
    const codes = codesOf(0);
    columns.forEach((column, x) => column && colours.set(LABELS[codes[column[0]]], 3 * x));
    return colours;
  }
  const marks = columns.map(() => null);
  for (const channel of channelsIn(sight)) {
    const codes = codesOf(channel);
    const [low, high] = sight.windows[channel];
    const isNegative = sight.negatives.includes(channel);
    const parts = partsOf(sight.colors[channel]);
    columns.forEach((column, x) => {
      if (!column) return;
      const [one, other, part] = column;
      const code = codes[one] + (codes[other] - codes[one]) * part;
      if (Number.isNaN(code)) return;
      const linear = (code - low) / (high - low);
      if (sight.marked.includes(channel)) {
        if (linear > 1 + ROUNDING) marks[x] = MARKS[1];
        else if (linear < -ROUNDING) marks[x] ??= MARKS[0];
      }
      const light = Math.min(Math.max(linear, 0), 1) ** (1 / sight.gammas[channel]);
      parts.forEach((most, i) => {
        const value = most * (isNegative ? 1 - light : light);
        const present = colours[3 * x + i] || 0;
        colours[3 * x + i] = sight.isBrightest ? Math.max(present, value) : present + value;
      });
    });
  }
  marks.forEach((mark, x) => mark?.forEach((value, i) => (colours[3 * x + i] = value)));
  return colours;
};

/** The lines where the other slices are: a light one on a dark one, and a gap in the middle. */
const LINES = [
  { width: 3, opacity: 0.45, colour: [0, 0, 0] },
  { width: 1, opacity: 0.9, colour: LENS.crosshair.match(/\d+/g).slice(0, 3).map(Number) },
];
const GAP = 14;

/** How much of a pixel such a line covers. */
const lineOver = ({ width }, [x, y], at, size, ratio) => {
  const across = (distance) => Math.min(Math.max((width * ratio) / 2 + 0.5 - distance, 0), 1);
  const along = (place, middle, end) => {
    const inside = place < middle ? middle - GAP * ratio - place : place - middle - GAP * ratio;
    return Math.min(Math.max(Math.min(inside, place, end - place) + 0.5, 0), 1);
  };
  return Math.max(
    across(Math.abs(x - at[0])) * along(y, at[1], size[1]),
    across(Math.abs(y - at[1])) * along(x, at[0], size[0]),
  );
};

/** Paints a slice over a screen, in the place of its tile. `ground` is the colour around it, and
 * `missing` that of places without a value. Returns the pixels that lines cover. It does not know
 * slices that are smooth and thick, or smooth and without some values. */
export const paintSlice = (sight, tile, stage, { ground, missing }, { pixels, width }) => {
  const { ratio } = stage;
  const { file } = sight;
  const { first, room } = pixelsOf(tile, stage);
  const [left, top] = first;
  const frame = frameOf(sight, tile, stage);
  const [columns, rows] = frame.map(({ axis, step, from }, i) =>
    Array.from({ length: room[i] }, (_, pixel) => {
      const at = from + (pixel + 0.5) * step;
      if (!isIn(sampleAt(at), file.size[axis])) return null;
      return between(at, file.size[axis], sight.isSmooth);
    }),
  );
  /** The codes of a channel along a row. */
  const codesOf = (row) => (channel) =>
    Float64Array.from({ length: file.size[frame[0].axis] }, (_, sample) => {
      const [one, other] = row.slice(0, 2).map((line) => {
        const place = sight.point.with(frame[0].axis, sample).with(frame[1].axis, line);
        return shownAt(sight, tile.across, place, channel).code;
      });
      return one + (other - one) * row[2];
    });
  const point = frame.map(({ axis, step, from }) => (sight.point[axis] - from) / step);
  const isOnLine = (x, y) =>
    sight.view === "slices" &&
    sight.hasLines &&
    [x, y].some((at, i) => Math.abs(at + 0.5 - point[i]) < 1.5 * ratio + 0.5);
  const onLines = [];
  let [last, colours] = [null, null];
  rows.forEach((row, y) => {
    // Many rows are the same.
    if (row && String(row) !== last) colours = colourLine(sight, codesOf(row), columns);
    last = row && String(row);
    for (let x = 0, at = 4 * ((top + y) * width + left); x < room[0]; x += 1, at += 4) {
      const isInside = row && columns[x];
      const plain = isInside ? missing : ground;
      const hasColour = isInside && !Number.isNaN(colours[3 * x]);
      for (let i = 0; i < 3; i += 1) {
        pixels[at + i] = hasColour ? rounded(colours[3 * x + i]) : plain[i];
      }
      if (!isOnLine(x, y)) continue;
      for (const { colour, ...line } of LINES) {
        const covers = line.opacity * lineOver(line, [x + 0.5, y + 0.5], point, room, ratio);
        for (let i = 0; i < 3; i += 1) {
          pixels[at + i] = rounded(pixels[at + i] + (colour[i] - pixels[at + i]) * covers);
        }
      }
      onLines.push(at);
    }
  });
  return onLines;
};
