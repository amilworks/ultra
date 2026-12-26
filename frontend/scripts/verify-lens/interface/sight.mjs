/** What is to be seen of a file, and where. It follows from what somebody has done, by the rules of
 * `engine/docs/picture.md`.
 *
 * A stage has `tiles` in CSS pixels of the page and the `ratio` of the screen. */

/** The rules for edges, and for slices that are shown whole. */
export const EDGE = 0.0019;
const MARGIN = 1.02;

const product = (a, b) =>
  a.map((row) => row.map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
const aroundX = (angle) => {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return [
    [1, 0, 0],
    [0, cos, -sin],
    [0, sin, cos],
  ];
};
const aroundY = (angle) => {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return [
    [cos, 0, sin],
    [0, 1, 0],
    [-sin, 0, cos],
  ];
};

/** How a volume is turned. The columns are what is to the right, down, and away from the eye. */
export const SEEN_FROM = {
  Tilted: product(aroundY(-0.6), aroundX(-0.45)),
  Front: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  Top: [
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0],
  ],
  Side: [
    [0, 0, 1],
    [0, 1, 0],
    [-1, 0, 0],
  ],
};

/** The same after a hand has moved over the volume by so many pixels. */
export const turned = (sight, [right, down]) => {
  const turn = product(aroundY(0.007 * right), aroundX(-0.007 * down));
  return { ...sight, turn: product(sight.turn, turn) };
};

/** What is seen of a file that has just been opened. `scale` is the length of a CSS pixel, or
 * `null` while all slices are shown whole. `center` is what lies in the middle of them, and
 * `pointer` where the mouse is on the page. */
export const firstSight = (file) => ({
  file,
  view: "2d",
  point: file.size.map((edge) => Math.floor(edge / 2)),
  /** In 2D nobody sees it before somebody has put it somewhere. */
  isPointSet: false,
  time: 0,
  shown: file.channels.map((_, channel) => channel).slice(0, 3),
  /** Whether each number has a colour of its own. Then a slice is all that can be painted. */
  isLabels: false,
  /** Channels that a server does not give. */
  lost: [],
  windows: file.windows,
  colors: file.colors,
  gammas: file.channels.map(() => 1),
  /** Channels with their dark and bright turned round. */
  negatives: [],
  /** Channels whose values outside of their window are marked. */
  marked: [],
  isBrightest: false,
  isSmooth: file.isSmooth,
  /** Whether lines show in Slices where the others are. */
  hasLines: true,
  /** Whether the numbers of slice and time stand beside the picture. */
  hasPanel: true,
  /** How much of the file a slice shows, as a length. 0 is one slice of the file. */
  thickness: 0,
  projection: "maximum",
  scale: null,
  center: file.size.map((edge) => (edge - 1) / 2),
  pointer: null,
  turn: SEEN_FROM.Tilted,
  /** How a volume is drawn. */
  mode: "maximum",
  /** The first and the last slice of a volume that are left. */
  cut: file.size.map((edge) => [0, edge - 1]),
});

/** The slices of the file that a slice shows as one: the first, and the one after the last. */
export const slabOf = ({ file, point, thickness }, across) => {
  const count = Math.max(Math.round(thickness / file.spacing[across]), 1);
  const first = point[across] - Math.floor((count - 1) / 2);
  return [Math.max(first, 0), Math.min(first + count, file.size[across])];
};

/** What a slice shows of a channel at a place: the largest or the smallest of the samples behind
 * each other, with the number of its slice, or their average. */
export const shownAt = (sight, across, place, channel) => {
  const { file, time, projection } = sight;
  const [first, end] = slabOf(sight, across);
  const codes = Array.from({ length: end - first }, (_, i) =>
    file.codeAt(place.with(across, first + i), channel, time),
  );
  if (codes.length === 1) return { code: codes[0] };
  if (projection === "mean") return { code: codes.reduce((a, b) => a + b) / codes.length };
  const code = projection === "maximum" ? Math.max(...codes) : Math.min(...codes);
  return { code, slice: first + codes.indexOf(code) };
};

/** The channels that are in the picture. */
export const channelsIn = ({ shown, lost }) => shown.filter((channel) => !lost.includes(channel));

/** The slices of a stage, without the volume. */
export const slicesOf = ({ tiles }) => tiles.filter(({ across }) => across < 3);

/** How long a CSS pixel is. All slices on a stage have one scale. A volume that is shown whole has
 * room to turn. */
export const scaleOf = ({ file, scale }, stage) => {
  const lengths = file.size.map((edge, axis) => edge * file.spacing[axis]);
  const whole = ({ across, width, height }) => {
    if (across === 3) return Math.hypot(...lengths) / Math.min(width, height);
    const { right, down } = file.slices[across];
    return MARGIN * Math.max(lengths[right[0]] / width, lengths[down[0]] / height);
  };
  const slices = slicesOf(stage);
  return scale ?? Math.max(...(slices.length > 0 ? slices : stage.tiles).map(whole));
};

/** The pixels of the screen that a tile has: the first one, and how many, to the right and down. A
 * stage begins with a whole pixel, and so does every tile on it. */
export const pixelsOf = (tile, { tiles: [corner], ratio }) => {
  const pixel = (at) => Math.round(at * ratio);
  const along = (edge, length) => {
    const from = tile[edge] - corner[edge];
    return [pixel(from), pixel(from + tile[length])];
  };
  const [[left, right], [top, bottom]] = [along("x", "width"), along("y", "height")];
  return {
    first: [pixel(corner.x) + left, pixel(corner.y) + top],
    room: [right - left, bottom - top],
  };
};

/** Pixels of whole samples, and samples of whole pixels, have common edges. */
const align = (edge, step) => {
  const isWhole = (x) => Math.round(x) >= 1 && Math.abs(x - Math.round(x)) < 1e-6 * Math.max(x, 1);
  let unit = 0;
  if (isWhole(step)) unit = Math.round(step);
  else if (isWhole(1 / step)) unit = 1 / Math.round(1 / step);
  return unit ? Math.round((edge + 0.5) / unit) * unit - 0.5 : edge;
};

/** How a slice lies on its tile, to the right and down: the axis, the place in the data at the edge
 * of the tile, and how much farther the next pixel of the screen is. */
export const frameOf = (sight, tile, stage) => {
  const { file, center } = sight;
  const { right, down } = file.slices[tile.across];
  const along = ([axis, sign], pixels) => {
    const size = scaleOf(sight, stage) / stage.ratio / file.spacing[axis];
    const edge = center[axis] - (sign * size * pixels) / 2;
    return { axis, step: sign * size, from: align(edge, size) };
  };
  const { room } = pixelsOf(tile, stage);
  return [along(right, room[0]), along(down, room[1])];
};

export const sampleAt = (at) => Math.floor(at + 0.5 + EDGE);
export const isIn = (sample, edge) => sample >= 0 && sample < edge;

/** The slice of a stage under a point of the page. */
export const sliceUnder = (stage, [right, down]) =>
  slicesOf(stage).find(
    ({ x, y, width, height }) => right >= x && down >= y && right < x + width && down < y + height,
  );

/** The place in the data at a point of the page, also between the samples, or `null` beside the
 * slices. */
export const placeAt = (sight, stage, point) => {
  const tile = sliceUnder(stage, point);
  if (!tile) return null;
  const place = [...sight.point];
  const { first } = pixelsOf(tile, stage);
  frameOf(sight, tile, stage).forEach(({ axis, step, from }, i) => {
    // A mouse is at the corner of a pixel, or seems to be a tiny bit before it.
    const pixel = Math.floor(point[i] * stage.ratio + 0.001) - first[i];
    place[axis] = from + (pixel + 0.5) * step;
  });
  return place;
};

/** The sample under a point of the page, or `null` if there is none. */
export const placeUnder = (sight, stage, point) => {
  const place = placeAt(sight, stage, point)?.map(sampleAt);
  return place?.every((at, axis) => isIn(at, sight.file.size[axis])) ? place : null;
};

const tileAcross = (stage, across) => stage.tiles.find((tile) => tile.across === across);

/** Where a place in the data is on the page, in the slice across an axis. */
export const pointOf = (sight, stage, across, place) => {
  const tile = tileAcross(stage, across);
  const { first } = pixelsOf(tile, stage);
  return frameOf(sight, tile, stage).map(
    ({ axis, step, from }, i) => (first[i] + (place[axis] - from) / step) / stage.ratio,
  );
};

/** The same after somebody has moved a slice by so many pixels. */
export const moved = (sight, stage, across, by) => {
  const { file } = sight;
  const { right, down } = file.slices[across];
  const scale = scaleOf(sight, stage);
  const center = [...sight.center];
  [right, down].forEach(([axis, sign], i) => {
    center[axis] -= (sign * by[i] * scale) / file.spacing[axis];
  });
  return { ...sight, scale, center };
};

/** The same after a slice was enlarged. What lies under the point `at` of the page stays there. */
export const zoomed = (sight, stage, across, factor, at) => {
  const { x, y, width, height } = tileAcross(stage, across);
  const [right, down] = [at[0] - x - width / 2, at[1] - y - height / 2];
  const larger = { ...sight, scale: scaleOf(sight, stage) / factor };
  const next = moved(larger, stage, across, [right * (1 - factor), down * (1 - factor)]);
  // The other slices are enlarged around the point.
  next.center[across] = sight.point[across] + (sight.center[across] - sight.point[across]) / factor;
  return next;
};
