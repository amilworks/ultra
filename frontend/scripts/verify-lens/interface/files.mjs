/** The files that the interface is checked with. What they hold can be calculated, so every number
 * and every pixel on the screen can be compared with the file.
 *
 * All but those in colour and the heights have whole numbers of 16 bits: a GPU needs other programs
 * for other samples. */
import { documentOf } from "../made.mjs";
import { WATCHED, watched } from "../watched.mjs";

/** The slices across x, y and z: what they are called, and which axis runs to the right and down
 * in them. One with -1 runs against its samples. */
const IMAGE = [
  { name: "YZ", slider: "X", right: [1, 1], down: [2, 1] },
  { name: "XZ", slider: "Y", right: [0, 1], down: [2, 1] },
  { name: "XY", slider: "Z", right: [0, 1], down: [1, 1] },
];

/** The arrays that hold the samples of a type. */
const ARRAYS = { uint8: Uint8Array, uint16: Uint16Array, float32: Float32Array };

/** `offset` is where the first sample lies, and `steps` how far the next one along each axis is.
 * Without a `unit` the file says nothing about sizes. `codeAt` says what is stored at a place, for
 * a channel and a time. If the file holds several `images`, it is the first of them. */
const fileOf = ({ id, name, size, steps, channels, codeAt, times = 1, ...more }) => {
  const { offset = [0, 0, 0], unit = "micrometer", frame = "image", step } = more;
  // Where nobody counts requests, several slices are in one chunk.
  const { depth = 1, positionText, valueText = String, semantics, type = "uint16" } = more;
  const { images, plate, image = images?.[0].path } = more;
  const [width, height] = size;
  const row = (axis) => [...[0, 1, 2].map((one) => (one === axis ? steps[axis] : 0)), offset[axis]];
  const ultra = {
    space: unit ? { unit, frame, index_to_world: [0, 1, 2].flatMap(row) } : undefined,
    channels,
    time: step && { step, unit: "second" },
    images,
    plate,
  };
  const grid = { size, chunk: [width, height, depth], type, times, image };
  return {
    slices: IMAGE,
    /** What a picture is dark and bright with at first. */
    windows: channels.map(({ window }) => window),
    colors: channels.map(({ color = "#ffffff" }) => color),
    isSmooth: false,
    ...more,
    id,
    name,
    size,
    channels,
    times,
    unit: { micrometer: "µm", millimeter: "mm" }[unit] ?? (size[2] > 1 ? "voxels" : "px"),
    spacing: steps.map(Math.abs),
    codeAt,
    valueText,
    /** What is read there. */
    positionText: (place) => positionText(place.map((at, axis) => offset[axis] + steps[axis] * at)),
    /** `wanted` is what somebody says that the numbers are. */
    document: (wanted) => {
      const meant = { ...ultra, semantics: wanted ?? semantics };
      return documentOf({ ...grid, channels: channels.length, ultra: meant });
    },
    chunk: (inStore) => {
      const [time, channel, part] = inStore.split("/c/")[1].split("/").map(Number);
      const codes = ARRAYS[type].from({ length: width * height * depth }, (_, i) => {
        const line = Math.floor(i / width);
        const z = part * depth + Math.floor(line / height);
        return z < size[2] ? codeAt([i % width, line % height, z], channel, time) : 0;
      });
      return Buffer.from(codes.buffer);
    },
  };
};

/** A length in micrometres, with so many digits that two neighbours differ. */
const inMicrometres = (digits) => (position) =>
  `${position.map((at) => at.toFixed(digits)).join(", ")} µm`;

/** One level of brightness on the screen is this much in a file. */
const STEP = 200;
const WINDOW = [0, 255 * STEP];

/** A stack with channels and time points. No two neighbours are the same, whatever tells them
 * apart: a slice, a time point or a channel too far would be seen, and so would a mirrored axis. */
export const CELLS = fileOf({
  id: "lens_cells",
  name: "cells.ome.tif",
  size: [24, 18, 10],
  steps: [0.5, 0.5, 2],
  positionText: inMicrometres(1),
  times: 4,
  step: 1.5,
  channels: [
    { name: "Nuclei", color: "#ff0000", window: WINDOW },
    { name: "Actin", color: "#00ff00", window: WINDOW },
    { name: "Tubulin", color: "#0000ff", window: WINDOW },
  ],
  codeAt: ([x, y, z], channel, time) =>
    STEP * (20 + ((3 * x + 5 * y + 11 * z + 23 * time + 71 * channel) % 220)),
});

/** As large as the cells and quite another picture: yellow, and nowhere more red than green. */
export const YEAST = fileOf({
  id: "lens_yeast",
  name: "yeast.ome.tif",
  size: [24, 18, 10],
  steps: [0.5, 0.5, 2],
  positionText: inMicrometres(1),
  times: 4,
  step: 1.5,
  channels: [{ name: "Septin", color: "#ffff00", window: WINDOW }],
  codeAt: ([x, y, z], _, time) => STEP * (30 + ((7 * x + 4 * y + 13 * z + 31 * time) % 200)),
});

/** The stain of the yeast beside another one, in other colours and shown darker. */
export const MITOSIS = fileOf({
  id: "lens_mitosis",
  name: "mitosis.ome.tif",
  size: [24, 18, 10],
  steps: [0.5, 0.5, 2],
  positionText: inMicrometres(1),
  times: 4,
  step: 1.5,
  channels: [
    { name: "Septin", color: "#ff0000", window: [0, 320 * STEP] },
    { name: "Tubulin", color: "#00ffff", window: WINDOW },
  ],
  codeAt: ([x, y, z], channel, time) =>
    STEP * (20 + ((5 * x + 11 * y + 3 * z + 23 * time + 97 * channel) % 220)),
});

/** A CT of a head: air around it, bone at one side, and soft tissue. Its samples run from the
 * right to the left, from the front to the back and from the feet to the head. */
export const HEAD = fileOf({
  id: "lens_head",
  name: "head.nii",
  size: [20, 24, 12],
  steps: [-0.9, -0.9, 3],
  offset: [9, 9.9, -15],
  unit: "millimeter",
  frame: "patient",
  // The left side of a patient is on the left, and `letters` are at the right and lower edges.
  slices: [
    { name: "Sagittal", slider: "Sagittal", right: [1, -1], down: [2, -1], letters: ["A", "I"] },
    { name: "Coronal", slider: "Coronal", right: [0, -1], down: [2, -1], letters: ["R", "I"] },
    { name: "Axial", slider: "Axial", right: [0, -1], down: [1, 1], letters: ["R", "P"] },
  ],
  channels: [{ slope: 1, intercept: -1024, unit: "HU" }],
  // The brain window, from 0 to 80.
  windows: [[1024, 1104]],
  isSmooth: true,
  positionText: (position) => {
    const parts = position.map((at, axis) => {
      const [positive, negative] = ["RL", "AP", "SI"][axis];
      const text = Math.abs(at).toFixed(1);
      return `${at < 0 && Number(text) > 0 ? negative : positive} ${text}`;
    });
    return `${parts.join(" ")} mm`;
  },
  valueText: (code) => `${code - 1024} HU`,
  codeAt: ([x, y, z]) => {
    if (x === 0 || y === 0) return 24;
    return x === 19 ? 2024 : 1024 + ((7 * x + 3 * y + 5 * z) % 80);
  },
});

/** It has samples, and says nothing about them. */
export const PLAIN = fileOf({
  id: "lens_plain",
  name: "stack.tif",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  positionText: (position) => `${position.join(", ")} voxels`,
  channels: [{}],
  codeAt: ([x, y, z]) => STEP * (20 + ((3 * x + 5 * y + 11 * z) % 220)),
});

/** A picture without depth. Its three channels are one colour. */
export const PHOTO = fileOf({
  id: "lens_photo",
  name: "photo.png",
  size: [24, 18, 1],
  steps: [1, 1, 1],
  unit: null,
  type: "uint8",
  semantics: "rgb",
  positionText: ([x, y]) => `${x}, ${y} px`,
  channels: [
    { name: "Red", color: "#ff0000", window: [0, 255] },
    { name: "Green", color: "#00ff00", window: [0, 255] },
    { name: "Blue", color: "#0000ff", window: [0, 255] },
  ],
  codeAt: ([x, y], channel) => 20 + ((3 * x + 5 * y + 71 * channel) % 220),
});

/** A stack in colour that uses a small part of what 8 bits hold, and does not say so. */
export const DARK = fileOf({
  id: "lens_dark",
  name: "dark.tif",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  type: "uint8",
  semantics: "rgb",
  positionText: (position) => `${position.join(", ")} voxels`,
  channels: [{}, {}, {}],
  colors: ["#ff0000", "#00ff00", "#0000ff"],
  codeAt: ([x, y, z], channel) => (3 * x + 5 * y + 11 * z + 17 * channel) % 41,
});

/** Measured heights. Where nothing came back, in a corner of every slice but the last one, there is
 * no number. */
export const HEIGHTS = fileOf({
  id: "lens_heights",
  name: "heights.tif",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  type: "float32",
  positionText: (position) => `${position.join(", ")} voxels`,
  valueText: (height) => (Number.isNaN(height) ? "No data" : String(height)),
  channels: [{ window: [0, 55] }],
  codeAt: ([x, y, z]) => (z < 9 && x + y < 12 ? NaN : (20 + ((3 * x + 5 * y + 11 * z) % 200)) / 4),
});

/** There is nothing in the slices in the middle, where a stack opens. */
export const HOLLOW = fileOf({
  id: "lens_hollow",
  name: "hollow.tif",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  positionText: (position) => `${position.join(", ")} voxels`,
  channels: [{}],
  codeAt: ([x, y, z]) => (z > 2 && z < 8 ? 0 : STEP * (20 + ((3 * x + 5 * y + 11 * z) % 220))),
});

/** The stain has failed. There is something only in the other channel, which starts hidden because
 * its name stands for transmitted light. */
export const UNSTAINED = fileOf({
  id: "lens_unstained",
  name: "unstained.ome.tif",
  size: [24, 18, 1],
  steps: [0.5, 0.5, 1],
  positionText: ([x, y]) => `${x.toFixed(1)}, ${y.toFixed(1)} µm`,
  channels: [
    { name: "BF", color: "#ffffff" },
    { name: "GFP", color: "#00ff00" },
  ],
  codeAt: ([x, y], channel) => (channel === 0 ? STEP * (20 + ((3 * x + 5 * y) % 220)) : 0),
});

/** Round cells that a program has found, each with a number of its own, in no order. Nothing in the
 * file says that this is more than brightness. */
const foundCells = (names) =>
  fileOf({
    ...names,
    size: [96, 72, 1],
    steps: [0.5, 0.5, 1],
    positionText: ([x, y]) => `${x.toFixed(1)}, ${y.toFixed(1)} µm`,
    codeAt: ([x, y]) => {
      const cell = 4 * Math.floor(y / 24) + Math.floor(x / 24);
      const isWithin = Math.hypot((x % 24) - 11.5, (y % 24) - 11.5) < 7 + (cell % 4);
      return isWithin ? 1 + ((5 * cell + 3) % 12) : 0;
    },
  });

/** It is called like labels. */
export const MASKS = foundCells({ id: "lens_masks", name: "cells_cp_masks.tif", channels: [{}] });

/** It is not, and says how bright it is, as ImageJ writes it. */
export const NUCLEI = foundCells({
  id: "lens_nuclei",
  name: "nuclei.tif",
  channels: [{ window: [0, 12] }],
});

/** The stain in which a program has found cells, and what it has found, in one store. */
const FOUND_IN = {
  id: "lens_store",
  name: "cells.ome.zarr",
  images: [
    { path: "0", name: "Actin" },
    { path: "1", name: "Labels" },
  ],
};
const STAIN = fileOf({
  ...FOUND_IN,
  size: [96, 72, 1],
  steps: [0.5, 0.5, 1],
  positionText: ([x, y]) => `${x.toFixed(1)}, ${y.toFixed(1)} µm`,
  channels: [{ window: WINDOW }],
  codeAt: ([x, y]) => STEP * (100 + ((3 * x + 5 * y) % 100)),
});
const FOUND = foundCells({ ...FOUND_IN, image: "1", channels: [{ window: [0, 12] }] });
export const STORE = {
  ...STAIN,
  labels: FOUND,
  document: (wanted, path) => (path === "1" ? FOUND : STAIN).document(wanted),
  chunk: (inStore) => (inStore.startsWith("1/") ? FOUND : STAIN).chunk(inStore),
};

/** Stained tissue in a block of white. */
export const TISSUE = fileOf({
  id: "lens_tissue",
  name: "tissue.tif",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  type: "uint8",
  semantics: "rgb",
  positionText: (position) => `${position.join(", ")} voxels`,
  channels: [{}, {}, {}],
  colors: ["#ff0000", "#00ff00", "#0000ff"],
  codeAt: ([x, y, z], channel) => {
    const isWithin = x > 4 && x < 19 && y > 3 && y < 14 && z > 1 && z < 8;
    return isWithin ? 60 + ((3 * x + 5 * y + 11 * z + 37 * channel) % 120) : 240;
  },
});

/** Everything about it is long: its name, the names of its channels, and its numbers. The name of
 * the other picture in it has no space. */
export const SCREEN = fileOf({
  id: "lens_screen",
  name: "2026-12-02_HeLa_FUCCI_plate-03_well-B07_site-12_deconvolved_registered.ome.tif",
  size: [24, 18, 120],
  depth: 120,
  steps: [0.1625, 0.1625, 0.3],
  positionText: inMicrometres(1),
  times: 12_000,
  step: 0.25,
  channels: Array.from({ length: 12 }, (_, channel) => ({
    name: `Anti-acetylated tubulin, clone 6-11B-${channel + 1}, Alexa Fluor 488`,
    window: WINDOW,
  })),
  images: [
    { path: "0", name: "Overview" },
    {
      path: "1",
      name: "HeLa_FUCCI_plate03_wellB07_site12_DAPI_FITC_TRITC_Cy5_deconvolved_registered_merged",
    },
  ],
  codeAt: ([x, y, z], channel, time) => STEP * (20 + ((3 * x + 5 * y + z + time + channel) % 220)),
});

/** A plate, of which each field is a flat picture with samples of its own. `fieldAt` is the file
 * that is seen in a field, and `open` is the one that is seen first. */
const plateOf = ({ plate, fields, open, codeIn, ...like }) => {
  const fieldAt = (path) => {
    const [row, column, field] = path.split("/");
    const paths = Array.from({ length: fields }, (_, one) => ({ path: `${row}/${column}/${one}` }));
    const place = [plate.wells.indexOf(`${row}/${column}`), Number(field)];
    return fileOf({
      ...like,
      size: [24, 18, 1],
      steps: [0.5, 0.5, 1],
      positionText: ([x, y]) => `${x.toFixed(1)}, ${y.toFixed(1)} µm`,
      image: path,
      plate: { ...plate, fields: paths },
      field: { index: Number(field), count: fields },
      codeAt: ([x, y], channel) => codeIn(place, 3 * x + 5 * y, channel),
    });
  };
  return {
    ...fieldAt(open),
    fieldAt,
    document: (wanted, path) => fieldAt(path || open).document(wanted),
    chunk: (inStore) => fieldAt(inStore.split("/", 3).join("/")).chunk(inStore),
  };
};
const SIX_WELLS = {
  rows: ["A", "B"],
  columns: ["1", "2", "3"],
  wells: ["A/1", "A/3", "B/2", "B/3"],
};

/** A2 and B1 hold nothing. A well or a field too far would be seen. */
export const PLATE = plateOf({
  id: "lens_plate",
  name: "plate.ome.zarr",
  plate: SIX_WELLS,
  fields: 2,
  open: "B/2/0",
  channels: [
    { name: "DAPI", color: "#0080ff", window: WINDOW },
    { name: "GFP", color: "#80ff00", window: WINDOW },
  ],
  codeIn: ([well, field], at, channel) =>
    STEP * (20 + ((at + 41 * well + 97 * field + 71 * channel) % 220)),
});

/** One that does not say how bright it is. The first well is empty, and each is brighter than the
 * one before. */
export const DOSES = plateOf({
  id: "lens_doses",
  name: "doses.ome.zarr",
  plate: SIX_WELLS,
  fields: 1,
  open: "B/2/0",
  channels: [{}],
  codeIn: ([well], at) => (well === 0 ? 100 : 100 + (at % 100) * 100 * well),
});

/** Slices across x and y need all 185 MB of its finest level, which has an image in each chunk. No
 * picture of it is compared, so what it holds is everywhere the same. */
export const DEEP = {
  id: "lens_deep",
  name: "deep.tif",
  document: () => {
    const grid = { size: [1024, 1024, 176], chunk: [1024, 1024, 1], levels: 4, type: "uint8" };
    return documentOf({ ...grid, ultra: { channels: [{ window: [0, 255] }] } });
  },
  chunk: (inStore) => BYTES.subarray(0, (1024 >> Number(inStore[0])) ** 2),
};
const BYTES = Buffer.from(Array.from({ length: 1024 * 1024 }, (_, i) => i % 251));

/** Its finest level has 268 MB, and a phone has less memory for pictures. But only a branch goes
 * through it, and the store has no chunks for what is empty. The layers of the branch are bright
 * and dark in turn, and coarser levels have their average. So one can see which level is shown. */
export const BRANCH = {
  id: "lens_branch",
  name: "branch.tif",
  /** How bright the middle is seen, of 255. */
  brightness: { finest: 255, coarser: 155 },
  document: () => {
    const grid = { size: [512, 512, 512], chunk: [64, 64, 64], levels: 4, type: "uint16" };
    return documentOf({ ...grid, ultra: { channels: [{ window: WINDOW }] } });
  },
  chunk: (inStore) => {
    const [level, , , , part, row, column] = inStore.split("/").map(Number);
    const codes = new Uint16Array(64 ** 3);
    for (let i = 0; i < codes.length; i += 1) {
      const x = (64 * column + (i & 63)) << level;
      const y = (64 * row + ((i >> 6) & 63)) << level;
      const z = (64 * part + (i >> 12)) << level;
      const isWithin = Math.abs(x - y) < 16 && Math.abs(z - 256) < 16;
      if (isWithin) codes[i] = STEP * (level > 0 ? 155 : z % 2 === 0 ? 55 : 255);
    }
    return codes.some(Boolean) ? Buffer.from(codes.buffer) : null;
  },
};

/** A video. It is packed with losses, so `interface/watching.mjs` has rules of its own for it. */
export const RECORDING = {
  ...(await watched(WATCHED[0])),
  id: "lens_recording",
  name: "recording.webm",
  contentType: "video/webm",
  size: [90, 62, 1],
  spacing: [1, 1, 1],
  slices: IMAGE,
  channels: [{}, {}, {}],
};

/** The structure of a metal, in an HDF5 file. It holds more than pictures: what that is, the mock
 * server says, which knows a file by this name. */
export const METAL = fileOf({
  id: "file_hdf5_dream3d",
  name: "metal.dream3d",
  format: "hdf5",
  size: [24, 18, 10],
  steps: [1, 1, 1],
  unit: null,
  positionText: (position) => `${position.join(", ")} voxels`,
  channels: [{ window: WINDOW }],
  codeAt: ([x, y, z]) => STEP * (20 + ((5 * x + 3 * y + 13 * z) % 220)),
});

export const FILES = [
  ...[CELLS, YEAST, MITOSIS, HEAD, PLAIN, PHOTO, DARK, HEIGHTS],
  ...[HOLLOW, UNSTAINED, MASKS, NUCLEI, STORE, TISSUE, SCREEN, PLATE, DOSES, DEEP, BRANCH],
  ...[RECORDING, METAL],
];

/** As the server lists them. */
export const RECORDS = FILES.map(({ id, name, contentType = "image/tiff" }) => ({
  file_id: id,
  original_name: name,
  content_type: contentType,
  size_bytes: 1_000_000,
  sha256: id,
  source_type: "upload",
  resource_kind: "image",
  created_at: "2026-06-07T12:00:00.000Z",
  has_thumbnail: false,
  tags: [],
  metadata: {},
  share_summary: {
    share_status: "private",
    active_grant_count: 0,
    shared_by_me: false,
    shared_with_me: false,
  },
}));
