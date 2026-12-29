/** For tests: files as the engine describes them, and a stage to show them on. */
import { readFileSync } from "node:fs";
import type { Opened, SourceChannel, SourceInfo, Vec3 } from "./engine/protocol";
import { initSync, LensReader } from "./engine/wasm/data";
import type { Surface } from "./model/layout";
import { entriesToSave, provenanceOf, type SavedMask } from "./model/savedMasks";
import type { Plate } from "./model/plate";
import { describeFile, type LensFile } from "./model/source";

// The real engine: how a file is shown at first is its choice, and the interface goes by it.
initSync({ module: readFileSync("src/lens/engine/wasm/data_bg.wasm") });

/** Units by their short form. */
const UNITS = { "µm": "micrometer", mm: "millimeter" };

export interface FileLike {
  size: Vec3;
  spacing?: Vec3;
  /** Instead of `spacing`: x, y and z column by column, then the place of the first sample. */
  indexToWorld?: number[];
  unit?: keyof typeof UNITS;
  times?: number;
  /** `null` if the file does not say how far apart its time points are. */
  timeAxis?: SourceInfo["timeAxis"];
  /** Of each time point, if they are not equally far apart. */
  moments?: number[];
  isFilm?: boolean;
  channels?: readonly Partial<Omit<SourceChannel, "invert">>[];
  dataType?: string;
  isPatient?: boolean;
  semantics?: SourceInfo["semantics"];
  /** The number of resolution levels. Each is half as fine as the one before. */
  levels?: number;
  /** The first of them that the server has to compute. */
  computedFrom?: number;
  /** Whether the server cuts slices across x and y from the file. */
  isCutAcross?: boolean;
  images?: Opened["images"];
  notes?: string[];
  /** The plate that it is a field of. */
  plate?: Plate;
  /** Whether there is more in it than pictures, which the engine does not know. */
  hasMore?: boolean;
}

/** What the server says about such a file: `engine/docs/wire.md`, section 1. */
const documentOf = (like: FileLike): string => {
  const { size, spacing: [x, y, z] = [1, 1, 1], unit, times = 1, levels = 1 } = like;
  const { indexToWorld = [x, 0, 0, 0, y, 0, 0, 0, z, 0, 0, 0], channels = [{}] } = like;
  const { dataType = "uint16", semantics = "intensity", isPatient = false } = like;
  const { timeAxis = times > 1 ? { step: 0.8, unit: "second" } : null, images, notes } = like;
  const { moments, isFilm = false } = like;
  const names = ["t", "c", "z", "y", "x"];
  const kinds = ["time", "channel", "space", "space", "space"];
  const steps = Array.from({ length: levels }, (_, level) => 2 ** level);
  const multiscale = {
    axes: names.map((name, axis) => ({ name, type: kinds[axis] })),
    datasets: steps.map((step, level) => ({
      path: String(level),
      coordinateTransformations: [{ type: "scale", scale: [1, 1, step, step, step] }],
    })),
  };
  const group = {
    zarr_format: 3,
    node_type: "group",
    attributes: { ome: { version: "0.5", multiscales: [multiscale] } },
  };
  const arrayOf = (path: string, step: number, chunk: Vec3): [string, string] => {
    const samples = size.map((all) => Math.ceil(all / step));
    const array = {
      zarr_format: 3,
      node_type: "array",
      shape: [times, channels.length, ...samples.reverse()],
      data_type: dataType,
      chunk_grid: { name: "regular", configuration: { chunk_shape: [1, 1, ...chunk] } },
      chunk_key_encoding: { name: "default" },
      fill_value: 0,
      codecs: [{ name: "bytes", configuration: { endian: "little" } }],
      dimension_names: names,
    };
    return [`${path}/zarr.json`, JSON.stringify(array)];
  };
  const arrays = steps.map((step, level) => arrayOf(String(level), step, [1, 64, 64]));
  const across = like.isCutAcross ? { x: "across/x", y: "across/y" } : undefined;
  if (across) arrays.push(arrayOf(across.x, 1, [64, 64, 8]), arrayOf(across.y, 1, [64, 8, 64]));
  return JSON.stringify({
    format: "ultra-lens",
    version: 1,
    store: "store/",
    metadata: { "zarr.json": JSON.stringify(group), ...Object.fromEntries(arrays) },
    ultra: {
      semantics,
      space: {
        // Row by row, with the place of the first sample at the end of each.
        index_to_world: [0, 1, 2].flatMap((row) => [0, 3, 6, 9].map((at) => indexToWorld[at + row])),
        unit: unit && UNITS[unit],
        frame: isPatient ? "patient" : "image",
      },
      channels: channels.map(({ window, scale, ...channel }) => ({
        ...channel,
        ...scale,
        window: window && [window.low, window.high],
      })),
      time: timeAxis && { ...timeAxis, at: moments },
      video: isFilm ? {} : undefined,
      images,
      notes,
      computed_from: like.computedFrom,
      across,
    },
  });
};

export const openedLike = (like: FileLike): Opened => {
  const reader = new LensReader(documentOf(like), 1, 1);
  const opened = JSON.parse(reader.opened()) as Opened;
  reader.free();
  return opened;
};

export const fileLike = (like: FileLike): LensFile =>
  describeFile(openedLike(like), like);

/** A CT scan with thick slices. */
export const SCAN: FileLike = {
  size: [512, 512, 40],
  spacing: [0.5, 0.5, 5],
  unit: "mm",
  dataType: "int16",
  isPatient: true,
  channels: [{ name: "CT", unit: "HU" }],
};
/** A stack whose file does not say how far apart its planes are. The engine draws them as close as
 * the pixels. */
export const GUESSED: FileLike = {
  size: [100, 80, 20],
  spacing: [0.65, 0.65, 0.65],
  unit: "µm",
  notes: ["space:assumed:z"],
};
/** Cells under a microscope: a stack with four channels, over time. */
export const CELLS: FileLike = {
  size: [1024, 1024, 96],
  spacing: [0.1, 0.1, 0.5],
  unit: "µm",
  times: 12,
  levels: 3,
  channels: [
    { name: "DAPI", color: "#0000ff", window: { low: 100, high: 2000 } },
    { name: "GFP", color: "#00ff00", window: { low: 50, high: 900 } },
    { name: null, color: "#ff0000", window: { low: 0, high: 400 } },
    { name: "Cy5", color: "#ff00ff", window: { low: 0, high: 65_535 }, active: false },
  ],
};
/** A photograph. */
export const PHOTO: FileLike = {
  size: [1600, 900, 1],
  dataType: "uint8",
  semantics: "rgb",
  channels: [{ name: "Red" }, { name: "Green" }, { name: "Blue" }],
};
/** A video. */
export const FILM: FileLike = {
  ...PHOTO,
  size: [1280, 720, 1],
  levels: 3,
  times: 2400,
  timeAxis: { step: 1 / 30, unit: "second" },
  isFilm: true,
};
/** One whose pictures were taken when something happened. */
export const UNEVEN_FILM: FileLike = {
  ...FILM,
  times: 5,
  timeAxis: { step: 0.1, unit: "second" },
  moments: [0, 0.04, 0.08, 0.36, 0.4],
};
/** One with more than 8 bits for a colour. */
export const DEEP_PHOTO: FileLike = { ...PHOTO, dataType: "uint16" };
/** A colour picture with depth, such as photographs of slices, or cells in three colours. */
export const COLOR_STACK: FileLike = { ...PHOTO, size: [800, 600, 40] };
/** What belongs to which organ. */
export const ORGANS: FileLike = { ...SCAN, semantics: "labels", dataType: "uint8", channels: [{}] };
/** A thin section with more channels than can be shown together. */
export const STAINS: FileLike = {
  size: [2000, 1500, 1],
  spacing: [0.5, 0.5, 1],
  unit: "µm",
  channels: Array.from({ length: 44 }, (_, channel) => ({ name: `CD${channel + 3}` })),
};

/** The digest of a file with which something is saved. */
export const SHA = "ab".repeat(32);
interface Saving {
  t?: number;
  revision?: number;
  /** In a plate: which field it is from, and what its channel is called. */
  field?: string;
  name?: string;
}
/** A threshold that is saved with a file, for its first channel. */
export const savedMask = (
  code: number,
  { t = 0, revision = 1, field, name }: Saving = {},
): SavedMask => {
  const otsu = { code: 77, samples: 9, planes: [0], isExact: true, isUsual: true };
  const provenance = provenanceOf(otsu, { channel: 0, t, sha256: SHA, field });
  return { ...entriesToSave([], code, provenance, undefined, name)[0], revision };
};

/** The stage in a window of 1440 × 900, on a screen with a pixel ratio of 2. */
export const SURFACE: Surface = {
  width: 772,
  height: 796,
  device: [1544, 1592],
  pixelRatio: 2,
  colors: {
    page: "#fafbfb",
    slice: "#e5e5e5",
    volume: "#08090b",
    pending: "#c3c5c7",
    lines: "#73dfff",
  },
};
