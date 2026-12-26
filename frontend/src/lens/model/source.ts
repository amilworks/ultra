/** What never changes while a file is open, worked out once from its description. */
import type { Opened, SourceChannel, SourceInfo, Vec3 } from "../engine/protocol";
import type { Plate } from "./plate";

/** x, y and z. */
export type Axis = 0 | 1 | 2;
export const AXES = [0, 1, 2] as const;

export interface SliceDirection {
  /** The axis across the slice. */
  axis: Axis;
  /** What the slice is called: `Axial`, or `XY`. */
  slice: string;
  /** What the slider through the slices is called: `Axial`, or `Z`. */
  slider: string;
}

export interface LensFile {
  opened: Opened;
  /** The plate of wells that it is a field of. */
  plate: Plate | null;
  /** Samples along x, y and z. */
  size: Vec3;
  /** From one sample to the next along x, y and z, in the unit of the file. */
  spacing: Vec3;
  /** The axes for which the file has no such distance. The one above is a guess, which places the
   * samples in the picture. Nobody may read or measure it. */
  guessed: Axis[];
  /** The slices across the three axes, in the order in which they are shown. */
  directions: [SliceDirection, SliceDirection, SliceDirection];
  /** Whether it lies in a patient, so that slices have names and edges have letters. */
  isPatient: boolean;
  isLabels: boolean;
  /** Whether it may turn out to hold labels: it has whole numbers in a single channel, and nobody
   * has said what they are. */
  mayBeLabels: boolean;
  isRgb: boolean;
  /** Whether there is a window to choose. Labels have none, and a photo is shown as it is: one
   * colour picture of 8 bits. With more bits, or in a stack or series, the colours are measured
   * and may be dark. They share a window. */
  hasContrast: boolean;
  /** Whether there are slices in all three directions, and a body to look at from outside. */
  hasDepth: boolean;
  /** The axis across a flat picture. `null` for data with depth. */
  flat: Axis | null;
  /** Whether lengths have a meaning beyond the number of samples. */
  isCalibrated: boolean;
  /** Whether there is more in the file than pictures, such as tables. The workspace shows that. */
  hasMore: boolean;
}

const PLANES: LensFile["directions"] = [
  { axis: 2, slice: "XY", slider: "Z" },
  { axis: 1, slice: "XZ", slider: "Y" },
  { axis: 0, slice: "YZ", slider: "X" },
];

/** By their names in the patient, if each axis has one of its own. */
const directionsOf = ({ anatomy }: Opened): LensFile["directions"] => {
  const named = (["axial", "coronal", "sagittal"] as const).map((name) => {
    const axis = AXES.find((candidate) => anatomy[candidate] === name);
    const title = name.charAt(0).toUpperCase() + name.slice(1);
    return axis === undefined ? null : { axis, slice: title, slider: title };
  });
  const [axial, coronal, sagittal] = named;
  return axial && coronal && sagittal ? [axial, coronal, sagittal] : PLANES;
};

/** The way from one sample to the next along an axis, in the unit of the file. The matrix comes
 * column by column: one for each axis, and as the fourth the place of the first sample. */
export const columnOf = ({ info }: Opened, index: Axis | 3): Vec3 =>
  info.space.indexToWorld.slice(index * 3, index * 3 + 3) as Vec3;

/** As in `SourceInfo::has_windows` of the engine. Where that waits for a window and nobody looks
 * for one, nothing is shown. */
const hasWindows = ({ semantics, voxel, times }: SourceInfo, [, , planes]: Vec3): boolean =>
  semantics === "intensity" ||
  (semantics === "rgb" && (voxel !== "u8" || planes > 1 || times > 1));

/** What the engine does not know about a file. */
export interface About {
  /** The plate that it is a field of. */
  plate?: Plate | null;
  /** Whether the server or somebody has said what the numbers are. */
  isSaid?: boolean;
  /** Whether there is more in it than pictures. */
  hasMore?: boolean;
}

export const describeFile = (
  opened: Opened,
  { plate = null, isSaid = false, hasMore = false }: About = {},
): LensFile => {
  const { info, units, notes } = opened;
  const { size } = info.levels[0].geometry;
  const flat = ([2, 1, 0] as const).find((axis) => size[axis] === 1) ?? null;
  return {
    opened,
    plate,
    size,
    spacing: AXES.map((axis) => Math.hypot(...columnOf(opened, axis))) as Vec3,
    guessed: AXES.filter((axis) => notes.includes(`space:assumed:${"xyz"[axis]}`)),
    directions: directionsOf(opened),
    isPatient: info.space.frame === "patient",
    isLabels: info.semantics === "labels",
    mayBeLabels:
      !isSaid &&
      info.semantics === "intensity" &&
      info.channels.length === 1 &&
      isWhole({ opened }, 0),
    isRgb: info.semantics === "rgb",
    hasContrast: hasWindows(info, size),
    hasDepth: flat === null,
    flat,
    isCalibrated: units.length !== "px" && units.length !== "voxels",
    hasMore,
  };
};

/** Some files have names that consist of spaces. */
export const nameInFile = ({ name }: SourceChannel): string | undefined => name?.trim();

/** Whether there is anything to set. A photo has nothing. */
export const hasPanel = ({ isLabels, hasContrast, hasDepth, opened, plate }: LensFile): boolean =>
  plate !== null ||
  isLabels ||
  hasContrast ||
  hasDepth ||
  opened.info.times > 1 ||
  opened.images.length > 1;

/** The axes along which samples lie next to each other. */
export const axesOf = ({ flat }: LensFile): Axis[] => AXES.filter((axis) => axis !== flat);

export const directionAcross = ({ directions }: LensFile, axis: Axis): SliceDirection =>
  directions.find((direction) => direction.axis === axis) as SliceDirection;

/** Where a place in the data lies, in the unit of the file. */
export const toWorld = ({ opened }: LensFile, place: Vec3): Vec3 => {
  const columns = AXES.map((axis) => columnOf(opened, axis));
  const start = columnOf(opened, 3);
  return AXES.map((row) =>
    AXES.reduce<number>((sum, axis) => sum + columns[axis][row] * place[axis], start[row]),
  ) as Vec3;
};

/** The distance of two places in the data, in the unit of the file. */
export const distance = (file: LensFile, from: Vec3, to: Vec3): number => {
  const [a, b] = [toWorld(file, from), toWorld(file, to)];
  return Math.hypot(...AXES.map((axis) => a[axis] - b[axis]));
};

/** What a channel is called. Channels count from 1. */
export const channelName = ({ opened }: LensFile, channel: number): string =>
  nameInFile(opened.info.channels[channel]) || `Channel ${channel + 1}`;

/** Whether the values of a channel are whole numbers. */
export const isWhole = ({ opened }: Pick<LensFile, "opened">, channel: number): boolean => {
  const { slope, intercept } = opened.info.channels[channel].scale;
  return (
    /^(u?int|bool)/.test(opened.dataType) && Number.isInteger(slope) && Number.isInteger(intercept)
  );
};

/** Rounding must not decide which of two samples the edge between them belongs to, and it has to
 * be the one that the engine draws there: `engine/docs/picture.md`, Edges. A surface begins this
 * much below its threshold. */
export const EDGE = 0.0019;

/** The number of the sample at a position along an axis. An edge belongs to the upper one. */
export const sampleAt = (position: number): number => Math.floor(position + 0.5 + EDGE);

/** The nearest sample to a place. */
export const nearestSample = ({ size }: LensFile, place: Vec3): Vec3 =>
  AXES.map((axis) => Math.min(Math.max(sampleAt(place[axis]), 0), size[axis] - 1)) as Vec3;

/** Whether two files have as many samples and the same way from each to the next, wherever the
 * first one lies. */
export const isSameShape = (a: LensFile, b: LensFile): boolean => {
  const nearly = 1e-3 * Math.min(...a.spacing);
  return (
    a.size.every((samples, axis) => samples === b.size[axis]) &&
    a.opened.info.space.frame === b.opened.info.space.frame &&
    AXES.every((axis) => isNear(columnOf(a.opened, axis), columnOf(b.opened, axis), nearly))
  );
};

const isNear = (a: Vec3, b: Vec3, nearly: number): boolean =>
  AXES.every((axis) => Math.abs(a[axis] - b[axis]) <= nearly);

/** Whether two files have their samples at the same places, so that a place in one is the same
 * place in the other. */
export const isSameGrid = (a: LensFile, b: LensFile): boolean =>
  isSameShape(a, b) &&
  isNear(columnOf(a.opened, 3), columnOf(b.opened, 3), 1e-3 * Math.min(...a.spacing));
