import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Vec3 } from "../engine/protocol";
import {
  CELLS,
  COLOR_STACK,
  DEEP_PHOTO,
  fileLike,
  openedLike,
  ORGANS,
  PHOTO,
  SCAN,
  STAINS,
  type FileLike,
} from "../testing";
import {
  axesOf,
  channelName,
  describeFile,
  directionAcross,
  distance,
  hasPanel,
  isSameGrid,
  isWhole,
  nearestSample,
  sampleAt,
  toWorld,
} from "./source";

/** Turned by 53 degrees around the third axis, which runs towards the feet. */
const TURNED = fileLike({
  ...SCAN,
  indexToWorld: [3, 4, 0, -4, 3, 0, 0, 0, -2, 10, 20, 30],
});

describe("Slices and Volume are offered with at least 2 samples along every axis", () => {
  it.each<[Vec3, boolean, number | null]>([
    [[2, 2, 2], true, null],
    [[512, 512, 1], false, 2],
    [[512, 1, 300], false, 1],
    [[1, 512, 300], false, 0],
    [[1, 1, 300], false, 1],
    [[1, 1, 1], false, 2],
  ])("%j has depth: %j, else it lies across axis %j", (size, hasDepth, flat) => {
    expect(fileLike({ size })).toMatchObject({ hasDepth, flat });
  });
});

describe("the slices are called", () => {
  const names = (file: ReturnType<typeof fileLike>) =>
    file.directions.map(({ axis, slice, slider }) => [axis, slice, slider]);

  it("XY, XZ, YZ, and their sliders Z, Y, X", () => {
    expect(names(fileLike(CELLS))).toEqual([
      [2, "XY", "Z"],
      [1, "XZ", "Y"],
      [0, "YZ", "X"],
    ]);
  });

  it("Axial, Coronal, Sagittal in a patient, in this order", () => {
    expect(names(fileLike(SCAN))).toEqual([
      [2, "Axial", "Axial"],
      [1, "Coronal", "Coronal"],
      [0, "Sagittal", "Sagittal"],
    ]);
    // This one was taken from the side: x runs to the front, y to the head and z to the right.
    const fromTheSide = fileLike({
      ...SCAN,
      indexToWorld: [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    });
    expect(names(fromTheSide).map(([axis, name]) => [axis, name])).toEqual([
      [1, "Axial"],
      [0, "Coronal"],
      [2, "Sagittal"],
    ]);
    expect(directionAcross(fromTheSide, 0).slice).toBe("Coronal");
  });

  it.each([
    ["the body", [1, 0, 0, 0, 1, 0, 0, 1, 0.9, 0, 0, 0]],
    ["the view from the front", [1, 0, 0, 1, 0.9, 0, 0, 0, 1, 0, 0, 0]],
    ["the view from the side", [0.9, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]],
  ])("the same if they lie askew across %s, each of them once", (_, indexToWorld) => {
    const askew = fileLike({ ...SCAN, indexToWorld });
    expect(names(askew).map(([, name]) => name)).toEqual(["Axial", "Coronal", "Sagittal"]);
  });
});

it("knows what a file holds", () => {
  const kinds = [CELLS, SCAN, ORGANS, PHOTO, COLOR_STACK].map(fileLike).map((file) => [
    file.isPatient,
    file.isLabels,
    file.isRgb,
    file.hasContrast,
  ]);
  expect(kinds).toEqual([
    [false, false, false, true],
    [true, false, false, true],
    [true, true, false, false],
    [false, false, true, false],
    [false, false, true, true],
  ]);
});

describe("a file may turn out to hold labels", () => {
  const LIKE: FileLike = { size: [8, 8, 1] };
  const mayBe = (change: Partial<FileLike> = {}, isSaid = false) =>
    describeFile(openedLike({ ...LIKE, ...change }), null, isSaid).mayBeLabels;

  it.each(["uint8", "uint16", "int16", "int32"])("if a single channel is %s", (dataType) => {
    expect(mayBe({ dataType })).toBe(true);
  });

  it("but not once somebody has said what its numbers are", () => {
    expect(mayBe({}, true)).toBe(false);
  });

  it.each<[string, Partial<FileLike>]>([
    ["with fractions", { dataType: "float32" }],
    ["whose numbers stand for others", { channels: [{ scale: { slope: 0.5, intercept: 0 } }] }],
    ["with two channels", { channels: [{}, {}] }],
    ["with colors", { semantics: "rgb", channels: [{}, {}, {}] }],
    ["that says that it has labels", { semantics: "labels" }],
  ])("but not one %s", (_, change) => {
    expect(mayBe(change)).toBe(false);
  });
});

describe("there is a contrast to set", () => {
  const of = (semantics: FileLike["semantics"], change: Partial<FileLike>): FileLike => ({
    size: [8, 8, 1],
    dataType: "uint8",
    channels: semantics === "rgb" ? [{}, {}, {}] : [{}],
    semantics,
    ...change,
  });
  const CHANGES: Partial<FileLike>[] = [
    {},
    { dataType: "uint16" },
    { dataType: "float32" },
    { size: [8, 8, 2] },
    // A picture on its side counts as a stack.
    { size: [8, 1, 8] },
    { size: [1, 8, 8] },
    { times: 2 },
  ];

  it("in all colour pictures but a single one of 8 bits", () => {
    const some = CHANGES.map((change) => fileLike(of("rgb", change)).hasContrast);
    expect(some).toEqual([false, true, true, true, true, true, true]);
  });

  it("exactly where the engine waits for a window. It would show nothing without one", () => {
    for (const semantics of ["intensity", "rgb", "labels"] as const) {
      for (const change of CHANGES) {
        const file = fileLike(of(semantics, change));
        const waits = file.opened.view.channels.some(({ window }) => window === null);
        expect(file.hasContrast, `${semantics} ${JSON.stringify(change)}`).toBe(waits);
      }
    }
  });
});

describe("a place in the unit of the file", () => {
  it("follows the matrix, also a turned one with a negative factor", () => {
    expect(toWorld(TURNED, [0, 0, 0])).toEqual([10, 20, 30]);
    // 10 + 3 − 2 · 4, 20 + 4 + 2 · 3, 30 − 3 · 2
    expect(toWorld(TURNED, [1, 2, 3])).toEqual([5, 30, 24]);
  });

  it("has the distance between two samples as its spacing", () => {
    expect(TURNED.spacing).toEqual([5, 5, 2]);
    expect(fileLike({ ...SCAN, spacing: [-0.5, -0.5, 5] }).spacing).toEqual([0.5, 0.5, 5]);
  });
});

describe("a length is measured in the unit of the file", () => {
  it("so unequal samples count as what they are", () => {
    const scan = fileLike(SCAN);
    // Samples are 0.5, 0.5 and 5 mm apart: 3 and 4 mm make 5 mm.
    expect(distance(scan, [0, 0, 0], [6, 8, 0])).toBeCloseTo(5, 10);
    expect(distance(scan, [10, 10, 0], [10, 10, 2])).toBeCloseTo(10, 10);
    expect(distance(TURNED, [7, 7, 7], [8, 7, 7])).toBeCloseTo(5, 10);
  });

  it("and in samples where it names none", () => {
    const file = fileLike({ size: [100, 100, 1] });
    expect(file.isCalibrated).toBe(false);
    expect(distance(file, [0, 0, 0], [3, 4, 0])).toBeCloseTo(5, 10);
  });

  it.each<[string, boolean, FileLike]>([
    ["µm", true, { size: [100, 100, 20], unit: "µm" }],
    ["units", true, { size: [100, 100, 20], spacing: [2, 2, 2] }],
    ["voxels", false, { size: [100, 100, 20] }],
    ["px", false, { size: [100, 100, 1] }],
  ])("%s means more than the number of samples: %j", (unit, isCalibrated, like) => {
    const file = fileLike(like);
    expect(file.opened.units.length).toBe(unit);
    expect(file.isCalibrated).toBe(isCalibrated);
  });
});

describe("the nearest sample", () => {
  it("is the upper one at an edge, whatever rounding makes of it", () => {
    expect([0.49, 0.5 - 1e-9, 0.5, 0.5 + 1e-9, 1.49].map(sampleAt)).toEqual([0, 1, 1, 1, 1]);
    expect([-0.51, -0.5 - 1e-9, -0.5, 0].map(sampleAt)).toEqual([-1, 0, 0, 0]);
  });

  it("is the one that the engine draws there", () => {
    const source = readFileSync("../engine/crates/lens-core/src/num.rs", "utf8");
    const edge = Number(/pub const EDGE: f64 = ([\d.]+);/.exec(source)?.[1]);
    expect(edge).toBeGreaterThan(0);
    expect(sampleAt(0.5 - 1.01 * edge)).toBe(0);
    expect(sampleAt(0.5 - 0.99 * edge)).toBe(1);
  });

  it("is never beside the data", () => {
    const file = fileLike({ size: [10, 20, 1] });
    expect(nearestSample(file, [9.5, 19.6, 0.7])).toEqual([9, 19, 0]);
    expect(nearestSample(file, [-0.6, -40, -3])).toEqual([0, 0, 0]);
  });
});

it("calls a channel by its name, or else by its number counted from 1", () => {
  const file = fileLike({ size: [9, 9, 1], channels: [{ name: " GFP " }, { name: "  " }, {}] });
  expect([0, 1, 2].map((channel) => channelName(file, channel))).toEqual([
    "GFP",
    "Channel 2",
    "Channel 3",
  ]);
});

it.each([
  ["uint8", 1, 0, true],
  ["bool", 1, 0, true],
  ["int16", 1, -1024, true],
  ["uint64", 1, 0, true],
  ["int16", 0.5, 0, false],
  ["int16", 1, 0.5, false],
  ["float32", 1, 0, false],
])("%s times %d plus %d is whole: %j", (dataType, slope, intercept, expected) => {
  const channels = [{ scale: { slope, intercept } }];
  expect(isWhole(fileLike({ size: [9, 9, 1], dataType, channels }), 0)).toBe(expected);
});

describe("a photo has nothing to set", () => {
  const TWO = ["0", "1"].map((path) => ({ path, name: null }));

  it("so it has no panel", () => {
    expect(hasPanel(fileLike(PHOTO))).toBe(false);
  });

  it.each([
    ["with time", { ...PHOTO, times: 2 }],
    ["with depth", COLOR_STACK],
    ["beside another one in a store", { ...PHOTO, images: TWO }],
    ["with more than 8 bits", DEEP_PHOTO],
    ["of measured values", { ...PHOTO, semantics: "intensity" as const }],
    ["of labels", { ...PHOTO, semantics: "labels" as const }],
  ])("but a picture %s has one", (_, like) => {
    expect(hasPanel(fileLike(like))).toBe(true);
  });
});

describe("files share the place", () => {
  const isShared = (change: object) => isSameGrid(fileLike(SCAN), fileLike({ ...SCAN, ...change }));

  it("if they have the same size and spacing, whatever they hold", () => {
    expect(isSameGrid(fileLike(SCAN), fileLike(ORGANS))).toBe(true);
    // One of the two was stored with 32 bits.
    expect(isShared({ spacing: [0.5, 0.5, 5 + 1e-7] })).toBe(true);
  });

  it("up to a thousandth of the smallest distance between two samples", () => {
    const movedBy = (mm: number) => ({ indexToWorld: [0.5, 0, 0, 0, 0.5, 0, 0, 0, 5, 0, 0, mm] });
    expect(isShared(movedBy(0.0004))).toBe(true);
    expect(isShared(movedBy(0.0006))).toBe(false);
  });

  it.each([
    ["size", { size: [512, 512, 41] }],
    ["spacing", { spacing: [0.5, 0.5, 5.1] }],
    ["place in the patient", { indexToWorld: [0.5, 0, 0, 0, 0.5, 0, 0, 0, 5, 0, 0, 40] }],
    ["direction in the patient", { spacing: [-0.5, 0.5, 5] }],
    ["kind of space", { isPatient: false }],
  ])("but not with another %s", (_, change) => {
    expect(isShared(change)).toBe(false);
  });
});

it("knows the axes along which samples lie next to each other", () => {
  expect(axesOf(fileLike(CELLS))).toEqual([0, 1, 2]);
  expect(axesOf(fileLike(STAINS))).toEqual([0, 1]);
  expect(axesOf(fileLike({ size: [1, 512, 300] }))).toEqual([1, 2]);
});
