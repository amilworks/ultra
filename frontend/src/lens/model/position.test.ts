import { describe, expect, it } from "vitest";
import type { SourceInfo, Vec3 } from "../engine/protocol";
import {
  CELLS,
  fileLike,
  FILM,
  GUESSED,
  ORGANS,
  SCAN,
  UNEVEN_FILM,
  type FileLike,
} from "../testing";
import { firstState } from "./first";
import {
  isThick,
  lengthText,
  measuredText,
  pictureName,
  sliceSpoken,
  slicesText,
  steppable,
  thicknessLine,
  thicknessText,
  tileName,
  timeSpoken,
  timeText,
} from "./position";
import type { Field } from "./plate";
import type { LensState } from "./state";

const stateOf = (like: FileLike, change: Partial<LensState> = {}): LensState => ({
  ...firstState(fileLike(like)),
  ...change,
});

describe("one can go through the slices", () => {
  const sliders = (like: FileLike, change: Partial<LensState> = {}) =>
    steppable(fileLike(like), stateOf(like, change)).map(({ slider }) => slider);

  it("across the slice in 2D, and in all three directions in Slices", () => {
    expect(sliders(CELLS)).toEqual(["Z"]);
    expect(sliders(CELLS, { across: 0 })).toEqual(["X"]);
    expect(sliders(CELLS, { view: "slices" })).toEqual(["Z", "Y", "X"]);
    expect(sliders(SCAN, { view: "slices" })).toEqual(["Axial", "Coronal", "Sagittal"]);
  });

  it("also if there are only two", () => {
    expect(sliders({ size: [512, 300, 2] })).toEqual(["Z"]);
  });

  it("not in a volume, which has none", () => {
    expect(sliders(CELLS, { view: "volume" })).toEqual([]);
  });

  it.each<[Vec3]>([[[512, 300, 1]], [[512, 1, 300]], [[1, 1, 300]], [[1, 1, 1]]])(
    "not where there is only one: %j",
    (size) => {
      expect(sliders({ size })).toEqual([]);
    },
  );
});

it("names the slices that a picture is made of, counted from 1, if they are several", () => {
  expect(slicesText([40, 8])).toBe("41–48");
  expect(slicesText([40, 2])).toBe("41–42");
  expect(slicesText([40, 1])).toBeNull();
});

describe("the time since the first point", () => {
  const timed = (step: number, point: number, unit: string | null = "second") => {
    const timeAxis = { step, unit } as SourceInfo["timeAxis"];
    return timeText(fileLike({ ...CELLS, timeAxis }), point);
  };

  it("has the digits of the step", () => {
    // The twelfth point is eleven steps after the first.
    expect(timed(0.8, 11)).toBe("8.8 s");
    expect(timed(1.25, 3)).toBe("3.75 s");
    expect(timed(2, 11)).toBe("22 s");
    expect(timed(100, 11)).toBe("1100 s");
    expect(timed(0.8, 0)).toBe("0.0 s");
    expect(timed(0.00000025, 3)).toBe("0.00000075 s");
  });

  it("has no digits that only come from storing the step", () => {
    // 0.8 as 32 bits hold it.
    expect(timed(0.800000011920929, 11)).toBe("8.8 s");
    expect(timed(1 / 3, 11)).toBe("3.667 s");
  });

  it("is written as players write it, in a video of more than a minute", () => {
    const texts = [0, 1, 45, 1799, 1800, 2064].map((time) => timeText(fileLike(FILM), time));
    expect(texts).toEqual(["0.00 s", "0.03 s", "1.50 s", "59.97 s", "1:00.00", "1:08.80"]);
    // Never a second 60.
    const fine = { ...FILM, timeAxis: { step: 59.996, unit: "second" } };
    expect(timeText(fileLike(fine), 1)).not.toContain("60");
  });

  it("is the one of the point itself, where they are not equally far apart", () => {
    const file = fileLike({ ...UNEVEN_FILM, moments: [2, 2.04, 2.08, 2.36, 2.4] });
    expect([0, 1, 3].map((time) => timeText(file, time))).toEqual(["0.00 s", "0.04 s", "0.36 s"]);
  });

  it("is not there if the file does not say how far its points are apart", () => {
    expect(timeText(fileLike({ ...CELLS, timeAxis: null }), 3)).toBeNull();
    expect(timed(0.8, 3, null)).toBeNull();
  });
});

it("writes a length with four digits and the unit of the file", () => {
  expect(lengthText(fileLike(SCAN), 12.3)).toBe("12.3 mm");
  expect(lengthText(fileLike(CELLS), 5 / 3)).toBe("1.667 µm");
  expect(lengthText(fileLike({ size: [9, 9, 1] }), 12345.6)).toBe("12346 px");
  const body = fileLike({ size: [9, 9, 9] });
  expect([1, 2].map((length) => lengthText(body, length))).toEqual(["1 voxel", "2 voxels"]);
  expect(lengthText(fileLike({ size: [9, 9, 9], spacing: [2, 2, 2] }), 1)).toBe("1 unit");
});

describe("a measured line", () => {
  it("has its length", () => {
    expect(measuredText(fileLike(SCAN), { from: [0, 0, 0], to: [6, 8, 0] })).toBe("5 mm");
  });

  it("has none from plane to plane if nobody knows how far apart they are", () => {
    const file = fileLike(GUESSED);
    const from: Vec3 = [0, 5, 2];
    expect(measuredText(file, { from, to: [10, 5, 4] })).toBe("Unknown length");
    // In one plane it does not matter, although the hand is never quite steady.
    expect(measuredText(file, { from, to: [10, 5, 2.4] })).toBe("6.5 µm");
  });
});

describe("a thickness", () => {
  const textOf = (like: FileLike, thickness: number, change: Partial<LensState> = {}) =>
    thicknessText(fileLike(like), stateOf(like, { thickness, ...change }));

  it("is one slice or a length", () => {
    expect(textOf(SCAN, 0)).toBe("1 slice");
    expect(textOf(SCAN, 0.5)).toBe("1 slice");
    expect(textOf(SCAN, 10)).toBe("10 mm");
    expect(textOf(CELLS, 3 * 0.1, { across: 0 })).toBe("0.3 µm");
  });

  it("is one slice where that is all there is of it on the stage", () => {
    expect(textOf(SCAN, 5)).toBe("1 slice");
    expect(textOf(SCAN, 5, { view: "slices" })).toBe("5 mm");
    expect(textOf({ size: [64, 64, 1] }, 5)).toBe("1 slice");
  });

  it("counts slices if it is a guess how far apart they are", () => {
    expect(textOf(GUESSED, 4 * 0.65)).toBe("4 slices");
  });

  it("counts them across the slice in 2D, and where they are closest in Slices", () => {
    const apart: FileLike = { ...GUESSED, spacing: [0.65, 0.65, 5] };
    expect(textOf(apart, 10)).toBe("2 slices");
    expect(textOf(apart, 10, { across: 0 })).toBe("15 slices");
    expect(textOf(apart, 10, { view: "slices" })).toBe("15 slices");
  });

  it("counts slices where the file has no spacing", () => {
    const like: FileLike = { size: [64, 64, 64] };
    expect([0, 1, 2, 10].map((thickness) => textOf(like, thickness))).toEqual([
      "1 slice",
      "1 slice",
      "2 slices",
      "10 slices",
    ]);
  });

  it("is chosen slice by slice in 2D, and by the closest slices in Slices", () => {
    const scan = fileLike(SCAN);
    expect(thicknessLine(scan, stateOf(SCAN))).toEqual({ step: 5, steps: 40 });
    expect(thicknessLine(scan, stateOf(SCAN, { across: 0 }))).toEqual({ step: 0.5, steps: 512 });
    // The scan is 256 mm wide and 200 mm high.
    const slices = { view: "slices" } as const;
    expect(thicknessLine(scan, stateOf(SCAN, slices))).toEqual({ step: 0.5, steps: 512 });
    // As numbers of the browser 43 · 0.1 / 0.1 is a little less than 43.
    const small: FileLike = { size: [43, 43, 43], spacing: [0.1, 0.1, 0.1], unit: "µm" };
    expect(thicknessLine(fileLike(small), stateOf(small, slices)).steps).toBe(43);
  });

  it("shows only where it is more than one slice of the file", () => {
    const scan = fileLike(SCAN);
    const thick = (thickness: number, change: Partial<LensState> = {}) =>
      isThick(scan, stateOf(SCAN, { thickness, ...change }));
    expect(thick(0)).toBe(false);
    expect(thick(5)).toBe(false);
    expect(thick(5, { across: 0 })).toBe(true);
    expect(thick(5, { view: "slices" })).toBe(true);
    expect(thick(10)).toBe(true);
  });
});

describe("a saved picture is called after what it shows", () => {
  it.each<[string, FileLike, Partial<LensState>]>([
    ["axial-21", SCAN, {}],
    ["coronal-7", SCAN, { across: 1, point: [0, 6, 0] }],
    ["axial-1-coronal-2-sagittal-3", SCAN, { view: "slices", point: [2, 1, 0] }],
    ["volume", SCAN, { view: "volume" }],
    ["xy-49-time-4", CELLS, { time: 3 }],
    ["volume-time-1", CELLS, { view: "volume" }],
    ["time-2", { size: [9, 9, 1], times: 3 }, { time: 1 }],
    // There is nothing to tell apart.
    ["view", { size: [9, 9, 1] }, {}],
  ])("%s", (name, like, change) => {
    expect(pictureName(fileLike(like), stateOf(like, change), "")).toBe(name);
  });

  it("and which picture it is, in a file that holds several", () => {
    const images = ["0", "1", "2"].map((path) => ({ path, name: "Lung" }));
    const nameOf = (like: FileLike) => pictureName(fileLike({ ...like, images }), stateOf(like), "1");
    expect(nameOf({ size: [9, 9, 1] })).toBe("picture-2");
    expect(nameOf(CELLS)).toBe("picture-2-xy-49-time-1");
  });

  it("and in a plate the well and the field", () => {
    const plate = {
      rows: ["A"],
      columns: ["3"],
      wells: ["A/3"],
      acquisitions: [{ id: "1", name: "Before" }, { id: "2" }],
      fields: [{ path: "A/3/0", acquisition: "1" }, { path: "A/3/1", acquisition: "1" }],
    };
    const nameOf = (fields: Field[], path: string) => {
      const like: FileLike = { size: [9, 9, 1], plate: { ...plate, fields } };
      return pictureName(fileLike(like), stateOf(like), path);
    };
    expect(nameOf(plate.fields.slice(1), "A/3/1")).toBe("a3");
    expect(nameOf(plate.fields, "A/3/1")).toBe("a3-field-2");
    const again = [...plate.fields, { path: "A/3/2", acquisition: "2" }];
    expect(nameOf(again, "A/3/1")).toBe("a3-before-field-2");
  });
});

describe("a screen reader is told", () => {
  const labels = fileLike(ORGANS);

  it("which slice a tile shows", () => {
    const state = stateOf(ORGANS, { point: [10, 20, 39] });
    expect(labels.directions.map((direction) => tileName(labels, direction, state))).toEqual([
      "Axial, slice 40 of 40",
      "Coronal, slice 21 of 512",
      "Sagittal, slice 11 of 512",
    ]);
  });

  it("no number where there is one slice only", () => {
    const nameOf = (like: FileLike) => {
      const file = fileLike(like);
      return tileName(file, file.directions[0], stateOf(like, { point: [0, 0, 0] }));
    };
    expect(nameOf({ size: [512, 300, 1] })).toBe("XY");
    expect(nameOf({ size: [512, 300, 2] })).toBe("XY, slice 1 of 2");
  });

  it("where a key has led to, counted from 1", () => {
    expect(sliceSpoken(labels, 2, 0)).toBe("Slice 1 of 40");
    expect(timeSpoken(fileLike(CELLS), 11)).toBe("Time 12 of 12");
  });
});
