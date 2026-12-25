import { describe, expect, it } from "vitest";
import type { Vec3, VolumeStyle } from "../engine/protocol";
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
import { colorInFile, firstState } from "./first";
import { describeFile, directionAcross } from "./source";
import { awaitsWindow, isCut } from "./state";

const first = (like: FileLike) => firstState(fileLike(like));

describe("a file is first seen", () => {
  it("in 2D, at the middle slice and the first time point", () => {
    expect(first(CELLS)).toMatchObject({ view: "2d", time: 0, point: [512, 512, 48] });
  });

  it("or where the file says", () => {
    const opened = openedLike(CELLS);
    const info = { ...opened.info, initialTime: 7, initialIndex: [100, 200, 30] as Vec3 };
    expect(firstState(describeFile({ ...opened, info }))).toMatchObject({
      time: 7,
      point: [100, 200, 30],
    });
  });

  it("as one whole slice, with nothing cut away, no cross and no line", () => {
    const state = first(CELLS);
    expect(state).toMatchObject({ showsMetadata: false, thickness: 0, isPointSet: false });
    expect(state).toMatchObject({ isMeasuring: false, line: null });
    expect(state.volume.cut).toEqual([
      [0, 1023],
      [0, 1023],
      [0, 95],
    ]);
    expect(isCut(state, fileLike(CELLS))).toBe(false);
  });
});

describe("the first slice", () => {
  /** What the slice is called that a file with samples this far apart is first seen in. */
  const sliceOf = (like: FileLike) => {
    const file = fileLike(like);
    return directionAcross(file, firstState(file).across).slice;
  };

  it("is XY", () => {
    expect(sliceOf(CELLS)).toBe("XY");
    expect(sliceOf({ ...CELLS, spacing: [5, 1, 1] })).toBe("XY");
  });

  it("of a flat picture is the picture, however it is stored", () => {
    expect(first({ size: [512, 300, 1] }).across).toBe(2);
    expect(first({ size: [512, 1, 300] }).across).toBe(1);
    expect(first({ size: [1, 512, 300] }).across).toBe(0);
  });

  it.each<[Vec3, string]>([
    [[0.5, 0.5, 5], "Axial"],
    [[0.5, 5, 0.5], "Coronal"],
    [[5, 0.5, 0.5], "Sagittal"],
    [[1.5, 1, 1], "Sagittal"],
    [[1.2, 1, 1], "Sagittal"],
    // About equal, or thick in two directions.
    [[1.19, 1, 1], "Axial"],
    [[1, 1, 1], "Axial"],
    [[5, 5, 1], "Axial"],
  ])("of a patient lies across the thickest slices: %j is %s", (spacing, slice) => {
    expect(sliceOf({ ...SCAN, spacing })).toBe(slice);
  });

  it("is Axial also where that is not the last axis", () => {
    // x runs to the front, y to the head and z to the right.
    const indexToWorld = [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0];
    expect(sliceOf({ ...SCAN, indexToWorld })).toBe("Axial");
    expect(first({ ...SCAN, indexToWorld }).across).toBe(1);
  });
});

describe("the first channels", () => {
  it("are those that the file marks, else the first three", () => {
    const channels = [false, true, false, true].map((active) => ({ active }));
    expect(first({ ...CELLS, channels }).shown).toEqual([1, 3]);
    expect(first(STAINS).shown).toEqual([0, 1, 2]);
    expect(first(PHOTO).shown).toEqual([0, 1, 2]);
  });

  it("are in the order of the file, and the first one has its contrast set", () => {
    const opened = openedLike(STAINS);
    const channels = [40, 7, 12].map((channel) => opened.channels[channel]);
    const view = { ...opened.view, channels };
    expect(firstState(describeFile({ ...opened, view }))).toMatchObject({
      shown: [7, 12, 40],
      tried: [7, 12, 40],
      active: 7,
    });
  });

  it("are one for labels", () => {
    const state = first({ ...ORGANS, channels: [{}, {}, {}] });
    expect(state).toMatchObject({ shown: [0], tried: [0], active: 0 });
  });
});

describe("the first contrast", () => {
  it("is the window in the file, or none until one is found", () => {
    const channels = [{ window: { low: 100, high: 2000 } }, {}];
    const state = first({ ...CELLS, channels });
    expect(state.channels.map(({ window }) => window)).toEqual([{ low: 100, high: 2000 }, null]);
    expect([0, 1].map((channel) => awaitsWindow(state, channel))).toEqual([false, true]);
  });

  it("of a photo is all that 8 bits hold. Pictures in a stack or series wait for one", () => {
    const windows = (like: FileLike) => first(like).channels.map(({ window }) => window);
    expect(windows(PHOTO)).toEqual(Array(3).fill({ low: 0, high: 255 }));
    expect(windows(COLOR_STACK)).toEqual([null, null, null]);
    expect(windows({ ...PHOTO, times: 2 })).toEqual([null, null, null]);
  });

  it("is the same for the colours of a picture, once all three are known", () => {
    const [red, green, blue] = [500, 900, 700].map((high) => ({ window: { low: high / 100, high } }));
    const windows = (channels: FileLike["channels"]) =>
      first({ ...DEEP_PHOTO, channels }).channels.map(({ window }) => window);
    const shared = { low: 5, high: 900 };
    expect(windows([red, green, blue])).toEqual([shared, shared, shared]);
    expect(windows([red, green, {}])).toEqual([null, null, null]);
  });

  it("goes evenly from dark to bright, in the colour of the file", () => {
    const even = { gamma: 1, invert: false };
    expect(first(CELLS).channels[1]).toMatchObject({ ...even, color: { solid: "#00ff00" } });
    expect(first(SCAN).channels[0]).toMatchObject({ ...even, color: { map: "gray" } });
    // The engine need not mention what is as usual.
    const opened = openedLike(SCAN);
    const channels = opened.channels.map(({ channel, window, color }) => {
      return { channel, window, color };
    });
    expect(firstState(describeFile({ ...opened, channels })).channels[0]).toMatchObject(even);
  });
});

it("is smooth for patients. For others a sample is a square, and a label always", () => {
  expect([SCAN, CELLS, PHOTO, ORGANS].map((like) => first(like).isSmooth)).toEqual([
    true,
    false,
    false,
    false,
  ]);
});

it("is first drawn in the way that is most often wanted", () => {
  expect(first(CELLS)).toMatchObject({
    mixing: "add",
    projection: "maximum",
    hasCrosshair: true,
    volume: { isFullDetail: false },
  });
});

describe("the first volume", () => {
  it("is solid for patients and colours, and shows the brightest values otherwise", () => {
    expect(first(SCAN).volume.mode).toBe("composite");
    expect(first(COLOR_STACK).volume.mode).toBe("composite");
    expect(first(CELLS).volume.mode).toBe("maximum");
  });

  it("is drawn as the engine says", () => {
    const opened = openedLike(CELLS);
    const settings = { density: 0.2, floor: 0.1, surface: 0.4, lighting: 0.7 };
    const volume: VolumeStyle = { ...opened.view.volume, mode: "surface", ...settings };
    const view = { ...opened.view, volume };
    expect(firstState(describeFile({ ...opened, view })).volume).toMatchObject({
      mode: "surface",
      density: 0.2,
      floor: { part: 0.1 },
      surface: { part: 0.4 },
      light: 0.7,
    });
  });
});

describe("the colour that a channel has in the file", () => {
  const inFile = (like: FileLike) => {
    const file = fileLike(like);
    return file.opened.channels.map(({ channel }) => colorInFile(file, channel));
  };
  const channels = ["Red", "Gray", "DAPI"].map((name) => ({ name }));

  it("is the one that it gives, or that the channel is named after", () => {
    expect(inFile(CELLS)).toEqual(["#0000ff", "#00ff00", "#ff0000", "#ff00ff"]);
    // White is on offer already, and so is the colour of a channel whose name says none.
    expect(inFile({ ...CELLS, channels })).toEqual(["#ff0000", null, null]);
    expect(inFile(SCAN)).toEqual([null]);
  });

  it("is red, green or blue in a picture that has its colours in three channels", () => {
    const picture: FileLike = { size: [64, 64, 1], dataType: "uint8", channels: [{}, {}, {}] };
    expect(inFile(picture)).toEqual(["#ff0000", "#00ff00", "#0000ff"]);
  });
});
