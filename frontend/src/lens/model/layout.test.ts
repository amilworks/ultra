import { describe, expect, it } from "vitest";
import { CELLS, fileLike, SCAN, SURFACE } from "../testing";
import { firstState } from "./first";
import { axisOf, layTiles, middleOf, pixelAt, tileAt, toStage, VOLUME } from "./layout";
import type { LensState } from "./state";

const lay = (state: Partial<LensState>, width = 772, height = 796, like = CELLS) => {
  const file = fileLike(like);
  return layTiles(file, { ...firstState(file), ...state }, { width, height });
};
const slices = (width?: number, height?: number, like?: typeof CELLS) =>
  lay({ view: "slices" }, width, height, like);
/** The number of each tile, then its x, y, width and height. */
const places = (tiles: ReturnType<typeof lay>) =>
  tiles.map(({ id, x, y, width, height }) => [id, x, y, width, height]);

describe("one picture has the whole stage", () => {
  it("in 2D: the slice across the chosen axis", () => {
    expect(lay({ view: "2d", across: 1 })).toEqual([
      { id: 1, look: "y", x: 0, y: 0, width: 772, height: 796 },
    ]);
  });

  it("in Volume: the body", () => {
    expect(lay({ view: "volume" })).toEqual([
      { id: VOLUME, look: "volume", x: 0, y: 0, width: 772, height: 796 },
    ]);
  });
});

describe("in Slices the tiles stand", () => {
  it("two by two, 12 apart, with the volume as the fourth", () => {
    // (772 − 12) / 2 and (796 − 12) / 2
    expect(places(slices())).toEqual([
      [2, 0, 0, 380, 392],
      [1, 392, 0, 380, 392],
      [0, 0, 404, 380, 392],
      [VOLUME, 392, 404, 380, 392],
    ]);
    expect(slices().map(({ look }) => look)).toEqual(["z", "y", "x", "volume"]);
  });

  it("on whole pixels, also where the stage cannot be divided", () => {
    expect(places(slices(773, 797))).toEqual(places(slices(772, 796)));
  });

  it("for a patient in the order Axial, Coronal, Sagittal, however it was stored", () => {
    const fromTheSide = { ...SCAN, indexToWorld: [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0] };
    expect(slices(772, 796, fromTheSide).map(({ id }) => id)).toEqual([1, 0, 2, VOLUME]);
  });

  it("in one row without the volume where the stage is wide and low", () => {
    // (900 − 2 · 12) / 3
    expect(places(slices(900, 400))).toEqual([
      [2, 0, 0, 292, 400],
      [1, 304, 0, 292, 400],
      [0, 608, 0, 292, 400],
    ]);
  });

  it.each([
    [900, 479, 3],
    [900, 480, 4],
    [719, 479, 3],
    [718, 479, 4],
    [390, 420, 4],
  ])("on a stage of %i by %i as %i tiles", (width, height, count) => {
    expect(slices(width, height)).toHaveLength(count);
  });

  it("so that a slice is as large as it can be on a low stage", () => {
    const edge = ({ width, height }: { width: number; height: number }) => Math.min(width, height);
    for (const height of [250, 350, 470]) {
      for (let width = 300; width < 1200; width += 20) {
        const [slice] = slices(width, height);
        const inRow = (width - 24) / 3;
        const twoByTwo = Math.min((width - 12) / 2, (height - 12) / 2);
        const best = Math.max(Math.min(inRow, height), twoByTwo);
        // The gaps between the tiles are left out of the rule.
        expect(edge(slice)).toBeGreaterThan(best - 7);
      }
    }
  });

  it("with a size, however small the stage is", () => {
    for (const { width, height } of slices(5, 5)) expect([width, height]).toEqual([1, 1]);
  });
});

it("finds the tile under a pixel, and none in the gap between two", () => {
  const at = (x: number, y: number) => tileAt(slices(), x, y)?.id;
  expect([at(0, 0), at(379.9, 391.9)]).toEqual([2, 2]);
  expect([at(392, 10), at(10, 404), at(771, 795)]).toEqual([1, 0, VOLUME]);
  for (const [x, y] of [[380, 10], [391.9, 10], [10, 392], [10, 403.9], [772, 10], [-1, 10]]) {
    expect(at(x, y)).toBeUndefined();
  }
});

it("knows the middle of a tile, and the axis across its slices", () => {
  expect(middleOf(slices()[1])).toEqual([582, 196]);
  expect(slices().map(axisOf)).toEqual([2, 1, 0, null]);
});

it("gives a volume a ground of its own, in Slices as in Volume", () => {
  const { slice, volume } = SURFACE.colors;
  const grounds = (tiles: ReturnType<typeof lay>) =>
    toStage(tiles, SURFACE).viewports.map(({ background }) => background);
  expect(grounds(slices())).toEqual([slice, slice, slice, volume]);
  expect(grounds(lay({ view: "volume" }))).toEqual([volume]);
});

it("knows with which pixel of the screen something begins", () => {
  // A page at 115 % on a screen with four pixels in the place of one.
  expect(pixelAt(671.59375 / 2.3, 2.3)).toBe(672);
  expect(pixelAt(321.1875 / 1.1, 1.1)).toBe(321);
  // Halves go up, also where a half is not quite one.
  expect(pixelAt(328.499999, 1)).toBe(329);
});

it("tells the engine the pixels of the screen, and the colours that belong to no picture", () => {
  const { page, pending, lines } = SURFACE.colors;
  expect(toStage(slices(), SURFACE)).toMatchObject({
    size: [1544, 1592],
    pixelRatio: 2,
    background: page,
    pending,
    lines,
    viewports: slices(),
  });
});
