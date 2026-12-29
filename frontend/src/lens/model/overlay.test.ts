import { describe, expect, it } from "vitest";
import type { PlaneReport, Vec2, Vec3 } from "../engine/protocol";
import { CELLS, fileLike, reportOn, sessionFor } from "../testing";
import {
  centerOfPixel,
  isInside,
  isNear,
  isOnTile,
  pixelOf,
  placeAt,
  REACH,
  viewportOf,
} from "./overlay";
import { nearestSample } from "./source";

describe("a point of the stage and a place in the data lead to each other", () => {
  it.each<[string, PlaneReport["frame"], Vec2, Vec3]>([
    [
      "where x runs to the left, as it does for a patient",
      { origin: [511.5, -0.5, 20], du: [-0.25, 0, 0], dv: [0, 0.25, 0] },
      [10, 20],
      [509, 4.5, 20],
    ],
    [
      "where z runs to the right, y runs up, and slices are thicker than samples are wide",
      { origin: [7, 60, 0], du: [0, 0, 0.125], dv: [0, -0.5, 0] },
      [24, 8],
      [7, 56, 3],
    ],
  ])("%s", (_, frame, pixel, place) => {
    expect(placeAt(frame, pixel)).toEqual(place);
    expect(pixelOf(frame, place)).toEqual(pixel);
  });

  it("also if the place is in another slice: it is seen where it would lie in this one", () => {
    expect(pixelOf({ origin: [0, 0, 20], du: [0.5, 0, 0], dv: [0, 0.5, 0] }, [4, 6, 33])).toEqual([
      8, 12,
    ]);
  });
});

describe("a pixel shows what is at its centre", () => {
  it("wherever in it the pointer is", () => {
    expect([10, 10.4, 10.99].map((x) => centerOfPixel([x, 7], 1))).toEqual([
      [10.5, 7.5],
      [10.5, 7.5],
      [10.5, 7.5],
    ]);
    // On a screen with four pixels in the place of one.
    expect(centerOfPixel([10, 7.5], 2)).toEqual([10.25, 7.75]);
  });

  it("also on a zoomed page, where browsers give places that are not quite exact", () => {
    for (const ratio of [1.1, 1.25, 1.75, 2.2]) {
      for (let pixel = 0; pixel < 4000; pixel += 1) {
        const [x] = centerOfPixel([Math.fround(pixel / ratio), 0], ratio);
        expect(x * ratio).toBeCloseTo(pixel + 0.5);
      }
    }
  });

  it("so the sample that is read is the one that is drawn, also where an axis is mirrored", () => {
    // At 100 % the edges of pixels are those of samples. The first row shows sample 19.
    const file = fileLike({ size: [10, 20, 1] });
    const frame: PlaneReport["frame"] = {
      origin: [-0.5, 19.5, 0],
      du: [1, 0, 0],
      dv: [0, -1, 0],
    };
    const sampleUnder = (point: Vec2) =>
      nearestSample(file, placeAt(frame, centerOfPixel(point, 1)));
    expect(sampleUnder([0, 0])).toEqual([0, 19, 0]);
    expect(sampleUnder([4, 6])).toEqual([4, 13, 0]);
  });
});

describe("the data ends", () => {
  const file = fileLike({ size: [10, 20, 1] });

  it("half a sample before the first and after the last", () => {
    expect(isInside(file, [-0.49, -0.49, -0.49])).toBe(true);
    expect(isInside(file, [9.49, 19.49, 0.49])).toBe(true);
    expect(isInside(file, [-0.51, 0, 0])).toBe(false);
    expect(isInside(file, [0, 19.51, 0])).toBe(false);
    expect(isInside(file, [0, 0, 1])).toBe(false);
  });

  it("where the picture of the engine does, whatever rounding makes of an edge", () => {
    for (const noise of [-1e-9, 0, 1e-9]) {
      expect(isInside(file, [-0.5 + noise, 0, 0])).toBe(true);
      expect(isInside(file, [9.5 + noise, 0, 0])).toBe(false);
    }
  });
});

it("a pixel is on a tile up to its sides", () => {
  const tile = { id: 1, look: "y", x: 392, y: 0, width: 380, height: 392 } as const;
  expect(isOnTile(tile, [392, 0])).toBe(true);
  expect(isOnTile(tile, [772, 392])).toBe(true);
  for (const [x, y] of [[391.9, 10], [772.1, 10], [400, -0.1], [400, 392.1]]) {
    expect(isOnTile(tile, [x, y])).toBe(false);
  }
});

it("takes hold of the point within a distance, which for a finger makes a target of 44 px", () => {
  // 5, 12 and 13 are the sides of a right triangle.
  expect(isNear([100, 100], [105, 88], 13)).toBe(true);
  expect(isNear([100, 100], [105, 88], 12.9)).toBe(false);
  expect(REACH).toEqual({ mouse: 12, touch: 22 });
});

it("finds what is reported about one tile, once there is a report", () => {
  const { session } = sessionFor(CELLS, { view: "slices" });
  session.close();
  const report = reportOn(session);
  expect(viewportOf(report, 1)).toBe(report.viewports[1]);
  expect(viewportOf(report, 7)).toBeUndefined();
  expect(viewportOf(null, 1)).toBeUndefined();
});
