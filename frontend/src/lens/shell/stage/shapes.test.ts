import { describe, expect, it } from "vitest";
import type { Vec2 } from "../../engine/protocol";
import { layTiles, type Tile } from "../../model/layout";
import { fileLike, SCAN, sessionFor } from "../../testing";
import { cornersPath, crossPath, labelPlace, measurePath } from "./shapes";

describe("the corners", () => {
  const tile = (x: number): Tile => ({ id: 0, look: "x", x, y: 0, width: 100, height: 50 });

  it("are covered where tiles meet, and not where the stage has its own", () => {
    expect(cornersPath([tile(0), tile(112)])).toBe(
      "M100 0H88A12 12 0 0 1 100 12ZM100 50H88A12 12 0 0 0 100 38Z" +
        "M112 0H124A12 12 0 0 0 112 12ZM112 50H124A12 12 0 0 1 112 38Z",
    );
  });

  it("are twelve with four tiles, and eight in a row of three", () => {
    const { state } = sessionFor(SCAN, { view: "slices" }).session;
    const count = (width: number, height: number) =>
      cornersPath(layTiles(fileLike(SCAN), state.get(), { width, height })).split("M").length - 1;
    expect(count(772, 796)).toBe(12);
    expect(count(800, 400)).toBe(8);
  });
});

it("a cross leaves its middle free, and lies in the middle of a pixel, where it is sharp", () => {
  expect(crossPath([10.2, 20.9], { free: 5, arm: 8 })).toBe(
    "M-2.5 20.5H5.5M15.5 20.5H23.5M10.5 7.5V15.5M10.5 25.5V33.5",
  );
});

describe("a measured line", () => {
  it("has a short line across each of its ends", () => {
    expect(measurePath([10, 20], [110, 20])).toBe("M10 20L110 20M10 15L10 25M110 15L110 25");
    expect(measurePath([10, 20], [10, 120])).toBe("M10 20L10 120M15 20L5 20M15 120L5 120");
  });

  it("is a small cross as long as it has no length", () => {
    expect(measurePath([10, 20], [10, 20])).toBe("M5 20h10M10 15v10");
  });
});

describe("the length of a line", () => {
  const LABEL = "123.4 mm";
  const TILE = { width: 380, height: 392 };
  const MIDDLE: Vec2 = [190, 196];
  /** How far a place is outside of the label, which is no larger than this. */
  const gap = ([left, top]: Vec2, [x, y]: Vec2) =>
    Math.max(Math.abs(x - left) - 36, Math.abs(y - top) - 12);
  const around = Array.from({ length: 24 }, (_, step): Vec2 => {
    const angle = (step / 24) * 2 * Math.PI;
    return [Math.cos(angle), Math.sin(angle)];
  });

  it("stands beyond its end, in the direction of the line", () => {
    for (const [right, down] of around) {
      const end: Vec2 = [MIDDLE[0] + 60 * right, MIDDLE[1] + 60 * down];
      const place = labelPlace(MIDDLE, end, LABEL, TILE);
      const [x, y] = [place[0] - end[0], place[1] - end[1]];
      expect(x * down - y * right).toBeCloseTo(0, 6);
      expect(x * right + y * down).toBeGreaterThan(0);
      expect(gap(place, end)).toBeGreaterThanOrEqual(4);
    }
  });

  it("stands beside its end where there is no room beyond it", () => {
    expect(labelPlace(MIDDLE, [370, 196], LABEL, TILE)).toEqual([300, 174]);
    expect(gap(labelPlace(MIDDLE, [370, 196], LABEL, TILE), [370, 196])).toBeGreaterThan(4);
  });

  it("stays in its tile, and away from the name, the zoom and the scale", () => {
    for (const [right, down] of around) {
      const end: Vec2 = [MIDDLE[0] + 185 * right, MIDDLE[1] + 190 * down];
      const [x, y] = labelPlace(MIDDLE, end, LABEL, TILE);
      expect(x).toBeGreaterThanOrEqual(48);
      expect(x).toBeLessThanOrEqual(332);
      expect(y).toBeGreaterThanOrEqual(72);
      expect(y).toBeLessThanOrEqual(320);
    }
  });

  it("stays away from the letter in the middle of the right edge", () => {
    for (let y = 80; y < 320; y += 1) {
      const place = labelPlace([200, y], [372, y], LABEL, TILE);
      // The letter is 24 px wide and high and stands 12 px from the edge.
      const [across, down] = [344 - (place[0] + 36), Math.abs(place[1] - 196) - (12 + 12)];
      expect(Math.max(across, down)).toBeGreaterThanOrEqual(4);
    }
  });
});
