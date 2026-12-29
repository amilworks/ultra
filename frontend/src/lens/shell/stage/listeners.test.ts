import { afterEach, expect, it, vi } from "vitest";
import { pixelOf } from "./listeners";

afterEach(() => vi.unstubAllGlobals());

it("counts the pixels under a pointer from the first one of the canvas", () => {
  // The page is zoomed to 110 %. The stage begins at 321.1875, and its canvas with pixel 321.
  vi.stubGlobal("devicePixelRatio", 1.1);
  const stage = document.createElement("div");
  const corner = { left: 321.1875 / 1.1, top: 79.1875 / 1.1 };
  vi.spyOn(stage, "getBoundingClientRect").mockReturnValue(corner as DOMRect);
  const at = (x: number, y: number) =>
    pixelOf({ currentTarget: stage, clientX: x / 1.1, clientY: y / 1.1 }).map((v) => v * 1.1);
  const [x, y] = at(321, 90);
  expect(x).toBeCloseTo(0.5);
  expect(y).toBeCloseTo(11.5);
});
