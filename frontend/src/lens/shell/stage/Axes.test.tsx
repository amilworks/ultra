import { describe, expect, it } from "vitest";
import type { VolumeCamera } from "../../engine/protocol";
import { SCAN } from "../../testing";
import { showStage, standInForBrowser } from "./testing";

standInForBrowser();

/** The axes of a patient whose head was turned towards the eye by so many degrees: how long the
 * line of each is, how far beyond its end the letter stands, and how much of that is seen. */
const axesAt = (degrees: number) => {
  const { draw, container, unmount } = showStage(SCAN, { view: "volume" });
  const half = (degrees / 360) * Math.PI;
  const orientation: VolumeCamera["orientation"] = [Math.sin(half), 0, 0, Math.cos(half)];
  draw({ camera: { kind: "volume", orientation, center: [0, 0, 0], scale: 1, fieldOfView: null } });
  const lines = [...container.querySelectorAll(".lens-axes line")];
  const letters = [...container.querySelectorAll<HTMLElement>(".lens-axes span")];
  const axes = letters.map(({ textContent, style }, axis) => {
    const [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"].map((name) =>
      Number(lines[axis].getAttribute(name)),
    );
    const beyond = Math.hypot(parseFloat(style.left) - x2, parseFloat(style.top) - y2);
    return [textContent, { length: Math.hypot(x2 - x1, y2 - y1), beyond, seen: style.opacity }];
  });
  unmount();
  return Object.fromEntries(axes);
};

describe("the letter of an axis", () => {
  it("stands as far beyond its end, however short the axis is seen", () => {
    const [across, turned, nearly] = [0, 60, 80].map(axesAt);
    expect(across.A).toMatchObject({ length: 16, seen: "1" });
    expect(turned.A.length).toBeLessThan(10);
    expect(nearly.A.length).toBeLessThan(4);
    for (const { A } of [across, turned, nearly]) expect(A.beyond).toBeCloseTo(8);
  });

  it("fades when the axis points at the eye, where it would lie on the others", () => {
    expect(axesAt(0)).toMatchObject({ R: { seen: "1" }, A: { seen: "1" }, S: { seen: "0" } });
    const nearly = Number(axesAt(80).A.seen);
    expect(nearly).toBeGreaterThan(0.2);
    expect(nearly).toBeLessThan(0.8);
  });
});
