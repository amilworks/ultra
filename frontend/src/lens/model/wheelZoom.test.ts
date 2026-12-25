import { describe, expect, it } from "vitest";
import { ZOOM_STEP, wheelZoom, type WheelLike } from "./input";

const wheel = (deltaY: number, more: Partial<WheelLike> = {}): number =>
  wheelZoom({ deltaX: 0, deltaY, deltaMode: 0, ctrlKey: false, metaKey: false, ...more });

describe("a wheel that zooms", () => {
  it("zooms as much with a notch as a press of + or −", () => {
    // Firefox counts in lines. A Mac calls a slow notch 4.000244140625 pixels.
    expect(wheel(-3, { deltaMode: 1 })).toBe(ZOOM_STEP);
    expect(wheel(3, { deltaMode: 1 })).toBe(1 / ZOOM_STEP);
    expect(wheel(-4.000244140625)).toBe(ZOOM_STEP);
    expect(wheel(-120)).toBe(ZOOM_STEP);
  });

  it("follows the fingers of a pinch", () => {
    // Twice as far apart, in ten events.
    const all = Array.from({ length: 10 }, () => wheel(-10 * Math.log(2), { ctrlKey: true }));
    expect(all.reduce((product, factor) => product * factor, 1)).toBeCloseTo(2, 1);
  });

  it("goes as far as the fingers, in however many events they arrive", () => {
    expect(wheel(-20) * wheel(-35)).toBeCloseTo(wheel(-55), 10);
    expect(wheel(-55) ** 2).toBeCloseTo(ZOOM_STEP, 10);
  });

  it("goes back to where it was with the same movement back", () => {
    expect(wheel(-17) * wheel(17)).toBeCloseTo(1, 10);
  });

  it("is never more than one press in one event", () => {
    expect(wheel(-900, { ctrlKey: true })).toBe(ZOOM_STEP);
    expect(wheel(900)).toBe(1 / ZOOM_STEP);
  });
});
