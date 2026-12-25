import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Surface } from "../model/layout";
import { followSurface } from "./surface";

/** What the browser says about sizes, when the test wants it to. */
const browser: {
  observed: (ResizeObserverOptions | undefined)[];
  isWatching: boolean;
  /** Whether it counts in pixels of the screen. Safari does not. */
  counts: boolean;
  resolution: EventTarget;
  listeners: number;
  resize: (width: number, height: number, device?: [number, number]) => void;
} = {
  observed: [],
  isWatching: false,
  counts: true,
  resolution: new EventTarget(),
  listeners: 0,
  resize: () => {},
};
const colors: Record<string, string> = {};
/** The one colour that a contrast theme has for everything that does not refuse it. */
let forced: string | null = null;
const colorOf = ({ style }: HTMLElement): string =>
  forced !== null && style.getPropertyValue("forced-color-adjust") !== "none"
    ? forced
    : (colors[style.color] ?? "");
const stops: (() => void)[] = [];

beforeEach(() => {
  Object.assign(browser, { observed: [], isWatching: false, counts: true, listeners: 0 });
  vi.stubGlobal("devicePixelRatio", 2);
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(tell: (entries: object[]) => void) {
        browser.resize = (width, height, device) => {
          const counted = device && [{ inlineSize: device[0], blockSize: device[1] }];
          tell([{ contentRect: { width, height }, devicePixelContentBoxSize: counted }]);
        };
      }
      observe(_element: Element, options?: ResizeObserverOptions) {
        if (options && !browser.counts) throw new TypeError("no such box");
        browser.observed.push(options);
        browser.isWatching = true;
      }
      disconnect() {
        browser.isWatching = false;
      }
    },
  );
  vi.stubGlobal("matchMedia", () => ({
    addEventListener: (type: string, listener: () => void) => {
      browser.listeners += 1;
      browser.resolution.addEventListener(type, listener);
    },
    removeEventListener: (type: string, listener: () => void) => {
      browser.listeners -= 1;
      browser.resolution.removeEventListener(type, listener);
    },
  }));
  // The stand-in for a browser does not know variables.
  vi.spyOn(window, "getComputedStyle").mockImplementation(
    (element) =>
      ({ color: colorOf(element as HTMLElement) }) as CSSStyleDeclaration,
  );
});
afterEach(() => {
  for (const stop of stops.splice(0)) stop();
  for (const token of Object.keys(colors)) delete colors[token];
  forced = null;
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute("data-theme");
});

const follow = () => {
  const told: Surface[] = [];
  const element = document.createElement("div");
  const { measure, stop } = followSurface(element, (surface) => told.push(surface));
  stops.push(stop);
  return { told, measure, stop, element, last: () => told[told.length - 1] };
};

describe("the stage is measured", () => {
  it("in CSS pixels and in those of the screen, as the browser counts them", () => {
    const { told, last } = follow();
    expect(browser.observed).toEqual([{ box: "device-pixel-content-box" }]);
    browser.resize(700.4, 500, [1401, 1000]);
    expect(told).toHaveLength(1);
    expect(last()).toMatchObject({
      width: 700.4,
      height: 500,
      device: [1401, 1000],
      pixelRatio: 2,
    });
  });

  it("by calculating where the browser does not count", () => {
    browser.counts = false;
    const { last } = follow();
    expect(browser.observed).toEqual([undefined]);
    browser.resize(700.4, 500);
    expect(last().device).toEqual([1401, 1000]);
  });

  it("from whole pixel to whole pixel where the browser does not count", () => {
    browser.counts = false;
    const { last, element } = follow();
    const at = { left: 0, top: 0 };
    vi.spyOn(element, "getBoundingClientRect").mockImplementation(() => at as DOMRect);
    // As Safari showed them on a page at 50 %, 85 % and 115 %.
    for (const [ratio, left, top, right, bottom, ...device] of [
      [1, 328.5, 81, 2143, 1558, 1814, 1477],
      [1.7, 496.375, 122.375, 1926.84375, 1539.625, 1431, 1418],
      [2.3, 671.59375, 165.59375, 1701.21875, 1520.375, 1029, 1354],
    ]) {
      vi.stubGlobal("devicePixelRatio", ratio);
      Object.assign(at, { left: left / ratio, top: top / ratio });
      browser.resize((right - left) / ratio, (bottom - top) / ratio);
      expect(last().device).toEqual(device);
    }
  });

  it("at once when somebody asks for it, and then by the browser", () => {
    const { told, last, measure, element } = follow();
    browser.resize(700, 500, [1400, 1000]);
    const place = { left: 0, top: 80, width: 400.4, height: 500 };
    vi.spyOn(element, "getBoundingClientRect").mockReturnValue(place as DOMRect);
    measure();
    expect(told).toHaveLength(2);
    expect(last()).toMatchObject({ width: 400.4, height: 500, device: [801, 1000] });
    // It says how large something is as soon as it begins to watch it.
    expect(browser.observed).toHaveLength(2);
    expect(browser.isWatching).toBe(true);
  });

  it("by calculating where the browser counts the pixels of another screen", () => {
    const { last } = follow();
    browser.resize(390, 600, [390, 600]);
    expect(last().device).toEqual([780, 1200]);
  });

  it("again when it is on another screen or the page was zoomed", () => {
    const { last } = follow();
    for (const ratio of [1, 1.5]) {
      vi.stubGlobal("devicePixelRatio", ratio);
      browser.resolution.dispatchEvent(new Event("change"));
      browser.resize(700, 500);
      expect(last()).toMatchObject({ pixelRatio: ratio, device: [700 * ratio, 500 * ratio] });
    }
    expect(browser.observed).toHaveLength(3);
    expect(browser.listeners).toBe(1);
  });
});

describe("the colours", () => {
  it("are those of the theme at the stage, as #rrggbb", () => {
    colors["var(--viewer-bg)"] = "rgb(8, 9, 11)";
    colors["var(--viewer-crosshair)"] = "rgba(115, 223, 255, 0.92)";
    const { last, element } = follow();
    browser.resize(700, 500);
    expect(last().colors).toMatchObject({ slice: "#08090b", lines: "#73dfff" });
    // Nothing is left of asking.
    expect(element.children).toHaveLength(0);
  });

  it("have something that stands in where a page has no theme", () => {
    const { last } = follow();
    browser.resize(700, 500);
    for (const color of Object.values(last().colors)) expect(color).toMatch(/^#[0-9a-f]{6}$/);
  });

  it("stay apart under a contrast theme, which has one colour for all of them", () => {
    forced = "rgb(0, 0, 0)";
    colors["var(--viewer-bg)"] = "rgb(8, 9, 11)";
    colors["var(--viewer-crosshair)"] = "rgb(115, 223, 255)";
    const { last } = follow();
    browser.resize(700, 500);
    expect(last().colors).toMatchObject({ slice: "#08090b", lines: "#73dfff" });
  });

  it("change with the theme", async () => {
    const { told, last } = follow();
    // Without a size there is nothing to say.
    document.documentElement.dataset.theme = "day";
    await Promise.resolve();
    expect(told).toEqual([]);
    browser.resize(700, 500);
    colors["var(--viewer-bg)"] = "rgb(8, 9, 11)";
    document.documentElement.dataset.theme = "night";
    await Promise.resolve();
    expect(told).toHaveLength(2);
    expect(last().colors.slice).toBe("#08090b");
  });
});

it("is not followed any more once it was left", async () => {
  const { told, stop } = follow();
  browser.resize(700, 500);
  stop();
  expect(browser.isWatching).toBe(false);
  expect(browser.listeners).toBe(0);
  document.documentElement.dataset.theme = "night";
  await Promise.resolve();
  expect(told).toHaveLength(1);
});
