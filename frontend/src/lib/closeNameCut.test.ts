import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/* jsdom lays nothing out, so every letter here is 10 wide and “…” is 6. */
const LETTER = 10;
const DOTS = 6;
/** What is added to the dots, because layout rounds up. */
const HAIR = 0.1;

type Resized = (entries: Array<{ target: Element }>) => void;

let resized: Resized = () => {};
const observe = vi.fn();
const unobserve = vi.fn();

const rect = (left: number, width: number): DOMRect =>
  ({ left, right: left + width, width }) as DOMRect;

/** A name drawn in two parts, with `room` left for the first. */
const nameWith = (head: string, room: number): { name: HTMLElement; head: HTMLElement; end: HTMLElement } => {
  const name = document.createElement("span");
  name.innerHTML = `<span>${head}</span><span>tile_07.jpg</span>`;
  const [first, end] = Array.from(name.children) as HTMLElement[];
  const natural = (first.textContent ?? "").length * LETTER;
  Object.defineProperty(first, "clientWidth", { get: () => Math.min(room, natural) });
  Object.defineProperty(first, "scrollWidth", { get: () => natural });
  first.getBoundingClientRect = () => rect(0, Math.min(room, natural));
  return { name, head: first, end };
};

beforeEach(() => {
  vi.resetModules();
  observe.mockClear();
  unobserve.mockClear();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: Resized) {
        resized = callback;
      }
      observe = observe;
      unobserve = unobserve;
    }
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    font: "",
    measureText: () => ({ width: DOTS }),
  } as unknown as CanvasRenderingContext2D);
  Range.prototype.getBoundingClientRect = function (this: Range) {
    // Where the measured text starts: the letters of every part of the name before it.
    const head = this.startContainer.parentElement?.closest("span") as HTMLElement;
    const before = document.createTreeWalker(head, NodeFilter.SHOW_TEXT);
    let start = 0;
    for (let text = before.nextNode(); text && text !== this.startContainer; text = before.nextNode()) {
      start += (text.nodeValue ?? "").length;
    }
    return rect(start * LETTER, (this.endOffset - this.startOffset) * LETTER);
  };
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
});

describe("watchNameCut", () => {
  it("moves the space after the cut behind the end, and keeps the name as wide as it was", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    // 57 holds five letters and the dots, and nearly one of space.
    const { name, head, end } = nameWith("review-import-", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(5 * LETTER + DOTS + HAIR);
    expect(parseFloat(end.style.marginRight)).toBeCloseTo(1 - HAIR);
  });

  it("measures across a marked search match", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head, end } = nameWith("rev<mark>iew-im</mark>port-", 68);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(6 * LETTER + DOTS + HAIR);
    expect(parseFloat(end.style.marginRight)).toBeCloseTo(2 - HAIR);
  });

  it("leaves a name that fits alone, and lets go of a cut once there is room", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head, end } = nameWith("review", 200);
    head.style.maxWidth = "10px";
    end.style.marginRight = "4px";
    watchNameCut(name);
    resized([{ target: name }]);
    expect(head.style.maxWidth).toBe("");
    expect(end.style.marginRight).toBe("");
  });

  it("watches every name with one observer, until each goes", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const first = nameWith("review-import-", 57).name;
    const second = nameWith("review-import-", 57).name;
    const stop = watchNameCut(first);
    watchNameCut(second);
    expect(observe.mock.calls).toEqual([[first], [second]]);
    stop();
    expect(unobserve.mock.calls).toEqual([[first]]);
  });

  it("does nothing where sizes cannot be watched: the browser's own cut still reads", async () => {
    vi.stubGlobal("ResizeObserver", undefined);
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("review-import-", 57);
    expect(() => watchNameCut(name)()).not.toThrow();
    expect(head.style.maxWidth).toBe("");
  });
});
