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

/** Small letters read to the right, capitals stand in for a script that reads to the left. */
const isRtl = (letter: string): boolean => letter >= "A" && letter <= "Z";

/** The letters of a head in the order they stand, first the one the line starts with. */
const standing = (head: Element): number[] => {
  const text = head.textContent ?? "";
  const alongLine = (letter: string): boolean => isRtl(letter) === ((head as HTMLElement).dir === "rtl");
  const order: number[] = [];
  let from = 0;
  while (from < text.length) {
    let to = from;
    while (to < text.length && isRtl(text[to]) === isRtl(text[from])) {
      to += 1;
    }
    const run = Array.from({ length: to - from }, (_, index) => from + index);
    order.push(...(alongLine(text[from]) ? run : run.reverse()));
    from = to;
  }
  return order;
};

/** Where each letter in the range stands: the box is 100 from the left, and as wide as its room. */
const lettersIn = (range: Range): DOMRect[] => {
  const within = range.startContainer;
  const head = (within instanceof Element ? within : within.parentElement?.closest("span")) as HTMLElement;
  const texts = document.createTreeWalker(head, NodeFilter.SHOW_TEXT);
  let before = 0;
  for (let text = texts.nextNode(); text && text !== within && within !== head; text = texts.nextNode()) {
    before += (text.nodeValue ?? "").length;
  }
  const from = within === head ? 0 : before + range.startOffset;
  const to = within === head ? (head.textContent ?? "").length : before + range.endOffset;
  const box = head.getBoundingClientRect();
  return standing(head).flatMap((letter, place) =>
    letter < from || letter >= to
      ? []
      : [
          head.dir === "rtl"
            ? rect(box.right - (place + 1) * LETTER, LETTER)
            : rect(box.left + place * LETTER, LETTER),
        ]
  );
};

const around = (rects: DOMRect[]): DOMRect => {
  const left = Math.min(...rects.map((each) => each.left));
  return rect(left, Math.max(...rects.map((each) => each.right)) - left);
};

/** A name drawn in two parts, with `room` left for the first. */
const nameWith = (
  head: string,
  room: number,
  dir: "ltr" | "rtl" = "ltr"
): { name: HTMLElement; head: HTMLElement; end: HTMLElement } => {
  const name = document.createElement("span");
  name.innerHTML = `<span dir="${dir}" style="direction: ${dir}">${head}</span><span>tile_07.jpg</span>`;
  const [first, end] = Array.from(name.children) as HTMLElement[];
  first.getBoundingClientRect = () =>
    rect(100, Math.min(room, (first.textContent ?? "").length * LETTER));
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
    return around(lettersIn(this));
  };
  // A name in one direction is one piece. Letter by letter is as good as run by run for one in two.
  Range.prototype.getClientRects = function (this: Range) {
    const head = this.startContainer.parentElement?.closest("span") as HTMLElement;
    const oneWay = new Set(Array.from(head.textContent ?? "", isRtl)).size === 1;
    const letters = lettersIn(this);
    return (oneWay ? [around(letters)] : letters) as unknown as DOMRectList;
  };
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
  Reflect.deleteProperty(Range.prototype, "getClientRects");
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

  it("measures a name that starts at the right from the right", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head, end } = nameWith("REVIEWIMPORT", 57, "rtl");
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(5 * LETTER + DOTS + HAIR);
    // The end of such a name is at its left, and that is where names of every kind line up.
    expect(parseFloat(head.style.marginRight)).toBeCloseTo(1 - HAIR);
    expect(end.style.marginRight).toBe("");
  });

  it("measures the letters where they stand when a name reads both ways", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    // Four letters to the right, then a word that is read from its far end, which is the end that is cut.
    const { name, head } = nameWith("scanREVIEWIMPORT", 79);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(7 * LETTER + DOTS + HAIR);
  });

  it("closes a cut that is less than a pixel, and none where there is none", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const missing = nameWith("review-import-", 14 * LETTER - 0.1);
    const fitting = nameWith("review-import-", 14 * LETTER);
    watchNameCut(missing.name);
    watchNameCut(fitting.name);
    resized([{ target: missing.name }, { target: fitting.name }]);
    expect(parseFloat(missing.head.style.maxWidth)).toBeCloseTo(13 * LETTER + DOTS + HAIR);
    expect(fitting.head.style.maxWidth).toBe("");
  });

  it("keeps what it measured when the name gives way to what is beside it", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("review-import-", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(head.style.flexShrink).toBe("0");
  });

  it("reads every name before it writes to one, so many names are one layout", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const names = Array.from({ length: 5 }, () => nameWith("review-import-", 57));
    const order: string[] = [];
    names.forEach(({ name, head }) => {
      const measure = head.getBoundingClientRect;
      head.getBoundingClientRect = () => {
        order.push("read");
        return measure();
      };
      const style = head.style;
      Object.defineProperty(head, "style", {
        value: new Proxy(style, {
          set: (target, property, value) => {
            order.push(value === "" ? "clear" : "write");
            return Reflect.set(target, property, value);
          },
        }),
      });
      watchNameCut(name);
    });
    resized(names.map(({ name }) => ({ target: name })));
    const steps = order.filter((step, index) => step !== order[index - 1]);
    expect(steps).toEqual(["clear", "read", "write"]);
  });

  it("leaves a name that fits alone, and lets go of a cut once there is room", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head, end } = nameWith("review", 200);
    head.style.maxWidth = "10px";
    head.style.flexShrink = "0";
    head.style.marginRight = "2px";
    end.style.marginRight = "4px";
    watchNameCut(name);
    resized([{ target: name }]);
    expect(head.style.maxWidth).toBe("");
    expect(head.style.flexShrink).toBe("");
    expect(head.style.marginRight).toBe("");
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
