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

const END = "tile_07.jpg";

/** A name in two parts, with `room` left for the first. */
const nameWith = (
  head: string,
  room: number,
  dir: "ltr" | "rtl" = "ltr"
): { name: HTMLElement; head: HTMLElement; roomIs: (next: number) => void } => {
  const name = document.createElement("span");
  name.innerHTML = `<span dir="${dir}" style="direction: ${dir}">${head}</span><span>${END}</span>`;
  const [first, end] = Array.from(name.children) as HTMLElement[];
  let left = room;
  const headWidth = (): number => Math.min(left, (first.textContent ?? "").length * LETTER);
  first.getBoundingClientRect = () => rect(100, headWidth());
  end.getBoundingClientRect = () => rect(100 + headWidth(), END.length * LETTER);
  name.getBoundingClientRect = () => rect(100, headWidth() + END.length * LETTER);
  return {
    name,
    head: first,
    roomIs: (next) => {
      left = next;
    },
  };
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
  it("takes the space after the cut from the first part", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    // 57 holds five letters and the dots, and nearly one of space.
    const { name, head } = nameWith("review-import-", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(name.style.display).toBe("flex");
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(5 * LETTER + DOTS + HAIR);
  });

  it("asks for the room of the whole name while it is cut, or it could not grow again", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head, roomIs } = nameWith("review-import-", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    const natural = (14 + END.length) * LETTER;
    expect(parseFloat(name.style.width)).toBe(natural);
    roomIs(97);
    resized([{ target: name }]);
    expect(parseFloat(name.style.width)).toBe(natural);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(9 * LETTER + DOTS + HAIR);
    roomIs(14 * LETTER);
    resized([{ target: name }]);
    expect(name.style.display).toBe("");
    expect(name.style.width).toBe("");
    expect(head.style.maxWidth).toBe("");
  });

  it("does not cut inside “fi”, which is drawn as one letter and goes as one", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("scanfinalsetb", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(4 * LETTER + DOTS + HAIR);
  });

  it("measures across a marked search match", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("rev<mark>iew-im</mark>port-", 68);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(6 * LETTER + DOTS + HAIR);
  });

  it("measures a name that starts at the right from the right", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("REVIEWIMPORT", 57, "rtl");
    watchNameCut(name);
    resized([{ target: name }]);
    expect(parseFloat(head.style.maxWidth)).toBeCloseTo(5 * LETTER + DOTS + HAIR);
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
    // In two boxes its letters would no longer join, and in two directions it would read in another order.
    expect(fitting.name.style.display).toBe("");
    expect(fitting.head.style.maxWidth).toBe("");
  });

  it("keeps what it measured when the name gives way to what is beside it", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("review-import-", 57);
    watchNameCut(name);
    resized([{ target: name }]);
    expect(head.style.flexShrink).toBe("0");
  });

  it("reads every name before it writes to one, so many names are a few layouts", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const names = Array.from({ length: 5 }, () => nameWith("review-import-", 57));
    const order: string[] = [];
    names.forEach(({ name, head }) => {
      [name, head].forEach((box) => {
        const measure = box.getBoundingClientRect;
        box.getBoundingClientRect = () => {
          order.push("read");
          return measure();
        };
        Object.defineProperty(box, "style", {
          value: new Proxy(box.style, {
            set: (target, property, value) => {
              if (Reflect.get(target, property) !== value) {
                order.push("write");
              }
              return Reflect.set(target, property, value);
            },
          }),
        });
      });
      watchNameCut(name);
    });
    const stepsOfOne = (): string[] => {
      order.length = 0;
      resized(names.map(({ name }) => ({ target: name })));
      return order.filter((step, index) => step !== order[index - 1]);
    };
    expect(stepsOfOne()).toEqual(["read", "write", "read", "write"]);
    // Once they are cut, a window that is being resized costs one layout a step.
    names.forEach(({ roomIs }) => roomIs(67));
    expect(stepsOfOne()).toEqual(["read", "write"]);
  });

  it("leaves a name that fits alone, and lets go of a cut once there is room", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name, head } = nameWith("review", 200);
    name.style.display = "flex";
    name.style.width = "10px";
    head.style.maxWidth = "10px";
    head.style.flexShrink = "0";
    watchNameCut(name);
    resized([{ target: name }]);
    expect(name.getAttribute("style")).toBe("");
    expect(head.style.maxWidth).toBe("");
    expect(head.style.flexShrink).toBe("");
  });

  it("gives back the room it asked for when the name is no longer watched", async () => {
    const { watchNameCut } = await import("./closeNameCut");
    const { name } = nameWith("review-import-", 57);
    const stop = watchNameCut(name);
    resized([{ target: name }]);
    expect(name.style.width).not.toBe("");
    stop();
    expect(name.style.display).toBe("");
    expect(name.style.width).toBe("");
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
