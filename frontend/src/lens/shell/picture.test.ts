import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setSlice } from "../model/state";
import type { LensSession } from "../session/session";
import { SCAN, sessionFor } from "../testing";
import { pictureOf } from "./picture";

/** What the page computes for an element of which nothing else is said here. */
const PLAIN = {
  display: "block",
  visibility: "visible",
  opacity: "1",
  overflowX: "visible",
  overflowY: "visible",
  backgroundColor: "none",
  borderTopLeftRadius: "0px",
  paddingBottom: "8px",
  fontStyle: "normal",
  fontWeight: "400",
  fontSize: "12px",
  fontFamily: "Sans",
  color: "white",
  stroke: "none",
  strokeWidth: "1px",
  strokeLinecap: "butt",
};
type Look = Partial<typeof PLAIN>;
const looks = new Map<Element, Look>();

/** An element as it lies on the page. */
const part = (
  tag: string,
  [left, top, width, height]: number[],
  look: Look = {},
  children: (Element | string)[] = [],
): HTMLElement => {
  const isShape = ["svg", "path", "line"].includes(tag);
  const element = isShape
    ? document.createElementNS("http://www.w3.org/2000/svg", tag)
    : document.createElement(tag);
  element.getBoundingClientRect = () => new DOMRect(left, top, width, height);
  if (isShape) {
    const place = { a: 1, b: 0, c: 0, d: 1, e: left, f: top };
    Object.assign(element, { getScreenCTM: () => place });
  }
  element.append(...children);
  looks.set(element, look);
  return element as HTMLElement;
};
const shape = (tag: "path" | "line", look: Look, attributes: Record<string, string>) => {
  const element = part(tag, [100, 50, 0, 0], look);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
};
const inPicture = (element: HTMLElement): HTMLElement => {
  element.dataset.inPicture = "";
  return element;
};

/** Writes down what is drawn, with everything that decides how it looks. */
const drawn: string[] = [];
const pen = {
  fillStyle: "",
  strokeStyle: "",
  font: "",
  lineWidth: 0,
  lineCap: "",
  globalAlpha: 1,
  box: "",
  states: [] as number[],
  save: () => pen.states.push(pen.globalAlpha),
  restore: () => (pen.globalAlpha = pen.states.pop() ?? 1),
  note: (text: string) =>
    drawn.push(pen.globalAlpha === 1 ? text : `${text}, opacity ${pen.globalAlpha}`),
  putImageData: ({ width, height }: ImageData, x: number, y: number) =>
    drawn.push(`the pixels ${width} × ${height} at ${x},${y}`),
  scale: (x: number, y: number) => drawn.push(`scale ${x},${y}`),
  translate: (x: number, y: number) => drawn.push(`move ${x},${y}`),
  transform: (...place: number[]) => drawn.push(`in a drawing at ${place.slice(4).join()}`),
  beginPath: () => {},
  roundRect: (...box: number[]) => (pen.box = box.join()),
  rect: (...box: number[]) => (pen.box = box.join()),
  clip: () => pen.note(`only in ${pen.box}`),
  fill: () => pen.note(`box ${pen.box} ${pen.fillStyle}`),
  /** On its own a 1 is narrow. The marks for a direction have no width. */
  measureText: (text: string) => ({
    width: text === "1" ? 3 : 7 * text.replace(/[\u061c\u200f]/g, "").length,
    fontBoundingBoxAscent: 10,
    fontBoundingBoxDescent: 4,
  }),
  fillText: (text: string, x: number, y: number) =>
    pen.note(`“${text}” at ${x},${y} ${pen.fillStyle}, ${pen.font}`),
  stroke: ({ d }: Line) =>
    pen.note(`line ${d} ${pen.strokeStyle}, ${pen.lineWidth} wide, ${pen.lineCap} ends`),
};
class Line {
  constructor(public d = "") {}
  moveTo = (x: number, y: number) => (this.d += `M${x} ${y}`);
  lineTo = (x: number, y: number) => (this.d += `L${x} ${y}`);
}

let isUnfinished = false;

/** The stage at 100, 50 of the page, 772 × 796 large, with these parts on it. */
const save = (...parts: HTMLElement[]) => saveFrom(sessionFor(SCAN).session, parts);
const saveFrom = async (session: LensSession, parts: HTMLElement[]) => {
  const captured = { width: 1544, height: 1592, pixels: new Uint8Array(1544 * 1592 * 4) };
  vi.spyOn(session, "capture").mockResolvedValue({ ...captured, isUnfinished });
  const picture = await pictureOf(session, part("div", [100, 50, 772, 796], {}, parts), "");
  return { picture, drawn: drawn.slice(3) };
};

/** What is written of a text at 200, 300 that has room for so many signs in a line. */
const written = async (text: string, room = 100): Promise<string[]> => {
  Range.prototype.getBoundingClientRect = function () {
    const [first, last] = [this.startOffset, this.endOffset - 1];
    const [top, bottom] = [Math.floor(first / room), Math.floor(last / room)];
    const [left, right] = top === bottom ? [first % room, (last % room) + 1] : [0, room];
    const [width, height] = [7 * (right - left), 14 * (bottom - top + 1)];
    return new DOMRect(200 + 7 * left, 300 + 14 * top, width, height);
  };
  const { drawn } = await save(inPicture(part("span", [200, 300, 7 * room, 14], {}, [text])));
  return drawn.slice(1).map((text) => text.split(" white")[0]);
};

beforeEach(() => {
  drawn.length = 0;
  isUnfinished = false;
  vi.stubGlobal("Path2D", Line);
  vi.stubGlobal(
    "ImageData",
    class {
      constructor(
        readonly data: Uint8ClampedArray,
        readonly width: number,
        readonly height: number,
      ) {}
    },
  );
  vi.spyOn(window, "getComputedStyle").mockImplementation(
    (element) => ({ ...PLAIN, ...looks.get(element) }) as unknown as CSSStyleDeclaration,
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(pen as never);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (
    this: HTMLCanvasElement,
    done,
  ) {
    done(new Blob([`${this.width} × ${this.height}`], { type: "image/png" }));
  });
  // Every sign is 7 wide.
  Range.prototype.getBoundingClientRect = function () {
    const box = this.startContainer.parentElement?.getBoundingClientRect() ?? new DOMRect();
    const width = 7 * (this.endOffset - this.startOffset);
    return new DOMRect(box.left + 7 * this.startOffset, box.top, width, 14);
  };
});
afterEach(() => {
  looks.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
});

describe("a saved picture", () => {
  it("has one pixel for each pixel of the screen", async () => {
    const { blob } = (await save()).picture;
    expect(blob.type).toBe("image/png");
    await expect(blob.text()).resolves.toBe("1544 × 1592");
    expect(drawn).toEqual(["the pixels 1544 × 1592 at 0,0", "scale 2,2", "move -100,-50"]);
  });

  it("says what it shows, also if somebody goes on while it is packed", async () => {
    const { session } = sessionFor(SCAN);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((done) => {
      session.apply(setSlice(2, 30));
      done(new Blob());
    });
    expect((await saveFrom(session, [])).picture.name).toBe("axial-21");
  });

  it("says whether something was still on its way", async () => {
    expect((await save()).picture.isUnfinished).toBe(false);
    isUnfinished = true;
    expect((await save()).picture.isUnfinished).toBe(true);
  });

  it("holds what is part of the picture, and nothing else that lies on it", async () => {
    const glass = { backgroundColor: "glass", borderTopLeftRadius: "9px" };
    const { drawn } = await save(
      part("div", [600, 60, 100, 36], glass, ["73%"]),
      part("div", [100, 50, 772, 796], {}, [inPicture(part("div", [112, 800, 90, 38], glass))]),
    );
    expect(drawn).toEqual(["box 112,800,90,38,9 glass"]);
  });

  it("has every word where the page has it, in its font and colour", async () => {
    const look = { color: "ink", fontWeight: "600", fontSize: "13px" };
    const { drawn } = await save(inPicture(part("span", [200, 300, 70, 20], look, ["50 µm"])));
    expect(drawn.slice(1)).toEqual([
      "“5” at 200,310 ink, normal 600 13px Sans",
      "“0” at 207,310 ink, normal 600 13px Sans",
      "“µm” at 221,310 ink, normal 600 13px Sans",
    ]);
  });

  it("goes on with a long name in the next line where the page does", async () => {
    await expect(written("a cre\u0301u", 4)).resolves.toEqual([
      "“a” at 200,310",
      "“cr” at 214,310",
      "“e\u0301u” at 200,324",
    ]);
  });

  it("measures a word in one line only twice, however long it is", async () => {
    const boxOf = vi.spyOn(Range.prototype, "getBoundingClientRect");
    await save(inPicture(part("span", [200, 300, 70, 20], {}, ["x".repeat(500)])));
    expect(boxOf).toHaveBeenCalledTimes(2);
  });

  it.each([
    { script: "Hebrew", word: "\u05d0\u05d1" },
    { script: "Arabic", word: "\u0628\u062a" },
    { script: "Syriac", word: "\u0712\u0715" },
    { script: "N’Ko", word: "\u07d3\u07d5" },
    { script: "Adlam", word: "\u{1e900}" },
  ])("lets the canvas order a line with $script words in it", async ({ word }) => {
    const line = `DAPI_${word}_12 (3)`;
    await expect(written(` ${line}`)).resolves.toEqual([`“${line}” at 207,310`]);
  });

  it.each([
    // The digits stand to the left of the word, also where they are alone in their line.
    { text: "\u05d0\u05d1 12", lines: ["\u05d0\u05d1\u200f", "\u200f12"] },
    { text: "\u0628\u062a 12", lines: ["\u0628\u062a\u061c", "\u061c12"] },
    // These go with a Latin letter.
    { text: "\u05d0b 12", lines: ["\u05d0b", "12"] },
    { text: "\u05d0- c", lines: ["\u05d0-", "\u200fc"] },
    { text: "a- \u05d0", lines: ["a-\u200f", "\u05d0"] },
  ])("tells the canvas in which direction the lines beside go: $lines", async ({ text, lines }) => {
    const places = ["200,310", "200,324"];
    const expected = lines.map((line, i) => `“${line}” at ${places[i]}`);
    await expect(written(text, 3)).resolves.toEqual(expected);
  });

  it("has one space where the page makes one of several", async () => {
    await expect(written("\u05d0 \n\t1")).resolves.toEqual(["“\u05d0 1” at 207,310"]);
  });

  it("keeps a digit and the mark over it together", async () => {
    const { drawn } = await save(inPicture(part("span", [200, 300, 70, 20], {}, ["1\u0304"])));
    expect(drawn.slice(1)).toHaveLength(1);
  });

  it("has a narrow digit in the middle of its place, where all digits are as wide", async () => {
    const { drawn } = await save(inPicture(part("span", [200, 300, 14, 20], {}, ["17"])));
    expect(drawn.slice(1)).toEqual([
      "“1” at 202,310 white, normal 400 12px Sans",
      "“7” at 207,310 white, normal 400 12px Sans",
    ]);
  });

  it("has the lines with their edges, in the same order", async () => {
    const edge = shape("path", { stroke: "glass", strokeWidth: "4px" }, { d: "M0 0L9 9" });
    const look = { stroke: "blue", strokeWidth: "2px", strokeLinecap: "round" };
    const line = shape("line", look, { x1: "1", y1: "2", x2: "3", y2: "4" });
    const mark = part("div", [100, 50, 772, 796], {}, [
      part("svg", [100, 50, 772, 796], {}, [edge, line]),
    ]);
    const { drawn } = await save(inPicture(mark));
    expect(drawn.slice(1)).toEqual([
      "in a drawing at 100,50",
      "line M0 0L9 9 glass, 4 wide, butt ends",
      "in a drawing at 100,50",
      "line M1 2L3 4 blue, 2 wide, round ends",
    ]);
  });

  it("has no buttons, and the box of the words ends before them", async () => {
    const button = part("button", [300, 800, 60, 28], { backgroundColor: "hover" }, ["Try again"]);
    const glass = { backgroundColor: "glass" };
    const words = part("div", [112, 796, 252, 36], glass, ["Damaged", button]);
    const { drawn } = await save(inPicture(words));
    expect(drawn).toEqual([
      "box 112,796,188,36,0 glass",
      "“Damaged” at 112,806 white, normal 400 12px Sans",
    ]);
  });

  it("has the whole width of the words where the button stands below them", async () => {
    const button = part("button", [112, 800, 80, 28], {}, ["Try again"]);
    const text = part("span", [124, 768, 160, 20], {}, ["Damaged"]);
    const words = part("div", [112, 760, 184, 72], { backgroundColor: "glass" }, [text, button]);
    const { drawn } = await save(inPicture(words));
    // As much room under the words as over them.
    expect(drawn[0]).toBe("box 112,760,184,36,0 glass");
    expect(drawn).toHaveLength(3);
  });

  it("does not show what cannot be seen", async () => {
    const seen = part("b", [0, 0, 1, 1], { visibility: "visible" });
    const half = { opacity: "0.5" };
    const { drawn } = await save(
      inPicture(part("div", [1, 1, 1, 1], { display: "none" }, ["none"])),
      inPicture(part("div", [2, 2, 2, 2], { visibility: "hidden" }, ["room", seen])),
      inPicture(part("div", [3, 3, 3, 3], half, [part("i", [4, 4, 4, 4], half)])),
    );
    expect(drawn).toEqual([
      "box 0,0,1,1,0 none",
      "box 3,3,3,3,0 none, opacity 0.5",
      "box 4,4,4,4,0 none, opacity 0.25",
    ]);
  });

  it("cuts off what does not fit into its slice", async () => {
    const mark = inPicture(part("div", [90, 40, 900, 900], { backgroundColor: "glass" }));
    const hidden = { overflowX: "hidden", overflowY: "hidden" };
    const { drawn } = await save(part("div", [100, 50, 380, 392], hidden, [mark]));
    expect(drawn).toEqual(["only in 100,50,380,392", "box 90,40,900,900,0 glass"]);
  });

  it.each([
    { look: { overflowX: "clip" }, place: "100,-1000000,380,2000000" },
    { look: { overflowY: "clip" }, place: "-1000000,50,2000000,60" },
  ])("cuts off along one axis alone where the page does: $look", async ({ look, place }) => {
    const words = inPicture(part("div", [112, 20, 90, 80], { backgroundColor: "glass" }));
    const { drawn } = await save(part("div", [100, 50, 380, 60], look, [words]));
    expect(drawn).toEqual([`only in ${place}`, "box 112,20,90,80,0 glass"]);
  });
});

describe("it fails, and does not give an empty picture", () => {
  it("if there is no canvas", async () => {
    vi.mocked(HTMLCanvasElement.prototype.getContext).mockReturnValue(null);
    await expect(save()).rejects.toThrow("no canvas");
  });

  it("if there is no memory for it", async () => {
    vi.mocked(HTMLCanvasElement.prototype.toBlob).mockImplementation((done) => done(null));
    await expect(save()).rejects.toThrow("empty");
  });
});
