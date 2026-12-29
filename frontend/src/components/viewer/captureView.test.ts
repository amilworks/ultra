import { afterEach, describe, expect, it, vi } from "vitest";

import {
  canCopyImageToClipboard,
  composeViewBlob,
  copyBlobToClipboard,
  copyTextToClipboard,
  exportFileStem,
} from "./captureView";

describe("captureView helpers", () => {
  it("derives a safe export filename stem from a resource name", () => {
    expect(exportFileStem("EnrNE_Day2_Run1_0210.JPG")).toBe("EnrNE_Day2_Run1_0210");
    expect(exportFileStem("cell stack.ome.tiff")).toBe("cell-stack");
    expect(exportFileStem("cells.OME.zarr")).toBe("cells");
    expect(exportFileStem("brain.nii.gz")).toBe("brain");
    expect(exportFileStem("brain.nii")).toBe("brain");
    expect(exportFileStem("run 3.24 h.tif")).toBe("run-3.24-h");
    expect(exportFileStem("home.tif")).toBe("home");
    expect(exportFileStem("weird name (1)!.png")).toBe("weird-name-1");
    expect(exportFileStem("")).toBe("image");
    expect(exportFileStem(undefined)).toBe("image");
    expect(exportFileStem(null)).toBe("image");
  });

  it("reports clipboard-image support without throwing", () => {
    // jsdom has no ClipboardItem, so support is false here; the call must be safe.
    expect(typeof canCopyImageToClipboard()).toBe("boolean");
  });
});

describe("copying", () => {
  /** What a browser can copy that takes more than text. */
  class Item {
    constructor(readonly parts: Record<string, Blob | Promise<Blob>>) {}
  }
  const browserWith = (clipboard: object, item?: typeof Item) => {
    vi.stubGlobal("navigator", { clipboard });
    vi.stubGlobal("ClipboardItem", item);
  };
  const png = new Blob(["png"], { type: "image/png" });

  afterEach(() => vi.unstubAllGlobals());

  it("begins within the click, with a picture that is still being made", async () => {
    const write = vi.fn(async ([item]: Item[]) => void (await item.parts["image/png"]));
    browserWith({ write }, Item);
    let finish: (picture: Blob) => void = () => {};
    const picture = new Promise<Blob>((resolve) => (finish = resolve));
    const copying = copyBlobToClipboard(picture);
    expect(write.mock.calls[0]?.[0][0].parts["image/png"]).toBe(picture);
    finish(png);
    await expect(copying).resolves.toBe(true);
  });

  it("begins within the click with words that are still being looked up, too", async () => {
    const write = vi.fn<(items: Item[]) => Promise<void>>().mockResolvedValue();
    browserWith({ write }, Item);
    await expect(copyTextToClipboard(Promise.resolve("37 HU"))).resolves.toBe(true);
    const blob = await write.mock.calls[0][0][0].parts["text/plain"];
    expect(blob.type).toBe("text/plain");
    await expect(blob.text()).resolves.toBe("37 HU");
  });

  it("copies words also where the browser can copy nothing else", async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue();
    browserWith({ writeText });
    await expect(copyTextToClipboard(Promise.resolve("37 HU"))).resolves.toBe(true);
    expect(writeText).toHaveBeenCalledExactlyOnceWith("37 HU");
    await expect(copyBlobToClipboard(png)).resolves.toBe(false);
  });

  it("says so when it has not worked", async () => {
    const refuse = async () => Promise.reject(new DOMException("no", "NotAllowedError"));
    browserWith({ write: refuse }, Item);
    await expect(copyBlobToClipboard(png)).resolves.toBe(false);
    await expect(copyTextToClipboard(Promise.resolve("37 HU"))).resolves.toBe(false);
    browserWith({ writeText: refuse });
    await expect(copyTextToClipboard(Promise.resolve("37 HU"))).resolves.toBe(false);
    await expect(copyTextToClipboard(Promise.reject(new Error("gone")))).resolves.toBe(false);
  });
});

describe("composeViewBlob", () => {
  /** A stage with a picture, a scale bar and an orientation letter, and a 2D context that writes down what is drawn. */
  const compose = async (selectors: string[]) => {
    const box = (left: number, top: number, width: number, height: number) =>
      ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect;
    const place = <T extends HTMLElement>(node: T, rect: DOMRect): T => {
      node.getBoundingClientRect = () => rect;
      Object.defineProperty(node, "offsetParent", { value: document.body });
      return node;
    };
    const part = (className: string, style: string, rect: DOMRect, text = "") => {
      const node = place(document.createElement("div"), rect);
      node.className = className;
      node.style.cssText = style;
      node.textContent = text;
      return node;
    };
    const host = document.createElement("div");
    const picture = place(document.createElement("canvas"), box(100, 50, 400, 300));
    picture.width = 800;
    picture.height = 600;
    Object.defineProperty(picture, "clientWidth", { value: 400 });
    const glass = "background-color: rgba(20, 22, 24, 0.78); border-radius: 9px;";
    const bar = part("viewer-scale-bar", glass, box(112, 300, 90, 38));
    bar.append(
      part("viewer-scale-bar-line", "background-color: rgb(242, 243, 243);", box(124, 308, 66, 2)),
      part("viewer-scale-bar-label", "color: rgb(242, 243, 243);", box(124, 314, 66, 16), "50 µm")
    );
    host.append(
      picture,
      bar,
      part("viewer-orientation-label", `${glass} color: rgb(242, 243, 243); text-align: center;`, box(288, 62, 24, 24), "A")
    );
    document.body.replaceChildren(host);

    const drawn: string[] = [];
    let start: number[] = [];
    const context = {
      fillStyle: "",
      font: "",
      textAlign: "",
      beginPath: () => (start = []),
      moveTo: (x: number, y: number) => start.push(x, y),
      arcTo: () => undefined,
      closePath: () => undefined,
      drawImage: () => drawn.push("picture"),
      fill: () => drawn.push(`plate ${context.fillStyle} at ${start[1]}`),
      fillRect: (...rect: number[]) => drawn.push(`rect ${context.fillStyle} ${rect.join(",")}`),
      fillText: (text: string, x: number, y: number) =>
        drawn.push(`${text} ${context.fillStyle} ${context.textAlign} ${x},${y}`),
    };
    const getContext = vi
      .spyOn(HTMLCanvasElement.prototype, "getContext")
      .mockReturnValue(context as unknown as CanvasRenderingContext2D);
    const toBlob = vi
      .spyOn(HTMLCanvasElement.prototype, "toBlob")
      .mockImplementation((done) => done(new Blob(["png"], { type: "image/png" })));
    try {
      expect(await composeViewBlob(host, picture, selectors, "rgb(229, 229, 229)")).toBeInstanceOf(Blob);
    } finally {
      getContext.mockRestore();
      toBlob.mockRestore();
      document.body.replaceChildren();
    }
    return drawn;
  };

  it("draws the scale bar as the screen shows it: on its plate, with the words where they stand", async () => {
    // Two canvas pixels to one of the screen. Without the plate a white bar is lost on a bright slide.
    expect(await compose([".viewer-scale-bar", ".viewer-scale-bar-line", ".viewer-scale-bar-label"])).toEqual([
      "rect rgb(229, 229, 229) 0,0,800,600",
      "picture",
      "plate rgba(20, 22, 24, 0.78) at 500",
      "rect rgb(242, 243, 243) 48,516,132,4",
      "50 µm rgb(242, 243, 243) left 48,544",
    ]);
  });

  it("draws an orientation letter in the middle of its pill", async () => {
    expect(await compose([".viewer-orientation-label"])).toEqual([
      "rect rgb(229, 229, 229) 0,0,800,600",
      "picture",
      "plate rgba(20, 22, 24, 0.78) at 24",
      "A rgb(242, 243, 243) center 400,48",
    ]);
  });
});
