import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { act, createEvent, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CELLS, SCAN, SURFACE, type FileLike } from "../../testing";
import type { StageProps } from "./Stage";
import { at, showStage, standInForBrowser, tileOf, wait } from "./testing";

standInForBrowser();

describe("over the stage", () => {
  it("the wheel goes through the slices and never scrolls the page", () => {
    const { session } = showStage(SCAN);
    expect(fireEvent.wheel(tileOf(), { ...at([100, 100]), deltaY: 120 })).toBe(false);
    expect(session.state.get().point[2]).toBe(21);
    const button = screen.getByRole("button", { name: "Zoom in" });
    expect(fireEvent.wheel(button, { deltaY: 120 })).toBe(false);
  });

  it("a pinch in Safari zooms the picture and never the page", () => {
    const { gestures } = showStage(SCAN);
    const pinch = (kind: string, scale: number) => {
      const event = createEvent(kind, tileOf(), { bubbles: true, cancelable: true });
      Object.assign(event, { scale, clientX: 100, clientY: 120 });
      return fireEvent(tileOf(), event);
    };
    for (const scale of [1.5, 3]) {
      expect(pinch("gesturestart", 1)).toBe(false);
      expect(pinch("gesturechange", scale)).toBe(false);
      expect(pinch("gesturechange", 6)).toBe(false);
      expect(pinch("gestureend", 6)).toBe(false);
    }
    expect(gestures().map(({ gesture }) => gesture)).toEqual(
      [1.5, 4, 3, 2].map((factor) => ({ kind: "zoom", factor, x: 100.5, y: 120.5 })),
    );
  });
});

describe("while a file opens", () => {
  const PREPARING = "Preparing this file";
  const opening = (progress: number | null): Partial<StageProps> => ({
    status: { kind: "opening", preparing: { progress } },
  });

  it("there are no words before it takes long, and before the first file no ground either", async () => {
    const { again } = showStage(SCAN);
    again({ status: { kind: "opening" }, session: null });
    const status = screen.getByRole("status");
    expect(status.closest(".lens-stage")).toHaveClass("viewer-stage-wait");
    await wait(1900);
    expect(status).toBeEmptyDOMElement();
    expect(status).toHaveAttribute("data-late", "false");
    await wait(200);
    expect(status).toHaveTextContent("Opening this file");
    expect(status).toHaveAttribute("data-late", "true");
  });

  it("the words lie on the picture of the file before, or stand where the workspace had them", async () => {
    const { again } = showStage(SCAN);
    again({ status: { kind: "opening" } });
    await wait(2100);
    const status = screen.getByRole("status");
    expect(status.querySelector("[data-slot=readout]")).toHaveTextContent("Opening this file");
    expect(status.closest(".lens-stage")).not.toHaveClass("viewer-stage-wait");
    again({ status: { kind: "opening" }, session: null });
    expect(status).toHaveClass("viewer-stage-message");
    expect(status.querySelector("[data-slot=readout]")).toBeNull();
  });

  it("they say how far the server is, but not aloud again and again", async () => {
    const { again } = showStage(SCAN);
    again(opening(null));
    await wait(2100);
    again(opening(0.42));
    expect(screen.getByText(`${PREPARING} · 42%`)).toHaveAttribute("aria-hidden", "true");
    const status = screen.getByRole("status");
    expect(within(status).getByText(PREPARING)).toHaveClass("sr-only");
  });

  it("they are gone as soon as it is open", async () => {
    const { again } = showStage(SCAN);
    again(opening(null));
    await wait(2100);
    again({});
    expect(screen.queryByText(PREPARING)).toBeNull();
  });
});

describe("the words, the reading and the scale", () => {
  const legend = () => document.querySelector<HTMLElement>(".lens-legend");

  it.each([
    ["the reading stands in its slice where half of that is enough", "beside", 772, 796, false],
    ["all stand above each other on a phone, although it lies sideways", "stacked", 1000, 420, true],
    ["also in three narrower ones in a row", "stacked", 700, 370, false],
    ["two by two a flat slice is free between the scale and the others", "apart", 390, 436, true],
    ["there is one at a time in a narrow one that is low", "single", 520, 138, true],
    ["or narrower still", "single", 330, 600, true],
    ["also in a wide one that is low, in its left half", "single-half", 1000, 160, true],
  ])("share a tile: %s", (_, form, width, height, isPhone) => {
    const { session } = showStage(SCAN, { view: "slices" }, { isPhone });
    act(() => session.setSurface({ ...SURFACE, width, height }));
    expect(legend()).toHaveAttribute("data-form", form);
  });

  it.each([
    ["stand above each other below the zoom", "stacked", 248, 203],
    ["take turns there if it is low", "single", 160, 153],
    ["take turns beside the zoom if it is low and wide", "single-half", 360, 108],
  ])("%s in a single slice", (_, form, width, height) => {
    const { session } = showStage(SCAN, {}, { isPhone: true });
    act(() => session.setSurface({ ...SURFACE, width, height }));
    expect(legend()).toHaveAttribute("data-form", form);
  });

  it.each([
    ["the letters of a patient", SCAN, "slices", ["28px", "28px"]],
    ["the axes of a volume, which stand at the right", CELLS, "volume", ["68px", "0px"]],
    ["nothing where nothing stands", CELLS, "2d", ["0px", "0px"]],
  ] as [string, FileLike, "2d" | "slices" | "volume", string[]][])(
    "spare %s at the right and at the lower edge of the tile",
    (_, like, view, edges) => {
      showStage(like, { view });
      const sizeOf = (name: string) => legend()?.style.getPropertyValue(name);
      expect(["--lens-edge", "--lens-foot"].map(sizeOf)).toEqual(edges);
    },
  );
});

it("a saved picture has all that explains it, and nothing that belongs to the hand", () => {
  const { container, apply, draw } = showStage(SCAN, { view: "slices", isMeasuring: true });
  apply((state) => ({
    ...state,
    line: { from: [9, 9, 20], to: [109, 9, 20], isDone: true, across: 2, slice: 20, time: 0 },
  }));
  draw({}, { problem: "damaged" });
  act(() => tileOf().focus());
  const parts = [...container.querySelectorAll("[data-in-picture]")];
  expect(parts.map((part) => part.textContent)).toEqual([
    "50 mm",
    "RP",
    "Axial",
    "RP",
    "Coronal",
    "RP",
    "Sagittal",
    "SRA",
    "Some parts of this file are damaged",
    "50 mm",
  ]);
  const others = [".lens-reading", ".viewer-zoom-toolbar", '[data-kind="focus"]'];
  for (const other of others) {
    const part = container.querySelector(other);
    expect(part).not.toBeNull();
    expect(part?.closest("[data-in-picture]")).toBeNull();
  }
});

describe("the stylesheet of the stage", () => {
  const folder = path.join(process.cwd(), "src/lens/shell/stage");
  const read = (name: string) => readFileSync(path.join(folder, name), "utf8");
  const styles = read("stage.css");

  it("has rules only for what there is", () => {
    const parts = readdirSync(folder).filter((name) => /^[A-Z]\w+\.tsx$/.test(name));
    const markup = new Set(parts.map(read).join("").match(/[\w-]+/g));
    // Classes, and values that the markup sets.
    const names = new Set(styles.match(/(?<=\.|var\()(?:--)?lens-[a-z-]+/g));
    expect(names.size).toBeGreaterThan(10);
    expect([...names].filter((name) => !markup.has(name))).toEqual([]);
  });

  it("keeps the colours of the channels where a contrast theme replaces all others", () => {
    expect(styles).toMatch(/\.lens-value i \{[^}]*forced-color-adjust: none;/);
  });
});
