import { act, fireEvent } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LensDataError } from "../../engine/client";
import type { Vec2 } from "../../engine/protocol";
import { dropPoint, putPoint, setSlice } from "../../model/state";
import { CELLS, SCAN } from "../../testing";
import { at, click, showStage, standInForBrowser, tileOf, wait } from "./testing";

standInForBrowser();

const MIDDLE: Vec2 = [386, 398];
const box = () => document.querySelector<HTMLElement>(".lens-reading");
/** The words that are seen, without those that only keep room. */
const reading = () => {
  const seen = box()?.cloneNode(true) as HTMLElement | undefined;
  for (const room of seen?.querySelectorAll("[aria-hidden]") ?? []) room.remove();
  return seen?.textContent?.replace(/\s+/g, " ").trim() ?? null;
};
/** The dots before the values. */
const colors = () =>
  [...(box()?.querySelectorAll("i") ?? [])].map(({ style }) => style.background);
const pointAt = (place: Vec2, name?: RegExp) => fireEvent.pointerMove(tileOf(name), at(place));
const leave = () => fireEvent.pointerLeave(tileOf(), { relatedTarget: document.body });

describe("the reading", () => {
  it("has the position under the pointer, and the value of each channel", async () => {
    const { answer } = showStage(CELLS);
    expect(reading()).toBeNull();
    pointAt(MIDDLE);
    expect(reading()).toBe("51.2, 51.2, 24.0 µm DAPI … GFP … Channel 3 …");
    await answer("37", "412", "0");
    expect(reading()).toBe("51.2, 51.2, 24.0 µm DAPI 37 GFP 412 Channel 3 0");
    expect(colors()).toEqual(["rgb(0, 0, 255)", "rgb(0, 255, 0)", "rgb(255, 0, 0)"]);
  });

  it("names no channel if there is only one", async () => {
    const { answer } = showStage(SCAN);
    pointAt(MIDDLE);
    await answer("-37");
    expect(reading()).toBe("R 128.0 A 128.0 S 100.0 mm -37 HU");
  });

  it("does not wait for values that cannot be read", async () => {
    const { engine } = showStage(SCAN);
    pointAt(MIDDLE);
    engine.probes[0].fail(new Error("no answer"));
    await wait(0);
    expect(reading()).toMatch(/ mm –$/);
  });

  it("has the values that are there while another one is asked for again", async () => {
    const { engine } = showStage(CELLS);
    pointAt(MIDDLE);
    const [dapi, gfp, third] = engine.probes;
    dapi.answer([{ code: "37", physical: 37 }]);
    gfp.fail(new LensDataError("server", "500"));
    third.answer([{ code: "0", physical: 0 }]);
    await wait(100);
    expect(reading()).toBe("51.2, 51.2, 24.0 µm DAPI 37 GFP … Channel 3 0");
  });

  it("says in which slice of a thick one the value is", async () => {
    const { engine } = showStage(SCAN, { thickness: 15 });
    pointAt(MIDDLE);
    const values = { 19: "12", 20: "90", 21: "7" };
    for (const { index, answer } of engine.probes) {
      const code = values[index[2] as keyof typeof values];
      answer([{ code, physical: Number(code) }]);
    }
    await wait(0);
    expect(reading()).toMatch(/ 90 HU, slice 21$/);
  });

  it("stands in the slice under the pointer, and at the point when that has left", () => {
    const { apply } = showStage(SCAN, { view: "slices" });
    const edges = () =>
      ["--lens-right", "--lens-bottom"].map((name) => box()?.style.getPropertyValue(name));
    pointAt([500, 100], /Coronal/);
    expect(edges()).toEqual(["772px", "392px"]);
    pointAt([100, 500], /Sagittal/);
    expect(edges()).toEqual(["380px", "796px"]);
    const pointed = reading();
    leave();
    expect(reading()).not.toBe(pointed);
    apply((state) => ({ ...state, hasCrosshair: false }));
    expect(reading()).toBeNull();
  });

  it("is that in the middle of the tile when the focus came by keyboard", () => {
    showStage(SCAN);
    act(() => tileOf().focus());
    expect(reading()).toBe("R 128.0 A 128.0 S 100.0 mm …");
    act(() => tileOf().blur());
    expect(reading()).toBeNull();
    document.documentElement.dataset.focusSource = "pointer";
    act(() => tileOf().focus());
    expect(reading()).toBeNull();
  });

  it("keeps room in each part for the widest words there, so that nothing moves", () => {
    showStage(SCAN);
    pointAt(MIDDLE);
    const parts = [...(box()?.querySelectorAll(".lens-steady") ?? [])];
    const rooms = parts.map((part) =>
      [...part.querySelectorAll("[aria-hidden]")].map(({ textContent }) => textContent),
    );
    expect(rooms).toEqual([
      ["R 0.0", "R 255.5"],
      ["A 0.0", "A 255.5"],
      ["S 0.0 mm", "S 195.0 mm"],
      ["0 HU", "1000 HU"],
    ]);
  });
});

describe("somebody who does not see the screen hears", () => {
  it("the values at the point, once it has rested", async () => {
    const { said, answer, apply } = showStage(CELLS);
    apply(putPoint([512, 512, 48]));
    await answer("37", "412", "0");
    await wait(400);
    expect(said).toEqual([]);
    await wait(200);
    expect(said).toEqual(["DAPI 37, GFP 412, Channel 3 0"]);
  });

  it("them once all of them are known, and which one could not be loaded", async () => {
    const { said, engine, apply } = showStage(CELLS);
    apply(putPoint([512, 512, 48]));
    const [dapi, gfp, third] = engine.probes;
    dapi.answer([{ code: "37", physical: 37 }]);
    third.answer([{ code: "0", physical: 0 }]);
    await wait(1000);
    expect(said).toEqual([]);
    gfp.fail(new LensDataError("damaged", "422"));
    await wait(1000);
    expect(said).toEqual(["DAPI 37, GFP not loaded, Channel 3 0"]);
  });

  it("them also where a mouse has rested before it clicks", async () => {
    document.documentElement.dataset.focusSource = "pointer";
    const { said, answer } = showStage(SCAN);
    pointAt(MIDDLE);
    await answer("37");
    await wait(1000);
    expect(said).toEqual([]);
    click(MIDDLE);
    await wait(1000);
    expect(said).toEqual(["R 128.0  A 128.0  S 100.0 mm", "37 HU"]);
  });

  it("them again when the point was taken away and is put there once more", async () => {
    const { said, answer, apply } = showStage(SCAN);
    pointAt(MIDDLE);
    await answer("37");
    for (const edit of [putPoint([256, 256, 20]), dropPoint(), putPoint([256, 256, 20])]) {
      apply(edit);
      await wait(1000);
    }
    expect(said).toEqual(["37 HU", "37 HU"]);
  });

  it("nothing as long as nobody has put the point, although it is read in Slices", async () => {
    const { said, answer } = showStage(SCAN, { view: "slices" });
    await answer("37");
    await wait(1000);
    expect(reading()).toMatch(/ 37 HU$/);
    expect(said).toEqual([]);
  });

  it("nothing about the reading under a moving pointer, nor the same again after it", async () => {
    const { said, answer, apply } = showStage(SCAN);
    apply(putPoint([256, 256, 20]));
    await answer("37");
    await wait(1000);
    pointAt([500, 398]);
    await answer("50");
    await wait(1000);
    leave();
    await answer("37");
    await wait(1000);
    expect(said).toEqual(["37 HU"]);
  });

  it("the value at the same point in the next slice", async () => {
    const { said, answer, apply } = showStage(SCAN);
    apply(putPoint([256, 256, 20]));
    await answer("37");
    await wait(1000);
    apply(setSlice(2, 21));
    await answer("38");
    await wait(1000);
    expect(said).toEqual(["37 HU", "38 HU"]);
  });

  it("no values while something plays, and those where it stops", async () => {
    const { session, said, answer, apply, draw } = showStage(CELLS);
    apply(putPoint([512, 512, 48]));
    await answer("37", "412", "0");
    act(() => session.player.play("time"));
    await wait(20);
    draw();
    await answer("38", "413", "0");
    // The next time point has been asked for, and takes long.
    await wait(1000);
    expect(said).toEqual([]);
    act(() => session.player.pause());
    await wait(1000);
    expect(said).toEqual(["DAPI 38, GFP 413, Channel 3 0"]);
  });

  it("no values of the steps that a video goes through, nor the same again after it", async () => {
    const { session, said, answer, apply } = showStage(SCAN);
    apply(putPoint([256, 256, 20]));
    await answer("37");
    await wait(1000);
    act(() => session.isFilmed.set(true));
    for (const [slice, code] of [[0, "50"], [1, "51"], [20, "37"]] as const) {
      apply(setSlice(2, slice));
      await answer(code);
      await wait(1000);
    }
    act(() => session.isFilmed.set(false));
    await wait(1000);
    expect(said).toEqual(["37 HU"]);
  });
});
