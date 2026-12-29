import { act, cleanup, fireEvent, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { chooseView, putPoint, setSlice, type MeasuredLine } from "../../model/state";
import { CELLS, GUESSED, SCAN } from "../../testing";
import { at, click, showStage, standInForBrowser, tileOf } from "./testing";

standInForBrowser();

const isSeen = (kind: "point" | "measure") =>
  tileOf().querySelector(`[data-kind="${kind}"]`) !== null;

it("the point has a cross in 2D once somebody has put it, and in Slices the crosshair", () => {
  const { apply } = showStage(SCAN);
  expect(isSeen("point")).toBe(false);
  apply(putPoint([100, 100, 20]));
  expect(isSeen("point")).toBe(true);
  apply((state) => ({ ...state, view: "slices" }));
  expect(isSeen("point")).toBe(false);
});

describe("a measured line", () => {
  const LINE: MeasuredLine = {
    from: [200, 256, 20],
    to: [300, 256, 20],
    isDone: true,
    across: 2,
    slice: 20,
    time: 0,
  };

  it("has its length at its end", () => {
    showStage(SCAN, { isMeasuring: true, line: LINE });
    expect(within(tileOf()).getByText("50 mm")).toBeInTheDocument();
  });

  it("says so if nobody knows its length", () => {
    const line: MeasuredLine = { ...LINE, from: [20, 40, 5], to: [40, 40, 9], across: 1, slice: 40 };
    showStage(GUESSED, { across: 1, isMeasuring: true, line });
    expect(within(tileOf()).getByText("Unknown length")).toBeInTheDocument();
  });

  it("goes along with the pointer, although the engine has nothing new to draw", () => {
    showStage(SCAN, { isMeasuring: true });
    click([386, 398]);
    fireEvent.pointerMove(tileOf(), at([486, 398]));
    expect(within(tileOf()).getByText("33.16 mm")).toBeInTheDocument();
    fireEvent.pointerMove(tileOf(), at([586, 398]));
    expect(within(tileOf()).getByText("66.32 mm")).toBeInTheDocument();
  });

  it("shows only in the slice and at the time where it was drawn", () => {
    const { apply } = showStage(CELLS, { isMeasuring: true, line: { ...LINE, slice: 48 } });
    expect(isSeen("measure")).toBe(true);
    apply(setSlice(2, 49));
    expect(isSeen("measure")).toBe(false);
    apply(setSlice(2, 48));
    expect(isSeen("measure")).toBe(true);
    apply((state) => ({ ...state, time: 1 }));
    expect(isSeen("measure")).toBe(false);
    apply((state) => ({ ...state, time: 0, across: 1 }));
    expect(isSeen("measure")).toBe(false);
  });

  it("waits for the first picture of a view that was just chosen", () => {
    const { session, draw } = showStage(SCAN, { isMeasuring: true, line: LINE });
    act(() => session.apply(chooseView("slices")));
    expect(isSeen("measure")).toBe(false);
    draw();
    expect(isSeen("measure")).toBe(true);
  });

  it("has no length as long as it is a point, or while its end is out of sight", () => {
    showStage(SCAN, { isMeasuring: true, line: { ...LINE, to: LINE.from } });
    expect(within(tileOf()).queryByText(/mm/)).toBeNull();
    cleanup();
    showStage(SCAN, { isMeasuring: true, line: { ...LINE, to: [2000, 256, 20] } });
    expect(isSeen("measure")).toBe(true);
    expect(within(tileOf()).queryByText(/mm/)).toBeNull();
  });
});
