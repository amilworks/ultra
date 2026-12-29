import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { chooseView, putPoint } from "../../model/state";
import { SCAN } from "../../testing";
import { showStage, standInForBrowser } from "./testing";

standInForBrowser();

const button = (name: string) => screen.queryByRole("button", { name });
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

describe("the zoom", () => {
  const number = () => screen.queryByTestId("viewer-zoom-readout")?.textContent;

  it("reads Fit while everything is in sight, and else how large a sample is", () => {
    const { draw } = showStage(SCAN);
    expect(number()).toBe("Fit");
    draw({ fitted: false, zoom: 0.73 });
    expect(number()).toBe("73%");
  });

  it("is said when it has changed, but not when another view has one of its own", () => {
    const { draw, session, said } = showStage(SCAN);
    draw({ fitted: false, zoom: 2 });
    draw({ fitted: false, zoom: 2 });
    draw({ fitted: true, zoom: 0.4 });
    expect(said).toEqual(["200%", "Fit"]);
    act(() => session.apply(chooseView("volume")));
    draw({ fitted: false, zoom: 3 });
    expect(said).toEqual(["200%", "Fit"]);
  });

  it("keeps the point where it is, else the middle", () => {
    const { gestures, apply, session } = showStage(SCAN);
    press("Zoom in");
    expect(gestures()).toEqual([
      { viewport: 2, gesture: { kind: "zoom", factor: 1.25, x: 386, y: 398 } },
    ]);
    apply(putPoint([100, 300, 20]));
    const [x, y] = session.pointIn(session.tiles.get()[0]) ?? [];
    press("Zoom out");
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "zoom", factor: 0.8, x, y } }]);
  });

  it("belongs to all slices, whichever tile has the focus, and Fit to the volume as well", () => {
    const { gestures, session } = showStage(SCAN, { view: "slices" });
    session.setFocus(3);
    press("Zoom in");
    expect(gestures().map(({ viewport }) => viewport)).toEqual([2]);
    press("Fit image to view");
    expect(gestures().map(({ viewport }) => viewport)).toEqual([2, 1, 0, 3]);
  });

  it("is not there on a phone in Slices, where two fingers zoom", () => {
    showStage(SCAN, { view: "slices" }, { isPhone: true });
    expect(button("Zoom in")).toBeNull();
    cleanup();
    showStage(SCAN, {}, { isPhone: true });
    expect(button("Zoom in")).toBeInTheDocument();
  });

  it("has no number in a narrow tile, where it would lie on the name", () => {
    showStage(SCAN, { view: "slices" }, { width: 600 });
    expect(number()).toBeUndefined();
    expect(button("Zoom in")).toBeInTheDocument();
    cleanup();
    showStage(SCAN, { view: "slices" });
    expect(number()).toBe("Fit");
  });

  it.each([
    ["2d", "the middle of the slice", 112],
    ["volume", "the axes", 132],
  ] as const)("is not in a low tile of %s, where it would lie on %s", (view, _, least) => {
    showStage(SCAN, { view }, { height: least - 1 });
    expect(button("Zoom in")).toBeNull();
    cleanup();
    showStage(SCAN, { view }, { height: least });
    expect(number()).toBe("Fit");
  });
});

describe("the scale", () => {
  it("is as long as it says", () => {
    showStage(SCAN);
    expect(screen.getByText("50 mm").previousElementSibling).toHaveStyle({ width: "100px" });
  });

  it("is not there in perspective", () => {
    const { draw } = showStage(SCAN, { view: "volume" });
    draw({ scaleBar: null });
    expect(screen.queryByText("50 mm")).toBeNull();
  });
});
