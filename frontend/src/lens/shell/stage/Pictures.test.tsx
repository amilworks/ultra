import { act, cleanup, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { PlaneReport, Vec2 } from "../../engine/protocol";
import { setThreshold } from "../../model/mask";
import { setMeasuring, setSlice, setWindow } from "../../model/state";
import { CELLS, PHOTO, reportOn, SCAN, sessionFor, SURFACE } from "../../testing";
import { at, click, showStage, standInForBrowser, tileOf } from "./testing";

standInForBrowser();

const FINGER = { pointerType: "touch" };

describe("a tile", () => {
  it("is called after its slice, and after the volume", () => {
    const { session, apply } = showStage(SCAN, { view: "slices" });
    const names = () =>
      screen.getAllByRole("application").map((tile) => tile.getAttribute("aria-label"));
    expect(names()).toEqual([
      "Axial, slice 21 of 40",
      "Coronal, slice 257 of 512",
      "Sagittal, slice 257 of 512",
      "Volume",
    ]);
    apply(setSlice(2, 30));
    expect(names()[0]).toBe("Axial, slice 31 of 40");
    // A name that changed with every step would be said with every step.
    act(() => session.player.play(2));
    expect(names()[0]).toBe("Axial, playing");
    expect(names()[1]).toBe("Coronal, slice 257 of 512");
  });

  it("has no slice to name in a flat picture", () => {
    showStage(PHOTO, {}, { showsPanel: false });
    expect(tileOf()).toHaveAccessibleName("Picture");
    expect(tileOf()).toHaveTextContent(/^$/);
  });

  it("can be reached by the Tab key, and takes the focus when it is pressed", () => {
    const { session } = showStage(SCAN, { view: "slices" });
    expect(tileOf("Volume").tabIndex).toBe(0);
    fireEvent.pointerDown(tileOf(/Coronal/), at([500, 100]));
    expect(tileOf(/Coronal/)).toHaveFocus();
    fireEvent.pointerDown(tileOf(/Sagittal/), at([100, 500], { button: 2 }));
    expect(tileOf(/Sagittal/)).toHaveFocus();
    expect(session.activeTile()?.id).toBe(0);
  });

  it("says which slice it is where there are several, and its number where no panel has it", () => {
    showStage(SCAN, { view: "slices" });
    expect(within(tileOf(/Axial/)).getByText("Axial")).toBeInTheDocument();
    expect(within(tileOf(/Sagittal/)).getByText("Sagittal")).toBeInTheDocument();
    cleanup();
    showStage(SCAN);
    expect(screen.queryByText(/^Axial/)).toBeNull();
    cleanup();
    showStage(SCAN, {}, { showsPanel: false });
    expect(screen.getByText("Axial 21/40")).toBeInTheDocument();
  });

  it("says once which well it is, where no panel has it", () => {
    const fields = [{ path: "A/3/0" }, { path: "A/3/1" }];
    const plate = { rows: ["A"], columns: ["3"], wells: ["A/3"], fields };
    for (const view of ["2d", "slices"] as const) {
      showStage({ ...SCAN, plate }, { view }, { showsPanel: false, picture: "A/3/1" });
      expect(screen.getAllByText("A3, field 2")).toHaveLength(1);
      cleanup();
    }
    showStage({ ...SCAN, plate }, {}, { picture: "A/3/1" });
    expect(screen.queryByText("A3, field 2")).toBeNull();
  });

  it("says once which time it is, where no panel has it", () => {
    const times = () => screen.queryAllByText(/^Time/).map(({ textContent }) => textContent);
    for (const view of ["2d", "slices", "volume"] as const) {
      showStage(CELLS, { view, time: 3 }, { showsPanel: false });
      expect(times()).toEqual(["Time 4/12 · 2.4 s"]);
      cleanup();
    }
    showStage({ size: [64, 64, 1], times: 5, timeAxis: null }, {}, { showsPanel: false });
    expect(times()).toEqual(["Time 1/5"]);
    cleanup();
    showStage(CELLS);
    expect(times()).toEqual([]);
  });

  it("has the letters of a patient at two edges, and none for anything else", () => {
    showStage(SCAN);
    expect(within(tileOf()).getByText("R")).toHaveClass("viewer-orientation-label-right");
    expect(within(tileOf()).getByText("P")).toHaveClass("viewer-orientation-label-bottom");
    cleanup();
    showStage(CELLS);
    expect(tileOf()).toHaveTextContent(/^$/);
  });

  it("has its corners covered where another one stands beside it", () => {
    const { container, apply } = showStage(SCAN, { view: "slices" });
    const covered = () => container.querySelector(".lens-corners path")?.getAttribute("d");
    expect(covered()).toMatch(/^M/);
    apply((state) => ({ ...state, view: "2d" }));
    expect(covered()).toBe("");
  });

  it("shows the axes of a volume with their letters", () => {
    showStage(SCAN, { view: "slices" });
    expect(tileOf("Volume")).toHaveTextContent("SRA");
    cleanup();
    showStage(CELLS, { view: "volume" });
    expect(tileOf("Volume")).toHaveTextContent("ZXY");
  });
});

describe("the hand", () => {
  it("is followed when it leaves the stage, but only with the button that moves things", () => {
    showStage(SCAN);
    const capture = HTMLElement.prototype.setPointerCapture;
    fireEvent.pointerDown(tileOf(), at([100, 100], { button: 2 }));
    expect(capture).not.toHaveBeenCalled();
    fireEvent.pointerDown(tileOf(), at([100, 100], { pointerId: 7 }));
    expect(capture).toHaveBeenCalledWith(7);
  });

  it("moves the picture, and puts the point and says where it is", () => {
    const { session, gestures, said } = showStage(SCAN);
    fireEvent.pointerDown(tileOf(), at([100, 100]));
    fireEvent.pointerMove(tileOf(), at([150, 120]));
    fireEvent.pointerUp(tileOf(), at([150, 120]));
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 50, dy: 20 } }]);
    click([386, 398]);
    expect(session.state.get()).toMatchObject({ isPointSet: true, point: [256, 256, 20] });
    expect(said).toEqual(["R 128.0  A 128.0  S 100.0 mm"]);
  });

  it("takes the sample that its pixel shows, also where the picture is mirrored", () => {
    const { session, draw } = showStage(SCAN);
    const [{ plane }] = reportOn(session).viewports;
    const frame: PlaneReport["frame"] = {
      origin: [511.5, -0.5, 20],
      du: [-1, 0, 0],
      dv: [0, 1, 0],
    };
    draw({ plane: plane && { ...plane, frame } });
    click([100, 200]);
    expect(session.state.get().point).toEqual([411, 200, 20]);
  });

  it("lets go when the browser takes the pointer away", () => {
    const { gestures } = showStage(SCAN);
    fireEvent.pointerDown(tileOf(), at([100, 100]));
    fireEvent.pointerCancel(tileOf(), at([100, 100]));
    fireEvent.pointerMove(tileOf(), at([150, 120]));
    fireEvent.pointerDown(tileOf(), at([100, 100]));
    fireEvent.lostPointerCapture(tileOf(), at([100, 100]));
    fireEvent.pointerMove(tileOf(), at([150, 120]));
    expect(gestures()).toEqual([]);
  });

  it("lets go when the menu opens", () => {
    const { again, gestures, session } = showStage(SCAN);
    const before = session.state.get();
    fireEvent.pointerDown(tileOf(), at([100, 100], FINGER));
    again({ "data-state": "open" });
    fireEvent.pointerMove(tileOf(), at([100, 300], FINGER));
    fireEvent.pointerUp(tileOf(), at([100, 300], FINGER));
    expect(gestures()).toEqual([]);
    expect(session.state.get()).toBe(before);
  });

  it("opens no menu with a finger that rests to measure", () => {
    const [onPointerDown, onContextMenu] = [vi.fn(), vi.fn()];
    const { apply } = showStage(SCAN, {}, { onPointerDown, onContextMenu });
    /** Whether the browser opens a menu of its own. */
    const rest = () => {
      fireEvent.pointerDown(tileOf(), at([100, 100], FINGER));
      const isOpened = fireEvent.contextMenu(tileOf());
      fireEvent.pointerUp(tileOf(), at([100, 100], FINGER));
      return isOpened;
    };
    rest();
    apply(setMeasuring(true));
    expect(rest()).toBe(false);
    expect(onPointerDown).toHaveBeenCalledTimes(1);
    expect(onContextMenu).toHaveBeenCalledTimes(1);
  });

  it("is not imitated by a mouse when a finger is lifted", () => {
    showStage(SCAN);
    expect(fireEvent.touchEnd(tileOf())).toBe(false);
  });

  it("is found where it rests by the next file, as long as it is a mouse and there", () => {
    const { again } = showStage(SCAN);
    /** What the next file reads as soon as it is there. */
    const next = () => {
      const { session } = sessionFor(SCAN);
      session.onReport(reportOn(session));
      again({ session });
      return session.readings.reading.get()?.sample;
    };
    fireEvent.pointerMove(tileOf(), at([100, 398], FINGER));
    expect(next()).toBeUndefined();
    fireEvent.pointerMove(tileOf(), at([386, 398]));
    expect(next()).toEqual([256, 256, 20]);
    expect(next()).toEqual([256, 256, 20]);
    fireEvent.pointerLeave(tileOf(), { relatedTarget: document.body });
    expect(next()).toBeUndefined();
  });

  it("sees what it can do", () => {
    const { apply, container } = showStage(SCAN, { view: "slices" });
    const cursorAt = (place: Vec2) => {
      fireEvent.pointerMove(tileOf(), at(place));
      return container.querySelector<HTMLElement>(".lens-pictures")?.style.cursor;
    };
    expect(cursorAt([100, 100])).toBe("");
    expect(cursorAt([190, 196])).toBe("move");
    expect(cursorAt([600, 600])).toBe("grab");
    fireEvent.pointerDown(tileOf("Volume"), at([600, 600]));
    expect(cursorAt([620, 600])).toBe("grabbing");
    fireEvent.pointerUp(tileOf("Volume"), at([620, 600]));
    apply(setMeasuring(true));
    expect(cursorAt([100, 100])).toBe("crosshair");
    expect(cursorAt([600, 600])).toBe("grab");
  });
});

describe("the key C", () => {
  /** Whether a drag sets the contrast now. */
  const isContrast = ({ session }: ReturnType<typeof showStage>) => {
    const before = session.state.get();
    fireEvent.pointerDown(tileOf(), at([100, 100]));
    fireEvent.pointerMove(tileOf(), at([150, 100]));
    fireEvent.pointerUp(tileOf(), at([150, 100]));
    return session.state.get() !== before;
  };
  const C = { key: "c", code: "KeyC" };

  it("makes a drag set the contrast for as long as it is held", () => {
    const stage = showStage(CELLS);
    fireEvent.keyDown(document.body, C);
    fireEvent.keyDown(document.body, { key: "x", code: "KeyX" });
    fireEvent.keyUp(document.body, { key: "x", code: "KeyX" });
    expect(isContrast(stage)).toBe(true);
    fireEvent.keyUp(document.body, C);
    expect(isContrast(stage)).toBe(false);
  });

  it("moves the threshold of a mask. Up is brighter there, too, so more is above it", () => {
    const { session } = showStage(SCAN);
    act(() => {
      session.apply(setWindow(0, { low: 0, high: 1000 }));
      session.apply(setThreshold(0, 400));
    });
    fireEvent.keyDown(document.body, C);
    fireEvent.pointerDown(tileOf(), at([100, 100]));
    fireEvent.pointerMove(tileOf(), at([300, 80]));
    fireEvent.pointerUp(tileOf(), at([300, 80]));
    fireEvent.keyUp(document.body, C);
    expect(session.state.get().channels[0]).toMatchObject({
      isMask: true,
      threshold: 300,
      window: { low: 0, high: 1000 },
    });
  });

  it("is let go with ⌘, or when the window is left, because then nobody tells of it", () => {
    const stage = showStage(CELLS);
    fireEvent.keyDown(document.body, C);
    fireEvent.keyUp(document.body, { key: "Meta", code: "MetaLeft" });
    expect(isContrast(stage)).toBe(false);
    fireEvent.keyDown(document.body, C);
    fireEvent.blur(window);
    expect(isContrast(stage)).toBe(false);
  });

  it("is only a letter in a field", () => {
    const stage = showStage(CELLS);
    const field = document.body.appendChild(document.createElement("input"));
    fireEvent.keyDown(field, C);
    field.remove();
    expect(isContrast(stage)).toBe(false);
  });
});

describe("the focus", () => {
  const hasCross = () => tileOf().querySelector('[data-kind="focus"]') !== null;

  it("shows the middle of the tile when it came by keyboard, until a pointer comes", () => {
    showStage(SCAN);
    act(() => tileOf().focus());
    expect(hasCross()).toBe(true);
    fireEvent.pointerDown(tileOf(), at([100, 398], { button: 2 }));
    expect(hasCross()).toBe(false);
    document.documentElement.dataset.focusSource = "pointer";
    act(() => tileOf().blur());
    act(() => tileOf().focus());
    expect(hasCross()).toBe(false);
  });

  it("shows it no longer when it has left", () => {
    showStage(SCAN);
    act(() => tileOf().focus());
    act(() => tileOf().blur());
    expect(hasCross()).toBe(false);
  });

  it("goes on to the first slice when the volume loses its tile in a low window", () => {
    const { session } = showStage(SCAN, { view: "slices" });
    const lower = (height: number) => act(() => session.setSurface({ ...SURFACE, height }));
    act(() => tileOf("Volume").focus());
    lower(400);
    expect(screen.queryByRole("application", { name: "Volume" })).toBeNull();
    expect(tileOf(/Axial/)).toHaveFocus();

    lower(796);
    act(() => tileOf().blur());
    lower(400);
    expect(document.body).toHaveFocus();
  });

  it("stays on a tile while the next file opens, and that file knows of it", () => {
    const { again } = showStage(SCAN);
    act(() => tileOf().focus());
    const { session } = sessionFor(SCAN);
    session.onReport(reportOn(session));
    again({ session });
    expect(session.readings.reading.get()?.sample).toEqual([256, 256, 20]);
  });
});
