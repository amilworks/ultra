import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Vec2 } from "../../engine/protocol";
import { CELLS, reportOn, SCAN, STAINS } from "../../testing";
import { at, choose, click, enter, field, namesOf, openPanel, press, type } from "./testing";

/** Pictures of one well over time. */
const PLATE = { ...STAINS, channels: [{}], times: 61, timeAxis: { step: 0.5, unit: "hour" } };

describe("the direction of the slice", () => {
  it("is called after the body for patients, and after the axes otherwise", () => {
    const { state, unmount } = openPanel(SCAN);
    expect(namesOf("radio", "Position")).toEqual(["Axial", "Coronal", "Sagittal"]);
    click("radio", "Sagittal");
    expect(state().across).toBe(0);
    expect(screen.getByRole("radio", { name: "Sagittal" })).toBeChecked();
    unmount();
    openPanel(CELLS);
    expect(namesOf("radio", "Position")).toEqual(["XY", "XZ", "YZ"]);
  });

  it("stays when the one in use is pressed again", () => {
    const { state } = openPanel(SCAN);
    click("radio", "Axial");
    expect(state().across).toBe(2);
    expect(screen.getByRole("radio", { name: "Axial" })).toBeChecked();
  });
});

describe("the sliders", () => {
  it("are one in 2D, called Slice, and in Slices those of the tiles in their order", () => {
    const { unmount } = openPanel(CELLS);
    expect(namesOf("slider", "Position")).toEqual(["Slice", "Time"]);
    unmount();
    openPanel(CELLS, { view: "slices" });
    expect(namesOf("slider", "Position")).toEqual(["Z", "Y", "X", "Time"]);
  });

  it("are called after the body for patients", () => {
    openPanel(SCAN, { view: "slices" });
    expect(namesOf("slider", "Position")).toEqual(["Axial", "Coronal", "Sagittal"]);
    expect(namesOf("radio", "Position")).toEqual([]);
  });

  it("are only for axes along which one can step", () => {
    openPanel(PLATE);
    expect(namesOf("slider", "Position")).toEqual(["Time"]);
    expect(namesOf("radio", "Position")).toEqual([]);
  });

  it("leave only the time where the volume is seen", () => {
    openPanel(CELLS, { view: "volume" });
    expect(namesOf("slider", "Position")).toEqual(["Time"]);
    expect(at("Time")).toBe("1 of 12, 0.0 s");
  });

  it("show the number counted from 1, and for time how long after the first point", () => {
    openPanel(CELLS, { time: 11 });
    expect(field("Slice")).toHaveValue("49");
    expect(at("Slice")).toBe("49 of 96");
    expect(field("Time")).toHaveValue("12");
    expect(screen.getByText("8.8 s")).toBeVisible();
  });

  it("say which slices a picture is made of, if there are several", () => {
    const { session, report } = openPanel(CELLS);
    const drawnFrom = (slices: Vec2) => {
      const whole = reportOn(session);
      const viewports = whole.viewports.map((viewport) => ({
        ...viewport,
        plane: viewport.plane && { ...viewport.plane, slices },
      }));
      report({ ...whole, viewports });
    };
    drawnFrom([40, 8]);
    expect(screen.getByText("41–48")).toBeVisible();
    expect(at("Slice")).toBe("49 of 96, 41–48");
    drawnFrom([48, 1]);
    expect(at("Slice")).toBe("49 of 96");
  });

  it("move what is shown: by a key, by a button, and by a number", () => {
    const { state } = openPanel(CELLS);
    press("Slice", "ArrowRight");
    expect(state().point[2]).toBe(49);
    click("button", "Slice, previous");
    expect(state().point[2]).toBe(48);
    enter("Slice", "999");
    expect(state().point[2]).toBe(95);
    enter("Time", "3");
    expect(state().time).toBe(2);
  });

  it("say where a button or a number has led, as after a key on the stage", () => {
    const { said } = openPanel(CELLS);
    click("button", "Slice, previous");
    enter("Slice", "999");
    click("button", "Time, next");
    // This one says itself where it is.
    press("Time", "ArrowRight");
    expect(said).toEqual(["Slice 48 of 96", "Slice 96 of 96", "Time 2 of 12"]);
  });

  it("keep their keys to themselves, so that the viewer does not move the slice once more", () => {
    openPanel(CELLS);
    for (const key of ["ArrowUp", "ArrowRight", "PageDown", "Home", "End"]) {
      expect(press("Time", key), key).toBe(false);
    }
  });

  it("keep what is being typed when the engine reports", () => {
    const { session, report } = openPanel(CELLS);
    type("Slice", "7");
    report(reportOn(session, { loading: 3 }));
    expect(field("Slice")).toHaveValue("7");
    expect(field("Slice")).toHaveFocus();
  });
});

describe("the button that plays", () => {
  const play = () => namesOf("button", "Position").filter((name) => /play|pause/.test(name ?? ""));

  it("stands before each slider", () => {
    const { unmount } = openPanel(CELLS);
    expect(play()).toEqual(["Slice, play", "Time, play"]);
    unmount();
    const { unmount: close } = openPanel(SCAN, { view: "slices" });
    expect(play()).toEqual(["Axial, play", "Coronal, play", "Sagittal, play"]);
    close();
    openPanel(CELLS, { view: "volume" });
    expect(play()).toEqual(["Time, play"]);
  });

  it("plays what the slider stands for and nothing else, and says so", () => {
    const { session, said } = openPanel(CELLS);
    click("button", "Time, play");
    expect(session.player.playing.get()).toBe("time");
    expect(play()).toEqual(["Slice, play", "Time, pause"]);
    click("button", "Slice, play");
    expect(play()).toEqual(["Slice, pause", "Time, play"]);
    click("button", "Slice, pause");
    expect(session.player.playing.get()).toBeNull();
    expect(said).toEqual(["Playing", "Playing", "Paused. Slice 49 of 96"]);
  });

  it("does not let the slider say every step", () => {
    openPanel(CELLS);
    click("button", "Time, play");
    expect(at("Time")).toBe("Playing");
    expect(at("Slice")).toBe("49 of 96");
    click("button", "Time, pause");
    expect(at("Time")).toBe("1 of 12, 0.0 s");
  });

  it("stops for a hand on the slider, also where that changes nothing", () => {
    const { session, state } = openPanel(CELLS, { time: 11 });
    const isPlaying = () => session.player.playing.get() === "time";
    const handle = screen.getByRole("slider", { name: "Time" });
    handle.setPointerCapture = () => {};
    handle.hasPointerCapture = () => true;
    handle.releasePointerCapture = () => {};
    const [mouse, finger] = [{ pointerType: "mouse" }, { pointerType: "touch" }];
    const hands = {
      "a key at the last step": () => press("Time", "ArrowRight"),
      "the number that stands there": () => {
        type("Time", "1");
        enter("Time", "12");
      },
      "a mouse that holds the handle": () => fireEvent.pointerDown(handle, mouse),
      "a finger that is lifted from it": () => {
        fireEvent.pointerDown(handle, finger);
        fireEvent.pointerUp(handle, finger);
      },
    };
    for (const [name, lay] of Object.entries(hands)) {
      click("button", "Time, play");
      expect(isPlaying(), name).toBe(true);
      lay();
      expect(isPlaying(), name).toBe(false);
      expect(state().time, name).toBe(11);
    }
    // This one scrolls the panel.
    click("button", "Time, play");
    fireEvent.pointerDown(handle, finger);
    fireEvent.pointerCancel(handle, finger);
    expect(isPlaying()).toBe(true);
  });

  it("has a speed that is only there while something plays, and that is kept", () => {
    const { state } = openPanel(CELLS);
    const speeds = () => namesOf("combobox", "Position");
    expect(speeds()).toEqual([]);
    click("button", "Time, play");
    expect(speeds()).toEqual(["Speed"]);
    expect(screen.getByRole("combobox", { name: "Speed" })).toHaveTextContent("5 per second");
    choose("Speed", "20 per second");
    expect(state().speed).toBe(20);
    click("button", "Time, pause");
    expect(speeds()).toEqual([]);
    click("button", "Slice, play");
    expect(screen.getByRole("combobox", { name: "Speed" })).toHaveTextContent("20 per second");
  });
});
