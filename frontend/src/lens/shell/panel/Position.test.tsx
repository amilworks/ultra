import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Vec2 } from "../../engine/protocol";
import { CELLS, reportOn, SCAN, STAINS } from "../../testing";
import { at, click, enter, field, namesOf, openPanel, press, type } from "./testing";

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
