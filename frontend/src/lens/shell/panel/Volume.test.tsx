import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Viewpoint } from "../../engine/protocol";
import { setWindow, toggleChannel } from "../../model/state";
import { CELLS, COLOR_STACK, ORGANS, reportOn, SCAN } from "../../testing";
import { at, choose, click, marked, namesOf, open, openPanel, press } from "./testing";

const VOLUME = { view: "volume" } as const;

describe("View from", () => {
  const openVolume = () => {
    const panel = openPanel(SCAN, VOLUME);
    /** The engine has drawn it from there, or from anywhere else. */
    const seenFrom = (from: Viewpoint | null) => {
      const whole = reportOn(panel.session);
      const viewports = whole.viewports.map((viewport) => ({ ...viewport, from }));
      panel.report({ ...whole, viewports });
    };
    return { ...panel, seenFrom };
  };

  it("turns the volume, and marks the button until the volume is turned by hand", async () => {
    const { seenFrom, gestures } = openVolume();
    expect(namesOf("radio", "Volume")).toEqual(["Tilted", "Front", "Top", "Side"]);
    click("radio", "Front");
    expect(await gestures()).toEqual([{ kind: "look", from: "front" }]);
    seenFrom("front");
    expect(marked("View from")).toEqual(["Front"]);
    seenFrom(null);
    expect(marked("View from")).toEqual([]);
  });

  it("does nothing where the volume is seen from already", async () => {
    const { seenFrom, gestures } = openVolume();
    seenFrom("top");
    click("radio", "Top");
    expect(marked("View from")).toEqual(["Top"]);
    expect(await gestures()).toEqual([]);
  });
});

describe("Projection", () => {
  it("offers four, and each has what belongs to it", () => {
    const { state } = openPanel(SCAN, VOLUME);
    open("Projection");
    expect(namesOf("option")).toEqual(["Maximum", "Average", "Solid", "Surface"]);
    click("option", "Maximum");
    expect(state().volume.mode).toBe("maximum");
    expect(namesOf("slider", "Volume")).toEqual([]);
    choose("Projection", "Average");
    expect(namesOf("slider", "Volume")).toEqual([]);
    choose("Projection", "Solid");
    expect(namesOf("slider", "Volume")).toEqual(["Density", "Hide below", "Light"]);
    choose("Projection", "Surface");
    expect(namesOf("slider", "Volume")).toEqual(["Surface at", "Light"]);
  });

  it("is not there for labels, which have light", () => {
    openPanel(ORGANS, VOLUME);
    expect(namesOf("combobox", "Volume")).toEqual([]);
    expect(namesOf("slider", "Volume")).toEqual(["Light"]);
  });

  it("offers two for colour pictures, and starts with Solid", () => {
    const { state } = openPanel(COLOR_STACK, VOLUME);
    expect(screen.getByRole("combobox", { name: "Projection" })).toHaveTextContent("Solid");
    expect(namesOf("slider", "Volume")).toEqual(["Density", "Hide below", "Light"]);
    open("Projection");
    expect(namesOf("option")).toEqual(["Average", "Solid"]);
    click("option", "Average");
    expect(state().volume.mode).toBe("mean");
    expect(namesOf("slider", "Volume")).toEqual([]);
    choose("Projection", "Solid");
    expect(state().volume.mode).toBe("composite");
    expect(namesOf("slider", "Volume")).toEqual(["Density", "Hide below", "Light"]);
  });
});

describe("what a volume is made of", () => {
  it("has a density that is relative to where it starts", () => {
    const { state } = openPanel(SCAN, VOLUME);
    expect(at("Density")).toBe("×1");
    const { density } = state().volume;
    press("Density", "ArrowRight", 6);
    expect(at("Density")).toBe("×2");
    expect(state().volume.density).toBeCloseTo(2 * density);
  });

  it("hides what is below a value of the file while one channel is shown", () => {
    const { state, apply } = openPanel(SCAN, VOLUME);
    apply(setWindow(0, { low: 0, high: 1000 }));
    // 8 percent of the way, as long as nobody has set it.
    expect(at("Hide below")).toBe("80");
    press("Hide below", "ArrowRight");
    expect(state().volume.floor).toEqual({ channel: 0, value: 81 });
    // The value stays when the contrast changes.
    apply(setWindow(0, { low: 0, high: 300 }));
    expect(at("Hide below")).toBe("81");
    press("Hide below", "End");
    expect(at("Hide below")).toBe("300");
  });

  it("hides what is below a part of the brightness while several channels are shown", () => {
    const { state, apply } = openPanel(CELLS, VOLUME);
    choose("Projection", "Surface");
    expect(at("Surface at")).toBe("50%");
    press("Surface at", "ArrowLeft");
    expect(state().volume.surface).toEqual({ part: 0.49 });
    apply(toggleChannel(1));
    apply(toggleChannel(2));
    // 49 percent of the way from 100 to 2000.
    expect(at("Surface at")).toBe("1031");
  });

  it("hides what is below a value in all three colours of a picture", () => {
    const { state, apply } = openPanel(COLOR_STACK, VOLUME);
    apply(setWindow(0, { low: 0, high: 50 }));
    // 8 percent of the way, which is 4 of 50 and 10 of 125.
    expect(at("Hide below")).toBe("4");
    apply(setWindow(0, { low: 0, high: 125 }));
    expect(at("Hide below")).toBe("10");
    press("Hide below", "ArrowRight");
    expect(state().volume.floor).toEqual({ channel: 0, value: 11 });
    apply(setWindow(0, { low: 0, high: 50 }));
    expect(at("Hide below")).toBe("11");
  });

  it("says light in percent", () => {
    const { state } = openPanel(SCAN, VOLUME);
    expect(at("Light")).toBe("60%");
    press("Light", "Home");
    expect(state().volume.light).toBe(0);
  });
});
