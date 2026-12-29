import { screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { Report } from "../../engine/protocol";
import { chooseView, type LensView } from "../../model/state";
import { preferences, setPreferences } from "../../preferences";
import { CELLS, COLOR_STACK, ORGANS, reportOn, SCAN, STAINS, type FileLike } from "../../testing";
import { at, choose, click, groups, openPanel, press } from "./testing";

afterEach(() => setPreferences({ convention: "neurological" }));

const fold = () => screen.getByRole("button", { name: "More" });
const CONTROLS = ["switch", "combobox", "slider", "radiogroup"].map((role) => `[role="${role}"]`);
/** The names of what is in the open group, from the first to the last. */
const inMore = (): (string | null)[] => {
  const group = fold().closest('[data-slot="collapsible"]');
  const controls = group?.querySelectorAll(CONTROLS.join()) ?? [];
  return [...controls].map((control) => control.getAttribute("aria-label"));
};

describe("More", () => {
  it.each<[string, FileLike, LensView, string[]]>([
    ["a scan in 2D", SCAN, "2d", ["Smooth", "Left and right", "Thickness"]],
    ["a scan in Slices", SCAN, "slices", ["Smooth", "Crosshair", "Left and right", "Thickness"]],
    ["a scan as a volume", SCAN, "volume", ["Perspective"]],
    ["cells in Slices", CELLS, "slices", ["Smooth", "Crosshair", "Overlap", "Thickness"]],
    ["cells as a volume", CELLS, "volume", ["Overlap", "Perspective", "Full detail"]],
    ["a flat section", STAINS, "2d", ["Smooth", "Overlap"]],
    ["organs of a patient", ORGANS, "2d", ["Left and right"]],
    ["other labels in Slices", { ...ORGANS, isPatient: false }, "slices", ["Crosshair"]],
    ["colour pictures of slices", COLOR_STACK, "2d", ["Smooth", "Thickness"]],
  ])("of %s has what can be set there, in one order", (_, like, view, names) => {
    openPanel(like, { view });
    click("button", "More");
    expect(inMore()).toEqual(names);
  });

  it("is closed at first, and says under its name what is not as usual", () => {
    const { apply } = openPanel(CELLS);
    expect(fold()).toHaveAttribute("aria-expanded", "false");
    apply((state) => ({ ...state, isSmooth: true, mixing: "maximum" }));
    expect(screen.getByText("Smooth · Brightest")).toBeVisible();
    click("button", "More");
    expect(screen.queryByText("Smooth · Brightest")).toBeNull();
  });

  it("is not there when there is nothing in it", () => {
    openPanel({ ...ORGANS, isPatient: false });
    expect(groups()).not.toContain("More");
  });

  it("changes how slices are drawn", () => {
    const { state } = openPanel(CELLS, { view: "slices" });
    click("button", "More");
    click("switch", "Smooth");
    click("switch", "Crosshair");
    click("radio", "Brightest");
    // Pressed again it stays.
    click("radio", "Brightest");
    expect(state()).toMatchObject({ isSmooth: true, hasCrosshair: false, mixing: "maximum" });
  });
});

describe("Left and right", () => {
  it("says at once which side is left, and is remembered in this browser", () => {
    openPanel(SCAN);
    expect(screen.getByText("Patient’s left on the left")).toBeVisible();
    click("button", "More");
    choose("Left and right", "Radiological");
    expect(preferences.get().convention).toBe("radiological");
    click("button", "More");
    expect(screen.getByText("Patient’s left on the right")).toBeVisible();
  });
});

describe("Thickness", () => {
  it("is one slice or a length, and how to draw it appears below once it is more", () => {
    const { state } = openPanel(SCAN);
    click("button", "More");
    expect(at("Thickness")).toBe("1 slice");
    expect(screen.queryByRole("radiogroup", { name: "Through the thickness" })).toBeNull();
    press("Thickness", "ArrowRight");
    expect(at("Thickness")).toBe("10 mm");
    expect(inMore().slice(-2)).toEqual(["Thickness", "Through the thickness"]);
    click("radio", "Average");
    expect(state()).toMatchObject({ thickness: 10, projection: "mean" });
    press("Thickness", "Home");
    expect(state().thickness).toBe(0);
  });

  it("averages colour pictures without a choice", () => {
    openPanel(COLOR_STACK);
    click("button", "More");
    press("Thickness", "End");
    expect(at("Thickness")).toBe("40 slices");
    expect(screen.queryByRole("radiogroup", { name: "Through the thickness" })).toBeNull();
  });
});

describe("Full detail", () => {
  it("is offered in Slices only where a phone loads less for them, or would", () => {
    const { session, report, state, apply } = openPanel(CELLS, { view: "slices" });
    click("button", "More");
    const offers = (saving: "on" | "off" | null) => {
      const whole = reportOn(session);
      whole.viewports[0].detail.saving = saving;
      report(whole);
      return inMore().includes("Full detail");
    };
    expect([offers(null), offers("on")]).toEqual([false, true]);
    click("switch", "Full detail");
    expect(state().volume.isFullDetail).toBe(true);
    expect([offers(null), offers("off")]).toEqual([false, true]);
    // The last report is still about Slices then.
    apply(chooseView("2d"));
    expect(inMore()).not.toContain("Full detail");
  });
});

describe("the volume", () => {
  it("is seen in perspective if somebody wants it, which the engine keeps", async () => {
    const { session, report, gestures } = openPanel(SCAN, { view: "volume" });
    click("button", "More");
    const perspective = () => screen.getByRole("switch", { name: "Perspective" });
    expect(perspective()).not.toBeChecked();
    click("switch", "Perspective");
    const wide = { kind: "perspective", fieldOfView: 30 };
    expect(await gestures()).toEqual([wide]);
    const whole = reportOn(session);
    const viewports = whole.viewports.map((viewport) => ({
      ...viewport,
      camera: { ...viewport.camera, fieldOfView: 30 },
    }));
    report({ ...whole, viewports } as Report);
    expect(perspective()).toBeChecked();
    click("switch", "Perspective");
    expect(await gestures()).toEqual([wide, { kind: "perspective", fieldOfView: null }]);
  });

  it("is drawn from the finest level that fits if somebody wants it", () => {
    const { state } = openPanel(CELLS, { view: "volume" });
    click("button", "More");
    click("switch", "Full detail");
    expect(state().volume.isFullDetail).toBe(true);
  });
});
