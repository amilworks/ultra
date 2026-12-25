import { act, fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { chooseView, setCut } from "../../model/state";
import { SCAN } from "../../testing";
import { at, click, namesOf, openPanel, press } from "./testing";

const openVolume = () => openPanel(SCAN, { view: "volume" });
const fold = () => screen.getByRole("button", { name: "Cutaway" });

describe("Cutaway", () => {
  it("is closed at first, and says under its name what is cut", () => {
    const { apply } = openVolume();
    expect(fold()).toHaveAttribute("aria-expanded", "false");
    expect(namesOf("slider")).not.toContain("Axial, first");
    apply(setCut(2, [0, 29]));
    expect(screen.getByText("Axial 1–30")).toBeVisible();
    click("button", "Cutaway");
    // Once open, each line says it itself.
    expect(screen.queryByText("Axial 1–30")).toBeNull();
  });

  it("has two handles for each axis, with the names and numbers of the sliders", () => {
    const { state } = openVolume();
    click("button", "Cutaway");
    expect(namesOf("slider").filter((name) => /, (first|last)$/.test(name ?? ""))).toEqual(
      ["Axial", "Coronal", "Sagittal"].flatMap((name) => [`${name}, first`, `${name}, last`]),
    );
    expect([at("Axial, first"), at("Axial, last")]).toEqual(["1 of 40", "40 of 40"]);
    press("Axial, first", "ArrowRight");
    press("Axial, last", "ArrowLeft");
    expect(state().volume.cut).toEqual([
      [0, 511],
      [0, 511],
      [1, 38],
    ]);
  });

  it("lets a handle go onto the other one, which leaves one slice, and past it", () => {
    const { state, apply } = openVolume();
    click("button", "Cutaway");
    apply(setCut(2, [19, 20]));
    press("Axial, first", "ArrowRight");
    expect(state().volume.cut[2]).toEqual([20, 20]);
    press("Axial, first", "ArrowRight");
    expect(state().volume.cut[2]).toEqual([20, 21]);
    apply(setCut(2, [20, 20]));
    press("Axial, last", "ArrowLeft");
    expect(state().volume.cut[2]).toEqual([19, 20]);
    // Ten slices on, past the end: now it is the end.
    apply(setCut(2, [20, 25]));
    press("Axial, first", "PageUp");
    expect(state().volume.cut[2]).toEqual([25, 30]);
  });

  it("offers Reset once something is cut, open or closed, and gives the focus back", () => {
    const { state, apply } = openVolume();
    expect(screen.queryByRole("button", { name: "Reset" })).toBeNull();
    apply(setCut(0, [100, 300]));
    const reset = screen.getByRole("button", { name: "Reset" });
    act(() => reset.focus());
    fireEvent.click(reset);
    expect(state().volume.cut[0]).toEqual([0, 511]);
    expect(screen.queryByRole("button", { name: "Reset" })).toBeNull();
    expect(fold()).toHaveFocus();
  });

  it("is still open after a look at the slices", () => {
    const { apply } = openVolume();
    click("button", "Cutaway");
    apply(chooseView("slices"));
    expect(screen.queryByRole("button", { name: "Cutaway" })).toBeNull();
    apply(chooseView("volume"));
    expect(fold()).toHaveAttribute("aria-expanded", "true");
  });
});
