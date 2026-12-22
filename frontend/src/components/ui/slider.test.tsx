import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { Slider } from "./slider";

describe("Slider", () => {
  it("gives one handle the name of the slider, and reads its value as the screen writes it", () => {
    const onValueChange = vi.fn();
    render(
      <Slider
        aria-label="Point size"
        value={[4]}
        min={0}
        max={10}
        valueText={(value) => `${value / 2} px`}
        onValueChange={onValueChange}
      />
    );
    const handle = screen.getByRole("slider", { name: "Point size" });
    expect(handle).toHaveAttribute("aria-valuetext", "2 px");
    act(() => handle.focus());
    fireEvent.keyDown(handle, { key: "ArrowRight" });
    expect(onValueChange).toHaveBeenCalledWith([5]);
  });

  it("names each handle of a range, and leaves out a reading nobody asked for", () => {
    render(<Slider thumbLabels={["Clip X start", "Clip X end"]} value={[20, 80]} />);
    expect(screen.getAllByRole("slider").map((handle) => handle.getAttribute("aria-label"))).toEqual([
      "Clip X start",
      "Clip X end",
    ]);
    expect(screen.getByRole("slider", { name: "Clip X end" })).not.toHaveAttribute("aria-valuetext");
  });

  it("lets a finger that moves up or down scroll the panel it lies in", () => {
    render(<Slider aria-label="Density" value={[50]} />);
    const classes = screen.getByRole("slider").closest('[data-slot="slider"]')?.className.split(/\s+/);
    expect(classes).toContain("touch-pan-y");
    expect(classes).not.toContain("touch-none");
  });

  it("can be named by words that are already on the screen", () => {
    render(
      <>
        <span id="lighting">Lighting strength</span>
        <Slider aria-labelledby="lighting" value={[65]} />
      </>
    );
    expect(screen.getByRole("slider", { name: "Lighting strength" })).toHaveAttribute("aria-valuenow", "65");
  });
});
