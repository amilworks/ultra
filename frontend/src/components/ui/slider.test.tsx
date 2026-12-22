import { useState } from "react";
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

  it("puts the value back when the finger turns out to be scrolling, and keeps it when it slides", () => {
    const Density = () => {
      const [value, setValue] = useState([50]);
      return <Slider aria-label="Density" value={value} onValueChange={setValue} />;
    };
    render(<Density />);
    const handle = screen.getByRole("slider", { name: "Density" });
    const line = handle.closest<HTMLElement>('[data-slot="slider"]')!;
    line.getBoundingClientRect = () => new DOMRect(0, 0, 100, 28);
    line.setPointerCapture = () => {};
    line.hasPointerCapture = () => true;
    line.releasePointerCapture = () => {};

    fireEvent.pointerDown(line, { pointerId: 1, pointerType: "touch", clientX: 20 });
    expect(handle).not.toHaveAttribute("aria-valuenow", "50");
    fireEvent.pointerCancel(line, { pointerId: 1, pointerType: "touch" });
    expect(handle).toHaveAttribute("aria-valuenow", "50");

    fireEvent.pointerDown(line, { pointerId: 2, pointerType: "touch", clientX: 20 });
    const slid = handle.getAttribute("aria-valuenow");
    fireEvent.pointerUp(line, { pointerId: 2, pointerType: "touch" });
    expect(slid).not.toBe("50");
    expect(handle).toHaveAttribute("aria-valuenow", slid);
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
