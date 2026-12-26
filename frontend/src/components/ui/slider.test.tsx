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

  it("moves the handle that has the focus with Home and End, as far as the next one", () => {
    const given = vi.fn();
    const range = { value: [20, 80], min: 0, max: 100, onValueChange: given };
    const { rerender } = render(<Slider thumbLabels={["From", "To"]} {...range} />);
    const pressAll = () => {
      for (const name of ["From", "To"]) {
        for (const key of ["Home", "End"]) {
          const handle = screen.getByRole("slider", { name });
          act(() => handle.focus());
          fireEvent.keyDown(handle, { key });
        }
      }
      return given.mock.calls.splice(0).map(([values]) => values);
    };
    expect(pressAll()).toEqual([[0, 80], [80, 80], [20, 20], [20, 100]]);
    rerender(<Slider thumbLabels={["From", "To"]} {...range} step={2} minStepsBetweenThumbs={3} />);
    expect(pressAll()).toEqual([[0, 80], [74, 80], [20, 26], [20, 100]]);
  });

  it("lets a finger that moves up or down scroll the panel it lies in", () => {
    render(<Slider aria-label="Density" value={[50]} />);
    const classes = screen.getByRole("slider").closest('[data-slot="slider"]')?.className.split(/\s+/);
    expect(classes).toContain("touch-pan-y");
    expect(classes).not.toContain("touch-none");
  });

  describe("under a hand", () => {
    /** A slider from 0 to 100, 1px for each step. Returns the values that it has given. */
    const openDensity = (pointerType: string) => {
      const given: number[] = [];
      const Density = () => {
        const [value, setValue] = useState([50]);
        const change = (next: number[]) => {
          given.push(...next);
          setValue(next);
        };
        return <Slider aria-label="Density" value={value} onValueChange={change} />;
      };
      render(<Density />);
      const line = screen.getByRole("slider").closest<HTMLElement>('[data-slot="slider"]')!;
      line.getBoundingClientRect = () => new DOMRect(0, 0, 100, 28);
      line.setPointerCapture = () => {};
      line.hasPointerCapture = () => true;
      line.releasePointerCapture = () => {};
      const at = (clientX: number, clientY = 14) => ({ pointerId: 1, pointerType, clientX, clientY });
      return {
        given,
        down: (x: number) => fireEvent.pointerDown(line, at(x)),
        move: (x: number, y?: number) => fireEvent.pointerMove(line, at(x, y)),
        up: (x: number) => fireEvent.pointerUp(line, at(x)),
        cancel: () => fireEvent.pointerCancel(line, at(0)),
      };
    };

    it("goes where a mouse is pressed at once", () => {
      const { given, down } = openDensity("mouse");
      down(20);
      expect(given).toEqual([20]);
    });

    it("changes nothing for a finger that scrolls, not even for a moment", () => {
      const { given, down, move, cancel } = openDensity("touch");
      down(20);
      move(24, 30);
      cancel();
      expect(given).toEqual([]);
    });

    it("follows a finger once it has gone sideways", () => {
      const { given, down, move, up } = openDensity("touch");
      down(50);
      move(56);
      expect(given).toEqual([]);
      move(62);
      move(63);
      up(63);
      expect(given).toEqual([62, 63]);
    });

    it("goes to where a finger is lifted, however little it has moved", () => {
      const { given, down, move, up } = openDensity("touch");
      down(20);
      move(21);
      up(21);
      expect(given).toEqual([21]);
    });
  });

  it("has each handle where its value is, so that none jumps when it is taken hold of", () => {
    const width = vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(20);
    const numbersIn = (css: string) => (css.replace(" - ", " -").match(/-?[\d.]+/g) ?? []).map(Number);
    render(<Slider thumbLabels={["From", "To"]} value={[10, 85]} />);
    for (const [name, percent] of [["From", 10], ["To", 85]] as const) {
      const handle = screen.getByRole("slider", { name });
      // Radix puts it so far along the line, and then by some pixels nearer to the middle.
      const [along, inwards] = numbersIn(handle.parentElement!.style.left);
      const [back] = numbersIn(handle.style.transform);
      expect(along).toBe(percent);
      expect(inwards + (back / 100) * 20).toBeCloseTo(0);
    }
    // The line that is seen goes on below a handle at its end.
    const line = document.querySelector('[data-slot="slider"]');
    expect(line).toHaveClass("mx-2.5");
    expect(line?.querySelector('[data-slot="slider-track"]')).toHaveClass("-mx-2.5");
    width.mockRestore();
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
