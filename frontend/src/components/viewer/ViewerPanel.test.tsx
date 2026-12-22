import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { ViewerMetadata, ViewerMetadataFacts, ViewerMetadataGroup } from "./ViewerMetadata";
import {
  sliderTicks,
  tickToValue,
  valueToTick,
  ViewerHistogram,
  ViewerPanelFold,
  ViewerRangeSlider,
  ViewerSlider,
} from "./ViewerPanel";

const press = (name: string, key: string, shiftKey = false): void => {
  const handle = screen.getByRole("slider", { name });
  act(() => handle.focus());
  fireEvent.keyDown(handle, { key, shiftKey });
};

describe("slider ticks", () => {
  it("counts whole steps, and one more for the part that is left", () => {
    expect(sliderTicks(0, 10, 1)).toBe(10);
    expect(sliderTicks(0, 1, 0.3)).toBe(4);
    expect(sliderTicks(0.5, 6, 0.1)).toBe(55);
    // 1e-7 does not divide 1e-3 evenly in floating point; that is not a step of its own.
    expect(sliderTicks(0, 1e-3, 1e-7)).toBe(10_000);
  });

  it("has nothing to move over an empty range", () => {
    expect(sliderTicks(1, 1, 1)).toBe(0);
    expect(sliderTicks(0, 10, 0)).toBe(0);
    expect(valueToTick(1, 1, 1, 1)).toBe(0);
  });

  it("gives the value back that was asked for, however small the step", () => {
    for (const [min, max, step] of [
      [0, 255, 1],
      [-1024, 3071, 0.5],
      [0, 1e-3, 1e-7],
      [0.5, 6, 0.1],
    ]) {
      const ticks = sliderTicks(min, max, step);
      expect(tickToValue(0, min, max, step)).toBe(min);
      expect(tickToValue(ticks, min, max, step)).toBe(max);
      for (const tick of [1, Math.floor(ticks / 3), ticks - 1]) {
        expect(valueToTick(tickToValue(tick, min, max, step), min, max, step)).toBe(tick);
      }
    }
    expect(tickToValue(3, 0, 1e-3, 1e-7)).toBe(3e-7);
    expect(tickToValue(11, 0.5, 6, 0.1)).toBe(1.6);
  });

  it("keeps a value from outside the range on the line", () => {
    expect(valueToTick(-5, 0, 10, 1)).toBe(0);
    expect(valueToTick(50, 0, 10, 1)).toBe(10);
    expect(valueToTick(Number.NaN, 0, 10, 1)).toBe(0);
  });
});

describe("ViewerSlider", () => {
  it("moves in steps of the data and reads the value with its unit", () => {
    const onValueChange = vi.fn();
    render(
      <ViewerSlider
        label="Point size"
        value={1.6}
        display="1.6 px"
        min={0.5}
        max={6}
        step={0.1}
        onValueChange={onValueChange}
      />
    );
    expect(screen.getByRole("slider", { name: "Point size" })).toHaveAttribute("aria-valuetext", "1.6 px");
    press("Point size", "ArrowRight");
    expect(onValueChange).toHaveBeenLastCalledWith(1.7);
    press("Point size", "End");
    expect(onValueChange).toHaveBeenLastCalledWith(6);
  });

  it("says when the hand is on it", () => {
    const onEditStart = vi.fn();
    const onEditEnd = vi.fn();
    render(
      <ViewerSlider
        label="Z slice"
        value={3}
        display="4 of 9"
        min={0}
        max={8}
        onValueChange={() => {}}
        onEditStart={onEditStart}
        onEditEnd={onEditEnd}
      />
    );
    press("Z slice", "ArrowRight");
    expect(onEditStart).toHaveBeenCalled();
    expect(onEditEnd).not.toHaveBeenCalled();
    fireEvent.keyUp(screen.getByRole("slider", { name: "Z slice" }), { key: "ArrowRight" });
    expect(onEditEnd).toHaveBeenCalledTimes(1);
  });

  it("stays put where there is only one value", () => {
    const onValueChange = vi.fn();
    render(
      <ViewerSlider label="Window width" value={1} display="1.0" min={1} max={1} onValueChange={onValueChange} />
    );
    const handle = screen.getByRole("slider", { name: "Window width" });
    expect(handle).toHaveAttribute("data-disabled");
    fireEvent.keyDown(handle, { key: "ArrowRight" });
    expect(onValueChange).not.toHaveBeenCalled();
  });
});

describe("ViewerRangeSlider", () => {
  function Clip({ onChange }: { onChange: (edge: string, value: number) => void }) {
    const [range, setRange] = useState([0, 100]);
    return (
      <ViewerRangeSlider
        label="Clip X"
        startName="Clip X start"
        endName="Clip X end"
        start={range[0]}
        end={range[1]}
        display={`${range[0]}-${range[1]}%`}
        min={0}
        max={100}
        gap={5}
        valueText={(value) => `${value}%`}
        onStartChange={(value) => {
          onChange("start", value);
          setRange([value, range[1]]);
        }}
        onEndChange={(value) => {
          onChange("end", value);
          setRange([range[0], value]);
        }}
      />
    );
  }

  it("moves one end at a time and keeps the gap between them", () => {
    const onChange = vi.fn();
    render(<Clip onChange={onChange} />);
    press("Clip X start", "ArrowRight", true);
    press("Clip X end", "ArrowLeft");
    expect(onChange.mock.calls).toEqual([
      ["start", 10],
      ["end", 99],
    ]);
    expect(screen.getByText("10-99%")).toBeInTheDocument();
    expect(screen.getByRole("slider", { name: "Clip X end" })).toHaveAttribute("aria-valuetext", "99%");

    for (let step = 0; step < 12; step += 1) press("Clip X end", "ArrowLeft", true);
    const [start, end] = screen
      .getAllByRole("slider")
      .map((handle) => Number(handle.getAttribute("aria-valuenow")));
    expect(end - start).toBeGreaterThanOrEqual(5);
  });
});

describe("panel and metadata parts", () => {
  it("keeps a fold closed until it is asked for, with one line about what is in it", () => {
    render(
      <ViewerPanelFold title="Scene details" summary="source frame · arbitrary">
        <p>Provenance</p>
      </ViewerPanelFold>
    );
    const fold = screen.getByRole("button", { name: "Scene details" });
    expect(fold).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByText("source frame · arbitrary")).toBeInTheDocument();
    expect(screen.queryByText("Provenance")).not.toBeInTheDocument();
    fireEvent.click(fold);
    expect(screen.getByText("Provenance")).toBeInTheDocument();
  });

  it("draws a histogram with a floor, so an almost empty bin can still be seen", () => {
    const { container } = render(
      <ViewerHistogram label="Intensity distribution" bins={[0, 50, 100]} range="0-255" sample="3 bins" marker={40} />
    );
    expect(screen.getByRole("img", { name: "Intensity distribution" })).toBeInTheDocument();
    expect(
      Array.from(container.querySelectorAll<HTMLElement>(".viewer-histogram > span")).map((bar) => bar.style.height)
    ).toEqual(["4%", "50%", "100%"]);
    expect(container.querySelector<HTMLElement>(".viewer-histogram > i")?.style.left).toBe("40%");
  });

  it("leaves out a fact that has no value", () => {
    render(
      <ViewerMetadata aria-label="Image metadata">
        <ViewerMetadataGroup title="Data" headingLevel="h4">
          <ViewerMetadataFacts rows={[{ label: "Array shape", value: "36 × 246" }, null, false]} />
        </ViewerMetadataGroup>
      </ViewerMetadata>
    );
    const page = screen.getByLabelText("Image metadata");
    expect(within(page).getByRole("heading", { level: 4, name: "Data" })).toBeInTheDocument();
    expect(within(page).getAllByRole("term")).toHaveLength(1);
    expect(within(page).getByRole("definition")).toHaveTextContent("36 × 246");
  });
});
