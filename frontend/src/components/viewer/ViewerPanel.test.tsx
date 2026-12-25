import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { createRef, useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { ViewerMetadata, ViewerMetadataFacts, ViewerMetadataGroup } from "./ViewerMetadata";
import {
  histogramShape,
  sliderTicks,
  tickToValue,
  valueToTick,
  ViewerHistogram,
  ViewerHistogramRange,
  ViewerPanelFold,
  ViewerPanelNumber,
  ViewerRangeSlider,
  ViewerSlider,
  ViewerStepSlider,
} from "./ViewerPanel";

HTMLElement.prototype.scrollIntoView ??= vi.fn();

const press = (name: string, key: string, shiftKey = false): void => {
  const handle = screen.getByRole("slider", { name });
  act(() => handle.focus());
  fireEvent.keyDown(handle, { key, shiftKey });
};

/** The slider around a handle, 100px wide, for a pointer. */
const lineOf = (name: string): HTMLElement => {
  const line = screen.getByRole("slider", { name }).closest<HTMLElement>('[data-slot="slider"]')!;
  line.getBoundingClientRect = () => new DOMRect(0, 0, 100, 28);
  line.setPointerCapture = () => {};
  line.hasPointerCapture = () => true;
  line.releasePointerCapture = () => {};
  return line;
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

describe("ViewerStepSlider", () => {
  const Slices = ({
    onChange,
    onSilentChange,
  }: {
    onChange?: (index: number) => void;
    onSilentChange?: (index: number) => void;
  }) => {
    const [index, setIndex] = useState(42);
    return (
      <ViewerStepSlider
        label="Slice"
        index={index}
        count={96}
        note="41–48"
        onIndexChange={(next) => {
          onChange?.(next);
          setIndex(next);
        }}
        onSilentChange={onSilentChange}
      />
    );
  };
  const field = () => screen.getByRole("textbox", { name: "Slice" });
  const slider = () => screen.getByRole("slider", { name: "Slice" });

  it("counts from 1, and says how many there are and what the number stands for", () => {
    render(<Slices />);
    expect(field()).toHaveValue("43");
    expect(field().closest("label")).toHaveTextContent("/96");
    expect(slider()).toHaveAttribute("aria-valuetext", "43 of 96, 41–48");
  });

  it("does not move while its number is typed", () => {
    const onChange = vi.fn();
    render(<Slices onChange={onChange} />);
    act(() => field().focus());
    fireEvent.change(field(), { target: { value: "7" } });
    expect(onChange).not.toHaveBeenCalled();
    expect(slider()).toHaveAttribute("aria-valuenow", "43");
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(onChange.mock.calls).toEqual([[6]]);
    expect(slider()).toHaveAttribute("aria-valuenow", "7");
  });

  it.each([
    ["999", "96"],
    ["0", "1"],
    ["12.7", "12"],
    ["1,000", "96"],
    ["twelve", "43"],
    ["", "43"],
  ])("makes of a typed “%s” the number %s", (typed, number) => {
    render(<Slices />);
    act(() => field().focus());
    fireEvent.change(field(), { target: { value: typed } });
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(field()).toHaveValue(number);
  });

  it("goes one back and one on with the buttons, and to the ends with the keyboard", () => {
    render(<Slices />);
    const previous = screen.getByRole("button", { name: "Slice, previous" });
    const next = screen.getByRole("button", { name: "Slice, next" });
    fireEvent.click(next);
    fireEvent.click(next);
    fireEvent.click(previous);
    expect(field()).toHaveValue("44");
    press("Slice", "End");
    expect(field()).toHaveValue("96");
    expect(next).toHaveAttribute("aria-disabled", "true");
    expect(previous).toHaveAttribute("aria-disabled", "false");
    press("Slice", "Home");
    expect(field()).toHaveValue("1");
    expect(previous).toHaveAttribute("aria-disabled", "true");
  });

  it("tells where a button or a number has led, while the slider says that itself", () => {
    const onSilentChange = vi.fn();
    render(<Slices onSilentChange={onSilentChange} />);
    fireEvent.click(screen.getByRole("button", { name: "Slice, next" }));
    press("Slice", "ArrowRight");
    act(() => field().focus());
    fireEvent.change(field(), { target: { value: "999" } });
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(onSilentChange.mock.calls).toEqual([[43], [95]]);
  });

  it("goes on while a button is held, up to the last one", () => {
    vi.useFakeTimers();
    render(<Slices />);
    fireEvent.pointerDown(screen.getByRole("button", { name: "Slice, next" }), { button: 0 });
    for (let passed = 0; passed < 1000; passed += 20) act(() => vi.advanceTimersByTime(20));
    expect(Number(slider().getAttribute("aria-valuenow"))).toBeGreaterThan(48);
    for (let passed = 0; passed < 9000; passed += 20) act(() => vi.advanceTimersByTime(20));
    expect(field()).toHaveValue("96");
    vi.useRealTimers();
  });

  it("reaches 44px under a finger with everything in its line, and none of it lies over the slider", () => {
    render(<Slices />);
    // The line is as high as the reach of what is in it, and the slider begins where it ends.
    expect(field().closest("label")?.parentElement).toHaveClass("pointer-coarse:h-(--control)");
    expect(lineOf("Slice")).toHaveClass("pointer-coarse:h-(--control)");
    expect(field().closest("label")).toHaveClass("pointer-coarse:before:inset-(--touch-inset)");
  });
});

describe("histogramShape", () => {
  it("draws logarithms, and nothing at all where nothing was counted", () => {
    expect(histogramShape([0, 9, 99])).toBe("M0 1V1H1V0.5H2V0H3V1Z");
  });

  it("draws nothing when there are no samples", () => {
    expect(histogramShape([0, 0])).toBe("M0 1V1H1V1H2V1Z");
  });
});

describe("ViewerHistogramRange", () => {
  const Contrast = ({
    first,
    onChange,
    ...props
  }: { first: [number, number]; onChange?: (range: number[]) => void } & Partial<
    Parameters<typeof ViewerHistogramRange>[0]
  >) => {
    const [range, setRange] = useState(first);
    return (
      <ViewerHistogramRange
        label="Histogram"
        startName="Darkest"
        endName="Brightest"
        bins={{ counts: [1, 0, 3, 4], from: 0, to: 200 }}
        start={range[0]}
        end={range[1]}
        min={0}
        max={100}
        step={1}
        valueText={String}
        onRangeChange={(...next) => {
          onChange?.(next);
          setRange(next);
        }}
        {...props}
      />
    );
  };
  const values = () =>
    screen.getAllByRole("slider").map((handle) => handle.getAttribute("aria-valuetext"));

  it("moves one end at a time, and leaves the other exactly where it is", () => {
    const onChange = vi.fn();
    render(<Contrast first={[10.25, 80.75]} onChange={onChange} />);
    expect(values()).toEqual(["10.25", "80.75"]);
    press("Darkest", "ArrowRight");
    press("Brightest", "ArrowLeft");
    expect(onChange.mock.calls).toEqual([[[11, 80.75]], [[11, 80]]]);
  });

  it.each([
    ["on", 80, ["50", "80"]],
    ["back", 20, ["20", "50"]],
  ])("lets two handles that lie on each other be drawn apart, %s", (_, to, apart) => {
    render(<Contrast first={[50, 50]} />);
    const line = lineOf("Darkest");
    fireEvent.pointerDown(line, { pointerId: 1, clientX: 50 });
    fireEvent.pointerMove(line, { pointerId: 1, clientX: to });
    fireEvent.pointerUp(line, { pointerId: 1 });
    expect(values()).toEqual(apart);
  });

  it("puts the bars where their values are on the line, and marks those in the range", () => {
    render(<Contrast first={[25, 75]} />);
    const [all, within] = screen.getByRole("img", { name: "Histogram" }).children;
    // Four bars from 0 to 200, on a line that ends at 100.
    expect(all).toHaveAttribute("viewBox", "0 0 2 1");
    expect(within).toHaveStyle({ clipPath: "inset(0 25% 0 25%)" });
    expect(all).not.toHaveAttribute("style");
  });

  it("has a line before the bars are there", () => {
    render(<Contrast first={[25, 75]} bins={null} />);
    expect(screen.queryByRole("img")).toBeNull();
    expect(values()).toEqual(["25", "75"]);
  });

  it("says when a handle is taken hold of, and when it is let go", () => {
    const told: string[] = [];
    render(
      <Contrast
        first={[25, 75]}
        onEditStart={() => told.push("hold")}
        onEditEnd={() => told.push("let go")}
      />
    );
    const line = lineOf("Darkest");
    fireEvent.pointerDown(line, { pointerId: 1, clientX: 25 });
    expect(told).toEqual(["hold"]);
    fireEvent.pointerUp(line, { pointerId: 1 });
    expect(told).toEqual(["hold", "let go"]);
  });

  it("is still held while the focus goes from one handle to the other, and no longer when it leaves", () => {
    const told: string[] = [];
    render(
      <Contrast
        first={[25, 75]}
        onEditStart={() => told.push("hold")}
        onEditEnd={() => told.push("let go")}
      />
    );
    act(() => screen.getByRole("slider", { name: "Brightest" }).focus());
    const line = lineOf("Darkest");
    fireEvent.pointerDown(line, { pointerId: 1, clientX: 30 });
    expect(screen.getByRole("slider", { name: "Darkest" })).toHaveFocus();
    // Past the other handle, which then has the focus.
    fireEvent.pointerMove(line, { pointerId: 1, clientX: 90 });
    expect(screen.getByRole("slider", { name: "Brightest" })).toHaveFocus();
    expect(told).toEqual(["hold"]);
    act(() => screen.getByRole("slider", { name: "Brightest" }).blur());
    expect(told).toEqual(["hold", "let go"]);
  });
});

describe("panel and metadata parts", () => {
  it("shows what is in a fold only while it is closed, and an action always", () => {
    const Cutaway = () => {
      const [isOpen, setOpen] = useState(false);
      return (
        <>
          <button onClick={() => setOpen(true)}>Open it</button>
          <ViewerPanelFold
            title="Cutaway"
            summary="Axial 1–90"
            action={<button>Reset</button>}
            open={isOpen}
            onOpenChange={setOpen}
          >
            <p>Three lines</p>
          </ViewerPanelFold>
        </>
      );
    };
    render(<Cutaway />);
    const fold = screen.getByRole("button", { name: "Cutaway" });
    expect(screen.getByText("Axial 1–90")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reset" })).toBeInTheDocument();
    fireEvent.click(screen.getByText("Open it"));
    expect(fold).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Three lines")).toBeInTheDocument();
    expect(screen.queryByText("Axial 1–90")).toBeNull();
    expect(screen.getByRole("button", { name: "Reset" })).toBeInTheDocument();
    fireEvent.click(fold);
    expect(screen.getByText("Axial 1–90")).toBeInTheDocument();
  });

  it("hands out the name of a fold, for the focus of an action that is gone", () => {
    const name = createRef<HTMLButtonElement>();
    render(<ViewerPanelFold title="Cutaway" nameRef={name} />);
    expect(name.current).toBe(screen.getByRole("button", { name: "Cutaway" }));
  });

  it("puts the name of a number beside its field", () => {
    const onEnter = vi.fn();
    render(<ViewerPanelNumber label="Darkest" value="180" digits={3} onEnter={onEnter} />);
    const field = screen.getByRole("textbox", { name: "Darkest" });
    expect(screen.getByText("Darkest")).toBeVisible();
    act(() => field.focus());
    fireEvent.change(field, { target: { value: "200" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(onEnter.mock.calls).toEqual([["200"]]);
  });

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

  it("brings into sight what somebody has opened, with the name of the fold, and nothing else", () => {
    const seen: (string | null)[] = [];
    const reveal = vi.spyOn(HTMLElement.prototype, "scrollIntoView").mockImplementation(function (
      this: HTMLElement
    ) {
      seen.push(this.textContent);
    });
    const folds = (isOpen?: boolean) => (
      <ViewerPanelFold title="More" open={isOpen} onOpenChange={isOpen === undefined ? undefined : vi.fn()}>
        <p>Three lines</p>
      </ViewerPanelFold>
    );
    // One that is open from the start, or that something else has opened, stays where it is.
    const { rerender, unmount } = render(folds(true));
    rerender(folds(false));
    rerender(folds(true));
    unmount();
    render(folds());
    expect(seen).toEqual([]);
    fireEvent.click(screen.getByRole("button", { name: "More" }));
    fireEvent.click(screen.getByRole("button", { name: "More" }));
    expect(seen).toEqual(["MoreThree lines"]);
    expect(reveal).toHaveBeenCalledWith({ block: "nearest" });
    reveal.mockRestore();
  });

  it("turns the mark of a fold at once for someone who asked for less motion", () => {
    render(<ViewerPanelFold title="More" />);
    const mark = screen.getByRole("button", { name: "More" }).querySelector("svg");
    expect(mark).toHaveClass("motion-reduce:transition-none");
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
