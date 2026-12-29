import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { RepeatButton } from "./repeat-button";
import { Tip } from "./tooltip";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const button = () => screen.getByRole("button", { name: "Next" });
const press = () => fireEvent.pointerDown(button(), { button: 0 });
const letGo = () => {
  fireEvent.pointerUp(button());
  fireEvent.click(button(), { detail: 1 });
};
/** In small parts, so that the screen follows each step before the next one. */
const wait = (ms: number) => {
  for (let passed = 0; passed < ms; passed += 20) act(() => vi.advanceTimersByTime(20));
};

describe("RepeatButton", () => {
  it("takes one step for a click, and one for a key", () => {
    const onStep = vi.fn();
    render(<RepeatButton aria-label="Next" onStep={onStep} />);
    press();
    // The finger may only want to scroll.
    expect(onStep).not.toHaveBeenCalled();
    wait(100);
    letGo();
    expect(onStep).toHaveBeenCalledTimes(1);
    fireEvent.click(button(), { detail: 0 });
    expect(onStep).toHaveBeenCalledTimes(2);
  });

  it("goes on while it is held, and letting go is not one more step", () => {
    const onStep = vi.fn();
    render(<RepeatButton aria-label="Next" onStep={onStep} />);
    press();
    wait(1000);
    const steps = onStep.mock.calls.length;
    expect(steps).toBeGreaterThan(5);
    letGo();
    wait(1000);
    expect(onStep).toHaveBeenCalledTimes(steps);
    // A key after that is a step again.
    fireEvent.click(button(), { detail: 0 });
    expect(onStep).toHaveBeenCalledTimes(steps + 1);
  });

  it.each([
    ["the pointer leaves it", () => fireEvent.mouseLeave(button())],
    ["the finger turns out to be scrolling", () => fireEvent.pointerCancel(button())],
  ])("stops when %s", (_, stop) => {
    const onStep = vi.fn();
    render(<RepeatButton aria-label="Next" onStep={onStep} />);
    press();
    stop();
    wait(1000);
    expect(onStep).not.toHaveBeenCalled();
  });

  it("does not go on for the other buttons of a mouse", () => {
    const onStep = vi.fn();
    render(<RepeatButton aria-label="Next" onStep={onStep} />);
    fireEvent.pointerDown(button(), { button: 2 });
    wait(1000);
    expect(onStep).not.toHaveBeenCalled();
  });

  it("is off after the last step, does not run on by itself, and keeps the focus", () => {
    const Steps = () => {
      const [step, setStep] = useState(0);
      return (
        <>
          <RepeatButton aria-label="Next" disabled={step === 2} onStep={() => setStep(step + 1)} />
          <button onClick={() => setStep(0)}>Back to the start</button>
          <output>{step}</output>
        </>
      );
    };
    render(<Steps />);
    act(() => button().focus());
    press();
    wait(2000);
    expect(screen.getByRole("status")).toHaveTextContent("2");
    expect(button()).toHaveAttribute("aria-disabled", "true");
    expect(button()).toHaveFocus();
    fireEvent.click(button(), { detail: 0 });
    fireEvent.click(screen.getByText("Back to the start"));
    // It is off under the pointer, so it never heard that it was let go.
    wait(2000);
    expect(screen.getByRole("status")).toHaveTextContent("0");
  });

  it("works inside a Tip, which listens to the same events", () => {
    const onStep = vi.fn();
    render(
      <Tip label="One slice on">
        <RepeatButton aria-label="Next" onStep={onStep} />
      </Tip>,
    );
    const tip = () => screen.queryByRole("tooltip", { hidden: true });
    fireEvent.focus(button());
    expect(tip()).toHaveTextContent("One slice on");
    press();
    expect(tip()).toBeNull();
    wait(1000);
    expect(onStep.mock.calls.length).toBeGreaterThan(5);
  });
});
