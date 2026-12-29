import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { NumberField } from "./number-field";

const field = () => screen.getByRole<HTMLInputElement>("textbox", { name: "Slice" });
const type = (text: string) => {
  act(() => field().focus());
  fireEvent.change(field(), { target: { value: text } });
};
const selected = () => {
  const { value, selectionStart, selectionEnd } = field();
  return value.slice(selectionStart ?? 0, selectionEnd ?? 0);
};

describe("NumberField", () => {
  it("follows the number it is given, and keeps what is being typed when that changes", () => {
    const { rerender } = render(<NumberField aria-label="Slice" value="43" onEnter={() => {}} />);
    rerender(<NumberField aria-label="Slice" value="44" onEnter={() => {}} />);
    expect(field()).toHaveValue("44");
    type("7");
    rerender(<NumberField aria-label="Slice" value="45" onEnter={() => {}} />);
    expect(field()).toHaveValue("7");
  });

  it("takes what was typed on Enter, and then shows the number as the screen writes it", () => {
    const onEnter = vi.fn();
    render(<NumberField aria-label="Slice" value="96" onEnter={onEnter} />);
    type("999");
    expect(onEnter).not.toHaveBeenCalled();
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(onEnter.mock.calls).toEqual([["999"]]);
    expect(field()).toHaveValue("96");
    // The next number can be typed at once.
    expect(field()).toHaveFocus();
    expect(selected()).toBe("96");
  });

  it("takes what was typed when it is left, and nothing if nothing was typed", () => {
    const onEnter = vi.fn();
    render(<NumberField aria-label="Slice" value="43" onEnter={onEnter} />);
    act(() => field().focus());
    expect(selected()).toBe("43");
    fireEvent.keyDown(field(), { key: "Enter" });
    act(() => field().blur());
    expect(onEnter).not.toHaveBeenCalled();
    type("12");
    act(() => field().blur());
    expect(onEnter.mock.calls).toEqual([["12"]]);
  });

  it("takes it before what is pressed takes the field away, as the tab of another view does", () => {
    const onEnter = vi.fn();
    const Views = () => {
      const [hasField, setField] = useState(true);
      return (
        <>
          <button onMouseDown={() => setField(false)}>Volume</button>
          {hasField ? <NumberField aria-label="Slice" value="43" end="/96" onEnter={onEnter} /> : null}
        </>
      );
    };
    render(<Views />);
    type("12");
    // The caret goes somewhere else in the field.
    fireEvent.mouseDown(field());
    fireEvent.mouseDown(screen.getByText("/96"));
    expect(onEnter).not.toHaveBeenCalled();
    fireEvent.mouseDown(screen.getByRole("button", { name: "Volume" }));
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(onEnter.mock.calls).toEqual([["12"]]);
  });

  describe("Esc", () => {
    const onEscape = vi.fn();
    const listen = (event: KeyboardEvent) => onEscape(event.key);
    afterEach(() => {
      document.removeEventListener("keydown", listen, true);
      onEscape.mockClear();
    });

    it("brings the number back, and only then belongs to the sheet around it", () => {
      const onEnter = vi.fn();
      // A Radix dialog listens like this.
      document.addEventListener("keydown", listen, true);
      render(<NumberField aria-label="Slice" value="43" onEnter={onEnter} />);
      type("7");
      fireEvent.keyDown(field(), { key: "Escape" });
      expect(field()).toHaveValue("43");
      expect(onEscape).not.toHaveBeenCalled();
      fireEvent.keyDown(field(), { key: "Escape" });
      expect(onEscape).toHaveBeenCalledOnce();
      act(() => field().blur());
      expect(onEnter).not.toHaveBeenCalled();
    });
  });

  it("is one control: the shell carries the ring, and what stands behind the number is not read", () => {
    render(<NumberField aria-label="Slice" value="43" end="/96" onEnter={() => {}} />);
    expect(field().closest("[data-field-shell]")).toHaveTextContent("/96");
    expect(screen.getByText("/96")).toHaveAttribute("aria-hidden", "true");
  });
});
