import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PhoneBarActionProvider, ScreenHeader } from "./ScreenHeader";

const originalWidth = window.innerWidth;
const setWidth = (width: number) => {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
});

const header = (
  <ScreenHeader
    title="Notes"
    context="3 notes"
    actions={<button type="button">New note</button>}
    phoneAction={
      <button type="button" aria-label="New note">
        +
      </button>
    }
  />
);

describe("ScreenHeader", () => {
  it("puts the name, what it holds and the actions on one line", () => {
    setWidth(1280);
    render(header);
    expect(screen.getByRole("heading", { level: 2, name: "Notes" })).toBeTruthy();
    expect(screen.getByText("3 notes")).toBeTruthy();
    expect(screen.getAllByRole("button", { name: "New note" })).toHaveLength(1);
  });

  it("says nothing twice on a phone: the bar has the name, and the one action moves up there", () => {
    setWidth(390);
    const slot = document.createElement("div");
    document.body.append(slot);
    render(<PhoneBarActionProvider value={slot}>{header}</PhoneBarActionProvider>);
    expect(screen.queryByRole("heading")).toBeNull();
    expect(slot.querySelector("button")?.getAttribute("aria-label")).toBe("New note");
    expect(screen.getAllByRole("button", { name: "New note" })).toHaveLength(1);
    slot.remove();
  });
});
