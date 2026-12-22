import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PhoneBarActionProvider, PhoneBarLeadingProvider, ScreenHeader } from "./ScreenHeader";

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
    expect(screen.getByRole("heading", { level: 1, name: "Notes" })).toBeTruthy();
    expect(screen.getByText("3 notes")).toBeTruthy();
    expect(screen.getAllByRole("button", { name: "New note" })).toHaveLength(1);
  });

  it("lets the context go before the name, and whole: half a number says something wrong", () => {
    setWidth(900);
    render(<ScreenHeader title="subject-a-nph.nii.gz" context="Volume · 256 × 256 × 36 vox" />);
    const words = screen.getByText("Volume · 256 × 256 × 36 vox");
    expect(words).toHaveClass("shrink-0", "whitespace-nowrap");
    // One line high: words that do not fit wrap to a second line, which is cut.
    expect(words.parentElement).toHaveClass("h-5", "flex-wrap", "overflow-hidden", "shrink-1000", "before:h-5");
    expect(words.parentElement).not.toHaveClass("truncate");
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

  it("puts the way back at the other end of the phone's bar, and nowhere on a wide screen", () => {
    const slot = document.createElement("div");
    document.body.append(slot);
    const deep = (
      <PhoneBarLeadingProvider value={slot}>
        <ScreenHeader
          title="Notes"
          phoneLeading={
            <button type="button" aria-label="Back to notes">
              &lt;
            </button>
          }
        />
      </PhoneBarLeadingProvider>
    );
    setWidth(390);
    const phone = render(deep);
    expect(slot.querySelector("button")?.getAttribute("aria-label")).toBe("Back to notes");
    phone.unmount();
    setWidth(1280);
    render(deep);
    expect(screen.queryByRole("button", { name: "Back to notes" })).toBeNull();
    slot.remove();
  });
});
