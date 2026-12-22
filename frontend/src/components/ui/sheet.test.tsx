import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Sheet, SheetContent, SheetDescription, SheetTitle } from "./sheet";

describe("Sheet", () => {
  it("is moved by the stylesheet, which goes by its side and state, and by nothing of its own", () => {
    render(
      <Sheet open>
        <SheetContent side="right" data-testid="sheet-content">
          <SheetTitle>Resource filters</SheetTitle>
          <SheetDescription>Filter resources and choose a view.</SheetDescription>
        </SheetContent>
      </Sheet>
    );

    const sheet = screen.getByTestId("sheet-content");
    expect(sheet).toHaveAttribute("data-slot", "sheet-content");
    expect(sheet).toHaveAttribute("data-side", "right");
    expect(sheet).toHaveAttribute("data-state", "open");
    expect(sheet.className).not.toMatch(/animate-|transition|slide-(?:in|out)|translate-/);
    expect(sheet.className).toContain("data-[state=closed]:hidden");
  });
});
