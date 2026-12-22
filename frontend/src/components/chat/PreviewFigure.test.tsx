import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { PreviewFigure, previewGridClass } from "./PreviewFigure";

describe("PreviewFigure", () => {
  it("tries each address in turn, then says nothing rather than showing a broken picture", () => {
    const { container } = render(
      <PreviewFigure name="0210.JPG" caption="JPEG" sources={["/a.png", null, "/a.png", "/b.png"]} />
    );
    expect(screen.getByAltText("0210.JPG")).toHaveAttribute("src", "/a.png");
    fireEvent.error(screen.getByAltText("0210.JPG"));
    expect(screen.getByAltText("0210.JPG")).toHaveAttribute("src", "/b.png");
    fireEvent.error(screen.getByAltText("0210.JPG"));
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
    // The name and the line under it stay: they are how you know what is missing.
    expect(screen.getByText("JPEG")).toBeInTheDocument();
  });

  it("starts over when it is given a different picture", () => {
    const { rerender } = render(<PreviewFigure name="One" sources={["/one.png"]} />);
    fireEvent.error(screen.getByAltText("One"));
    rerender(<PreviewFigure name="Two" sources={["/two.png"]} />);
    expect(screen.getByAltText("Two")).toHaveAttribute("src", "/two.png");
  });

  it("stands pictures side by side only when there is more than one", () => {
    expect(previewGridClass(1)).toBe("grid grid-cols-1");
    expect(previewGridClass(2)).toContain("auto-fill");
  });
});
