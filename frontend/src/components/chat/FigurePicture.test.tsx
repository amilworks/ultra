import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { FigurePicture, NoPicture } from "./FigurePicture";

describe("FigurePicture", () => {
  it("opens large, and says so when it did not load", () => {
    const onOpen = vi.fn();
    const { container } = render(<FigurePicture src="/a.png" title="Burrow counts" onOpen={onOpen} />);
    fireEvent.click(screen.getByRole("button", { name: "View Burrow counts" }));
    expect(onOpen).toHaveBeenCalledOnce();

    fireEvent.error(screen.getByAltText("Burrow counts"));
    expect(screen.getByText("Couldn’t load this picture")).toBeInTheDocument();
    // Neither the browser's broken mark, nor a button with nothing to open.
    expect(container.querySelector("img, button")).toBeNull();
  });

  it("tries again when it is given a different picture", () => {
    const { rerender } = render(<FigurePicture src="/a.png" title="One" onOpen={vi.fn()} />);
    fireEvent.error(screen.getByAltText("One"));
    rerender(<FigurePicture src="/b.png" title="Two" onOpen={vi.fn()} />);
    expect(screen.getByAltText("Two")).toHaveAttribute("src", "/b.png");
  });

  it("keeps a file that has no picture apart from one that failed", () => {
    render(<NoPicture />);
    expect(screen.getByText("No preview")).toBeInTheDocument();
  });
});
