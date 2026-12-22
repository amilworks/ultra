import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { FigureLightboxOverlay } from "./FigureLightboxOverlay";
import type { LightboxFigure } from "@/lib/figureLightbox";
import { registerLensOpener } from "@/lib/lensNavigation";

beforeAll(() => {
  if (!window.matchMedia) {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: (query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        addListener: () => undefined,
        removeListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });
  }
});

afterEach(() => {
  registerLensOpener(null);
});

const FIGURES: LightboxFigure[] = [
  { url: "/fig-a.png", downloadUrl: "/fig-a.png?dl=1", title: "0210 Heatmap Panel" },
  { url: "/fig-b.png", title: "0250 Tile Uncertainty" },
  { url: "/fig-c.png", title: "Survey Uncertainty Heatmap" },
];

const stage = () => document.querySelector(".figure-lightbox-stage") as HTMLElement;
const panes = () => Array.from(document.querySelectorAll(".figure-lightbox-pane"));

describe("FigureLightboxOverlay", () => {
  it("opens at the given index and steps through the set", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    expect(screen.getByRole("dialog", { name: "0210 Heatmap Panel" })).toHaveFocus();
    expect(screen.getByText("1 of 3")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next figure" }));
    expect(screen.getByText("2 of 3")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Previous figure" }));
    expect(screen.getByText("1 of 3")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(screen.getByText("3 of 3")).toBeInTheDocument();
  });

  it("zooms with the buttons and the keyboard, and fits again", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    const readout = screen.getByTestId("viewer-zoom-readout");
    expect(readout).toHaveTextContent("100%");
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(readout).toHaveTextContent("125%");
    fireEvent.keyDown(window, { key: "+" });
    expect(readout).toHaveTextContent("156%");
    fireEvent.click(screen.getByRole("button", { name: "Fit image to view" }));
    expect(readout).toHaveTextContent("100%");
  });

  it("leaves a press on a control to the control, even when the figure can be dragged", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    const capture = vi.fn();
    stage().setPointerCapture = capture;
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));

    fireEvent.pointerDown(screen.getByRole("button", { name: "Next figure" }), { pointerId: 1 });
    fireEvent.doubleClick(screen.getByRole("button", { name: "Zoom out" }));
    expect(capture).not.toHaveBeenCalled();
    expect(screen.getByTestId("viewer-zoom-readout")).toHaveTextContent("125%");

    fireEvent.pointerDown(screen.getByRole("img", { name: "0210 Heatmap Panel" }), { pointerId: 1 });
    expect(capture).toHaveBeenCalledTimes(1);
  });

  it("compare shows two named figures side by side, and stepping keeps the last one beside the new one", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    expect(panes()).toHaveLength(1);
    const compare = screen.getByRole("button", { name: "Compare" });
    expect(compare).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(compare);
    expect(compare).toHaveAttribute("aria-pressed", "true");
    expect(panes().map((pane) => pane.textContent)).toEqual(["0250 Tile Uncertainty", "0210 Heatmap Panel"]);

    const strip = within(screen.getByRole("group", { name: "Figures" }));
    fireEvent.click(strip.getByRole("button", { name: "Survey Uncertainty Heatmap" }));
    expect(panes().map((pane) => pane.textContent)).toEqual([
      "0210 Heatmap Panel",
      "Survey Uncertainty Heatmap",
    ]);
    expect(strip.getByRole("button", { current: true })).toHaveAccessibleName("Survey Uncertainty Heatmap");
  });

  it("has no compare, strip or steps for one figure", () => {
    render(<FigureLightboxOverlay figures={FIGURES.slice(0, 1)} initialIndex={0} onClose={vi.fn()} />);
    fireEvent.keyDown(window, { key: "c" });
    expect(panes()).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Compare" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Next figure" })).not.toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Figures" })).not.toBeInTheDocument();
  });

  it("download link points at the figure's download url", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    expect(screen.getByRole("link", { name: "Download figure" })).toHaveAttribute("href", "/fig-a.png?dl=1");
  });

  it("offers Lens only for a figure with a file, and only when something can open it", () => {
    const figure = { ...FIGURES[0], fileId: "file-1" };
    const onClose = vi.fn();
    const { rerender } = render(
      <FigureLightboxOverlay figures={[figure]} initialIndex={0} onClose={onClose} />
    );
    expect(screen.queryByRole("button", { name: "Open in Lens" })).not.toBeInTheDocument();

    const openInLens = vi.fn();
    act(() => registerLensOpener(openInLens));
    rerender(<FigureLightboxOverlay figures={[{ ...figure }]} initialIndex={0} onClose={onClose} />);
    fireEvent.click(screen.getByRole("button", { name: "Open in Lens" }));
    expect(openInLens).toHaveBeenCalledWith(["file-1"]);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("says so when a figure cannot be loaded", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    fireEvent.error(screen.getByRole("img", { name: "0210 Heatmap Panel" }));
    expect(screen.getByRole("alert")).toHaveTextContent("This figure couldn't be loaded");
    fireEvent.click(screen.getByRole("button", { name: "Next figure" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("img", { name: "0250 Tile Uncertainty" })).toBeInTheDocument();
  });

  it("calls onClose from the close button", () => {
    const onClose = vi.fn();
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={onClose} />);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalled();
  });

  it("renders a filmstrip with one thumb per figure", () => {
    render(<FigureLightboxOverlay figures={FIGURES} initialIndex={0} onClose={vi.fn()} />);
    expect(within(screen.getByRole("group", { name: "Figures" })).getAllByRole("button")).toHaveLength(3);
  });
});
