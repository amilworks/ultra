import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { toast } from "sonner";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DeferredToaster } from "./DeferredToaster";

const originalWidth = window.innerWidth;
const setWidth = (width: number) => {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
};

const raise = async (words: string, options?: Parameters<typeof toast>[1]) => {
  render(<DeferredToaster theme="light" />);
  // The toaster listens a moment after it is drawn, and a toast raised before that is lost. One id, one toast.
  await vi.waitFor(() => {
    act(() => {
      toast(words, { id: "only", ...options });
    });
    expect(screen.getByText(words)).toBeInTheDocument();
  }, 4_000);
  return document.querySelector<HTMLElement>("[data-sonner-toaster]")!;
};

describe("DeferredToaster", () => {
  beforeEach(() => {
    vi.stubGlobal("requestIdleCallback", (show: () => void) => window.setTimeout(show, 0));
    vi.stubGlobal("cancelIdleCallback", (id: number) => window.clearTimeout(id));
    HTMLElement.prototype.setPointerCapture ??= () => undefined;
  });
  afterEach(() => {
    act(() => {
      toast.dismiss();
    });
    cleanup();
    vi.unstubAllGlobals();
    Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
  });

  it("comes in under the top bar on a phone, away from the composer and the foot of a sheet", async () => {
    setWidth(390);
    const toaster = await raise("Moved to trash");
    expect(toaster).toHaveAttribute("data-y-position", "top");
    const top = "calc(var(--frame-phone-header) + env(safe-area-inset-top, 0px) + var(--space-8))";
    // Sonner reads the second one up to 600, and the first from there to 720.
    expect(toaster.style.getPropertyValue("--mobile-offset-top")).toBe(top);
    expect(toaster.style.getPropertyValue("--offset-top")).toBe(top);
  });

  it("stays at the bottom right of a desktop, in the interface's own letters", async () => {
    setWidth(1440);
    const toaster = await raise("Moved to trash");
    expect(toaster).toHaveAttribute("data-y-position", "bottom");
    expect(toaster).toHaveAttribute("data-x-position", "right");
    expect(toaster.style.fontFamily).toBe("inherit");
  });

  it("takes its own presses, so that none reaches what lies behind it", async () => {
    setWidth(390);
    const onUndo = vi.fn();
    await raise("Moved to trash", { action: { label: "Undo", onClick: onUndo } });
    // A modal layer turns the page's pointer events off, and a layer closes at a press it sees outside itself.
    expect(screen.getByText("Moved to trash").closest("li")).toHaveClass("pointer-events-auto");
    const seenByLayers = vi.fn();
    document.addEventListener("pointerdown", seenByLayers);
    const undo = screen.getByRole("button", { name: "Undo" });
    fireEvent.pointerDown(undo);
    fireEvent.click(undo);
    document.removeEventListener("pointerdown", seenByLayers);
    expect(seenByLayers).not.toHaveBeenCalled();
    expect(onUndo).toHaveBeenCalledOnce();
  });
});
