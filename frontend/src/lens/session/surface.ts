/** Follows the size of the stage, the pixels of the screen, and the colours of the theme. */
import { observeViewerTheme } from "@/components/viewer/viewerSurround";
import type { Vec2 } from "../engine/protocol";
import { pixelAt, type Surface } from "../model/layout";

/** What the engine paints that is not data, and what stands in where a page has no theme. */
const COLORS: Record<keyof Surface["colors"], { token: string; fallback: string }> = {
  // A sheet has another ground than a page.
  page: { token: "var(--slider-ground, var(--bg-main))", fallback: "#fafbfb" },
  slice: { token: "var(--viewer-bg)", fallback: "#e5e5e5" },
  volume: { token: "var(--viewer-volume)", fallback: "#08090b" },
  pending: { token: "var(--viewer-pending)", fallback: "#c3c5c7" },
  lines: { token: "var(--viewer-crosshair)", fallback: "#73dfff" },
};

/** The colours as they are at an element of the page. */
const colorsAt = (element: HTMLElement): Surface["colors"] => {
  const probe = document.createElement("i");
  probe.hidden = true;
  // A contrast theme would put one colour of its own in the place of all of them.
  probe.style.setProperty("forced-color-adjust", "none");
  element.append(probe);
  const colorOf = ({ token, fallback }: { token: string; fallback: string }) => {
    probe.style.color = token;
    const parts = /^rgba?\((\d+),? (\d+),? (\d+)/.exec(getComputedStyle(probe).color);
    if (!parts) return fallback;
    const hex = parts.slice(1, 4).map((part) => Number(part).toString(16).padStart(2, "0"));
    return `#${hex.join("")}`;
  };
  const colors = Object.fromEntries(
    Object.entries(COLORS).map(([name, color]) => [name, colorOf(color)]),
  ) as unknown as Surface["colors"];
  probe.remove();
  return colors;
};

/** A length in pixels of the screen. The browser counts them itself, as only it knows how it
 * rounds. While it imitates another screen it counts those of the real one, which are of no use.
 * Safari does not count. It puts both ends on whole pixels. */
const inPixels = (start: number, length: number, counted: number | undefined): number => {
  const ratio = window.devicePixelRatio;
  if (counted !== undefined && Math.abs(counted - length * ratio) < 1) return counted;
  return pixelAt(start + length, ratio) - pixelAt(start, ratio);
};

export interface SurfaceWatch {
  /** Tells at once, for when something beside the pictures has come or gone. Without this it is
   * told before the browser paints, which is too late for a picture that is on its way. */
  measure(): void;
  stop(): void;
}

/** Tells what the pictures are drawn to, now and whenever that changes. */
export const followSurface = (
  element: HTMLElement,
  onChange: (surface: Surface) => void,
): SurfaceWatch => {
  let size: { width: number; height: number; device: Vec2 } | null = null;
  let colors = colorsAt(element);
  const tell = () => {
    if (size) onChange({ ...size, pixelRatio: window.devicePixelRatio, colors });
  };
  const take = ({ width, height }: DOMRectReadOnly, counted?: ResizeObserverSize) => {
    const { left, top } = element.getBoundingClientRect();
    const device: Vec2 = [
      inPixels(left, width, counted?.inlineSize),
      inPixels(top, height, counted?.blockSize),
    ];
    size = { width, height, device };
    tell();
  };
  const observer = new ResizeObserver((entries) => {
    const entry = entries[entries.length - 1];
    take(entry.contentRect, entry.devicePixelContentBoxSize?.[0]);
  });
  const observe = () => {
    observer.disconnect();
    try {
      observer.observe(element, { box: "device-pixel-content-box" });
    } catch {
      // Safari does not count in pixels of the screen.
      observer.observe(element);
    }
  };

  // The window has moved to another screen, or the page was zoomed.
  let resolution: MediaQueryList | null = null;
  const onResolution = () => {
    resolution?.removeEventListener("change", onResolution);
    resolution = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    resolution.addEventListener("change", onResolution);
    observe();
  };
  onResolution();

  const stopTheme = observeViewerTheme(() => {
    colors = colorsAt(element);
    tell();
  });
  return {
    measure() {
      take(element.getBoundingClientRect());
      // The browser has the last word.
      observe();
    },
    stop() {
      observer.disconnect();
      resolution?.removeEventListener("change", onResolution);
      stopTheme();
    },
  };
};
