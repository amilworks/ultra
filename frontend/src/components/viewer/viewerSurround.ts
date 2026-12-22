// The neutral surround (--viewer-bg) an image plane floats on. The WebGL canvases
// clear to it so letterboxed space matches the chrome around it in both themes;
// the literal each canvas cleared to before stays the fallback when the token is
// absent or unreadable.

const HEX_COLOR = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i;
const RGB_COLOR = /^rgba?\(\s*(\d{1,3})(?:\s*,\s*|\s+)(\d{1,3})(?:\s*,\s*|\s+)(\d{1,3})/i;

/** The effective --viewer-bg at `element`, as a 0xRRGGBB number. */
export const resolveViewerSurround = (element: Element | null | undefined, fallback: number): number => {
  if (!element || typeof window === "undefined" || typeof window.getComputedStyle !== "function") {
    return fallback;
  }
  const value = window.getComputedStyle(element).getPropertyValue("--viewer-bg").trim();
  const hex = HEX_COLOR.exec(value);
  if (hex) {
    const digits =
      hex[1].length === 3
        ? hex[1]
            .split("")
            .map((digit) => digit + digit)
            .join("")
        : hex[1];
    return Number.parseInt(digits, 16);
  }
  const rgb = RGB_COLOR.exec(value);
  if (rgb) {
    const [red, green, blue] = rgb.slice(1, 4).map((channel) => Math.min(255, Number(channel)));
    return (red << 16) | (green << 8) | blue;
  }
  return fallback;
};

export const viewerSurroundCss = (color: number): string => `#${color.toString(16).padStart(6, "0")}`;

/** Calls `onChange` when the app switches theme (it toggles `.dark` / data-theme on <html>). */
export const observeViewerTheme = (onChange: () => void): (() => void) => {
  if (typeof MutationObserver === "undefined" || typeof document === "undefined") {
    return () => {};
  }
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });
  return () => observer.disconnect();
};
