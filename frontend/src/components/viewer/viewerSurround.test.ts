import { afterEach, describe, expect, it, vi } from "vitest";

import { observeViewerTheme, resolveViewerSurround, viewerSurroundCss } from "./viewerSurround";

const addedStyles: HTMLStyleElement[] = [];

const themeStyle = () => {
  const style = document.createElement("style");
  style.textContent = ":root { --viewer-bg: #e5e5e5; } :root.dark { --viewer-bg: #08090b; }";
  document.head.appendChild(style);
  addedStyles.push(style);
  return style;
};

afterEach(() => {
  addedStyles.splice(0).forEach((style) => style.remove());
  document.documentElement.classList.remove("dark");
  document.documentElement.style.removeProperty("--viewer-bg");
});

describe("viewer surround", () => {
  it("reads the inherited --viewer-bg for both themes", () => {
    themeStyle();
    const element = document.createElement("div");
    document.body.appendChild(element);

    expect(resolveViewerSurround(element, 0x05070a)).toBe(0xe5e5e5);
    document.documentElement.classList.add("dark");
    expect(resolveViewerSurround(element, 0x05070a)).toBe(0x08090b);
    element.remove();
  });

  it("parses short hex and rgb() forms, and falls back when the token is unusable", () => {
    const element = document.createElement("div");
    document.body.appendChild(element);

    expect(resolveViewerSurround(element, 0x05070a)).toBe(0x05070a);
    document.documentElement.style.setProperty("--viewer-bg", "#abc");
    expect(resolveViewerSurround(element, 0x05070a)).toBe(0xaabbcc);
    document.documentElement.style.setProperty("--viewer-bg", "rgb(8, 9, 11)");
    expect(resolveViewerSurround(element, 0x05070a)).toBe(0x08090b);
    document.documentElement.style.setProperty("--viewer-bg", "color-mix(in oklab, black, white)");
    expect(resolveViewerSurround(element, 0xf5f2eb)).toBe(0xf5f2eb);
    expect(resolveViewerSurround(null, 0xf5f2eb)).toBe(0xf5f2eb);
    element.remove();
  });

  it("formats the colour for a 2D canvas fill", () => {
    expect(viewerSurroundCss(0x08090b)).toBe("#08090b");
    expect(viewerSurroundCss(0xe5e5e5)).toBe("#e5e5e5");
  });

  it("reports theme switches on the root element", async () => {
    const onChange = vi.fn();
    const stop = observeViewerTheme(onChange);

    document.documentElement.classList.add("dark");
    await Promise.resolve();
    expect(onChange).toHaveBeenCalledTimes(1);

    stop();
    document.documentElement.classList.remove("dark");
    await Promise.resolve();
    expect(onChange).toHaveBeenCalledTimes(1);
  });
});
