import { describe, expect, it } from "vitest";

import { isInLayerOverViewer, isTypingTarget, keyToFullscreenAction, nextFullscreen } from "./fullscreenState";

describe("nextFullscreen", () => {
  it("toggles from the current flag", () => {
    expect(nextFullscreen(false, "toggle")).toBe(true);
    expect(nextFullscreen(true, "toggle")).toBe(false);
  });

  it("always resolves to false on exit", () => {
    expect(nextFullscreen(true, "exit")).toBe(false);
    expect(nextFullscreen(false, "exit")).toBe(false);
  });
});

describe("keyToFullscreenAction", () => {
  it("maps F (either case) to toggle", () => {
    expect(keyToFullscreenAction("f", false)).toBe("toggle");
    expect(keyToFullscreenAction("F", false)).toBe("toggle");
  });

  it("maps Escape to exit", () => {
    expect(keyToFullscreenAction("Escape", false)).toBe("exit");
  });

  it("ignores keys while typing in a field", () => {
    expect(keyToFullscreenAction("f", true)).toBeNull();
    expect(keyToFullscreenAction("Escape", true)).toBeNull();
  });

  it("ignores F when a modifier is held (do not hijack browser shortcuts)", () => {
    expect(keyToFullscreenAction("f", false, true)).toBeNull();
  });

  it("ignores unrelated keys", () => {
    expect(keyToFullscreenAction("g", false)).toBeNull();
  });
});

describe("isInLayerOverViewer", () => {
  const viewer = document.createElement("div");
  const within = (role: string, ...children: Element[]) => {
    const layer = document.createElement("div");
    layer.setAttribute("role", role);
    layer.append(...children);
    return layer;
  };

  it("leaves a key to a dialog, a menu or a list that is open over the viewer", () => {
    for (const role of ["dialog", "alertdialog", "menu", "listbox"]) {
      const key = document.createElement("button");
      viewer.replaceChildren(within(role, key));
      expect(isInLayerOverViewer(key, viewer), role).toBe(true);
    }
  });

  it("keeps a key pressed in the viewer, or in the sheet the viewer lies in", () => {
    const picture = document.createElement("div");
    viewer.replaceChildren(picture);
    expect(isInLayerOverViewer(picture, viewer)).toBe(false);
    const close = document.createElement("button");
    within("dialog", close, viewer);
    expect(isInLayerOverViewer(picture, viewer)).toBe(false);
    expect(isInLayerOverViewer(close, viewer)).toBe(false);
    expect(isInLayerOverViewer(null, viewer)).toBe(false);
    const searched = within("listbox", picture);
    searched.setAttribute("cmdk-list", "");
    viewer.replaceChildren(searched);
    expect(isInLayerOverViewer(picture, viewer)).toBe(false);
  });
});

describe("isTypingTarget", () => {
  it("detects input / textarea / select", () => {
    for (const tag of ["input", "textarea", "select"] as const) {
      expect(isTypingTarget(document.createElement(tag))).toBe(true);
    }
  });

  it("is false for non-typing elements", () => {
    expect(isTypingTarget(document.createElement("div"))).toBe(false);
    expect(isTypingTarget(null)).toBe(false);
  });

  it("detects contenteditable", () => {
    const el = document.createElement("div");
    el.setAttribute("contenteditable", "true");
    // jsdom does not derive isContentEditable from the attribute; emulate the DOM.
    Object.defineProperty(el, "isContentEditable", { value: true });
    expect(isTypingTarget(el)).toBe(true);
  });
});
