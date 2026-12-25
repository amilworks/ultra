import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { installFocusSource, isTextEntry } from "./focusSource";

const key = (init: KeyboardEventInit) =>
  window.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, ...init }));
const pointer = () => window.dispatchEvent(new Event("pointerdown", { bubbles: true }));
const source = () => document.documentElement.dataset.focusSource;

describe("focusSource", () => {
  let uninstall: () => void;

  beforeEach(() => {
    uninstall = installFocusSource();
  });

  afterEach(() => {
    uninstall();
    document.body.innerHTML = "";
  });

  it("starts calm, as pointer, until someone navigates", () => {
    expect(source()).toBe("pointer");
  });

  it("switches to keyboard on Tab and back to pointer on any press", () => {
    key({ key: "Tab" });
    expect(source()).toBe("keyboard");
    pointer();
    expect(source()).toBe("pointer");
    key({ key: "Tab", shiftKey: true });
    expect(source()).toBe("keyboard");
  });

  it("counts arrows, Enter and Escape as navigation outside a text field", () => {
    const button = document.createElement("button");
    document.body.append(button);
    button.focus();
    for (const name of ["ArrowDown", "Enter", "Escape", " "]) {
      pointer();
      key({ key: name });
      expect(source(), name).toBe("keyboard");
    }
  });

  it("leaves a clicked field calm while the person types and moves the caret in it", () => {
    const input = document.createElement("input");
    document.body.append(input);
    input.focus();
    pointer();
    for (const name of ["a", "ArrowLeft", "Enter", "Escape", "Home"]) {
      key({ key: name });
      expect(source(), name).toBe("pointer");
    }
  });

  it("ignores shortcuts held with a modifier", () => {
    key({ key: "Tab", metaKey: true });
    key({ key: "Tab", ctrlKey: true });
    key({ key: "Tab", altKey: true });
    key({ key: "ArrowDown", metaKey: true });
    expect(source()).toBe("pointer");
  });

  it("removes its attribute and listeners when uninstalled", () => {
    uninstall();
    expect(source()).toBeUndefined();
    key({ key: "Tab" });
    expect(source()).toBeUndefined();
    uninstall = installFocusSource();
  });
});

describe("isTextEntry", () => {
  it("treats text inputs, textareas and contenteditable as text entry, and controls as not", () => {
    const make = (html: string) => {
      document.body.innerHTML = html;
      return document.body.firstElementChild;
    };
    expect(isTextEntry(make('<input type="text">'))).toBe(true);
    expect(isTextEntry(make('<input type="search">'))).toBe(true);
    expect(isTextEntry(make("<textarea></textarea>"))).toBe(true);
    expect(isTextEntry(make('<div contenteditable="true"><p>x</p></div>')?.firstElementChild ?? null)).toBe(true);
    expect(isTextEntry(make('<input type="checkbox">'))).toBe(false);
    expect(isTextEntry(make('<input type="range">'))).toBe(false);
    expect(isTextEntry(make("<button></button>"))).toBe(false);
    expect(isTextEntry(make('<div contenteditable="false"></div>'))).toBe(false);
    expect(isTextEntry(null)).toBe(false);
  });
});
