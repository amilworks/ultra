import { afterEach, describe, expect, it } from "vitest";

import { hasBlockingOverlay, hasOverlayOverSidebar, isTextWithItsOwnShortcuts } from "./shortcutScope";

const draw = (html: string): Element => {
  document.body.innerHTML = html;
  return document.body.firstElementChild!;
};

afterEach(() => {
  document.body.innerHTML = "";
  document.body.removeAttribute("data-scroll-locked");
});

describe("hasBlockingOverlay", () => {
  it.each([
    '<div role="dialog" data-state="open"></div>',
    '<div role="alertdialog" data-state="open"></div>',
    '<div role="menu" data-state="open"></div>',
    '<div data-slot="popover-content" data-state="open"></div>',
  ])("stands down behind %s", (html) => {
    draw(html);
    expect(hasBlockingOverlay()).toBe(true);
    draw(html.replace("open", "closed"));
    expect(hasBlockingOverlay()).toBe(false);
  });

  it("stands down while a modal layer holds the page still", () => {
    document.body.setAttribute("data-scroll-locked", "1");
    expect(hasBlockingOverlay()).toBe(true);
  });
});

describe("hasOverlayOverSidebar", () => {
  it("does not count the phone's drawer, only what lies over it", () => {
    draw('<div role="dialog" data-slot="sidebar" data-state="open"></div>');
    expect(hasOverlayOverSidebar()).toBe(false);
    draw(
      '<div><div role="dialog" data-slot="sidebar" data-state="open"></div><div role="menu" data-state="open"></div></div>'
    );
    expect(hasOverlayOverSidebar()).toBe(true);
  });
});

describe("isTextWithItsOwnShortcuts", () => {
  it("leaves every field alone but the composer", () => {
    expect(isTextWithItsOwnShortcuts(draw("<input />"))).toBe(true);
    expect(isTextWithItsOwnShortcuts(draw("<textarea></textarea>"))).toBe(true);
    expect(isTextWithItsOwnShortcuts(draw('<div contenteditable="true" class="notes"></div>'))).toBe(true);
    expect(
      isTextWithItsOwnShortcuts(draw('<div contenteditable="true" class="ProseMirror composer-editor"></div>'))
    ).toBe(false);
    expect(isTextWithItsOwnShortcuts(draw("<button></button>"))).toBe(false);
    expect(isTextWithItsOwnShortcuts(null)).toBe(false);
  });
});
