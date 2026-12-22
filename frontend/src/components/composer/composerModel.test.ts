import { afterEach, describe, expect, it, vi } from "vitest";

import {
  clampMentionAnchor,
  composerPlaceholder,
  deriveComposerStage,
  textTakesFocusBack,
} from "./composerModel";

const quiet = {
  running: false,
  focused: false,
  hasText: false,
  hasTokens: false,
  hasFiles: false,
  hasWorkflow: false,
  menuOpen: false,
  welcomeStage: false,
};

describe("deriveComposerStage", () => {
  it("rests only when nothing is happening", () => {
    expect(deriveComposerStage(quiet)).toBe("rest");
  });
  it("composes on focus, content, files, a workflow, an open menu, or the welcome stage", () => {
    for (const key of ["focused", "hasText", "hasTokens", "hasFiles", "hasWorkflow", "menuOpen", "welcomeStage"] as const) {
      expect(deriveComposerStage({ ...quiet, [key]: true })).toBe("composing");
    }
  });
  it("running outranks everything", () => {
    expect(deriveComposerStage({ ...quiet, running: true, focused: true })).toBe("running");
  });
});

describe("composerPlaceholder", () => {
  const base = { welcomeStage: false, readMode: false, running: false, hasTokens: false, hasFiles: false, phone: false };
  it("keeps the same simple invitation on desktop, phone, and the welcome stage", () => {
    expect(composerPlaceholder(base)).toBe("Ask Ultra…");
    expect(composerPlaceholder({ ...base, phone: true })).toBe("Ask Ultra…");
    expect(composerPlaceholder({ ...base, welcomeStage: true })).toBe("Ask Ultra…");
  });
  it("names what still works while collapsed, and what a run accepts", () => {
    expect(composerPlaceholder({ ...base, readMode: true })).toBe("Just start typing");
    expect(composerPlaceholder({ ...base, running: true, readMode: true })).toBe("Steer this run, or queue for after");
  });
  it("keeps the invitation with files, and has no words for loading", () => {
    expect(composerPlaceholder({ ...base, hasTokens: true })).toBe("Ask Ultra…");
    expect(composerPlaceholder({ ...base, hasFiles: true })).toBe("Ask Ultra…");
    // The transcript says that a chat is loading. The invitation never changes under it.
    expect(composerPlaceholder.toString()).not.toMatch(/loading/i);
  });
});

describe("clampMentionAnchor", () => {
  it("keeps the picker inside the surface", () => {
    expect(clampMentionAnchor(900, 1000)).toBe(560);
    expect(clampMentionAnchor(-4, 1000)).toBe(0);
    expect(clampMentionAnchor(100, 300)).toBe(0);
  });
});

describe("textTakesFocusBack", () => {
  afterEach(() => {
    delete document.documentElement.dataset.focusSource;
    vi.unstubAllGlobals();
  });

  it("leaves the keyboard of a touch screen down after a tap, however wide the screen is", () => {
    const pointer = (kind: "coarse" | "fine") =>
      vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === `(pointer: ${kind})` }));
    document.documentElement.dataset.focusSource = "pointer";
    pointer("coarse");
    expect(textTakesFocusBack()).toBe(false);
    pointer("fine");
    expect(textTakesFocusBack()).toBe(true);
    document.documentElement.dataset.focusSource = "keyboard";
    pointer("coarse");
    expect(textTakesFocusBack()).toBe(true);
  });
});
