/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AppSettingsDialog } from "@/components/AppSettingsDialog";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8").replace(
  /\/\*[\s\S]*?\*\//g,
  ""
);

/** The classes on the open section's tab: a row beside the page on a desktop, a strip on a phone. */
const sectionTabClasses = (width: number): string[] => {
  vi.stubGlobal("innerWidth", width);
  vi.stubGlobal(
    "matchMedia",
    vi.fn(() => ({ addEventListener: vi.fn(), removeEventListener: vi.fn() }))
  );
  render(
    createElement(AppSettingsDialog, {
      open: true,
      onOpenChange: vi.fn(),
      authUser: "ada@example.com",
      authMode: "workos",
      authIsAdmin: false,
      bisqueCredentialsLinked: false,
      themePreference: "system",
      bisqueNavLinks: null,
      onThemePreferenceChange: vi.fn(),
      onOpenAdmin: vi.fn(),
      onLogout: vi.fn(),
      onUnlinkBisqueAccount: vi.fn(),
      onLinkBisqueAccount: vi.fn(),
      formatError: String,
    })
  );
  return screen.getByRole("tab", { name: "General" }).className.split(/\s+/);
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Settings section keyboard focus", () => {
  it.each([
    ["rows on a desktop", 1280, 2],
    ["the strip on a phone", 390, 6],
  ])("keeps a visible focus outline inside %s, which would clip an outer one", (_, width, inset) => {
    const classes = sectionTabClasses(width);
    expect(classes).toContain("focus-visible:outline-2");
    expect(classes).toContain("focus-visible:outline-solid");
    const offsets = classes.filter((name) => /^focus-visible:-?outline-offset-/.test(name));
    expect(offsets).toEqual([`focus-visible:-outline-offset-${inset}`]);

    // The base layer gives every such outline its ink.
    expect(stylesSource).toMatch(
      /@layer base \{[\s\S]*?:focus-visible \{\s*outline: 2px solid var\(--ring\);/
    );
  });

  it("draws keyboard focus as the ring alone, never the pointer hover wash", () => {
    // Radix Tabs activates a tab on focus here, so the focused tab is the open
    // one and keeps its fill; only the pointer gets the hover wash.
    const row = sectionTabClasses(1280);
    expect(row).toContain("hover:bg-(--fill-1)");
    expect(row).toContain("data-[state=active]:bg-(--fill-2)");
    expect(row.filter((name) => /focus[\w-]*:.*bg-/.test(name))).toEqual([]);
  });

  it("leaves the tabs to their part: a rule in styles.css would outrank its classes", () => {
    // Under forced colours the classes' own grounds are gone, so one shared rule marks the chosen tab there.
    const forced = stylesSource.match(/\n {2}@media \(forced-colors: active\) \{[\s\S]*?\n {2}\}/)?.[0] ?? "";
    expect(forced).toContain('[data-slot="tabs-trigger"][data-state="active"]');
    expect(stylesSource.replace(forced, "")).not.toMatch(/tabs-(list|trigger)|\[role="tab"\]|app-settings-nav/);
  });
});
