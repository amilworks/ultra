import { readFileSync } from "node:fs";
import path from "node:path";
import { createElement } from "react";

import { render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AppSettingsDialog } from "@/components/AppSettingsDialog";
import { tokenValue } from "@/test/cssTokens";

const readSource = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const stylesSource = readSource("src/styles.css");
const typographySource = readSource("src/typography.css");
const heatmapSource = readSource("src/components/TokenActivityHeatmap.tsx");
/** The four steps after nothing, in order. */
const heatmapSteps = [...heatmapSource.matchAll(/bg-\((--chart-seq-\d)\)/g)].map((match) => match[1]);

const escapeRegExp = (value: string): string =>
  value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const blockBody = (source: string, selector: string, requiredText?: string): string => {
  const selectorMatches = [
    ...source.matchAll(new RegExp(`^${escapeRegExp(selector)}\\s*\\{`, "gm")),
  ];
  for (const selectorMatch of selectorMatches) {
    const selectorStart = selectorMatch.index;
    const bodyStart = source.indexOf("{", selectorStart);
    const bodyEnd = source.indexOf("}", bodyStart);
    const body = source.slice(bodyStart + 1, bodyEnd);
    if (!requiredText || body.includes(requiredText)) {
      return body;
    }
  }
  throw new Error(
    `Missing CSS selector ${selector}${requiredText ? ` containing ${requiredText}` : ""}`
  );
};

const groupedBlockBody = (source: string, selectorAnchor: string): string => {
  const selectorMatch = new RegExp(`^${escapeRegExp(selectorAnchor)}`, "m").exec(source);
  expect(selectorMatch, `Missing CSS selector anchor ${selectorAnchor}`).not.toBeNull();
  const selectorStart = selectorMatch?.index ?? -1;
  const bodyStart = source.indexOf("{", selectorStart);
  const bodyEnd = source.indexOf("}", bodyStart);
  return source.slice(bodyStart + 1, bodyEnd);
};

const variables = (body: string): Map<string, string> =>
  new Map(
    [...body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)].map((match) => [
      match[1],
      match[2].trim().toLowerCase(),
    ])
  );

const relativeLuminance = (hex: string): number => {
  const channels = hex
    .replace("#", "")
    .match(/.{2}/g)
    ?.map((channel) => Number.parseInt(channel, 16) / 255)
    .map((channel) =>
      channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4
    );
  if (!channels || channels.length !== 3) {
    throw new Error(`Expected a six-digit hex color, received ${hex}`);
  }
  return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
};

const contrastRatio = (foreground: string, background: string): number => {
  const foregroundLuminance = relativeLuminance(foreground);
  const backgroundLuminance = relativeLuminance(background);
  return (
    (Math.max(foregroundLuminance, backgroundLuminance) + 0.05) /
    (Math.min(foregroundLuminance, backgroundLuminance) + 0.05)
  );
};

const resolved = (theme: "light" | "dark", names: string[]): Record<string, string | undefined> =>
  Object.fromEntries(names.map((name) => [name, tokenValue(theme, name)]));
const typographyLightTokens = variables(blockBody(typographySource, ":root"));
const typographyDarkTokens = new Map([
  ...typographyLightTokens,
  ...variables(blockBody(typographySource, ".dark")),
]);

describe("Ultra monochrome identity contract", () => {
  it("defines exact monochrome identity tokens, with no colour kept for announcements", () => {
    // Meridian Drift. Identity is still monochrome — the heatmap is now the
    // magnitude ladder run in reverse (m4 -> m1, quiet to loud), so density
    // reads as brightness on the same scale the rest of the hierarchy uses,
    // rather than as a second set of greys.
    const light = {
      "--account-avatar-fill": "#171b1d",
      "--account-avatar-foreground": "#ffffff",
      "--status-success": "#047857",
    };
    expect(resolved("light", Object.keys(light))).toEqual(light);
    // Night runs the charcoal ladder the same way (m4 -> m1).
    const night = {
      "--account-avatar-fill": "#ebeced",
      "--account-avatar-foreground": "#1c1e21",
      "--status-success": "#7db78f",
    };
    expect(resolved("dark", Object.keys(night))).toEqual(night);
    // The launch blue left with the panel it was made for. Announcements are a
    // Notice, in ink, and nothing may bring a second product colour back.
    expect(stylesSource).not.toMatch(/--ultra-launch|#1994ff|#006fd6/i);
    expect(stylesSource).not.toMatch(/--ultra-accent-/);
  });

  it("preserves the chart palette while identity stops borrowing chart colors", () => {
    expect(tokenValue("light", "--chart-2")).toBe("#c14701");
    expect(tokenValue("dark", "--chart-2")).toBe("#e66933");
    expect(stylesSource).not.toMatch(/--chart-\d\s*:/);
    const avatarRules = groupedBlockBody(
      stylesSource,
      '.app-sidebar-account-avatar [data-slot="avatar-fallback"],'
    );
    expect(avatarRules).not.toContain("var(--chart-2)");
    expect(avatarRules).toContain("background: var(--account-avatar-fill)");
    expect(avatarRules).toContain("color: var(--account-avatar-foreground)");

    // Token activity is an amount, so it takes the ramp for amounts and no series colour.
    expect(heatmapSource).not.toMatch(/--chart-\d\)|\bchart-\d\b/);
    expect(heatmapSteps).toHaveLength(4);
    expect(stylesSource).not.toContain("--activity-heatmap-");
  });

  it("meets avatar contrast and strict heatmap luminance requirements", () => {
    expect(
      contrastRatio(
        tokenValue("light", "--account-avatar-foreground") ?? "",
        tokenValue("light", "--account-avatar-fill") ?? ""
      )
    ).toBeGreaterThanOrEqual(4.5);
    expect(
      contrastRatio(
        tokenValue("dark", "--account-avatar-foreground") ?? "",
        tokenValue("dark", "--account-avatar-fill") ?? ""
      )
    ).toBeGreaterThanOrEqual(4.5);

    const lightLuminance = heatmapSteps.map((step) => relativeLuminance(tokenValue("light", step) ?? ""));
    const darkLuminance = heatmapSteps.map((step) => relativeLuminance(tokenValue("dark", step) ?? ""));
    expect(
      lightLuminance.every(
        (value, index) => index === 0 || value < lightLuminance[index - 1]
      )
    ).toBe(true);
    expect(
      darkLuminance.every(
        (value, index) => index === 0 || value > darkLuminance[index - 1]
      )
    ).toBe(true);
    expect(
      contrastRatio(tokenValue("light", heatmapSteps[3]) ?? "", "#ffffff")
    ).toBeGreaterThanOrEqual(3);
    expect(
      contrastRatio(tokenValue("dark", heatmapSteps[3]) ?? "", tokenValue("dark", "--bg-raised") ?? "")
    ).toBeGreaterThanOrEqual(3);
  });

  it("preserves success, warning, danger, and scientific color boundaries", () => {
    expect(tokenValue("light", "--status-success")).toBe("#047857");
    expect(tokenValue("dark", "--status-success")).toBe("#7db78f");
    // A linked account is the usual state of things: it says so in words, and borrows no colour.
    const settingsSource = readFileSync(
      path.join(process.cwd(), "src/components/AppSettingsDialog.tsx"),
      "utf8"
    );
    expect(settingsSource).toContain('name="BisQue account linked"');
    expect(settingsSource).not.toMatch(/--chart-|status-success|emerald|green/);
    expect(stylesSource).not.toMatch(/\.app-settings-bisque/);

    expect(tokenValue("light", "--danger")).toBe("#c62828");
    // Destructive IS danger in both themes, so a destructive control and an
    // error line can never disagree.
    expect(tokenValue("light", "--destructive")).toBe(tokenValue("light", "--danger"));
    expect(tokenValue("dark", "--destructive")).toBe(tokenValue("dark", "--danger"));
    expect(tokenValue("dark", "--danger")).toBe("#d5766f");
    // Admin reports state with Status, so no state there borrows a series colour, and no series a state's.
    for (const file of ["AdminConsole", "AdminOperations", "AdminPlatformValue", "AdminUsers", "AdminParts"]) {
      const source = readSource(`src/components/${file}.tsx`);
      expect(source, file).not.toMatch(/--(?:status-success|danger|warn|live|done)\b/);
      expect(source, file).not.toMatch(/\b(?:bg|text|border)-(?:emerald|amber|sky|rose|red|green)-\d/);
    }
    expect(stylesSource).not.toMatch(/^\s*\.admin-/m);

    const syntax = ["--tv-string", "--tv-number", "--tv-bool", "--tv-link"];
    expect(resolved("light", syntax)).toEqual({
      "--tv-string": "#0f6e56",
      "--tv-number": "#185fa5",
      "--tv-bool": "#993c1d",
      "--tv-link": "#185fa5",
    });
    expect(resolved("dark", syntax)).toEqual({
      "--tv-string": "#5dcaa5",
      "--tv-number": "#85b7eb",
      "--tv-bool": "#f0997b",
      "--tv-link": "#85b7eb",
    });
  });

  it("preserves representative chart-2 data-series consumers", () => {
    for (const relativePath of [
      "src/components/AdminOperations.tsx",
    ]) {
      expect(readSource(relativePath), relativePath).toContain('color: "var(--chart-2)"');
    }
    // One series alone is always the first colour, and every HDF5 chart draws one.
    for (const relativePath of [
      "src/components/viewer/hdf5/MaterialsHdf5Dashboard.tsx",
      "src/components/viewer/hdf5/Hdf5DatasetPreview.tsx",
    ]) {
      const charts = readSource(relativePath);
      expect(charts, relativePath).toContain('color: "var(--chart-1)"');
      expect(charts, relativePath).not.toMatch(/var\(--chart-[2-9]\)/);
    }
    // One series alone is always the first colour.
    const platformValue = readSource("src/components/AdminPlatformValue.tsx");
    expect(platformValue).toContain('color: "var(--chart-1)"');
    expect(platformValue).not.toContain("var(--chart-2)");
    expect(readSource("src/features/chat/chart-spec.ts")).toContain(
      "return `var(--chart-${n})`"
    );
  });

  it("uses accessible monochrome context and emphasis in every wordmark theme", () => {
    // Meridian ladder rungs, solved against the sidebar ground the wordmark
    // sits on: emphasis = m0, context = m1. Dark emphasis must never exceed
    // body ink — the old #f5f5f5 was the brightest text in Night.
    expect(Object.fromEntries(typographyLightTokens)).toMatchObject({
      "--brand-wordmark-context-light": "#424547",
      "--brand-wordmark-emphasis-light": "#171b1d",
      "--brand-wordmark-context-dark": "#b3b4b5",
      "--brand-wordmark-emphasis-dark": "#ebeced",
      "--brand-wordmark-context": "var(--brand-wordmark-context-light)",
      "--brand-wordmark-emphasis": "var(--brand-wordmark-emphasis-light)",
    });
    expect(typographyDarkTokens.get("--brand-wordmark-context")).toBe(
      "var(--brand-wordmark-context-dark)"
    );
    expect(typographyDarkTokens.get("--brand-wordmark-emphasis")).toBe(
      "var(--brand-wordmark-emphasis-dark)"
    );

    // Measured on the grounds the wordmark actually sits on — the sidebar in
    // each theme — not on pure white/black, which the wordmark never touches.
    for (const color of ["#424547", "#171b1d"]) {
      expect(contrastRatio(color, "#f2f3f3")).toBeGreaterThanOrEqual(4.5);
    }
    for (const color of ["#b3b4b5", "#ebeced"]) {
      expect(contrastRatio(color, "#212326")).toBeGreaterThanOrEqual(4.5);
    }
    expect(typographyLightTokens.get("--brand-wordmark-context-light")).not.toBe(
      typographyLightTokens.get("--brand-wordmark-emphasis-light")
    );
    expect(typographyLightTokens.get("--brand-wordmark-context-dark")).not.toBe(
      typographyLightTokens.get("--brand-wordmark-emphasis-dark")
    );

    const bisqueRules = blockBody(typographySource, ".brand-wordmark__bisque");
    expect(bisqueRules).toContain("color: var(--brand-wordmark-context)");
    expect(bisqueRules).toContain("font-weight: 400");
    const ultraRules = blockBody(typographySource, ".brand-wordmark__ultra");
    expect(ultraRules).toContain("color: var(--brand-wordmark-emphasis)");
    expect(ultraRules).toContain("font-weight: 500");

    const authRules = blockBody(typographySource, ".auth-screen-logo");
    expect(authRules).toContain(
      "--brand-wordmark-context: var(--brand-wordmark-context-dark)"
    );
    expect(authRules).toContain(
      "--brand-wordmark-emphasis: var(--brand-wordmark-emphasis-dark)"
    );
    expect(typographySource).not.toContain("--brand-wordmark-accent");
  });
});

describe("Settings responsive layout contract", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("wraps the linked BisQue row before it can overflow a narrow dialog", () => {
    vi.stubGlobal(
      "matchMedia",
      vi.fn(() => ({ addEventListener: vi.fn(), removeEventListener: vi.fn() }))
    );
    const authUser = "a.very.long.account.name.without.a.space@imaging.example.edu";
    render(
      createElement(AppSettingsDialog, {
        open: true,
        onOpenChange: vi.fn(),
        initialTab: "bisque",
        authUser,
        authMode: "workos",
        authIsAdmin: false,
        bisqueCredentialsLinked: true,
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
    const row = screen
      .getByText("BisQue account linked")
      .closest<HTMLElement>('[data-slot="setting-row"]') as HTMLElement;

    // On a phone the buttons take a line of their own.
    expect(row).toHaveClass("flex", "max-md:flex-col", "max-md:items-stretch");

    // Beside them the words give way, and break anywhere: an account name has no spaces.
    const copy = within(row).getByText(new RegExp(authUser)).parentElement;
    expect(copy).toHaveClass("min-w-0", "[overflow-wrap:anywhere]");
    expect(copy?.parentElement).toHaveClass("min-w-0");

    const actions = within(row).getByRole("button", { name: "Unlink account" }).parentElement;
    expect(actions).toHaveClass("shrink-0");
    expect(within(row).getByRole("link", { name: "Open BisQue" }).parentElement).toBe(actions);
  });
});
