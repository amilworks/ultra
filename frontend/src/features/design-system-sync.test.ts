/// <reference types="node" />

import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { DAY, MOTION, NIGHT, RADIUS, STATE, type MeridianTheme } from "../../design-system/tokens.mjs";

/**
 * styles.css is a copy of design-system/tokens.mjs, and this file holds the
 * copy to the source: every palette, state, radius and motion token, both
 * theme blocks. It also guards the chrome grammar the tokens exist for: one
 * float shadow, fills instead of lifts, floats that settle rather than zoom,
 * and outlines that actually paint.
 */

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const styles = read("src/styles.css");
const stylesNoComments = styles.replace(/\/\*[\s\S]*?\*\//g, "");

const blockFrom = (start: number): string =>
  start === -1 ? "" : styles.slice(start, styles.indexOf("\n}", start));
/** The light `:root` block: the first one in the file. */
const rootBlock = blockFrom(styles.indexOf(":root {"));
/** The Night palette: the last `.dark {` block (earlier ones carry component overrides). */
const nightBlock = blockFrom(styles.lastIndexOf(".dark {"));

const declarations = (block: string): Map<string, string> =>
  new Map(
    [...block.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)].map(
      (match) => [match[1], match[2].replace(/\s+/g, " ").trim().toLowerCase()]
    )
  );
const rootVars = declarations(rootBlock);
const nightVars = declarations(nightBlock);

const normalize = (value: string): string => value.replace(/\s+/g, " ").trim().toLowerCase();

/** A theme's value for a custom property, following `var(--x)` references. */
const resolve = (theme: MeridianTheme, name: string, depth = 0): string | undefined => {
  const raw = (theme === NIGHT ? nightVars.get(name) : undefined) ?? rootVars.get(name);
  const alias = raw?.match(/^var\((--[\w-]+)\)$/);
  return alias && depth < 8 ? resolve(theme, alias[1], depth + 1) : raw;
};
const declared = (theme: MeridianTheme, name: string): string | undefined =>
  (theme === NIGHT ? nightVars.get(name) : undefined) ?? rootVars.get(name);

/** Where each palette key lives in styles.css. */
const PALETTE: Record<Exclude<keyof MeridianTheme, "name">, string> = {
  page: "--bg-page",
  main: "--bg-main",
  raised: "--bg-raised",
  panelStrong: "--bg-panel-strong",
  sunk: "--bg-sunk",
  sidebar: "--sidebar",
  ink0: "--text-main",
  ink1: "--text-secondary",
  ink2: "--text-muted",
  // m3 and m4 are drawn by the activity heatmap, the ladder run in reverse.
  ink3: "--activity-heatmap-2",
  ink4: "--activity-heatmap-1",
  placeholder: "--composer-placeholder",
  line: "--line",
  lineStrong: "--line-strong",
  ring: "--ring",
  selection: "--selection-bg",
  live: "--accent-live",
  success: "--status-success",
  warn: "--status-warn",
  danger: "--danger",
  viewer: "--viewer-bg",
  floatShadow: "--shadow",
  raisedEdge: "--raised-edge",
};

const STATE_VARS: Record<keyof typeof STATE, string> = {
  hoverFill: "--hover-fill",
  activeFill: "--active-fill",
  tonalHover: "--tonal-hover",
  tonalActive: "--tonal-active",
  controlEdge: "--control-edge",
  menuHighlight: "--menu-highlight",
};

const MOTION_VARS: Record<keyof typeof MOTION, string> = {
  ease: "--motion-ease",
  press: "--motion-press",
  hoverIn: "--motion-hover-in",
  color: "--motion-color",
  exit: "--motion-exit",
  tooltip: "--motion-tooltip",
  float: "--motion-float",
  dialog: "--motion-dialog",
  geometry: "--motion-geometry",
  sheet: "--motion-sheet",
  sidebar: "--sidebar-motion-duration",
  floatSettlePx: "--float-settle",
  dialogSettlePx: "--dialog-settle",
};

/** A rule body by its exact selector text (the line that opens the block). */
const rule = (selector: string): string => {
  const start = styles.indexOf(`${selector} {`);
  expect(start, `missing rule: ${selector}`).toBeGreaterThan(-1);
  return styles.slice(start, styles.indexOf("}", start));
};

describe("styles.css follows design-system/tokens.mjs", () => {
  it.each([DAY, NIGHT])("carries the $name palette exactly", (theme) => {
    for (const [key, name] of Object.entries(PALETTE) as [keyof typeof PALETTE, string][]) {
      const expected = normalize(theme[key]);
      // Token values that are themselves references compare as written;
      // literals compare after following the CSS aliases.
      const actual = expected.includes("var(") ? declared(theme, name) : resolve(theme, name);
      expect(actual, `${theme.name} ${key} (${name})`).toBe(expected);
    }
  });

  it("declares the interaction and control values once, for both themes", () => {
    for (const [key, name] of Object.entries(STATE_VARS) as [keyof typeof STATE, string][]) {
      expect(rootVars.get(name), name).toBe(normalize(STATE[key]));
      // Mixed from the theme's own ink: a Night copy would be a second source.
      expect(nightVars.has(name), `${name} redefined for Night`).toBe(false);
    }
  });

  it("declares the radius roles in px", () => {
    for (const [role, px] of Object.entries(RADIUS)) {
      expect(rootVars.get(`--radius-${role}`), role).toBe(`${px}px`);
    }
  });

  it("declares the motion vocabulary, and Tailwind's transitions ride it", () => {
    for (const [key, name] of Object.entries(MOTION_VARS) as [keyof typeof MOTION, string][]) {
      const value = MOTION[key];
      const expected = typeof value === "number" ? `${value}${key.endsWith("Px") ? "px" : "ms"}` : value;
      expect(rootVars.get(name), name).toBe(normalize(expected));
    }
    const theme = styles.slice(styles.indexOf("@theme inline {"));
    expect(theme).toMatch(/--default-transition-duration:\s*var\(--motion-color\);/);
    expect(theme).toMatch(/--default-transition-timing-function:\s*var\(--motion-ease\);/);
  });

  it("wires the shadcn quiet fills to the sunk value in both themes", () => {
    for (const vars of [rootVars, nightVars]) {
      for (const name of ["--secondary", "--muted", "--accent"]) {
        expect(vars.get(name), name).toBe("var(--bg-sunk)");
      }
      expect(vars.get("--border")).toBe("var(--line)");
      expect(vars.get("--input")).toBe("var(--line)");
      expect(vars.get("--destructive")).toBe("var(--danger)");
    }
  });
});

describe("the chrome grammar", () => {
  const FLOATS = [
    "dropdown-menu-content",
    "dropdown-menu-sub-content",
    "context-menu-content",
    "context-menu-sub-content",
    "hover-card-content",
    "select-content",
    "popover-content",
  ];

  it("is a default: it sits in a layer that outranks Tailwind and yields to component CSS", () => {
    const at = styles.indexOf("@layer meridian {");
    expect(at).toBeGreaterThan(styles.indexOf("MERIDIAN · CHROME GRAMMAR"));
    // Everything after the opening brace is inside the layer, to the end of file.
    expect(styles.trimEnd().endsWith("}")).toBe(true);
    expect(styles.slice(at)).toContain("@keyframes ui-float-in");
    // The composer keeps its instant menus because the grammar cannot outrank it.
    expect(styles.slice(0, at)).toMatch(
      /\.composer-control-menu\[data-slot="dropdown-menu-content"\]\s*\{[^}]*animation: none;/
    );
  });

  it("gives every float the one shadow, and nothing else a shadow of its own", () => {
    const grammar = styles.slice(styles.indexOf("MERIDIAN · CHROME GRAMMAR"));
    const floats = grammar.slice(0, grammar.indexOf("}"));
    for (const slot of FLOATS) {
      expect(floats, slot).toContain(`[data-slot="${slot}"]`);
    }
    expect(floats).toMatch(/box-shadow: var\(--shadow\);/);
    expect(grammar).toMatch(
      /\[data-slot="dialog-content"\],\s*\[data-slot="alert-dialog-content"\]\s*\{[^}]*box-shadow: var\(--shadow\);/
    );
    // Ratchet. Ad-hoc drop shadows that remain sit on imagery in the viewer,
    // in the auth hero and on the launch notice; new chrome takes --shadow.
    const drops = [...stylesNoComments.matchAll(/box-shadow:\s*([^;]+);/g)]
      .map((match) => match[1].replace(/\s+/g, " ").trim())
      .filter((value) => /\b\d+(px|rem) \d+(px|rem) \d+(px|rem)/.test(value))
      .filter((value) => !/^0 0 0 [\d.]+(px|rem)/.test(value) || value.includes(","))
      .filter((value) => !value.startsWith("inset"));
    expect(drops.length).toBeLessThanOrEqual(15);
    expect(styles).not.toContain("--shadow-raised");
  });

  it("answers hover with a fill: no surface lifts or scales under the pointer", () => {
    // Only rules whose SUBJECT is hovered: an authored icon moving inside a
    // hovered button (the folder that opens) is a glyph animation, not a lift.
    const subjectHovered = (selectorList: string): boolean =>
      selectorList
        .split(/,(?![^()]*\))/)
        .some((selector) => {
          const compounds = selector.trim().split(/\s+(?![^()]*\))|\s*[>+~]\s*/);
          return compounds[compounds.length - 1].includes(":hover");
        });
    const lifts = [...stylesNoComments.matchAll(/([^{}]*:hover[^{}]*)\{([^{}]*)\}/g)]
      .filter(([, selector]) => subjectHovered(selector))
      .filter(([, , body]) => /transform:\s*(translate|scale)|translate:\s*0 -|scale:\s*1\.\d/.test(body))
      .map(([, selector]) => selector.trim());
    expect(lifts).toEqual([]);
  });

  it("settles floats into place instead of zooming them, and leaves by opacity", () => {
    expect(styles).toMatch(
      /@keyframes ui-float-in \{\s*from \{\s*opacity: 0;\s*transform: translate\(var\(--float-dx, 0px\), var\(--float-dy, 0px\)\);/
    );
    expect(styles).toMatch(/@keyframes ui-float-out \{\s*from \{\s*opacity: 1;\s*\}\s*to \{\s*opacity: 0;\s*\}\s*\}/);
    expect(styles).toMatch(/animation: ui-float-in var\(--motion-float\) var\(--motion-ease\) both;/);
    expect(styles).toMatch(/animation: ui-float-out var\(--motion-exit\) var\(--motion-ease\) both;/);
    // The mobile sidebar is a sheet under another slot name; it slides too.
    expect(styles).toMatch(
      /:is\(\[data-slot="sheet-content"\], \[data-slot="sidebar"\]\[data-mobile="true"\]\)\[data-side="left"\]\[data-state="open"\]/
    );
    const reduced = styles.slice(styles.indexOf("/* Floats appear in place; leaving is instant. */"));
    for (const slot of [...FLOATS, "tooltip-content", "dialog-content", "sheet-content"]) {
      expect(reduced.slice(0, reduced.indexOf("animation: none")), slot).toContain(`[data-slot="${slot}"]`);
    }
  });

  it("promotes muted ink on a highlighted row so detail text keeps AA", () => {
    expect(styles).toMatch(
      /\[cmdk-item\]\s*\):is\(\[data-highlighted\], \[data-selected="true"\], \[aria-selected="true"\]\) \{\s*--text-muted: var\(--text-secondary\);[^}]*--muted-foreground: var\(--text-muted\);\s*--composer-muted: var\(--text-muted\);/
    );
  });

  it("routes radii through the role tokens and holds the off-scale legacy", () => {
    // A literal on the role scale is a token nobody used.
    expect(stylesNoComments).not.toMatch(/border-radius:\s*(4|8|10|12|16|20|999)px;/);
    const offScale = [...stylesNoComments.matchAll(/border-radius:\s*[\d.]+(px|rem)\b/g)];
    expect(offScale.length).toBeLessThanOrEqual(86);
  });

  it("keeps keyboard focus at the ring ink, never a faded mix", () => {
    expect(stylesNoComments).not.toMatch(
      /:focus-visible[^{]*\{[^}]*outline:\s*2px solid color-mix\(in oklab, var\(--(foreground|text-main|brand|ring)\) \d+%, transparent\)/
    );
    expect(rule(".chat-find-bar:focus-within")).toContain("border-color: var(--ring)");
  });
});

describe("the focus grammar", () => {
  const tsxSources = (dir: string): string[] =>
    readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) return tsxSources(full);
      return entry.name.endsWith(".tsx") && !entry.name.includes(".test.") ? [full] : [];
    });
  const components = tsxSources(path.join(process.cwd(), "src")).map(
    (file) => [path.relative(process.cwd(), file), readFileSync(file, "utf8")] as const
  );
  const focusRules = [...stylesNoComments.matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .map(([, selector, body]) => ({ selector: selector.replace(/\s+/g, " ").trim(), body }))
    .filter(({ selector }) => /:focus(-visible|-within)?\b/.test(selector));

  it("draws every focus ring as the one ring: 2px of ring ink, 2px off or inset", () => {
    const RING_INKS = ["var(--ring)", "var(--sidebar-ring)", "var(--composer-focus)"];
    // The two grounds ring ink cannot read on: glass over imagery, and the
    // launch notice's own colour.
    const ON_COLOUR = ["currentColor", "var(--ultra-launch-foreground)"];
    expect(focusRules.length).toBeGreaterThan(50);
    for (const { selector, body } of focusRules) {
      const outline = body.match(/(?:^|;|\s)outline:\s*([^;]+);/)?.[1].trim();
      if (outline && outline !== "none") {
        const [width, style, ...color] = outline.split(/\s+/);
        expect(`${width} ${style}`, selector).toBe("2px solid");
        expect([...RING_INKS, ...ON_COLOUR], selector).toContain(color.join(" "));
      }
      const offset = body.match(/outline-offset:\s*([^;]+);/)?.[1].trim();
      if (offset !== undefined) {
        expect(["2px", "-2px"], selector).toContain(offset);
      }
    }
  });

  it("locates focus with the ring alone: no halo, no box-shadow ring, no focus fill", () => {
    for (const { selector, body } of focusRules) {
      const shadow = body.match(/box-shadow:\s*([^;]+);/)?.[1].trim();
      if (shadow) {
        expect(shadow, selector).toBe("none");
      }
      if (!selector.includes(":focus-visible") || selector.includes("::before")) {
        continue;
      }
      // Hover may fill a control; focus only rings it. (A separator's focus
      // is its line lit in ring ink: the ::before above.)
      expect(body, selector).not.toMatch(/(?:^|;|\s)background(-color)?:/);
      const edge = body.match(/border-color:\s*([^;]+);/)?.[1].trim();
      if (edge && edge !== "transparent") {
        // The writing surface's documented composing perimeter.
        expect(selector, selector).toMatch(/^\.composer-card:has\(\.composer-editor:focus-visible\)$/);
      }
    }
    // Nor in components: a box-shadow ring is erased by any resting
    // `box-shadow: none`, which is how the sidebar once lost focus entirely.
    for (const [file, source] of components) {
      expect(source, file).not.toMatch(/focus-visible:ring-(\d|\[|ring)/);
    }
  });

  it("keeps a click into a text field calm and rings fields and shells for the keyboard", () => {
    expect(stylesNoComments).toMatch(
      /:root\[data-focus-source="pointer"\]\s*:is\(\s*input:not\([^)]*\),\s*textarea\s*\):focus-visible \{\s*outline: none;/
    );
    const SHELLS = [
      ".resource-browser-search-field",
      ".notes-search",
      ".notes-resource-search",
      ".notes-link-pop",
      ".chat-find-bar",
      '.composer-note-picker [data-slot="command-input-wrapper"]',
    ];
    const inner = stylesNoComments.match(/:is\(([^)]*(?:\([^)]*\)[^)]*)*)\)\s*:is\(input, textarea\):focus-visible \{\s*outline: none;/)?.[1] ?? "";
    const ring = stylesNoComments.match(
      /:root:not\(\[data-focus-source="pointer"\]\)\s*:is\(([^)]*(?:\([^)]*\)[^)]*)*)\):has\(:is\(input, textarea\):focus\) \{\s*outline: 2px solid var\(--ring\);\s*outline-offset: 2px;/
    )?.[1] ?? "";
    for (const shell of SHELLS) {
      expect(inner, shell).toContain(shell);
      expect(ring, shell).toContain(shell);
    }
    expect(read("src/main.tsx")).toMatch(/installFocusSource\(\);/);
  });

  it("never animates a ring in: no transition-all, and no outline transitions", () => {
    expect(stylesNoComments).not.toMatch(/transition(-property)?:\s*all\b/);
    expect(stylesNoComments).not.toMatch(/transition:[^;]*outline-(offset|width)/);
    for (const [file, source] of components) {
      expect(source, file).not.toMatch(/\btransition-all\b/);
    }
  });
});

describe("the primitives speak the grammar", () => {
  const uiDir = path.join(process.cwd(), "src/components/ui");
  const primitives = readdirSync(uiDir)
    .filter((name) => name.endsWith(".tsx") && !name.includes(".test."))
    .map((name) => [name, readFileSync(path.join(uiDir, name), "utf8")] as const);

  it("carries no zoom, slide or fade utilities: the chrome grammar animates floats", () => {
    for (const [name, source] of primitives) {
      expect(source, name).not.toMatch(/\b(animate-in|animate-out|zoom-in-\d+|zoom-out-\d+|slide-in-from-|slide-out-to-|fade-in-\d+|fade-out-\d+)\b/);
    }
  });

  it("casts no shadow and draws no box-shadow focus ring", () => {
    for (const [name, source] of primitives) {
      expect(source, name).not.toMatch(/\bshadow-(xs|sm|md|lg|xl)\b/);
      expect(source, name).not.toMatch(/focus-visible:ring-(\[|\d|ring)/);
    }
  });

  it("pairs every focus outline width with a style, so a base outline-hidden cannot cancel it", () => {
    for (const [name, source] of primitives) {
      const widths = source.match(/focus-visible:outline-2\b/g)?.length ?? 0;
      const styled = source.match(/focus-visible:outline-solid\b/g)?.length ?? 0;
      expect(styled, name).toBe(widths);
    }
  });

  it("makes fields sunk wells that stay sunk in focus and ring like every control", () => {
    // The calm-focus rule: a field does not light up or rise when focused; the
    // caret and, for the keyboard, the ring say where typing goes.
    for (const name of ["input.tsx", "textarea.tsx"]) {
      const source = primitives.find(([file]) => file === name)?.[1] ?? "";
      expect(source, name).toContain("border-transparent bg-muted");
      expect(source, name).not.toMatch(/focus(-visible)?:bg-/);
      expect(source, name).toContain("focus-visible:outline-solid focus-visible:outline-offset-2");
    }
  });

  it("rings rows and regions inset, where their scroller cannot clip the ring", () => {
    for (const [name, inset] of [
      ["sidebar.tsx", 3],
      ["scroll-area.tsx", 1],
      ["tabs.tsx", 2],
    ] as const) {
      const source = primitives.find(([file]) => file === name)?.[1] ?? "";
      expect(source.match(/focus-visible:-outline-offset-2\b/g)?.length ?? 0, name).toBe(inset);
    }
  });

  it("marks a sheet's side so the grammar can slide it from that edge", () => {
    const sheet = primitives.find(([file]) => file === "sheet.tsx")?.[1] ?? "";
    expect(sheet).toMatch(/data-slot="sheet-content"\s*data-side=\{side\}/);
  });
});
