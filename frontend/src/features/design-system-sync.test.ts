/// <reference types="node" />

import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { buildTokensCss } from "../../design-system/build-tokens.mjs";
import { BREAKPOINT, DAY, MORE_CONTRAST, NIGHT, PALETTE_VARS, TYPE, type MeridianTheme } from "../../design-system/tokens.mjs";
import { cn } from "@/lib/utils";

/**
 * tokens.css is written from design-system/tokens.mjs, and this file holds the
 * two together. styles.css may only alias a token, never restate one. It also
 * guards the chrome grammar the tokens exist for: one float shadow, fills
 * instead of lifts, floats that settle rather than zoom, and outlines that
 * actually paint.
 */

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const styles = read("src/styles.css");
const tokens = read("src/tokens.css");
const stylesNoComments = styles.replace(/\/\*[\s\S]*?\*\//g, "");

/** Every custom property set directly on a selector, in file order. */
const variablesOn = (css: string, selector: string): Map<string, string> =>
  new Map(
    [...css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/(?:^|\n)([^{}\n]+) \{([^{}]*)\}/g)]
      .filter((match) => match[1].trim() === selector)
      .flatMap((match) => [...match[2].matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)])
      .map((match) => [match[1], match[2].replace(/\s+/g, " ").trim()])
  );
const tokenRoot = variablesOn(tokens, ":root");
const tokenNight = variablesOn(tokens, ".dark");
const aliasRoot = variablesOn(styles, ":root");

/** A rule body by its exact selector text (the line that opens the block). */
const rule = (selector: string): string => {
  const start = styles.indexOf(`${selector} {`);
  expect(start, `missing rule: ${selector}`).toBeGreaterThan(-1);
  return styles.slice(start, styles.indexOf("}", start));
};

const uiDir = path.join(process.cwd(), "src/components/ui");
const primitives = readdirSync(uiDir)
  .filter((name) => name.endsWith(".tsx") && !name.includes(".test."))
  .map((name) => [name, readFileSync(path.join(uiDir, name), "utf8")] as const);

describe("tokens.css follows design-system/tokens.mjs", () => {
  it("is exactly what the build script writes", () => {
    // Stale? node design-system/build-tokens.mjs
    expect(tokens).toBe(buildTokensCss());
  });

  it.each([DAY, NIGHT])("carries the $name palette", (theme: MeridianTheme) => {
    const vars = theme === NIGHT ? tokenNight : tokenRoot;
    for (const [key, name] of Object.entries(PALETTE_VARS) as [keyof typeof PALETTE_VARS, string][]) {
      expect(vars.get(name), `${theme.name} ${key} (${name})`).toBe(theme[key]);
    }
  });

  it("states the ink fills once, so Night can never hold a second copy", () => {
    for (const name of ["--fill-1", "--fill-2", "--fill-3", "--control-edge"]) {
      expect(tokenRoot.get(name), name).toMatch(/^color-mix\(in srgb, var\(--text-main\) \d+%, transparent\)$/);
      expect(tokenNight.has(name), `${name} redefined for Night`).toBe(false);
    }
  });

  it("is imported before styles.css's own rules, which restate no colour of it", () => {
    expect(styles).toMatch(/@import "\.\/tokens\.css";/);
    const palette = new Set(Object.values(PALETTE_VARS));
    expect([...aliasRoot.keys()].filter((name) => palette.has(name))).toEqual([]);
    // Night is the palette and nothing else: no screen keeps a second set of values for it.
    expect([...variablesOn(styles, ".dark").keys()]).toEqual([]);
  });

  it("points shadcn's names at the tokens", () => {
    expect(aliasRoot.get("--muted")).toBe("var(--bg-sunk)");
    expect(aliasRoot.get("--border")).toBe("var(--line)");
    expect(aliasRoot.get("--destructive")).toBe("var(--danger)");
    expect(aliasRoot.get("--primary-foreground")).toBe("var(--on-ink)");
  });

  it("switches Tailwind's `md:` and `lg:` at the token widths, in px like every media query", () => {
    // In rem they grow with the browser's own letter: at 20px the sidebar left before the phone's bar was there.
    const theme = styles.match(/@theme \{([^}]*)\}/)?.[1] ?? "";
    expect([...theme.matchAll(/--breakpoint-([^:]+): ([^;]+);/g)].map(([, name, width]) => [name, width])).toEqual([
      ["*", "initial"],
      ["md", `${BREAKPOINT.phone}px`],
      ["lg", `${BREAKPOINT.wide}px`],
    ]);
  });

  it("gives a finger the phone's controls at any width, and the phone's frame only on a phone", () => {
    const phone = tokens.match(/@media \(max-width: 719\.98px\) \{([\s\S]*?)\n\}/)?.[1] ?? "";
    const finger = tokens.match(/@media \(max-width: 719\.98px\), \(pointer: coarse\) \{([\s\S]*?)\n\}/)?.[1] ?? "";
    expect(phone).toContain("--gutter: var(--frame-phone-gutter);");
    expect(phone).not.toContain("--control:");
    expect(finger).toContain("--control: var(--control-lg);");
    expect(finger).toContain("--control-in: var(--control-md);");
    expect(finger).not.toContain("--gutter:");
  });

  it("draws edges for someone who asks for more contrast, in both themes", () => {
    const more = tokens.match(/@media \(prefers-contrast: more\) \{\s*:root, \.dark \{([^}]*)\}/)?.[1] ?? "";
    expect(Object.keys(MORE_CONTRAST).sort()).toEqual(["fieldEdge", "line", "lineStrong", "raisedEdge"]);
    for (const key of Object.keys(MORE_CONTRAST) as (keyof typeof PALETTE_VARS)[]) {
      expect(more, key).toContain(`${PALETTE_VARS[key]}: var(--control-edge);`);
    }
    // It outranks both palettes by coming last.
    expect(tokens.indexOf("@media (prefers-contrast: more)")).toBeGreaterThan(tokens.indexOf(".dark {"));
  });

  it("puts Tailwind's transitions on the house curve", () => {
    const theme = styles.slice(styles.indexOf("@theme inline {"));
    expect(theme).toMatch(/--default-transition-duration:\s*var\(--motion-color\);/);
    expect(theme).toMatch(/--default-transition-timing-function:\s*var\(--motion-ease\);/);
  });

  it("gives every type role a utility, and tailwind-merge knows each one is a size", () => {
    const theme = styles.slice(styles.indexOf("@theme inline {"));
    for (const [role, [, , weight]] of Object.entries(TYPE)) {
      if (role === "code") continue; // code also changes the face: `font: var(--type-code)`
      const declared = theme.match(new RegExp(`--text-${role}--font-weight: ([^;]+);`))?.[1] ?? "";
      expect(aliasRoot.get(declared.slice(4, -1)) ?? declared, role).toBe(String(weight));
      // Read as a colour, the size would be dropped beside a colour utility.
      expect(cn(`text-${role}`, "text-muted-foreground")).toBe(`text-${role} text-muted-foreground`);
      expect(cn("text-sm", `text-${role}`)).toBe(`text-${role}`);
    }
    expect(cn("rounded-md", "rounded-card")).toBe("rounded-card");
  });
});

describe("the chrome grammar", () => {
  const FLOATS = [
    "dropdown-menu-content",
    "context-menu-content",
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
      /\.composer-control-menu\s*\{[^}]*animation: none;/
    );
  });

  it("gives every float the one shadow, and nothing else a shadow of its own", () => {
    // components/ui draws every float: raised ground, one edge, one shadow, one layer.
    const source = primitives.map(([, text]) => text).join("\n");
    for (const slot of FLOATS) {
      const from = source.indexOf(`data-slot="${slot}"`);
      expect(from, slot).toBeGreaterThan(-1);
      const surface = source.slice(from, from + 900);
      expect(surface, slot).toContain("shadow-(--shadow)");
      expect(surface, slot).toContain("border-raised-edge");
      expect(surface, slot).toMatch(/z-\(--layer-(menu|dialog)\)/);
    }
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
  });

  it("lets nothing move for someone who asked for less motion", () => {
    // The stop has to win the cascade, not only be written: a sheet's slide named its side as well, and won.
    const layer = stylesNoComments.slice(stylesNoComments.indexOf("@layer meridian {"));
    const reducedAt = layer.indexOf("@media (prefers-reduced-motion: reduce)");
    const rules = [...layer.matchAll(/([^{};]+)\{([^{}]*animation:[^{}]*)\}/g)].map(([, selector, body], order) => ({
      selectors: selector.trim().split(/,(?![^()]*\))/),
      animation: body.match(/animation:\s*([^;]+);/)?.[1],
      order,
    }));
    expect(reducedAt).toBeGreaterThan(-1);
    /** Every selector here is attributes, alone or inside one `:is(...)`, which counts as its heaviest part. */
    const weight = (selector: string): number => {
      const attributes = (text: string) => text.match(/\[/g)?.length ?? 0;
      const lists = [...selector.matchAll(/:is\(([^()]*)\)/g)].map(([, list]) => list);
      return (
        attributes(selector.replace(/:is\([^()]*\)/g, "")) +
        lists.reduce((sum, list) => sum + Math.max(...list.split(",").map(attributes)), 0)
      );
    };
    const animationOf = (element: Element): string | undefined =>
      rules
        .flatMap(({ selectors, animation, order }) =>
          selectors.filter((one) => element.matches(one)).map((one) => ({ animation, order, weight: weight(one) }))
        )
        .sort((a, b) => b.weight - a.weight || b.order - a.order)[0]?.animation;
    const moving = [
      ...FLOATS,
      ...["tooltip-content", "dialog-overlay", "alert-dialog-overlay", "sheet-overlay"],
      ...["dialog-content", "alert-dialog-content", "sheet-content", "sidebar"],
    ];
    for (const slot of moving) {
      for (const side of ["top", "right", "bottom", "left"]) {
        for (const state of ["open", "closed", "delayed-open", "instant-open"]) {
          const element = document.createElement("div");
          Object.assign(element.dataset, { slot, side, state });
          if (slot === "sidebar") element.dataset.mobile = "true";
          expect(animationOf(element) ?? "none", `${slot} ${side} ${state}`).toBe("none");
        }
      }
    }
    expect(stylesNoComments).toMatch(
      /@media \(prefers-reduced-motion: reduce\) \{\s*\.chat-fold > summary > svg \{\s*transition: none;/
    );
  });

  it("promotes muted ink on a highlighted row and on any filled control, so detail text keeps AA", () => {
    // The composer's lists keep focus in the text, so their lit row is a class.
    expect(styles).toMatch(
      /\.composer-menu-row-active,\s*[^{]*\{\s*--text-muted: var\(--text-secondary\);\s*background: var\(--fill-2\);/
    );
    const [, promoted = ""] =
      stylesNoComments.match(
        /([^{}]*)\{\s*--text-muted: var\(--text-secondary\);\s*--muted-foreground: var\(--text-muted\);/
      ) ?? [];
    const matches = (html: string): boolean => {
      const host = document.createElement("table");
      host.innerHTML = html;
      return host.querySelector("*")!.matches(promoted.replace(/:hover|:active/g, ".pointed"));
    };
    for (const html of [
      '<button data-variant="outline"></button>',
      '<button class="pointed"></button>',
      '<summary class="pointed"></summary>',
      '<button aria-haspopup="menu" aria-expanded="true"></button>',
      '<button aria-pressed="true"></button>',
      '<button aria-current="true"></button>',
      '<a data-slot="sidebar-menu-button" aria-current="page"></a>',
      '<div role="menuitem" data-highlighted></div>',
      '<div role="option" data-selected="true"></div>',
    ]) {
      expect(matches(html), html).toBe(true);
    }
    for (const html of [
      '<button data-variant="ghost"></button>',
      '<button aria-pressed="false" aria-current="false"></button>',
      // A disclosure that is unfolded is not filled.
      '<button aria-expanded="true"></button>',
      '<a class="pointed" href="#"></a>',
    ]) {
      expect(matches(html), html).toBe(false);
    }
    // One rule, so no part or screen steps its own words up.
    for (const [name, source] of primitives) {
      expect(source, name).not.toMatch(/group-(hover|active|aria-)[^\s"]*:text-ink-secondary/);
    }
  });

  it("marks what is chosen, on or current with the system's colours when it has taken ours away", () => {
    const forced = styles.match(/\n {2}@media \(forced-colors: active\) \{[\s\S]*?\n {2}\}/)?.[0] ?? "";
    for (const chosen of [
      '[data-slot="tabs-trigger"][data-state="active"]',
      '[data-slot="toggle-group-item"][data-state="on"]',
      '[data-slot="dropdown-menu-segment-item"][data-state="checked"]',
      '[data-slot="switch"][data-state="checked"]',
      '[aria-pressed="true"]',
      '[aria-current]:not([aria-current="false"])',
      '[data-active="true"]',
      "[data-highlighted]",
    ]) {
      expect(forced, chosen).toContain(chosen);
    }
    expect(forced).toMatch(/background-color: Highlight;[\s\S]*color: HighlightText;/);
    expect(forced).toMatch(/\[data-slot="slider-track"\], \[role="progressbar"\]/);
    // `outline-hidden` turns into a real outline there, on every row of a menu.
    for (const name of ["dropdown-menu.tsx", "context-menu.tsx", "select.tsx", "popover.tsx", "hover-card.tsx"]) {
      expect(primitives.find(([file]) => file === name)?.[1], name).not.toContain("outline-hidden");
    }
  });

  it("keeps the colour of a channel in the metadata under a contrast theme, because it is data", () => {
    expect(rule(".viewer-metadata-swatch")).toContain("forced-color-adjust: none;");
  });

  it("routes radii through the role tokens", () => {
    // A literal on the role scale is a token nobody used, and one off it is a corner of its own.
    expect(stylesNoComments).not.toMatch(/border-radius:\s*[\d.]+(px|rem|em)\b/);
  });

  it("keeps keyboard focus at the ring ink, never a faded mix", () => {
    expect(stylesNoComments).not.toMatch(
      /:focus-visible[^{]*\{[^}]*outline:\s*2px solid color-mix\(in oklab, var\(--(foreground|text-main|brand|ring)\) \d+%, transparent\)/
    );
    expect(stylesNoComments).toMatch(
      /\.chat-find-bar\s*\):has\(:is\(input, textarea\):focus\) \{\s*outline: 2px solid var\(--ring\);/
    );
    // The find bar takes that ring from the field-shell rule and draws none of its own.
    expect(rule(".chat-find-bar")).not.toMatch(/outline|--ring/);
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
    const RING_INKS = ["var(--ring)"];
    // The one ground ring ink cannot read on: glass over imagery.
    const ON_COLOUR = ["currentColor"];
    // Enough to know the parser found them. The shared parts ring themselves, so this number only falls.
    expect(focusRules.length).toBeGreaterThan(10);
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
      "[data-field-shell]",
      ".chat-find-bar",
    ];
    const inner = stylesNoComments.match(/:is\(([^)]*(?:\([^)]*\)[^)]*)*)\)\s*:is\(input, textarea\):focus-visible \{\s*outline: none;/)?.[1] ?? "";
    const ring = stylesNoComments.match(
      /:root:not\(\[data-focus-source="pointer"\]\)\s*:is\(([^)]*(?:\([^)]*\)[^)]*)*)\):has\(:is\(input, textarea\):focus\) \{\s*outline: 2px solid var\(--ring\);\s*outline-offset: 2px;/
    )?.[1] ?? "";
    for (const shell of SHELLS) {
      expect(inner, shell).toContain(shell);
      expect(ring, shell).toContain(shell);
    }
    // A picker's search runs to the picker's own edge, so its ring lies inside.
    expect(stylesNoComments).toMatch(/\[data-field-shell="inset"\]:has\(:is\(input, textarea\):focus\) \{\s*outline-offset: -2px;/);
    expect(primitives.find(([file]) => file === "command.tsx")?.[1]).toContain('data-field-shell="inset"');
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
      expect(source, name).toContain("border-(--field-edge) bg-sunk");
      expect(source, name).not.toMatch(/focus(-visible)?:bg-/);
      expect(source, name).toContain("focus-visible:outline-solid focus-visible:outline-offset-2");
    }
  });

  it("rings rows and regions inset, where their scroller cannot clip the ring", () => {
    for (const [name, inset] of [
      ["sidebar.tsx", 2],
      ["tabs.tsx", 3],
      ["list-row.tsx", 1],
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
