/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { lightTokens, nightOverrides, tokenValue } from "@/test/cssTokens";

/**
 * The Meridian identity contract — the parts of the language that are not
 * colour tokens: the reserved brass accent, the symbol set, the de-boxed
 * chrome, and the welcome-stage field. The magnitude ladder itself is pinned
 * and DERIVED in light-theme-ink.test.ts; this file guards everything built
 * on top of it.
 */

const read = (p: string): string => readFileSync(path.join(process.cwd(), p), "utf8");

const stylesSource = read("src/styles.css");
const tokensSource = read("src/tokens.css");
const appSource = read("src/App.tsx");
const faviconSource = read("public/favicon.svg");
const resourceBrowserSource = read("src/components/ResourceBrowser.tsx");
const searchFieldSource = read("src/components/ui/field.tsx");

/** The class names on the element that carries a marker, up to the end of its first string of them. */
const classNameAfter = (source: string, marker: string): string[] => {
  const at = source.indexOf(marker);
  expect(at, `missing: ${marker}`).toBeGreaterThan(-1);
  const names = source.slice(at).match(/className=(?:\{cn\(\s*)?"([^"]*)"/)?.[1];
  expect(names, `no classes after: ${marker}`).toBeTruthy();
  return names?.split(/\s+/) ?? [];
};

describe("the point of light — brass is reserved", () => {
  it("defines the live accent in both themes, with no halo in either", () => {
    expect(tokenValue("light", "--accent-live")).toBe("#8a6a12");
    expect(tokenValue("dark", "--accent-live")).toBe("#d9ad4a");
    // The point is found by its pigment and its breath. The Night glow was the
    // one thing Night painted that Day did not, and a glow under an animated
    // point repaints every frame; the breath runs on opacity alone.
    expect(stylesSource).not.toContain("--accent-live-halo");
    const point = stylesSource.match(/\.running-status-point\s*\{[^}]*\}/s)?.[0];
    expect(point).toBeTruthy();
    expect(point).not.toMatch(/box-shadow/);
    const breath = stylesSource.match(/@keyframes running-point-breathe\s*\{[\s\S]*?\n\}/)?.[0];
    expect(breath).toBeTruthy();
    expect(breath).toMatch(/opacity/);
    expect(breath).not.toMatch(/transform|box-shadow|filter/);
  });

  it("keeps brass unborrowable — each pigment literal appears exactly once", () => {
    // The accent stays findable only while nothing else is allowed to use it.
    // Every consumer must go through var(--accent-live); the raw pigment
    // exists only at its definition.
    const everywhere = tokensSource + stylesSource;
    expect(everywhere.match(/#8a6a12/gi)).toHaveLength(1);
    expect(everywhere.match(/#d9ad4a/gi)).toHaveLength(1);
  });

  it("keeps the Day constellation quiet without weakening Night's live signal", () => {
    // Running conversations — the point of light in the sidebar.
    expect(stylesSource).toMatch(
      /\.running-status-pill\s*\{[^}]*--running-status-ink:\s*var\(--accent-live\);/s
    );
    // The large moving constellation can use m3 on paper because motion
    // carries its state; Night restores brass for legibility and atmosphere.
    expect(tokenValue("light", "--thinking-ink")).toBe("#939697");
    expect(nightOverrides.get("--thinking-ink")).toBe("var(--accent-live)");
    expect(stylesSource).toMatch(
      /\.thinking-constellation\s*\{[^}]*color:\s*var\(--thinking-ink\);/s
    );
    // The line beside it is words in ink. Nothing else in a running answer is brass or moves.
    const thinking = stylesSource.match(/\n\.chat-thinking \{[^}]*\}/)?.[0] ?? "";
    expect(thinking).toContain("color: var(--text-secondary);");
    expect(thinking).not.toMatch(/animation|--accent-live/);
  });

  it("breathes instead of spinning, and holds still under reduced motion", () => {
    // Light, not motion: the point dims and returns, never disappears, never
    // rotates. It and the constellation are the only two things that move on their own.
    expect(stylesSource).toMatch(/@keyframes running-point-breathe/);
    expect(stylesSource).not.toMatch(/running-point[^}]*rotate/s);
    expect(stylesSource).not.toMatch(/thinking-bar-trace|trace-write|text-shimmer|pk-loader/);
    expect(stylesSource).toMatch(
      /@media \(prefers-reduced-motion: reduce\)\s*\{\s*\.running-status-point,\s*\.status-breathe\s*\{\s*animation:\s*none;/s
    );
  });
});

describe("the palette holds — no off-ladder colour returns", () => {
  it("keeps every retired literal retired", () => {
    // The consistency pass replaced these with ladder rungs, tokens, or
    // token-mixes. Each one reappearing means someone minted a grey or an
    // accent outside the system — the exact drift this file exists to stop.
    // (Viewer glass, the figure lightbox, and axis/slice colours are exempt
    // ON-IMAGE families and do not appear here.)
    const retired = [
      // pre-Meridian theme tokens
      "#f8f8f7", "#f5f5f4", "#fafafa", "#0f0f10", "#111113", "#1b1b1d",
      "#2a2a2f", "#575a57", "#787f78", "#c3c7c3",
      // stray chrome killed in the consistency pass
      "#1d2f57", "#f8fafc", "#1f2937", "#334155", "#0f172a", "#6aa9ff",
      "#050505", "#f8faf9",
      // the earth-tone figure tints and PDF sage
      "#9b8867", "#a78d63", "#efe2c0", "#f6efe0", "#f1e4c8", "#efe4c9",
      "#d7c7a0", "#8b9a6d", "#9eb08a", "#715638", "#4d3a2a",
      "#4f8073", "#28594e", "#536b8f", "#6f8f85",
      // ad-hoc semantics, now tokens
      "#b45309", "#a16207", "#d4503b",
      // pre-shift Day surfaces, superseded by the one-step-lighter family
      "#e9ebeb", "#e4e6e6", "#e3e5e5", "#f8f9f9", "#fcfcfc",
      // the near-black Night, superseded by the charcoal ladder (2026-10-25)
      "#0b0e11", "#0d1012", "#0f1214", "#dce3ea", "#a5abb0", "#777c82",
      "#505559", "#2b2e32", "#1a1d20", "#eef3f8", "#e8b84b", "#d97f3e",
      "#d45e5e", "#6ee7b7",
    ];
    // --status-warn's own definition is the one permitted #b45309.
    const withoutWarnDefinition = (tokensSource + stylesSource).replace("--status-warn: #b45309;", "");
    for (const hex of retired) {
      expect(withoutWarnDefinition.includes(hex), `${hex} has returned`).toBe(false);
    }
  });

  it("defines the warning semantic on both grounds, orange never gold", () => {
    // Brass is reserved for "running"; a yellow warning would counterfeit it.
    // Night's warn is measurably darker and redder than brass (lum 0.33 vs 0.45).
    expect(tokenValue("light", "--status-warn")).toBe("#b45309");
    expect(tokenValue("dark", "--status-warn")).toBe("#d08b52");
    // Consumers draw the token, and the dead `--warning` fallback is gone.
    expect(stylesSource).not.toMatch(/var\(--warning[,)]/);
    // Training's "not checked on a new survey" says it through the shared Status.
    expect(read("src/components/training/Step.tsx")).toMatch(/function Caveat[\s\S]*<Status tone="warn">/);
    expect(read("src/components/ui/status.tsx")).toMatch(/warn:\s*"bg-warn"/);
    expect(stylesSource).toMatch(/--color-warn:\s*var\(--status-warn\)/);
  });

  it("sends the primary composer action through the ladder, not clipped black", () => {
    // Send is the shared default button. Its fill and its hover are the ladder's.
    const button = read("src/components/ui/button.tsx");
    expect(button).toMatch(/default:\s*"[^"]*bg-primary[^"]*text-primary-foreground[^"]*hover:bg-\(--solid-over\)/);
    const composerSource = read("src/components/composer/Composer.tsx");
    const send = composerSource.slice(0, composerSource.indexOf('className="composer-send '));
    expect(send.slice(send.lastIndexOf("<Button"))).not.toContain("variant=");
    expect(stylesSource).not.toMatch(/\.composer-send\b/);
  });

  it("marks viewer progress with the live accent — loading IS the instrument running", () => {
    expect(stylesSource).toMatch(/\.viewer-progress-bar\s*\{[^}]*background:\s*var\(--accent-live\);/s);
    // Every other bar in the viewers is the shared one, which is brass while Ultra works.
    expect(read("src/components/ui/progress.tsx")).toContain('yours ? "bg-primary" : "bg-live"');
    for (const viewer of [
      "src/components/viewer/scene3d/Scene3dViewerShell.tsx",
      "src/components/viewer/VolumeVideoExportDialog.tsx",
    ]) {
      expect(read(viewer), viewer).toMatch(/<Progress\b/);
    }
    // The dead --accent-strong fallback went with it.
    expect(stylesSource).not.toMatch(/var\(--accent-strong[,)]/);
  });
});

describe("the symbol set", () => {
  it("keeps the brand on the BisQue mark — the reticle is reserved, not the logo", () => {
    // DECISION, reversed once on purpose: the reticle briefly served as the
    // app mark and was pulled back — the product's lineage outranks the
    // language's own iconography. Brand surfaces (sidebar, auth, favicon)
    // carry the BisQue glyph; the reticle stays defined in the set for
    // alignment/calibration surfaces that may want it later.
    expect(appSource).toMatch(/app-sidebar-brand-button[\s\S]{0,400}<BisqueMarkIcon/);
    expect(appSource).not.toContain("<ReticleIcon");
    expect(read("src/components/auth/AuthScreen.tsx")).toContain("<BisqueMarkIcon");
    expect(read("src/components/auth/AuthShellScreens.tsx")).toContain("<BisqueMarkIcon");
    // The favicon is the BisQue U-and-wave, not the fiducial.
    expect(faviconSource).toContain("M32 32V72A32 32 0 0 0 96 72V32");
    expect(faviconSource).not.toContain('r="38"');
    // Reserved means still defined: the set keeps the reticle for later.
    expect(read("src/components/icons/MeridianIcons.tsx")).toContain("export function ReticleIcon");
  });

  it("normalises the note mark's dash math with pathLength", () => {
    // pathLength=1 lets the CSS write-on animation use dasharray 1 with no
    // geometry-dependent magic numbers.
    expect(read("src/components/icons/MeridianIcons.tsx")).toMatch(
      /className="meridian-notes-ink"\s*pathLength=\{1\}/
    );
    // The recorder trace went with the bar it drew.
    expect(read("src/components/icons/MeridianIcons.tsx")).not.toContain("TraceIcon");
  });

  it("keeps conversation-menu icons in the calm small-control register", () => {
    // Both menus on a chat draw the one list, and the menu row sizes every icon in it: 16 at the one stroke.
    const row = read("src/components/chat/ConversationHistoryRow.tsx");
    expect(row.match(/<ConversationMenuItems /g)).toHaveLength(2);
    expect(row).not.toMatch(/strokeWidth|size-\d|menu-icon/);
    for (const part of ["dropdown-menu.tsx", "context-menu.tsx"]) {
      expect(read(`src/components/ui/${part}`), part).toContain("[&_svg:not([class*='size-'])]:size-4");
    }
    expect(stylesSource).not.toContain(".conversation-history-menu-icon");
  });

  it("animates Resources and Notes as authored Meridian navigation marks", () => {
    const icons = read("src/components/icons/MeridianIcons.tsx");
    const collapsedRail = read("src/components/chat/CollapsedSidebarRail.tsx");

    expect(icons).toContain("export function MeridianFolderIcon");
    expect(icons).toContain("export function MeridianNotesIcon");
    expect(icons).toMatch(/data-meridian-icon="notes"[\s\S]*pathLength=\{1\}/);
    expect(appSource).toContain("<MeridianFolderIcon");
    expect(appSource).toContain("<MeridianNotesIcon");
    // The rail draws the sidebar's own list, so it gets the same marks.
    expect(collapsedRail).toContain("<SidebarPlaceIcons places={places} />");
    expect(stylesSource).toMatch(
      /\[data-nav\]:is\(:hover, :focus-visible\)\s+\.meridian-folder-open/
    );
    expect(stylesSource).toMatch(
      /\.meridian-folder-closed,[\s\S]*\.meridian-folder-open\s*\{[^}]*transition:[^}]*220ms var\(--motion-ease\)/s
    );
    expect(stylesSource).toMatch(/@keyframes meridian-notes-pen-write/);
    expect(stylesSource).toMatch(/@keyframes meridian-notes-ink-write/);
    expect(stylesSource).toMatch(
      /@media \(prefers-reduced-motion: reduce\)[\s\S]*\.meridian-notes-pen,[\s\S]*\.meridian-notes-ink\s*\{[^}]*animation:\s*none;/s
    );
  });
});

describe("de-boxed chrome — depth by value, edges only where real", () => {
  it("separates resource cards by a Day-raised value step, not enclosure", () => {
    // Cards SIT. Day's raised value is within 1.03x of the page, so a resting
    // card keeps a hairline edge; Night's raised value is a real step (1.14x)
    // and needs none. Neither casts a shadow: only floats do.
    expect(tokenValue("light", "--bg-raised")).toBe("#ffffff");
    expect(lightTokens.get("--raised-edge")).toBe("var(--line)");
    expect(tokenValue("dark", "--bg-raised")).toBe("#26292c");
    expect(tokenValue("dark", "--raised-edge")).toBe("transparent");
    expect(stylesSource).not.toContain("--shadow-raised");
    const tile = classNameAfter(resourceBrowserSource, 'data-slot="resource-tile"');
    expect(tile).toEqual(
      expect.arrayContaining(["border", "border-raised-edge", "bg-raised", "rounded-card"])
    );
    expect(tile.filter((name) => /shadow|translate|scale/.test(name))).toEqual([]);
    // Hover changes the fill, never the elevation, and never draws the box
    // the rule deletes. Focus only rings the card (MERIDIAN · FOCUS).
    const inState = (state: string): string[] =>
      tile.filter((name) => name.startsWith(`${state}:`)).map((name) => name.slice(state.length + 1));
    expect(inState("hover")).toEqual(["bg-[linear-gradient(var(--fill-1),var(--fill-1))]"]);
    expect(inState("active")).toEqual(["bg-[linear-gradient(var(--fill-2),var(--fill-2))]"]);
    expect(inState("focus-visible")).toEqual(["outline-2", "outline-solid", "outline-offset-2"]);
    // Selection keeps its edge on purpose: a selection boundary is a real
    // edge, like an ink contour on a silhouette.
    expect(inState("data-[selected=true]")).toEqual(["border-primary"]);
  });

  it("sinks the search well instead of bordering it", () => {
    expect(tokenValue("light", "--bg-sunk")).toBe("#edeeee");
    expect(tokenValue("dark", "--bg-sunk")).toBe("#141618");
    const well = classNameAfter(searchFieldSource, 'data-slot="search-field"');
    expect(well).toContain("bg-sunk");
    // Its one edge is there for a reader who asks for more contrast, and is clear for everyone else.
    expect(well.filter((name) => /^border|shadow/.test(name))).toEqual(["border", "border-(--field-edge)"]);
    for (const theme of ["light", "dark"] as const) expect(tokenValue(theme, "--field-edge")).toBe("transparent");
  });

  it("keeps pointer focus calm and reserves the ring for the keyboard", () => {
    // Clicking a text input is self-announcing (the caret); the well must not
    // light up, rise, or grow a ring.
    expect(searchFieldSource).not.toMatch(/focus(-within|-visible)?:/);
    // Keyboard focus keeps the ring, on the well as one control. A text field
    // matches :focus-visible on a click too, so the ring waits on how focus
    // arrived (lib/focusSource.ts), never on :focus-visible alone.
    expect(stylesSource).toMatch(
      /:root:not\(\[data-focus-source="pointer"\]\)\s*:is\(\s*\[data-field-shell\],[^)]*\):has\(:is\(input, textarea\):focus\) \{\s*outline: 2px solid var\(--ring\);\s*outline-offset: 2px;/s
    );
  });

  it("removes the back card — the browser sits on the canvas", () => {
    // A browser inside a panel inside a page is the box-in-box-in-box the
    // language deletes. The screen and what holds its content keep layout only.
    const boxed = /^(border|bg|shadow)(-|$)/;
    const screen = classNameAfter(resourceBrowserSource, "ref={screenRef}");
    expect(screen).toContain("resource-browser");
    expect(screen.filter((name) => boxed.test(name))).toEqual([]);
    expect(
      classNameAfter(resourceBrowserSource, 'data-slot="resource-content"').filter((name) =>
        boxed.test(name)
      )
    ).toEqual([]);
  });

  it("draws the Resources toolbar from the shared controls, with no look of its own", () => {
    const toolbar = resourceBrowserSource.slice(
      resourceBrowserSource.indexOf("const searchToolbar = ("),
      resourceBrowserSource.indexOf("const selectionActionLabel")
    );
    expect(toolbar).toContain("<SearchField");
    expect(toolbar).toMatch(/<Button\b[^>]*variant="outline"/);
    expect(toolbar).toMatch(/<Button\b[^>]*variant="ghost"/);
    expect(toolbar).not.toContain("<button");
    // Only where it goes and what its number looks like, never what a control looks like.
    expect([...toolbar.matchAll(/className="([^"]*)"/g)].map((match) => match[1])).toEqual([
      "flex-1",
      "text-ink-secondary tabular-nums",
    ]);
  });

  it("uses Meridian file marks for source code and unclassified formats", () => {
    const icons = read("src/components/icons/MeridianIcons.tsx");
    const browser = read("src/components/ResourceBrowser.tsx");
    expect(icons).toContain("export function MeridianSourceFileIcon");
    expect(icons).toContain("export function MeridianFileIcon");
    expect(browser).toContain("isSourceCodeName(resource.original_name)");
    expect(browser).toContain("MeridianSourceFileIcon");
    expect(browser).toContain("MeridianFileIcon");
  });
});

describe("the composer — a calm writing surface", () => {
  it("keeps the read-mode instruction legible at every breakpoint", () => {
    expect(stylesSource).toMatch(
      /\.composer-read-hint\s*\{[^}]*color:\s*var\(--text-muted\);/s
    );
  });

  it("keeps focus on the neutral well boundary", () => {
    // Contenteditable focus-visible can also match pointer focus. Keep its
    // treatment quiet in either case; actual keyboard visibility is browser QA.
    expect(stylesSource).toMatch(
      /\.composer-card:has\(\.composer-editor:focus-visible\)\s*\{[^}]*border-color:\s*var\(--line-strong\);/s
    );
  });

  it("communicates the run through its status without a competing animation", () => {
    const composerSource = read("src/components/composer/Composer.tsx");
    expect(composerSource).toContain("{runningLabel}");
    expect(composerSource).not.toMatch(/RecorderTraceIcon|composer-recorder|composer-run-dot/);
    expect(stylesSource).not.toMatch(/\.composer-recorder\b|\.composer-run-dot\b/);
  });
});

describe("the field — one impossibility, welcome stage only", () => {
  it("mounts MeridianField on the blank welcome and nowhere else", () => {
    expect(appSource).toMatch(
      /<WelcomeGreeting[\s\S]{0,120}isPhoneView \? null : \([\s\S]{0,160}<LazyMeridianField phaseKey=\{welcomeNonce\} \/>/
    );
    expect(appSource.match(/<LazyMeridianField/g)).toHaveLength(1);
    expect(appSource).toContain('import("./components/chat/MeridianField")');
  });

  it("stays decoration: hidden from the tree, inert to the pointer", () => {
    expect(read("src/components/chat/MeridianField.tsx")).toContain('aria-hidden="true"');
    expect(stylesSource).toMatch(/\.meridian-field\s*\{[^}]*pointer-events:\s*none;/s);
  });

  it("is fluid, precision-scaled, and cannot outgrow its container", () => {
    // Width is a share of the column, height leans on the viewport, and the
    // curve sampling scales by AREA so the analytic map stays smooth.
    expect(stylesSource).toMatch(/\.meridian-field\s*\{[^}]*width:\s*min\(39rem, 88%\);/s);
    expect(stylesSource).toMatch(
      /\.meridian-field\s*\{[^}]*height:\s*clamp\(82px, 13vh, 142px\);/s
    );
    expect(stylesSource).toMatch(/\.meridian-field\s*\{[^}]*opacity:\s*0\.82;/s);
    const fieldSource = read("src/components/chat/MeridianField.tsx");
    expect(fieldSource).toMatch(/\(width \* height\) \/ \d+/);
    // The runaway guard: a dev-server CSS hiccup once let the attribute-sized
    // canvas feedback-loop to full bleed. Layout-change gating plus an inline
    // max-width cap must both stay.
    expect(fieldSource).toContain("canvas.clientWidth === drawnWidth");
    expect(fieldSource).toContain('maxWidth: "100%"');
  });

  it("uses an analytic registration map rather than decorative topography", () => {
    const fieldSource = read("src/components/chat/MeridianField.tsx");
    expect(fieldSource).toContain("function registrationMap");
    expect(fieldSource).toContain("TWIST_RADIANS");
    expect(fieldSource).toContain("RADIAL_EXPANSION");
    expect(fieldSource).toContain("drawCoordinateFamily");
    expect(fieldSource).toContain("T(a) = a");
    expect(fieldSource).not.toMatch(
      /createRng|createFieldSampler|drawContours|drawTransect|starCount|speckCount|diffraction|extinction|halation|réseau/i
    );
  });

  it("runs one bounded solve and settles instead of looping ambiently", () => {
    const fieldSource = read("src/components/chat/MeridianField.tsx");
    expect(fieldSource).toContain("registrationMapAtPhase");
    expect(fieldSource).toContain("registrationSolvePhase");
    expect(fieldSource).toContain("window.requestAnimationFrame(advanceSolve)");
    expect(fieldSource).toContain("currentPhase < 1");
    expect(fieldSource).toContain("performance.now() - solveOriginMs");
    expect(fieldSource).toContain("(prefers-reduced-motion: reduce)");
    expect(fieldSource).not.toContain("setInterval");
  });
});
