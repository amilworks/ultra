/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { lightTokens, tokenValue } from "@/test/cssTokens";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const typographySource = readFileSync(path.join(process.cwd(), "src/typography.css"), "utf8");

describe("light theme ink", () => {
  it("uses Ultra Sans as the product face with Inter as its coverage fallback", () => {
    const productStack =
      '"BisQue Ultra Sans", "BisQue Inter Coverage", system-ui, "Segoe UI", sans-serif';
    expect(typographySource).toContain(`--font-sans: ${productStack};`);
    // One stack, one name: a second token with the same value is a way for the two to drift.
    expect(typographySource).not.toContain("--font-reading:");
  });

  it("puts body and secondary text on the Meridian magnitude ladder", () => {
    // Meridian Drift · Day. Hierarchy is a geometric series in CONTRAST RATIO
    // at 1.80x per step, solved numerically against the ground the text sits
    // on — not a set of greys anyone picked.
    //   m0 #171b1d 16.73:1 body · m1 #424547 9.32:1 · m2 #696b6d 5.16:1
    // m0 is not #000000 for the same reason Night's ink is not #ffffff: a
    // clipped top end reads as a display rather than as a material.
    expect(tokenValue("light", "--text-main")).toBe("#171b1d");
    // m2, the last rung that can legally hold text. 5.16:1 on the ground — the
    // grey it replaced sat under the AA line.
    expect(tokenValue("light", "--text-muted")).toBe("#696b6d");
  });

  it("re-solves the ladder for Night rather than inverting it", () => {
    // Mirroring a ladder from one ground onto the other collapses it (Day's
    // luminance ladder mirrored lands m1 at #acadae, 2.02:1), so each theme
    // solves its own values in contrast space. Night is the charcoal ladder
    // (design-system/tokens.mjs, NIGHT): surfaces separate by value, and m2 is
    // solved on the lightest ground that holds text, the raised float.
    // Neither ground clips to pure black or pure white.
    expect(tokenValue("dark", "--text-main")).toBe("#ebeced");
    expect(tokenValue("dark", "--text-muted")).toBe("#8f9091");
  });

  it("measures the ladder — a 1.80x contrast step, computed, on both grounds", () => {
    // The design's claim is that hierarchy is a DERIVATION, not a set of greys
    // somebody picked. So derive it: every adjacent pair of rungs must sit one
    // 1.80x contrast step apart on its own ground, and m2 — the last rung
    // allowed to carry text — must hold AA. Pinned hexes alone can't catch a
    // future edit that swaps one grey for a plausible-looking neighbour.
    const luminance = (hex: string): number => {
      const channel = (c: number): number => {
        const s = c / 255;
        return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      };
      const n = parseInt(hex.slice(1), 16);
      return (
        0.2126 * channel((n >> 16) & 255) +
        0.7152 * channel((n >> 8) & 255) +
        0.0722 * channel(n & 255)
      );
    };
    const contrast = (a: string, b: string): number => {
      const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
      return (hi + 0.05) / (lo + 0.05);
    };
    // Day is a true geometric series (1.80x per step). Night's charcoal ladder
    // keeps the shape but not the exact step: m2 is pulled up to hold AA on the
    // raised float (#26292c), which leaves the steps between 1.5x and 2.0x on
    // the working surface (14.12, 8.04, 5.22, 2.99, 1.51).
    const ladders = [
      {
        ground: "#fafbfb",
        raised: "#ffffff",
        rungs: ["#171b1d", "#424547", "#696b6d", "#939697", "#c8c9ca"],
        step: [1.68, 1.95],
      },
      {
        ground: "#1c1e21",
        raised: "#26292c",
        rungs: ["#ebeced", "#b3b4b5", "#8f9091", "#676869", "#3b3c3d"],
        step: [1.5, 2.0],
      },
    ];
    for (const { ground, raised, rungs, step: [low, high] } of ladders) {
      const ratios = rungs.map((rung) => contrast(rung, ground));
      expect(ratios[0]).toBeGreaterThan(14); // m0 body ink
      expect(ratios[2]).toBeGreaterThanOrEqual(4.5); // m2 must hold AA
      expect(contrast(rungs[2], raised), `${ground} m2 on raised`).toBeGreaterThanOrEqual(4.5);
      expect(ratios[3], `${ground} m3 is not a text rung`).toBeLessThan(3.0);
      for (let i = 1; i < ratios.length; i++) {
        const step = ratios[i - 1] / ratios[i];
        expect(step, `${ground} m${i - 1}->m${i}`).toBeGreaterThan(low);
        expect(step, `${ground} m${i - 1}->m${i}`).toBeLessThan(high);
      }
    }
    // The shipped tokens must BE rungs of these ladders, so the hex pins above
    // and this derivation cannot drift apart silently.
    for (const [theme, ladder] of [["light", ladders[0]], ["dark", ladders[1]]] as const) {
      expect(tokenValue(theme, "--bg-main")).toBe(ladder.ground);
      expect(tokenValue(theme, "--bg-raised")).toBe(ladder.raised);
      expect(
        ["--text-main", "--text-secondary", "--text-muted", "--mark", "--mark-faint"].map((name) =>
          tokenValue(theme, name)
        )
      ).toEqual(ladder.rungs);
    }
  });

  it("keeps the Day chrome achromatic — crisp, not tinted", () => {
    // The plate. Day surfaces run a channel spread of 1–2; past 3 they start
    // reading as a tinted panel, which is the failure Night hit at 12–16.
    const spread = (hex: string): number => {
      const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
      return Math.max(...c) - Math.min(...c);
    };
    for (const token of ["bg-main", "bg-raised", "sidebar"]) {
      const hex = tokenValue("light", `--${token}`);
      expect(hex, `${token} must be a hex literal`).toMatch(/^#[0-9a-f]{6}$/);
      expect(spread(hex as string), `${token} (${hex}) is tinted`).toBeLessThanOrEqual(3);
    }
  });

  it("gives Night its own danger instead of inheriting paper's", () => {
    // --danger was light-only for the theme's whole life: dark inherited
    // #c62828, sub-AA error text on any dark ground. Night's danger is solved
    // on the charcoal ladder to clear AA on every ground it is set on (4.63:1
    // on the raised float, the lightest; 5.29:1 on the working surface).
    expect(tokenValue("light", "--danger")).toBe("#c62828");
    expect(tokenValue("dark", "--danger")).toBe("#d5766f");
  });

  it("keeps the Night chrome from reading as a blue panel", () => {
    // An earlier cut ran the dark surfaces at a channel spread of 12–16 and the
    // sidebar read as blue rather than as black. Baffle black keeps a spread of
    // 6 because optical flock genuinely is cool; everything above it is held
    // tighter. Guard the surfaces that carry large areas.
    const spread = (hex: string) => {
      const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
      return Math.max(...c) - Math.min(...c);
    };
    for (const token of ["bg-main", "bg-raised", "sidebar"]) {
      const hex = tokenValue("dark", `--${token}`);
      expect(hex, `${token} must be a hex literal`).toMatch(/^#[0-9a-f]{6}$/);
      expect(spread(hex as string), `${token} (${hex}) is too chromatic`).toBeLessThanOrEqual(8);
    }
  });

  it("defines the strong hairline in BOTH theme blocks", () => {
    // --line-strong was consumed by three hover rules for months while never
    // being defined: border-color is non-inherited, so the invalid var()
    // resolved to currentcolor and those hovers silently painted full text
    // ink. The undefined-var() failure mode is invisible — no error, no
    // console warning — so the definitions are pinned here in both blocks
    // (any token consumed by theme-agnostic rules must exist in every theme).
    // Both grounds now carry the SAME alpha pair (.12 rest / .22 hover), which
    // they could not before: each resolves onto its own m4 rung, so the
    // perceived step matches without the hand-tuned per-theme offsets this
    // token used to need.
    expect(tokenValue("light", "--line-strong")).toBe("rgba(23, 27, 29, 0.22)");
    expect(tokenValue("dark", "--line-strong")).toBe("rgba(235, 236, 237, 0.22)");
    // And it must stay consumed — a defined-but-dead token is the opposite drift.
    expect(stylesSource).toMatch(/border(-left)?:\s*[\d.]+px solid var\(--line-strong\)/);
    expect(stylesSource).toMatch(/--color-line-strong:\s*var\(--line-strong\);/);
  });

  it("points the shadcn foreground tokens at the house ink tokens", () => {
    // Two palettes for one job is how a theme drifts: the app draws most text
    // through --text-main/--text-muted while Tailwind and shadcn primitives draw
    // through these, so an ink change touching one set left the other behind.
    for (const token of [
      "foreground",
      "card-foreground",
      "popover-foreground",
      "secondary-foreground",
      "accent-foreground",
    ]) {
      expect(lightTokens.get(`--${token}`), token).toBe("var(--text-main)");
    }
    expect(lightTokens.get("--muted-foreground")).toBe("var(--text-muted)");
  });

  it("keeps the sidebar's hover ink on the ladder: the pill says hover, not a blacker black", () => {
    // It used to be its own near-black (and near-white), one rung past body ink that nothing else drew.
    // Rows rest at full ink, so the fill carries hover and the ink has nowhere left to go.
    for (const theme of ["light", "dark"] as const) {
      expect(tokenValue(theme, "--sidebar-ink-hover")).toBe(tokenValue(theme, "--text-main"));
      expect(tokenValue(theme, "--sidebar-accent-foreground")).toBe(tokenValue(theme, "--text-main"));
    }
  });

  it("keeps the sidebar on the ladder: rows at full ink, supporting copy at m1", () => {
    // Upstream moved Recents rows to full ink with pill-carried hover (the
    // macOS-sidebar model), superseding the earlier quiet-row split. Meridian
    // keeps that model and puts the QUIET tier — account copy and labels that
    // draw --sidebar-foreground — on m1, measured against the sidebar's own
    // ground (8.69:1 light / 7.59:1 dark).
    expect(lightTokens.get("--sidebar-nav-foreground")).toBe("var(--text-main)");
    // m1. After the one-step-lighter shift the sidebar sits on the original
    // stage rung (m2 measures a legal 4.81:1 there), but the rows keep m1 —
    // the quiet tier is a hierarchy decision, one clean magnitude below the
    // nav ink above it, with margin instead of shipping at the AA line.
    expect(tokenValue("light", "--sidebar-foreground")).toBe("#424547");
    // Dark shipped its Recents at full white — it never got the quiet-sidebar
    // split light had. Both grounds now carry it.
    expect(tokenValue("dark", "--sidebar-foreground")).toBe("#b3b4b5");
    // Structural nav draws the nav token, not the quiet one.
    expect(stylesSource).toMatch(
      /\.app-new-chat-button,\s*\.app-resource-browser-button,\s*\.app-bisque-browser-button\s*\{[^}]*color:\s*var\(--sidebar-nav-foreground\);/s
    );
    expect(stylesSource).toMatch(
      /\.app-bisque-link-button\s*\{[^}]*color:\s*var\(--sidebar-nav-foreground\);/s
    );
    expect(stylesSource).toMatch(
      /\.app-sidebar-brand-button\[data-slot="button"\]\s*\{[^}]*color:\s*var\(--sidebar-nav-foreground\);/s
    );
    // Recents keeps the quiet token.
    expect(stylesSource).toMatch(
      /\n\.app-history-button\s*\{[^}]*color:\s*var\(--sidebar-nav-foreground\);/s
    );
    expect(stylesSource).toMatch(/color:\s*var\(--sidebar-foreground\);/);
  });

  it("puts the hover affordance where it can actually be seen", () => {
    // Recents rows darken: rest m1 to --sidebar-ink-hover is a legible ~2x
    // contrast step. This must be a real declaration, not just the
    // --sidebar-accent-foreground token: the rows pin `color:
    // var(--sidebar-foreground)` in unlayered CSS, which beats Tailwind v4's
    // LAYERED hover:text-sidebar-accent-foreground utility at any specificity.
    expect(stylesSource).toMatch(
      /\.app-history-button:hover\s*\{[^}]*color:\s*var\(--sidebar-ink-hover\);/s
    );
    expect(stylesSource).toMatch(
      /\.app-history-button\[data-active="true"\]\s*\{[^}]*color:\s*var\(--sidebar-ink-hover\);/s
    );
    // Structural nav must NOT darken on hover: already at full ink, so the step
    // to #0a0a0a is 1.13:1 — invisible, and misleading to keep as if it worked.
    // Its background shift carries the affordance instead.
    const navHover = stylesSource.match(
      /\.app-new-chat-button:hover,\s*\.app-resource-browser-button:hover,\s*\.app-bisque-browser-button:hover\s*\{[^}]*\}/s
    )?.[0];
    // Lookbehind so `border-color: transparent` does not count as a text colour.
    const TEXT_COLOR = /(?<![-\w])color\s*:/;
    expect(navHover).toBeTruthy();
    expect(navHover).toMatch(/background:/);
    expect(navHover).not.toMatch(TEXT_COLOR);
    const linkHover = stylesSource.match(/\.app-bisque-link-button:hover\s*\{[^}]*\}/s)?.[0];
    expect(linkHover).toMatch(/background:/);
    expect(linkHover).not.toMatch(TEXT_COLOR);
  });

  it("keeps Ultra Sans on its authored default glyph system", () => {
    expect(stylesSource).toMatch(/font-feature-settings:\s*"liga" 1, "calt" 1;/);
    // The custom C/O/G/s are defaults. The slashed zero remains dormant until a
    // data surface opts in, so no global stylistic set belongs here.
    expect(stylesSource).not.toMatch(/font-feature-settings:[^;]*ss02/);
    expect(stylesSource).not.toMatch(/font-feature-settings:[^;]*zero/);
  });
});

describe("response reading typography", () => {
  it("gives prose a measure without narrowing what needs the width", () => {
    // A fixed answer sample at 16px put 44rem at 83.9 characters per line and
    // the unconstrained 49rem column at 92.9. A 45rem cap keeps the intentionally
    // relaxed conversational measure near that calibrated wrap point while
    // preserving the wider column for code, tables and figures.
    // In rem, NOT ch: `ch` resolves per ELEMENT font-size, so one token handed
    // the h2 an 867px measure and the h3 763px while prose got 654px — three
    // right edges instead of one column.
    expect(tokenValue("light", "--frame-reading")).toBe("45rem");
    const measureRule = stylesSource.match(
      /\n\.pk-markdown > p,[\s\S]*?\{[^}]*max-width:\s*var\(--frame-reading\);[^}]*\}/
    )?.[0];
    expect(measureRule).toBeTruthy();
    // Narrowing a table to a prose measure re-wraps cells that were readable at
    // full width — trading one legibility problem for a worse one.
    expect(measureRule).not.toMatch(/\btable\b|\bpre\b|codeblock/);
  });

  it("keeps reading size and leading in the comfortable band", () => {
    expect(tokenValue("light", "--font-size-reading")).toBe("1rem");
    expect(tokenValue("light", "--line-height-reading")).toBe("1.625");
    // Ultra Sans Regular at 16px keeps long-form answers lighter than the
    // custom family's compact UI design point at 430 / opsz 15.
    expect(tokenValue("light", "--font-weight-reading-body")).toBe("400");
    expect(stylesSource).toMatch(
      /\.pk-message-content-plain\s*\{[^}]*font-weight:\s*var\(--font-weight-reading-body\);/s
    );
  });

  it("keeps the New Chat invitation lighter than the reading voice", () => {
    const desktopInvitation = tokenValue("light", "--font-weight-desktop-invitation");
    const invitation = tokenValue("light", "--font-weight-invitation");
    const reading = tokenValue("light", "--font-weight-reading-body");
    expect(desktopInvitation).toBe("300");
    // One question, one weight, on a desktop and a phone.
    expect(invitation).toBe("300");
    expect(reading).toBe("400");
    expect(Number(invitation)).toBeLessThan(Number(reading));
    expect(stylesSource).toMatch(
      /\.blank-chat-welcome-hero\s*\{[^}]*font-size:\s*1\.625rem;[^}]*font-weight:\s*var\(--font-weight-desktop-invitation\);/s
    );
    expect(stylesSource).toMatch(
      /\.mobile-chat-hero-title\s*\{[^}]*font-weight:\s*var\(--font-weight-invitation\);/s
    );
  });

  it("sets an answer's headings on the approved ladder: 26, 20, 16", () => {
    expect(tokenValue("light", "--type-figure")).toBe("500 1.625rem/2rem var(--font-sans)");
    expect(tokenValue("light", "--type-title")).toBe("600 1.25rem/1.75rem var(--font-sans)");
    expect(tokenValue("light", "--type-heading")).toBe("600 1rem/1.5rem var(--font-sans)");
    expect(tokenValue("light", "--type-reading")).toBe("400 1rem/1.625rem var(--font-sans)");
    // A figure is drawn at 500 and a heading at 600, so h1 takes the size and states the weight.
    expect(stylesSource).toMatch(
      /\.pk-markdown > :where\(h1\) \{[^}]*font: var\(--type-figure\);\s*font-weight: var\(--font-weight-reading-heading\);/s
    );
    // Below h3 the size stops falling. Ink says the rest.
    expect(stylesSource).toMatch(
      /\.pk-markdown > :where\(h4, h5, h6\) \{\s*color: var\(--text-secondary\);\s*\}/
    );
  });

  it("never lets inline emphasis outweigh a heading", () => {
    // h2/h3/h4 are all --font-weight-reading-heading. At 700, inline **emphasis**
    // was heavier than every heading above it, and at h4's 16px it beat the
    // heading at identical size.
    const heading = tokenValue("light", "--font-weight-reading-heading");
    const strong = tokenValue("light", "--font-weight-reading-strong");
    expect(heading).toBe("600");
    expect(strong).toBe("600");
    expect(Number(strong)).toBeLessThanOrEqual(Number(heading));
    // Weight has five values, 300 to 600. Chrome names things at 600 too, and size keeps them apart.
    expect(tokenValue("light", "--font-weight-strong")).toBe("600");
  });

  it("pins mono surfaces so they never inherit the proportional reading grade", () => {
    // Ultra Mono has its own variable weight axis. Code and data stay on the
    // nominal Regular master instead of inheriting the surrounding sans role.
    expect(tokenValue("light", "--font-weight-mono")).toBe("400");
    const mustPin = [
      /\.pk-inline-code\s*\{[^}]*font-weight:\s*var\(--font-weight-mono\);/s,
      /\.pk-code-render :where\(pre, code\)\s*\{[^}]*font-weight:\s*var\(--font-weight-mono\);/s,
    ];
    for (const pattern of mustPin) expect(stylesSource).toMatch(pattern);
  });

  it("uses Ultra Sans spacing derived by size and role", () => {
    for (const [token, value] of [
      ["display-regular", "-0.01em"],
      ["display", "-0.018em"],
      ["figure", "-0.015em"],
      ["title", "-0.012em"],
      ["heading", "-0.006em"],
    ]) {
      expect(tokenValue("light", `--tracking-${token}`), token).toBe(value);
    }
    // An answer has no tracking of its own: each heading takes the role it is set in, whole.
    expect(stylesSource).not.toMatch(/--tracking-(reading-|display-strong)/);
    for (const [heading, role] of [
      ["h1", "figure"],
      ["h2", "title"],
      ["h3, h4, h5, h6", "heading"],
    ]) {
      const start = stylesSource.indexOf(`.pk-markdown > :where(${heading}) {`);
      expect(start, heading).toBeGreaterThan(-1);
      const rule = stylesSource.slice(start, stylesSource.indexOf("}", start));
      expect(rule, heading).toContain(`font: var(--type-${role});`);
      expect(rule, heading).toContain(`letter-spacing: var(--tracking-${role});`);
    }
    expect(stylesSource).toMatch(
      /\.composer-text\s*\{[^}]*letter-spacing:\s*0;/s
    );
  });

  it("gives wide equations their own scrollport instead of amputating them", () => {
    // KaTeX sets `white-space: nowrap` on display math, and html/body are both
    // `overflow-x: clip` so the page never scrolls sideways. `clip` creates NO
    // scrollport, so the two together silently truncate a wide formula: measured
    // on a 390px phone, a radar-equation display ran to 728px with 338px
    // unreachable — no scrollbar, no gesture that could reveal it.
    const rule = stylesSource.match(
      /\.pk-markdown \.katex-display,[\s\S]*?\{[^}]*\}/
    )?.[0];
    expect(rule).toBeTruthy();
    expect(rule).toMatch(/overflow-x:\s*auto;/);
    // Must NOT be `hidden`/`clip` — those re-create the amputation.
    expect(rule).not.toMatch(/overflow-x:\s*(hidden|clip|visible);/);
    // A horizontal scrollport reports fractional vertical overflow from KaTeX's
    // negative struts, which would show a useless vertical scrollbar on tall math.
    expect(rule).toMatch(/overflow-y:\s*hidden;/);
    // The page itself must still never scroll sideways.
    expect(stylesSource).toMatch(/overflow-x:\s*clip;/);
    // Equations are NOT in the reading-width list — a formula needs the full
    // column, and narrowing it only makes the scroll longer.
    const measureRule = stylesSource.match(
      /\n\.pk-markdown > p,[\s\S]*?\{[^}]*max-width:\s*var\(--frame-reading\);[^}]*\}/
    )?.[0];
    expect(measureRule).not.toMatch(/katex/);
  });

  it("stops auto-hyphenating prose once it has a measure", () => {
    // At ~86 characters `hyphens: auto` absorbed the ragged gaps; at ~70 it fired
    // constantly ("bur-rows", "enhance-ment"), which reads as a rendering defect.
    expect(stylesSource).toMatch(
      /\.pk-markdown :where\(p, li, blockquote, a, strong, em\)\s*\{[^}]*hyphens:\s*manual;/s
    );
    // overflow-wrap still catches tokens too long to fit, so nothing overflows.
    expect(stylesSource).toMatch(
      /\.pk-markdown :where\(p, li, blockquote, td, th, a, strong, em\)\s*\{[^}]*overflow-wrap:\s*break-word;/s
    );
  });
});
