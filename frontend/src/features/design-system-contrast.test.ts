import { describe, expect, it } from "vitest";

import { contrast, over } from "../../design-system/ladder.mjs";
import {
  DAY,
  GLASS,
  NIGHT,
  PIGMENT_GROUNDS,
  STATE,
  TEXT_GROUNDS,
  type MeridianTheme,
} from "../../design-system/tokens.mjs";

/**
 * The contrast floors of the Meridian palette, computed from the source of
 * truth (design-system/tokens.mjs) with the solver that produced it. A palette
 * change that breaks a floor fails here before it reaches tokens.css; the sync
 * test then holds tokens.css to the source.
 */

const THEMES: MeridianTheme[] = [DAY, NIGHT];
const INKS = ["ink0", "ink1", "ink2", "ink3", "ink4"] as const;
const PIGMENTS = ["danger", "warn", "success", "live"] as const;

/** `ink` at `alpha` composited over `ground`, as the browser paints it. */
const inkOver = (ink: string, alpha: number, ground: string): string => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(ink.slice(i, i + 2), 16));
  return over(`rgba(${r}, ${g}, ${b}, ${alpha})`, ground);
};

describe.each(THEMES)("Meridian $name", (theme) => {
  it("holds AA for every text rung (m0-m2) on every ground that carries text", () => {
    for (const ground of TEXT_GROUNDS) {
      for (const rung of ["ink0", "ink1", "ink2"] as const) {
        const ratio = contrast(theme[rung], theme[ground]);
        expect(ratio, `${rung} on ${ground}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("keeps the ladder a ladder: strictly descending, m0 body ink, m3 and m4 below text", () => {
    const ratios = INKS.map((rung) => contrast(theme[rung], theme.main));
    for (let i = 1; i < ratios.length; i += 1) {
      expect(ratios[i], `${INKS[i]} below ${INKS[i - 1]}`).toBeLessThan(ratios[i - 1]);
    }
    expect(ratios[0]).toBeGreaterThanOrEqual(14);
    expect(ratios[1]).toBeGreaterThanOrEqual(7);
    // m3 is for large text and UI edges, m4 for hairlines: neither may be
    // mistaken for a text rung.
    expect(ratios[3]).toBeLessThan(4.5);
    expect(ratios[4]).toBeLessThan(2);
  });

  it("sets every status pigment as AA text on the grounds it is used on", () => {
    for (const ground of PIGMENT_GROUNDS) {
      for (const pigment of PIGMENTS) {
        const ratio = contrast(theme[pigment], theme[ground]);
        expect(ratio, `${pigment} on ${ground}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("draws the focus ring at 3:1 or better on every ground", () => {
    for (const ground of TEXT_GROUNDS) {
      expect(contrast(theme.ring, theme[ground]), `ring on ${ground}`).toBeGreaterThanOrEqual(3);
    }
  });

  it("edges an unchecked checkbox or switch at 3:1 or better on every ground", () => {
    const alpha = STATE.controlEdge / 100;
    for (const ground of TEXT_GROUNDS) {
      const edge = inkOver(theme.ink0, alpha, theme[ground]);
      expect(contrast(edge, theme[ground]), `control edge on ${ground}`).toBeGreaterThanOrEqual(3);
    }
  });

  it("keeps a highlighted menu row legible once it promotes its muted ink to m1", () => {
    // The highlight is the pressed step over the raised float. Muted detail
    // promotes to m1 there (the chrome grammar), so m0 and m1 carry the row.
    const row = inkOver(theme.ink0, STATE.fill2 / 100, theme.raised);
    expect(contrast(theme.ink0, row)).toBeGreaterThanOrEqual(4.5);
    expect(contrast(theme.ink1, row)).toBeGreaterThanOrEqual(4.5);
    // And the highlight must read as a position, not vanish into the float.
    expect(contrast(row, theme.raised)).toBeGreaterThanOrEqual(1.25);
  });

  it("keeps words legible on every fill, on every ground, once they step up a rung", () => {
    // A row under the pointer or selected promotes ink 2 to ink 1, so ink 1 is the least a fill carries. Fill 3 is a button being pressed, whose label is full ink.
    for (const ground of TEXT_GROUNDS) {
      for (const step of [STATE.fill1, STATE.fill2]) {
        const filled = inkOver(theme.ink0, step / 100, theme[ground]);
        expect(contrast(theme.ink1, filled), `ink 1 on ${step}% over ${ground}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("sets filled-button labels AA on ink and on danger, at rest, under the pointer and pressed", () => {
    for (const share of [100, STATE.solidOver, STATE.solidDown]) {
      expect(contrast(theme.onInk, inkOver(theme.ink0, share / 100, theme.main)), `ink ${share}%`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(theme.onInk, inkOver(theme.danger, share / 100, theme.ink0)), `danger ${share}%`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("keeps inline code legible on its own fill", () => {
    for (const ground of ["main", "raised"] as const) {
      expect(contrast(theme.codeInk, over(theme.codeFill, theme[ground])), ground).toBeGreaterThanOrEqual(4.5);
    }
  });
});

describe("Meridian across themes", () => {
  it("reads on glass over the brightest image there is", () => {
    const glass = over(GLASS.fill, "#ffffff");
    expect(contrast(GLASS.ink, glass)).toBeGreaterThanOrEqual(7);
    expect(contrast(GLASS.ink, over(GLASS.hover, glass))).toBeGreaterThanOrEqual(4.5);
  });

  it("separates Night's surfaces by value, so only floats need a shadow", () => {
    // The charcoal ladder's reason for being: every ground is a visible step
    // from the working surface (the near-black Night sat within 1.07x).
    for (const ground of ["page", "raised", "sunk", "sidebar"] as const) {
      expect(contrast(NIGHT[ground], NIGHT.main), `Night ${ground}`).toBeGreaterThanOrEqual(1.05);
    }
    // Day's raised value is within 1.03x of the page, which is why a resting
    // card keeps a hairline edge in Day and none in Night.
    expect(contrast(DAY.raised, DAY.main)).toBeLessThan(1.05);
    expect(DAY.raisedEdge).toBe("var(--line)");
    expect(NIGHT.raisedEdge).toBe("transparent");
  });

  it("gives Night's muted rung Day's legibility on the working surface", () => {
    const day = contrast(DAY.ink2, DAY.main);
    const night = contrast(NIGHT.ink2, NIGHT.main);
    expect(Math.abs(day - night)).toBeLessThan(0.2);
  });
});
