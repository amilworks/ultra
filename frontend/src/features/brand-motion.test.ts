import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

const tokensSource = readFileSync(path.join(process.cwd(), "src/tokens.css"), "utf8");

const transitionDeclarations = (): string[] =>
  [...stylesSource.matchAll(/transition\s*:\s*([^;]+);/g)].map((match) => match[1]);

/**
 * Motion is a brand signature here, not a per-component decision: one curve,
 * cubic-bezier(0.16, 1, 0.3, 1), so surfaces settle instead of sliding and the
 * product is recognisable with the logo cropped out.
 *
 * These are guards against drift, not a style preference. The curve was applied
 * to 59 declarations at once; without a test the next hand-written `ease` puts
 * a second gesture back into the product and nobody notices, because a wrong
 * easing curve looks like nothing at all — it just feels slightly off.
 */
describe("brand motion gesture", () => {
  it("defines exactly one house curve", () => {
    expect(tokensSource).toMatch(/--motion-ease:\s*cubic-bezier\(0\.16,\s*1,\s*0\.3,\s*1\);/);
    // One literal definition of the curve. Any second literal is a fork of the
    // gesture, even if the numbers happen to match today.
    expect((tokensSource + stylesSource).match(/cubic-bezier\(0\.16,\s*1,\s*0\.3,\s*1\)/g)).toHaveLength(1);
  });

  it("never leaves a bare `ease` in a transition", () => {
    const offenders = transitionDeclarations()
      // var(--motion-ease) contains the substring
      // "ease" and is the correct form — strip it before looking for strays.
      .map((declaration) => declaration.replace(/var\(--[\w-]*ease\)/g, ""))
      // ease-in / ease-out / ease-in-out are distinct named curves, not the
      // generic default this guards against.
      .filter((declaration) => /\bease\b(?!-)/.test(declaration));

    expect(offenders, `bare \`ease\` found in: ${offenders.join(" | ")}`).toEqual([]);
  });

  it("keeps the documented exemptions and nothing more", () => {
    const named = transitionDeclarations().flatMap(
      (declaration) =>
        declaration.match(/\blinear\b|\bsteps\([^)]*\)|\bease-in-out\b|\bease-out\b|\bease-in\b/g) ?? []
    );
    // Discrete flips and continuous indicators legitimately opt out; a growing
    // list here means the gesture is being negotiated away one component at a
    // time, which is exactly the drift this suite exists to catch.
    //   linear x2 — `visibility 0s linear <delay>`, an instant state flip that
    //               must not interpolate (see the sidebar rail's slim rules: a
    //               0-opacity control is still tabbable, so visibility has to
    //               flip rather than fade).
    expect(named.sort()).toEqual(["linear", "linear"]);
  });

  it("only ever animates `visibility` with linear, never a real property", () => {
    // Guards the exemption above from being borrowed: `linear` is permitted
    // because visibility cannot meaningfully interpolate, not because linear is
    // an acceptable second gesture for geometry or colour.
    for (const declaration of transitionDeclarations()) {
      for (const segment of declaration.split(",")) {
        if (/\blinear\b/.test(segment)) {
          expect(segment).toMatch(/visibility/);
        }
      }
    }
  });

  it("takes every duration from a token, and none is longer than 280ms", () => {
    const declarations = transitionDeclarations();
    // A number written here is one the table of times does not know. `0s` and `0ms` are no time at all.
    expect(declarations.flatMap((declaration) => declaration.match(/\b[1-9]\d*ms|\b\d*\.\d+s/g) ?? [])).toEqual([]);

    // Through the token to its value, or a slow one would pass by its name.
    const times = new Map(
      [...tokensSource.matchAll(/--motion-([\w-]+):\s*(\d+)ms;/g)].map(([, name, ms]) => [name, Number(ms)])
    );
    const used = new Set(
      declarations.flatMap((declaration) => [...declaration.matchAll(/var\(--motion-([\w-]+)\)/g)].map(([, name]) => name))
    );
    used.delete("ease");
    expect(used).toContain("icon");
    for (const name of used) expect(times.has(name), name).toBe(true);
    expect(Math.max(...times.values())).toBe(280);
    expect(Math.min(...times.values())).toBe(times.get("press"));
  });
});
