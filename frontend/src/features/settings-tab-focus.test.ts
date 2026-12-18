import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

describe("Settings section keyboard focus", () => {
  it("keeps a visible focus outline inside the scrollable tab strip", () => {
    const focusRules = [
      ...stylesSource.matchAll(
        /\.app-settings-nav-item\[data-slot="tabs-trigger"\]:focus-visible\s*\{([^}]*)\}/gs
      ),
    ];
    const focusRule = focusRules.find((match) => match[1].includes("outline:"));

    expect(focusRule, "Settings tab focus outline rule is missing").toBeDefined();
    expect(focusRule?.[1]).toMatch(/outline:\s*2px solid var\(--ring\);/);
    expect(focusRule?.[1]).toMatch(/outline-offset:\s*-2px;/);
  });

  it("draws keyboard focus as the ring alone, never the pointer hover wash", () => {
    // Radix Tabs activates a tab on focus here, so the focused tab is the active
    // one and keeps its active fill; only the pointer gets the hover wash.
    const rules = [
      ...stylesSource.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]*)\{([^{}]*)\}/g),
    ];
    const focusRules = rules.filter(
      ([, selector]) =>
        selector.includes(".app-settings-nav-item") && selector.includes(":focus-visible")
    );
    expect(focusRules.length).toBeGreaterThan(0);
    for (const [, selector, body] of focusRules) {
      expect(body, `${selector.trim()} paints a background`).not.toMatch(/background/);
    }
    const hoverRule = rules.find(
      ([, selector]) =>
        selector.trim() === '.app-settings-nav-item[data-slot="tabs-trigger"]:hover'
    );
    expect(hoverRule?.[2]).toMatch(/background:/);
  });
});
