import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const readSource = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

describe("signed-out screens", () => {
  const styles = readSource("src/styles.css");
  const authScreen = readSource("src/components/auth/AuthScreen.tsx");
  const shellScreens = readSource("src/components/auth/AuthShellScreens.tsx");

  it("holds still: no drift, no typing, no caret, no sheen and no spinner", () => {
    expect(styles).not.toMatch(/@keyframes auth-/);
    for (const [, body] of styles.matchAll(/\.auth-[^{}]*\{([^{}]*)\}/g)) {
      expect(body).not.toMatch(/animation|transition|transform/);
    }
    for (const source of [authScreen, shellScreens]) {
      expect(source).not.toMatch(/useTextStream|setInterval|setTimeout|animate-|Loader\b/);
    }
  });

  it("is drawn with the shared parts, and keeps one rule of its own: the picture", () => {
    expect([...new Set([...styles.matchAll(/\.(auth-[\w-]+)/g)].map(([, name]) => name))]).toEqual([
      "auth-screen-hero",
    ]);
    for (const part of ["field", "input", "button", "problem", "tabs"]) {
      expect(authScreen, part).toContain(`from "@/components/ui/${part}"`);
    }
    // The picture is dark in both themes, so its words take the ink made for that, wordmark included.
    expect(styles).toMatch(/\.auth-screen-hero\s*\{[^}]*color:\s*var\(--on-glass\);/s);
    expect(authScreen).toMatch(/auth-screen-logo[\s\S]{0,300}<BrandWordmark \/>/);
  });
});
