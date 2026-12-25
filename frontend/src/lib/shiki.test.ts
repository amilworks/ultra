import { describe, expect, it } from "vitest";

import { tokenValue } from "@/test/cssTokens";

import { codeToHtml } from "./shiki";

const luminance = (hex: string): number => {
  const [r, g, b] = [1, 3, 5].map((at) => {
    const channel = Number.parseInt(hex.slice(at, at + 2), 16) / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

const contrast = (ink: string, ground: string): number => {
  const [light, dark] = [luminance(ink), luminance(ground)].sort((a, b) => b - a);
  return (light + 0.05) / (dark + 0.05);
};

// Keywords, an argument name, numbers, strings, a decorator, comments, and in diff the added green.
const SAMPLES = [
  ["python", '@cache\ndef merge(boxes, t=0.5):\n    """Doc."""\n    return sorted(boxes, key=lambda b: -b.s)  # best first'],
  ["typescript", "const x: number = 3; // three\nclass A<T> extends B {}"],
  ["html", '<!-- note --><p class="a">Text</p>'],
] as const;

describe("code colours", () => {
  it.each(["light", "dark"] as const)("stay readable on the sunk surface in %s", async (theme) => {
    const ground = tokenValue(theme, "--bg-sunk")!;
    for (const [lang, code] of SAMPLES) {
      const html = await codeToHtml({ code, lang, theme: `github-${theme}` });
      const inks = new Set([...html.matchAll(/<span style="color:(#[0-9a-f]{6})/gi)].map((m) => m[1]));
      expect(inks.size, lang).toBeGreaterThan(1);
      for (const ink of inks) {
        expect(contrast(ink, ground), `${lang} ${ink} on ${ground}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });
});
