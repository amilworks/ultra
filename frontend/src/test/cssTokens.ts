/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";

/**
 * The custom properties a theme ends up with, read from source: tokens.css
 * (written by design-system/build-tokens.mjs), then the aliases in styles.css.
 * Tests ask this for a token instead of matching a file's text, so they hold
 * the value and not the place it is written.
 */
const source = (file: string): string =>
  readFileSync(path.join(process.cwd(), "src", file), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

const collect = (selector: ":root" | ".dark"): Map<string, string> => {
  const vars = new Map<string, string>();
  for (const css of [source("tokens.css"), source("styles.css")]) {
    // Top-level rules only: a selector at column 0. Media overrides are indented.
    for (const [, name, body] of css.matchAll(/(?:^|\n)([^\s{}][^{}\n]*) \{([^{}]*)\}/g)) {
      if (name.trim() !== selector) continue;
      for (const [, key, value] of body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
        vars.set(key, value.replace(/\s+/g, " ").trim());
      }
    }
  }
  return vars;
};

export const lightTokens = collect(":root");
/** Only what Night changes. */
export const nightOverrides = collect(".dark");
export const darkTokens = new Map([...lightTokens, ...nightOverrides]);

/** A theme's value for a token, following `var(--x)` aliases to the end. */
export const tokenValue = (theme: "light" | "dark", name: string): string | undefined => {
  const vars = theme === "dark" ? darkTokens : lightTokens;
  let value = vars.get(name);
  for (let hop = 0; hop < 10; hop += 1) {
    const alias = value?.match(/^var\((--[\w-]+)\)$/);
    if (!alias) break;
    value = vars.get(alias[1]);
  }
  return value;
};
