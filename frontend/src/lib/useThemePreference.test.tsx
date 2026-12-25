/// <reference types="node" />

import { readFileSync } from "node:fs";
import { useLayoutEffect } from "react";
import { render } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { tokenValue } from "@/test/cssTokens";

import { useThemePreference } from "./useThemePreference";

afterEach(() => {
  vi.unstubAllGlobals();
  for (const element of [document.documentElement, document.body]) {
    element.classList.remove("dark");
    element.removeAttribute("data-theme");
    element.removeAttribute("style");
  }
});

it("sets the theme before the browser paints, so that a dark room does not flash", () => {
  vi.stubGlobal("matchMedia", () => ({ matches: true, addEventListener() {}, removeEventListener() {} }));
  const painted: (string | null)[] = [];
  const App = () => {
    useThemePreference("system");
    useLayoutEffect(() => {
      painted.push(document.documentElement.getAttribute("data-theme"));
    });
    return null;
  };
  render(<App />);
  expect(painted[0]).toBe("dark");
});

it("has the ground of Night in the page itself, for the time before the app", () => {
  const page = readFileSync("index.html", "utf8");
  const ground = page.match(
    /@media \(prefers-color-scheme: dark\) \{\s*html:not\(\[data-theme\]\) body \{\s*background: (#\w+);/
  );
  expect(ground?.[1]).toBe(tokenValue("dark", "--bg-page"));
});
