/// <reference types="node" />

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { expect, it } from "vitest";

/**
 * The ratchet: scripts/design-contract.mjs counts every place a screen skips the
 * design system, and design-system/budget.json holds each count at or below
 * where it was. Lower a line with `node scripts/design-contract.mjs --write`.
 */
const contract = (...args: string[]): string =>
  execFileSync(process.execPath, ["scripts/design-contract.mjs", ...args], {
    cwd: process.cwd(),
    encoding: "utf8",
  });

it("keeps every design rule within its budget", () => {
  const report = contract();
  expect(report).not.toMatch(/OVER by|no budget/);
}, 20_000);

it("never reads a token that nobody defines", () => {
  // An undefined var() drops the whole declaration in silence: no error, no warning, just the wrong colour.
  expect(contract("--list", "undefined-token").trim()).toBe("");
}, 20_000);

it("counts a title that is a tooltip, not one a component writes on the page", () => {
  const src = mkdtempSync(path.join(tmpdir(), "design-contract-"));
  try {
    writeFileSync(
      path.join(src, "screen.tsx"),
      `const Heading = forwardRef(({ title }, ref) => <h2 ref={ref}>{title}</h2>);
function Button(props) { return <button {...props} />; }
export const Screen = ({ name }) => (
  <Heading title="Versions">
    <Button title="Close" />
    <span title={name}>{name}</span>
    <iframe title="Report preview" />
  </Heading>
);`,
    );
    const hits = contract("--src", src, "--list", "native-title").trim().split("\n");
    expect(hits).toEqual(['screen.tsx:5  title="Close"', "screen.tsx:6  title={name}"]);
  } finally {
    rmSync(src, { recursive: true });
  }
}, 20_000);

it("names every rule in the budget, so a new rule cannot ship without one", () => {
  const budget = JSON.parse(readFileSync(path.join(process.cwd(), "design-system/budget.json"), "utf8"));
  const rules = [...contract().matchAll(/^([\w-]+)\s+\d+\s/gm)].map((match) => match[1]);
  expect(Object.keys(budget).sort()).toEqual(rules.sort());
}, 20_000);
