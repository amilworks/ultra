import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { colorMaps } from "../engine/protocol.examples";
import { CHANNEL_COLORS, COLOR_MAPS, MARK_COLORS, solidOf } from "./colors";

/** The colours in a list of the engine. */
const inEngine = (name: string): string[] => {
  const source = readFileSync("../engine/crates/lens-core/src/color/mod.rs", "utf8");
  const written = new RegExp(`${name}: \\[Rgb; \\d+\\] = \\[([\\s\\S]*?)\\];`);
  const list = written.exec(source)?.[1] ?? "";
  return [...list.matchAll(/0x([0-9a-f]{2}), 0x([0-9a-f]{2}), 0x([0-9a-f]{2})/g)].map(
    ([, ...parts]) => `#${parts.join("")}`,
  );
};

it("offers the colours that the engine gives to channels without one", () => {
  const colors = inEngine("CHANNEL_COLORS");
  expect(colors.length).toBeGreaterThan(5);
  expect(CHANNEL_COLORS.slice(0, colors.length).map(({ color }) => color)).toEqual(colors);
});

it("explains the marks in the colours that the engine gives them", () => {
  expect([MARK_COLORS.below, MARK_COLORS.above]).toEqual(inEngine("MARKS"));
});

it("has a name for every colour map", () => {
  expect(Object.keys(COLOR_MAPS).sort()).toEqual(Object.keys(colorMaps).sort());
});

it("stands for a channel with its colour, and for gray with white", () => {
  expect(solidOf({ solid: "#1e90ff" })).toBe("#1e90ff");
  expect(solidOf({ map: "gray" })).toBe("#ffffff");
});
