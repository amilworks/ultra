import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { colorMaps } from "../engine/protocol.examples";
import { CHANNEL_COLORS, COLOR_MAPS, solidOf } from "./colors";

it("offers the colours that the engine gives to channels without one", () => {
  const source = readFileSync("../engine/crates/lens-core/src/color/mod.rs", "utf8");
  const list = /CHANNEL_COLORS: \[Rgb; \d+\] = \[([\s\S]*?)\];/.exec(source)?.[1] ?? "";
  const colors = [...list.matchAll(/0x([0-9a-f]{2}), 0x([0-9a-f]{2}), 0x([0-9a-f]{2})/g)].map(
    ([, ...parts]) => `#${parts.join("")}`,
  );
  expect(colors.length).toBeGreaterThan(5);
  expect(CHANNEL_COLORS.slice(0, colors.length).map(({ color }) => color)).toEqual(colors);
});

it("has a name for every colour map", () => {
  expect(Object.keys(COLOR_MAPS).sort()).toEqual(Object.keys(colorMaps).sort());
});

it("stands for a channel with its colour, and for gray with white", () => {
  expect(solidOf({ solid: "#1e90ff" })).toBe("#1e90ff");
  expect(solidOf({ map: "gray" })).toBe("#ffffff");
});
