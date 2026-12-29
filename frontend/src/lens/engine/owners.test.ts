import { describe, expect, it } from "vitest";

import { Owners } from "./owners";

describe("Owners", () => {
  it("gives new chunks to the workers in turn", () => {
    const owners = new Owners(3);
    // Numbers with a pattern, as neighbouring chunks have them.
    const chunks = [0, 6, 12, 18, 24, 30, 36];
    expect(chunks.map((chunk) => owners.of(chunk))).toEqual([0, 1, 2, 0, 1, 2, 0]);
  });

  it("sends whatever needs a chunk to the worker that has it", () => {
    const owners = new Owners(4);
    const first = [7, 8, 9].map((chunk) => owners.of(chunk));
    expect([9, 7, 8, 7].map((chunk) => owners.of(chunk))).toEqual([
      first[2],
      first[0],
      first[1],
      first[0],
    ]);
  });

  it("forgets chunks that nobody has asked for in a long time", () => {
    const owners = new Owners(2);
    expect([owners.of(-1), owners.of(-2)]).toEqual([0, 1]);
    const always = Array.from({ length: 20_001 }, (_, chunk) => {
      owners.of(chunk);
      return owners.of(-2);
    });
    expect(new Set(always)).toEqual(new Set([1]));
    expect(owners.of(-1)).toBe(1);
  });
});
