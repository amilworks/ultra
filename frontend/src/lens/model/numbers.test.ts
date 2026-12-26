import { describe, expect, it, vi } from "vitest";
import { digitsFor, fixed, grouped, parseNumber, plain, roundStep, short, toStep } from "./numbers";

/** How the positions of neighbouring samples read. */
const positions = (start: number, step: number, count: number): string[] =>
  Array.from({ length: count }, (_, sample) => fixed(start + sample * step, digitsFor(step)));

describe("a position has as many digits as tell two neighbours apart", () => {
  it.each([
    [5, 0],
    [1, 0],
    [0.5, 1],
    [0.25, 1],
    [0.1, 1],
    [0.099, 2],
    [0.065, 2],
    [2.5e-7, 7],
  ])("for a step of %d these are %i", (step, digits) => {
    expect(digitsFor(step)).toBe(digits);
  });

  it("and not one more because a file stores its numbers with 32 bits", () => {
    expect([1, 0.1, 0.01, 0.001].map((step) => digitsFor(Math.fround(step)))).toEqual([0, 1, 2, 3]);
  });

  it("and never more than twelve", () => {
    expect([1e-12, 1e-13, 1e-300].map(digitsFor)).toEqual([12, 12, 12]);
  });

  it("and none without a step", () => {
    expect([0, -1, Number.NaN, Number.POSITIVE_INFINITY].map(digitsFor)).toEqual([0, 0, 0, 0]);
  });

  it("and no two of them read the same, also where each one is a half", () => {
    expect(positions(0.05, 0.1, 4)).toEqual(["0.1", "0.2", "0.3", "0.4"]);
    expect(new Set(positions(-25.6 + 0.05, 0.1, 512)).size).toBe(512);
    expect(new Set(positions(0.5, 1, 512)).size).toBe(512);
    expect(new Set(positions(Math.fround(0.005), Math.fround(0.01), 512)).size).toBe(512);
  });
});

it("rounds to the nearest, and what is almost a half as if it were one", () => {
  expect([0.149, 0.15, 0.151].map((value) => fixed(value, 1))).toEqual(["0.1", "0.2", "0.2"]);
  // Numbers in the browser cannot hold 1.005. The nearest one is a little less.
  expect([1.004, 1.005, -1.234].map((value) => fixed(value, 2))).toEqual(["1.00", "1.01", "-1.23"]);
  expect(fixed(12.34567, 4)).toBe("12.3457");
});

it("writes zero without a sign", () => {
  expect([fixed(-0.04, 1), fixed(-0, 0), plain(-0), short(-0)]).toEqual(["0.0", "0", "0", "0"]);
});

it("leaves out digits that only come from calculating", () => {
  expect(plain(0.1 + 0.2)).toBe("0.3");
  expect(plain(3 * 0.7)).toBe("2.1");
  expect(plain(128.4375)).toBe("128.4375");
  expect(plain(1 / 3)).toBe("0.333333333333");
});

it("leaves out those that come from storing a number with 32 bits", () => {
  expect([0.37, 0.1, 1.234567, -273.15].map((value) => plain(Math.fround(value)))).toEqual([
    "0.37",
    "0.1",
    "1.234567",
    "-273.15",
  ]);
  // Nine digits tell every one of them apart.
  expect(Number(plain(Math.fround(1 / 3)))).toBeCloseTo(1 / 3, 7);
  expect(Math.fround(Number(plain(Math.fround(Math.PI))))).toBe(Math.fround(Math.PI));
  // These are what the file says.
  expect([1 / 4096, 123456792, 0.12345678912].map((value) => plain(value))).toEqual([
    "0.000244140625",
    "123456792",
    "0.12345678912",
  ]);
});

describe("a value that is not whole has six digits", () => {
  it.each([
    [0.123456789, "0.123457"],
    [-1024.4321, "-1024.43"],
    [123456.7, "123457"],
    // 0.1 as 32 bits hold it.
    [0.10000000149011612, "0.1"],
    [1.23456789e-9, "1.23457e-9"],
  ])("%d is %s", (value, text) => {
    expect(short(value)).toBe(text);
  });

  it("but never loses one of those before the point", () => {
    expect(short(1234567.89)).toBe("1234568");
    expect([12345.6, -12345.6].map((value) => plain(value, 4))).toEqual(["12346", "-12346"]);
  });
});

it("writes a whole value with all its digits", () => {
  expect([short(37), short(-1024), short(4294967295)]).toEqual(["37", "-1024", "4294967295"]);
  expect(short(2 ** 53)).toBe("9007199254740992");
});

describe("a count", () => {
  it("has a comma between its thousands, also in a browser that writes points there", () => {
    const written = Number.prototype.toLocaleString;
    const german = vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (
      this: number,
      language?: Intl.LocalesArgument,
    ) {
      return written.call(this, language ?? "de-DE");
    });
    expect([(1024).toLocaleString(), grouped(1024), grouped(12)]).toEqual(["1.024", "1,024", "12"]);
    german.mockRestore();
  });
});

describe("a round step", () => {
  it.each([
    [2000, 200, 10],
    [1999, 200, 1],
    [1, 200, 0.001],
    [0.2, 200, 0.001],
    [0.002, 200, 0.00001],
  ])("divides %d into at least %i parts: %d", (range, parts, step) => {
    expect(roundStep(range, parts)).toBe(step);
  });

  it("is 1 where there is nothing to divide", () => {
    expect([roundStep(0, 200), roundStep(Number.POSITIVE_INFINITY, 200)]).toEqual([1, 1]);
  });
});

it("finds the nearest multiple of a step, whatever the step is", () => {
  expect(toStep(0.29, 0.1)).toBe(0.3);
  expect(toStep(0.3, 0.25)).toBe(0.25);
  expect(toStep(1.1, 0.4)).toBe(1.2);
  expect(toStep(-7, 5)).toBe(-5);
});

describe("a typed number", () => {
  it.each([
    ["43", 43],
    [" 12.5 ", 12.5],
    [".5", 0.5],
    ["5.", 5],
    ["+3", 3],
    ["1e5", 100_000],
    ["2.5E-3", 0.0025],
  ])("%j is %d", (text, value) => {
    expect(parseNumber(text)).toBe(value);
  });

  it("may have a comma instead of the point", () => {
    expect(parseNumber("12,5")).toBe(12.5);
    expect(parseNumber("-0,25")).toBe(-0.25);
    expect(["0,500", "-0,125", "1234,567", "2,0005"].map(parseNumber)).toEqual([
      0.5, -0.125, 1234.567, 2.0005,
    ]);
  });

  it("may have its thousands apart, as the screen writes them", () => {
    expect(["3,000", "-12,000", "1,200,000", "1,234.5", "4,000e2"].map(parseNumber)).toEqual([
      3000, -12_000, 1_200_000, 1234.5, 400_000,
    ]);
    // Elsewhere a space is between them, which may be a narrow one.
    expect(["3 000", "1 234,5", "1\u202f200\u202f000"].map(parseNumber)).toEqual([
      3000, 1234.5, 1_200_000,
    ]);
  });

  it("may have a minus sign that is not a hyphen, also in the exponent", () => {
    expect(["−5", "–5", "‐5", "‑5"].map(parseNumber)).toEqual([-5, -5, -5, -5]);
    expect(parseNumber("−1,5e−3")).toBe(-0.0015);
  });

  it.each([
    ["", " ", "-", ".", "e5", "1.2.3", "12 mm", "0x10", "Infinity", "1e999"],
    // What could be meant in two ways, or in none.
    ["1.234,5", "1,234,5", "12,34,567", "1 23", "1,200 000"],
  ].flat())("%j is none", (text) => {
    expect(parseNumber(text)).toBeNull();
  });
});
