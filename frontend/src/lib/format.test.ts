import { describe, expect, it } from "vitest";

import { formatDurationSeconds, formatElapsed, formatTokens } from "./format";

describe("formatTokens", () => {
  it("renders small counts verbatim", () => {
    expect(formatTokens(0)).toBe("0");
    expect(formatTokens(1)).toBe("1");
    expect(formatTokens(999)).toBe("999");
  });

  it("compacts thousands, millions, and billions", () => {
    expect(formatTokens(1500)).toBe("1.5K");
    expect(formatTokens(14570)).toBe("14.6K");
    expect(formatTokens(812304)).toBe("812K");
    expect(formatTokens(1_250_000)).toBe("1.3M");
    expect(formatTokens(19_900_000_000)).toBe("19.9B");
  });

  it("guards against invalid input", () => {
    expect(formatTokens(-50)).toBe("0");
    expect(formatTokens(Number.NaN)).toBe("0");
  });
});

describe("formatElapsed", () => {
  it("writes a wait the way people say it, two units at most", () => {
    expect(formatElapsed(0.3)).toBe("1 s");
    expect(formatElapsed(8)).toBe("8 s");
    expect(formatElapsed(60)).toBe("1 min");
    expect(formatElapsed(72)).toBe("1 min 12 s");
    expect(formatElapsed(3600)).toBe("1 h");
    expect(formatElapsed(7_380)).toBe("2 h 3 min");
  });

  it("carries a rounded-up hour instead of writing 60 min", () => {
    expect(formatElapsed(7_199)).toBe("2 h");
  });

  it("is null when there is nothing to say", () => {
    for (const value of [0, -5, Number.NaN, null, undefined]) {
      expect(formatElapsed(value)).toBeNull();
    }
  });
});

describe("formatDurationSeconds", () => {
  it("renders hours and minutes for long tasks", () => {
    expect(formatDurationSeconds(38580)).toBe("10h 43m");
    expect(formatDurationSeconds(3600)).toBe("1h 0m");
  });

  it("renders minutes and seconds for shorter tasks", () => {
    expect(formatDurationSeconds(125)).toBe("2m 5s");
    expect(formatDurationSeconds(42)).toBe("42s");
  });

  it("renders an em dash for empty or invalid durations", () => {
    expect(formatDurationSeconds(0)).toBe("—");
    expect(formatDurationSeconds(-1)).toBe("—");
    expect(formatDurationSeconds(Number.NaN)).toBe("—");
  });
});
