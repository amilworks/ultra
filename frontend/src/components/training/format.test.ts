import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { formatDay, formatTimestamp } from "./format";

describe("training dates", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 11, 22, 12));
  });
  afterEach(() => {
    vi.useRealTimers();
  });
  const at = (year: number) => new Date(year, 8, 2, 13, 30).toISOString();

  it("say the year only when it isn't this one", () => {
    expect(formatDay(at(2026))).not.toContain("2026");
    expect(formatDay(at(2025))).toContain("2025");
    expect(formatTimestamp(at(2026))).not.toContain("2026");
    expect(formatTimestamp(at(2025))).toContain("2025");
  });
  it("keep a missing date a dash", () => {
    expect(formatDay(null)).toBe("—");
    expect(formatTimestamp(null)).toBe("—");
  });
});
