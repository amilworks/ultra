import { describe, expect, it } from "vitest";

import {
  countSteps,
  formatAdminDateTime,
  formatCount,
  formatDuration,
  formatShare,
  sentenceCase,
} from "./admin-format";

describe("admin format", () => {
  it("never marks an axis of whole things between two of them", () => {
    expect(countSteps([])).toBe(2);
    expect(countSteps([0, 1])).toBe(2);
    expect(countSteps([2, 1])).toBe(3);
    expect(countSteps([40, 3])).toBe(5);
  });

  it("names the year only when it isn't this one", () => {
    const year = new Date().getFullYear();
    expect(formatAdminDateTime(`${year}-06-15T12:00:00Z`)).not.toContain(String(year));
    expect(formatAdminDateTime(`${year - 1}-06-15T12:00:00Z`)).toContain(String(year - 1));
    expect(formatAdminDateTime(null)).toBe("—");
    expect(formatAdminDateTime("soon")).toBe("soon");
  });

  it("writes the server's share of 0 to 1 as percent", () => {
    expect(formatShare(0.932)).toBe("93%");
    expect(formatShare(1)).toBe("100%");
    // Five of 1,250 failed, so not all of them succeeded.
    expect(formatShare(0.996)).toBe("99.6%");
    expect(formatShare(0.9999)).toBe("99.9%");
    expect(formatShare(0.002)).toBe("0.2%");
    expect(formatShare(0)).toBe("0%");
    expect(formatShare(null)).toBe("0%");
  });

  it("keeps a short time, none and an unknown one apart", () => {
    expect(formatDuration(0.4)).toBe("400 ms");
    expect(formatDuration(0.0002)).toBe("1 ms");
    expect(formatDuration(0)).toBe("0 s");
    expect(formatDuration(null)).toBe("—");
    expect(formatDuration(30)).toBe("30 s");
    expect(formatDuration(1210)).toBe("20.2 min");
    expect(formatDuration(5420)).toBe("1.5 h");
  });

  it("writes counts and the server's statuses for a person", () => {
    expect(formatCount(1284)).toBe("1,284");
    expect(formatCount(undefined)).toBe("0");
    expect(sentenceCase("waiting_for_input")).toBe("Waiting for input");
    expect(sentenceCase("")).toBe("");
  });
});
