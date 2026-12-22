import { describe, expect, it } from "vitest";

import { countSteps, formatAdminDateTime, formatCount, sentenceCase } from "./admin-format";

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

  it("writes counts and the server's statuses for a person", () => {
    expect(formatCount(1284)).toBe("1,284");
    expect(formatCount(undefined)).toBe("0");
    expect(sentenceCase("waiting_for_input")).toBe("Waiting for input");
    expect(sentenceCase("")).toBe("");
  });
});
