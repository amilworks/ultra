import { describe, expect, it, vi } from "vitest";

import {
  derivePastedTitle,
  findQueryMatches,
  formatResourceDay,
  groupResourcesByDateSection,
  isPastedTextName,
  readResourceError,
  resourceDisplayName,
  resourceNameTail,
} from "./presentation";

describe("resourceDisplayName", () => {
  it("uses the original name when it is not an internal path", () => {
    expect(
      resourceDisplayName({ original_name: "scan.tif", file_id: "abc" })
    ).toBe("scan.tif");
  });
});

describe("isPastedTextName", () => {
  it("matches the chat paste naming scheme, with and without milliseconds", () => {
    expect(isPastedTextName("pasted-2026-08-29-004747-474.txt")).toBe(true);
    expect(isPastedTextName("pasted-2026-08-29-004747.txt")).toBe(true);
  });

  it("does not match ordinary uploads or pasted images", () => {
    expect(isPastedTextName("fused.ply")).toBe(false);
    expect(isPastedTextName("pasted-notes.txt")).toBe(false);
    expect(isPastedTextName("pasted-2026-08-29-004747-474.png")).toBe(false);
  });
});

describe("derivePastedTitle", () => {
  it("takes the first content line and strips markdown decoration", () => {
    const head =
      "\n### 1. Definite sign error: **not right**\nYou define\n$$\nQ=I-2nn^T\n$$\n";
    expect(derivePastedTitle(head)).toBe("1. Definite sign error: not right");
  });

  it("skips fences, dividers, and bare TeX lines", () => {
    const head = "$$\n\\tfrac12 x\n---\nThe main result is correct.\n";
    expect(derivePastedTitle(head)).toBe("The main result is correct.");
  });

  it("truncates long lines at a word boundary with an ellipsis", () => {
    const long =
      "The main result is correct, but I would not submit the writeup exactly as it stands today because";
    const title = derivePastedTitle(long);
    expect(title).not.toBeNull();
    expect(title!.length).toBeLessThanOrEqual(73);
    expect(title!.endsWith("…")).toBe(true);
    expect(title).not.toContain("  ");
  });

  it("returns null when nothing usable appears in the opening lines", () => {
    expect(derivePastedTitle("$$\n\\begin{bmatrix}1\\end{bmatrix}\n$$")).toBeNull();
    expect(derivePastedTitle("")).toBeNull();
  });
});

describe("groupResourcesByDateSection", () => {
  const now = new Date(2026, 7, 29, 12, 0, 0); // Aug 29 2026, local time
  const at = (iso: string) => ({ created_at: iso });

  it("buckets into Today / Yesterday / Last 7 days / month labels", () => {
    const sections = groupResourcesByDateSection(
      [
        at(new Date(2026, 7, 29, 0, 47).toISOString()),
        at(new Date(2026, 7, 28, 23, 0).toISOString()),
        at(new Date(2026, 7, 24, 9, 0).toISOString()),
        at(new Date(2026, 7, 2, 9, 0).toISOString()),
        at(new Date(2025, 11, 20, 9, 0).toISOString()),
      ],
      now
    );
    expect(sections.map((section) => section.label)).toEqual([
      "Today",
      "Yesterday",
      "Last 7 days",
      "August",
      "December 2025",
    ]);
  });

  it("merges adjacent same-bucket items and preserves order", () => {
    const first = at(new Date(2026, 7, 29, 1, 0).toISOString());
    const second = at(new Date(2026, 7, 29, 0, 30).toISOString());
    const sections = groupResourcesByDateSection([first, second], now);
    expect(sections).toHaveLength(1);
    expect(sections[0].items).toEqual([first, second]);
  });

  it("labels unparseable dates instead of throwing", () => {
    const sections = groupResourcesByDateSection([at("not-a-date")], now);
    expect(sections[0].label).toBe("Undated");
  });
});

describe("findQueryMatches", () => {
  it("finds case-insensitive occurrences", () => {
    expect(findQueryMatches("Fused.PLY", "ply")).toEqual([{ start: 6, end: 9 }]);
  });

  it("finds repeated occurrences without overlap", () => {
    expect(findQueryMatches("aaaa", "aa")).toEqual([
      { start: 0, end: 2 },
      { start: 2, end: 4 },
    ]);
  });

  it("returns nothing for an empty or whitespace query", () => {
    expect(findQueryMatches("anything", "  ")).toEqual([]);
  });
});

describe("resourceNameTail", () => {
  it("keeps the last word of a name with its extension", () => {
    expect(resourceNameTail("review-demo-tile_0007.jpg")).toBe("tile_0007.jpg".length);
    expect(resourceNameTail("notes on segmentation.md")).toBe("segmentation.md".length);
  });

  it("falls back to a fixed length when the last word is too short or too long to help", () => {
    expect(resourceNameTail("scan-1.png")).toBe(12);
    expect(resourceNameTail("a-max_projection_final_version_copy(2).ome.tiff")).toBe(12);
    expect(resourceNameTail("compute_xrd.py")).toBe(12);
    expect(resourceNameTail("-leading.png")).toBe(12);
  });
});

describe("formatResourceDay", () => {
  const now = new Date(2026, 11, 20);

  it("leaves out the year while it is this one", () => {
    expect(formatResourceDay(new Date(2026, 10, 28, 9).toISOString(), { now })).toBe("Nov 28");
    expect(formatResourceDay(new Date(2025, 10, 28, 9).toISOString(), { now })).toBe("Nov 28, 2025");
  });

  it("adds the time where there is room, and says nothing about a date it cannot read", () => {
    expect(formatResourceDay(new Date(2026, 10, 28, 9, 5).toISOString(), { now, time: true })).toMatch(
      /^Nov 28, 9:05\sAM$/
    );
    expect(formatResourceDay("not a date", { now })).toBe("");
  });

  it("makes no new formatter for each file, because a library asks for hundreds at once", () => {
    const at = new Date(2026, 10, 28, 9).toISOString();
    formatResourceDay(at, { now });
    const made = vi.spyOn(Intl, "DateTimeFormat");
    const madeInside = vi.spyOn(Date.prototype, "toLocaleString");
    formatResourceDay(at, { now });
    expect(made).not.toHaveBeenCalled();
    expect(madeInside).not.toHaveBeenCalled();
    vi.restoreAllMocks();
  });
});

describe("readResourceError", () => {
  it("passes the server's own sentence on, as a sentence", () => {
    expect(readResourceError("a folder with that name already exists")).toEqual({
      message: "A folder with that name already exists.",
      details: null,
    });
    expect(readResourceError("You can’t share this file.")).toEqual({
      message: "You can’t share this file.",
      details: null,
    });
  });

  it.each([
    "Request failed with status 502",
    "Failed to fetch",
    "NetworkError when attempting to fetch resource.",
    '{"error":"internal"}',
    "<html>Bad gateway</html>",
    "TypeError: x is undefined",
  ])("keeps %s for the details", (raw) => {
    expect(readResourceError(raw)).toEqual({ message: null, details: raw });
  });

  it("has nothing to say about nothing", () => {
    expect(readResourceError("  ")).toEqual({ message: null, details: null });
    expect(readResourceError(null)).toEqual({ message: null, details: null });
  });
});
