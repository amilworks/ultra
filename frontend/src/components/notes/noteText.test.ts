import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { listSnippet, listTitle, relativeTime } from "./noteText";
import { matchingSlashBlocks } from "./slashBlocks";

describe("relativeTime", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-03-10T12:00:00Z"));
  });
  afterEach(() => vi.useRealTimers());

  it("counts for a day, then gives the date", () => {
    expect(relativeTime("2026-03-10T11:59:40Z")).toBe("just now");
    expect(relativeTime("2026-03-10T11:55:00Z")).toBe("5m ago");
    expect(relativeTime("2026-03-10T09:00:00Z")).toBe("3h ago");
    expect(relativeTime("2026-02-01T12:00:00Z")).toMatch(/^Feb 1$/);
    expect(relativeTime("not a date")).toBe("");
  });

  it("names the year of an older one, so it is not read as this year's", () => {
    expect(relativeTime("2025-06-07T12:00:00Z")).toMatch(/2025/);
  });
});

describe("a note in the list", () => {
  it("takes its name from its first line when it has none", () => {
    expect(listTitle({ title: "", snippet: "## Field plan\nTwo passes" })).toBe("Field plan");
    expect(listSnippet({ title: "", snippet: "## Field plan\nTwo passes" })).toBe("Two passes");
    expect(listTitle({ title: "", snippet: "" })).toBe("Untitled");
  });

  it("sums up a table and a code block without their rules and fences", () => {
    const snippet = "Results\n| Plot | GSD |\n| --- | :--- |\n| 3 | 1.1 cm |\n\n---\n```python\nx = 1\n```";
    expect(listSnippet({ title: "Survey", snippet })).toBe("Results Plot GSD 3 1.1 cm x = 1");
  });

  it("knows the table the editor writes, with one dash in its rule", () => {
    const snippet = "start\n\n| a | b |\n| :- | :- |\n| 1 | 2 |\n\n<br />\n\nthe&#x20; end";
    expect(listSnippet({ title: "Survey", snippet })).toBe("start a b 1 2 the end");
  });

  it.each([
    ["survey_2026.csv holds run_7_raw", "survey_2026.csv holds run_7_raw"],
    ["GSD > 1.2 cm, ~5 plots, 3 * 4 tiles, p<0.05", "GSD > 1.2 cm, ~5 plots, 3 * 4 tiles, p<0.05"],
    ["> quoted > words\n> > and deeper", "quoted > words and deeper"],
    ["**bold _both_** *it* __strong__ ~~gone~~ `code`, ***all***", "bold both it strong gone code, all"],
    ["\\_private \\*starred\\* 1\\. and \\[ ]", "_private *starred* 1. and [ ]"],
  ])("takes the marks and leaves the words: %s", (snippet, words) => {
    expect(listSnippet({ title: "Survey", snippet })).toBe(words);
    if (!snippet.includes("\n")) expect(listTitle({ title: "", snippet })).toBe(words);
  });

  it("leaves dashes inside a sentence alone", () => {
    expect(listSnippet({ title: "Survey", snippet: "Run with --dry-run -- then again" })).toBe(
      "Run with --dry-run -- then again"
    );
  });
});

describe("matchingSlashBlocks", () => {
  it("finds a block by its name, its Markdown or another word for it", () => {
    const ids = (query: string) => matchingSlashBlocks(query).map((block) => block.id);
    expect(ids("quo")).toEqual(["quote"]);
    expect(ids("##")).toEqual(["heading"]);
    expect(ids("scientific")).toEqual(["observation", "decision", "hypothesis"]);
    expect(ids("")).toHaveLength(12);
  });
});
