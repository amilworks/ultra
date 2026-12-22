import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const styles = read("src/styles.css");
const browser = read("src/components/ResourceBrowser.tsx");
const shareSheet = read("src/components/ResourceShareSheet.tsx");
const sheet = read("src/components/ui/sheet.tsx");

/** Everything between two marks, so a rule is read from the part it is about. */
const between = (source: string, start: string, end: string): string => {
  const from = source.indexOf(start);
  expect(from, `missing: ${start}`).toBeGreaterThan(-1);
  const to = source.indexOf(end, from);
  expect(to, `missing after ${start}: ${end}`).toBeGreaterThan(-1);
  return source.slice(from, to);
};

const tile = between(browser, "const renderTile =", "const renderRow =");
const row = between(browser, "const renderRow =", "const renderSpacer =");

describe("resource browser responsive layout", () => {
  it("has no stylesheet of its own: the shared parts carry the look", () => {
    // The two hooks that are left name the screen and a sidebar button; neither is a rule for Resources.
    expect(styles).not.toMatch(/\.resource-(browser|thumb|quick|share|name)/);
    expect(styles).not.toMatch(/\.upload-flight/);
  });

  it("draws every colour, corner and size from a token", () => {
    for (const file of [
      "ResourceBrowser",
      "ResourceShareSheet",
      "ResourceQuickPeek",
      "ResourceThumbnailPreview",
      "UploadFlightChip",
    ]) {
      const source = read(`src/components/${file}.tsx`);
      expect(source, file).not.toMatch(/\b(text|rounded|leading|tracking|z)-\[[\d.]/);
      expect(source, file).not.toMatch(/#[0-9a-f]{3,8}\b/i);
      expect(source, file).not.toMatch(/\banimate-(spin|pulse)\b|Loader2/);
      expect(source, file).not.toMatch(/\bshadow-(?!\(--shadow\))/);
    }
  });

  it("keeps every sheet inside the viewport and scrolls what is in it", () => {
    // From the right a sheet is as tall as the window; from the bottom it stops short of the top.
    expect(sheet).toMatch(/side === "right" && "inset-y-0 right-0 h-full w-full max-w-100/);
    expect(sheet).toMatch(/inset-x-0 bottom-0 h-auto max-h-\[calc\(100dvh-/);
    const body = shareSheet.match(/RESOURCE_SHEET_BODY =\s*"([^"]*)"/)?.[1] ?? "";
    expect(body).toContain("min-h-0");
    expect(body).toContain("flex-1");
    expect(body).toContain("overflow-y-auto");
    // The last thing in it clears the bar at the foot of a phone.
    expect(body).toContain("env(safe-area-inset-bottom,0px)");
    // Filters and the three share sheets take the same frame and the same body.
    expect(browser).toMatch(/className=\{RESOURCE_SHEET_FRAME\}/);
    expect(browser).toMatch(/className=\{RESOURCE_SHEET_BODY\}/);
    expect(shareSheet).toMatch(/className=\{RESOURCE_SHEET_FRAME\}/);
    expect(shareSheet).toMatch(/className=\{RESOURCE_SHEET_BODY\}/);
    // A list you read through must be opaque.
    expect(sheet).toMatch(/fixed z-\(--layer-dialog\)[^"]*\bbg-raised\b/);
  });

  it("puts what you can do with a selection in the toolbar's own place", () => {
    // Same row, same height, so nothing under it moves.
    expect(browser).toMatch(
      /\{selectionEnabled && selectedResourceCount > 0 \? selectionBar : searchToolbar\}/
    );
    const bar = between(browser, "const selectionBar = (", "const canDragResources");
    expect(bar).toMatch(/^const selectionBar = \(\s*<ScreenToolbar>/);
    expect(between(browser, "const searchToolbar = (", "const selectionActionLabel")).toMatch(
      /^const searchToolbar = \(\s*<ScreenToolbar>/
    );
    // One line that never scrolls sideways: a sideways scroller once hid Move to trash off its edge.
    expect(bar).toMatch(/className="flex min-w-0 flex-1 items-center gap-2"/);
    expect(bar).not.toMatch(/overflow-x|flex-wrap/);
  });

  it("shows two tiles across on the narrowest phone and never one alone", () => {
    const grid = browser.match(/const TILE_GRID =\s*"([^"]*)"/)?.[1] ?? "";
    expect(grid).toContain(
      "grid-cols-[repeat(auto-fill,minmax(min(196px,calc(50%-(--spacing(2)))),1fr))]"
    );
    // Rows are as tall as what is in them. Equal rows once stretched a date to the height of a tile.
    expect(grid).not.toMatch(/auto-rows|grid-rows/);
    expect(browser).toMatch(/<h3[^>]*className="col-span-full /);
  });

  it("keeps the picture square and the words under it to what they need", () => {
    expect(tile).toMatch(/data-slot="resource-tile-preview"\s*className="relative aspect-square w-full/);
    // Without min-w-0 the longest line of a text preview once widened the tile past its column.
    expect(tile).toMatch(/className="group\/tile relative flex min-w-0 [^"]*overflow-hidden/);
    expect(tile).not.toMatch(/\bh-\[|\bmin-h-\[/);
    expect(tile).not.toMatch(/line-clamp/);
  });

  it("keeps the words over a picture legible on any picture", () => {
    // Glass is dark enough that its ink reads over the brightest image; design-system-contrast.test.ts
    // measures it.
    const status = tile.match(/data-slot="resource-tile-status"\s*className="([^"]*)"/)?.[1] ?? "";
    expect(status).toContain("[&>span]:bg-glass");
    expect(status).toContain("[&>span]:text-on-glass");
    expect(status).toContain("pointer-events-none");
  });

  it("shows the checkbox to the pointer, the keyboard, a selection under way and a finger", () => {
    const checkbox = tile.match(/<Checkbox[\s\S]*?className="([^"]*)"/)?.[1].split(/\s+/) ?? [];
    expect(checkbox).toEqual(
      expect.arrayContaining([
        "opacity-0",
        "group-hover/tile:opacity-100",
        "group-focus-within/tile:opacity-100",
        "group-data-[selecting=true]/tiles:opacity-100",
        "pointer-coarse:opacity-100",
      ])
    );
    // In a table it always has its own place, so it always shows.
    expect(row.match(/<Checkbox[\s\S]*?\/>/)?.[0]).not.toContain("opacity");
  });

  it("gives up the table's least useful columns by the table's own width, and never the name", () => {
    // The window says little: the sidebar takes 260 of it, or nothing.
    const columns = between(browser, "const TABLE_COLUMN = {", "} as const;");
    expect(columns).toMatch(/source: "[^"]*@max-5xl:hidden"/);
    expect(columns).toMatch(/sharing: "[^"]*@max-4xl:hidden"/);
    expect(columns).toMatch(/type: "[^"]*@max-2xl:hidden"/);
    expect(columns).toMatch(/added: "[^"]*@max-lg:hidden"/);
    expect(columns).toMatch(/size: "w-24"/);
    for (const [, hidden] of columns.matchAll(/([^\s"]+):hidden/g)) {
      expect(hidden).toMatch(/^@max-/);
    }
    expect(browser).toMatch(/data-slot="resource-table" className="@container /);
    expect(browser).toMatch(/className="table-fixed"/);
    expect(row).toMatch(/<TableCell className="first:pl-3">/);
  });

  it("keeps the folder path on one line, and cuts the names in it before it wraps", () => {
    const path = between(browser, 'aria-label="Folder path"', "</nav>");
    expect(path).toMatch(/className="grid min-w-0 [^"]*\bgrid-flow-col\b/);
    // Each name may shrink to nothing and is never wider than its words, so only one that is too long gives way.
    expect(path).toMatch(/\bauto-cols-\[minmax\(0,max-content\)\]/);
    expect(path).not.toMatch(/flex-wrap|grid-rows/);
    expect(path.match(/className="truncate"/g)).toHaveLength(2);
    // A path is words, not a box.
    expect(path).not.toMatch(/\bborder\b|\bbg-(raised|sunk|muted)\b/);
  });
});
