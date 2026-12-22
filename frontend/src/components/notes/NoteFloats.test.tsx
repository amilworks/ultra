import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LinkPopover, ResourcePicker, SelectionToolbar, SlashMenu, TableToolbar } from "./NoteFloats";
import { SLASH_BLOCKS } from "./slashBlocks";
import type { ResourceRecord } from "@/types";

const anchor = { left: 120, top: 200, bottom: 224 };
const idle = {
  bold: false,
  italic: false,
  strike: false,
  code: false,
  highlight: false,
  link: false,
  linkHref: null,
  block: "body",
  inTable: false,
} as const;

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the bars over a note", () => {
  it("formats the selection without taking it away from the writer", () => {
    const onAction = vi.fn();
    const onLink = vi.fn();
    render(
      <SelectionToolbar
        anchor={anchor}
        active={{ ...idle, bold: true }}
        onAction={onAction}
        onLink={onLink}
        onEscape={() => undefined}
        onLeave={() => undefined}
      />
    );
    expect(screen.getByRole("toolbar", { name: "Text formatting" })).toBeTruthy();
    expect(screen.getAllByRole("button").map((button) => button.getAttribute("aria-label"))).toEqual([
      "Bold",
      "Italic",
      "Highlight",
      "Inline code",
      "Link",
    ]);
    const bold = screen.getByRole("button", { name: "Bold" });
    expect(bold.getAttribute("aria-pressed")).toBe("true");
    // A press that moved focus would drop the selection it is about to format.
    expect(fireEvent.mouseDown(bold)).toBe(false);
    fireEvent.click(bold);
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }));
    expect(onAction.mock.calls).toEqual([["bold"], ["highlight"]]);
    fireEvent.click(screen.getByRole("button", { name: "Link" }));
    expect(onLink).toHaveBeenCalledOnce();
  });

  it("goes back to the text when Tab runs past either end", () => {
    const onEscape = vi.fn();
    render(
      <SelectionToolbar
        anchor={anchor}
        active={idle}
        onAction={() => undefined}
        onLink={() => undefined}
        onEscape={onEscape}
        onLeave={() => undefined}
      />
    );
    const tab = (name: string, shiftKey: boolean) => {
      const button = screen.getByRole("button", { name });
      act(() => button.focus());
      return fireEvent.keyDown(button, { key: "Tab", shiftKey });
    };
    expect(tab("Bold", false)).toBe(true);
    expect(tab("Link", true)).toBe(true);
    expect(onEscape).not.toHaveBeenCalled();
    expect(tab("Link", false)).toBe(false);
    expect(onEscape).toHaveBeenCalledTimes(1);
    expect(tab("Bold", true)).toBe(false);
    expect(onEscape).toHaveBeenCalledTimes(2);
  });

  it("says in words what it does to a table", () => {
    const onAction = vi.fn();
    render(<TableToolbar anchor={anchor} onAction={onAction} onLeave={() => undefined} />);
    expect(screen.getByRole("toolbar", { name: "Table actions" })).toBeTruthy();
    for (const name of ["Add row", "Delete row", "Add column", "Delete column", "Delete table"]) {
      const button = screen.getByRole("button", { name });
      expect(fireEvent.mouseDown(button)).toBe(false);
      fireEvent.click(button);
    }
    expect(onAction.mock.calls.flat()).toEqual([
      "rowBelow",
      "rowDelete",
      "colRight",
      "colDelete",
      "tableDelete",
    ]);
  });
});

describe("the block menu", () => {
  const menu = (query: string, blocks = SLASH_BLOCKS) => (
    <SlashMenu
      anchor={anchor}
      blocks={blocks}
      index={1}
      query={query}
      onHighlight={onHighlight}
      onPick={onPick}
      onEscape={onEscape}
      onLeave={() => undefined}
    />
  );
  const onHighlight = vi.fn();
  const onPick = vi.fn();
  const onEscape = vi.fn();

  it("highlights one row, follows the pointer and picks on a press", () => {
    render(menu(""));
    const rows = screen.getAllByRole("option");
    expect(rows).toHaveLength(SLASH_BLOCKS.length);
    expect(rows.filter((row) => row.getAttribute("aria-selected") === "true")).toEqual([rows[1]]);
    fireEvent.mouseMove(rows[1]);
    expect(onHighlight).not.toHaveBeenCalled();
    fireEvent.mouseMove(rows[3]);
    expect(onHighlight).toHaveBeenCalledWith(3);
    fireEvent.click(rows[3]);
    expect(onPick).toHaveBeenCalledWith(SLASH_BLOCKS[3]);
  });

  it("says so when nothing matches, and hands Escape back", () => {
    render(menu("zz", []));
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("No matching block");
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(onEscape).toHaveBeenCalledOnce();
  });
});

describe("the link field", () => {
  const field = (linked: boolean) => (
    <LinkPopover
      anchor={anchor}
      value="example.org"
      linked={linked}
      onChange={() => undefined}
      onApply={onApply}
      onRemove={onRemove}
      onEscape={() => undefined}
      onLeave={() => undefined}
    />
  );
  const onApply = vi.fn();
  const onRemove = vi.fn();

  it("applies with Enter, and offers Remove only on a link", () => {
    const view = render(field(false));
    fireEvent.submit(screen.getByRole("textbox", { name: "Link URL" }));
    expect(onApply).toHaveBeenCalledOnce();
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
    view.rerender(field(true));
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(onRemove).toHaveBeenCalledOnce();
  });
});

describe("the resource picker", () => {
  it("keeps the caret in the search when it is cleared", () => {
    const onQueryChange = vi.fn();
    render(picker({ query: "zzz", onQueryChange }));
    const clear = screen.getByRole("button", { name: "Clear search" });
    act(() => clear.focus());
    fireEvent.click(clear);
    expect(onQueryChange).toHaveBeenCalledWith("");
    expect(document.activeElement).toBe(screen.getByRole("searchbox", { name: "Search Ultra resources" }));
  });

  const picker = (props: Partial<Parameters<typeof ResourcePicker>[0]>) => (
    <ResourcePicker
      anchor={anchor}
      query=""
      resources={[]}
      loading={false}
      error={null}
      onQueryChange={() => undefined}
      onRetry={onRetry}
      onPick={onPick}
      onUpload={onUpload}
      onEscape={() => undefined}
      onLeave={() => undefined}
      {...props}
    />
  );
  const onRetry = vi.fn();
  const onPick = vi.fn();
  const onUpload = vi.fn();

  it("shows shapes while it waits, and what to do when it failed", () => {
    const view = render(picker({ loading: true }));
    expect(document.querySelectorAll('[data-slot="skeleton"]').length).toBeGreaterThan(0);
    view.rerender(picker({ error: "502" }));
    expect(screen.getByRole("alert").textContent).toContain("Ultra couldn’t load your resources");
    expect(screen.getByRole("alert").textContent).not.toContain("502");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("names a resource, says what it is, and always leaves uploading open", () => {
    const resource = {
      file_id: "f1",
      original_name: "hippocampus_scan.nii.gz",
      resource_kind: "table",
      created_at: "2025-06-07T00:00:00Z",
    } as ResourceRecord;
    render(picker({ resources: [resource] }));
    const row = screen.getByRole("button", { name: /hippocampus_scan/ });
    expect(row.textContent).toContain("Data · ");
    fireEvent.click(row);
    expect(onPick).toHaveBeenCalledWith(resource);
    fireEvent.click(screen.getByRole("button", { name: "Upload a new file" }));
    expect(onUpload).toHaveBeenCalledOnce();
  });
});
