import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { NotesListPane } from "./NotesListPane";
import type { NoteListItem } from "@/lib/api";

const item = (id: string, extra: Partial<NoteListItem> = {}): NoteListItem => ({
  note_id: id,
  title: `Note ${id}`,
  snippet: `Text of ${id}`,
  pinned: false,
  revision: 1,
  updated_at: "2025-06-07T12:00:00Z",
  ...extra,
});

const pane = (props: Partial<Parameters<typeof NotesListPane>[0]> = {}) => (
  <NotesListPane
    items={[]}
    loading={false}
    loadingMore={false}
    hasMore={false}
    error={null}
    moreError={null}
    hasNotes={true}
    onlyPane={false}
    currentNoteId={null}
    query=""
    usableInChat={true}
    onQueryChange={() => undefined}
    onOpen={() => undefined}
    onNew={() => undefined}
    onRetry={() => undefined}
    onLoadMore={() => undefined}
    {...props}
  />
);

const originalWidth = window.innerWidth;

beforeEach(() => {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: 1440 });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
});

describe("the notes list", () => {
  it("gives a note its name, one line and a date, and marks the pinned and the open one", () => {
    const onOpen = vi.fn();
    render(
      pane({ items: [item("a", { pinned: true }), item("b")], currentNoteId: "b", onOpen })
    );
    const pinned = screen.getByRole("button", { name: /^Pinned, Note a, Jun 7, 2025$/ });
    expect(pinned.querySelector("svg")).not.toBeNull();
    const open = screen.getByRole("button", { name: /^Note b, Jun 7, 2025$/ });
    expect(open.querySelector("svg")).toBeNull();
    expect(open.textContent).toBe("Note bJun 7, 2025Text of b");
    expect(open.getAttribute("aria-current")).toBe("true");
    expect(pinned.getAttribute("aria-current")).toBeNull();
    fireEvent.click(pinned);
    expect(onOpen).toHaveBeenCalledWith("a");
  });

  it("waits in shapes, and never spins", () => {
    render(pane({ loading: true }));
    expect(document.querySelectorAll('[data-slot="skeleton"]').length).toBeGreaterThan(0);
    expect(document.querySelector(".animate-spin")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("Loading your notes");
  });

  it("says what to do when it could not be read, with the server's words folded away", () => {
    const onRetry = vi.fn();
    render(pane({ error: "dial tcp: connection refused", onRetry }));
    const problem = screen.getByRole("alert");
    expect(problem.textContent).toContain("Ultra couldn’t load your notes");
    expect(problem.textContent).not.toContain("dial tcp");
    fireEvent.click(within(problem).getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("answers a search that found nothing, and clears it from there", () => {
    const onQueryChange = vi.fn();
    render(pane({ query: "burow ", onQueryChange }));
    expect(screen.getByRole("heading", { name: "Nothing matches “burow”" })).toBeTruthy();
    fireEvent.click(
      within(document.querySelector('[data-slot="empty-state"]') as HTMLElement).getByRole("button", {
        name: "Clear search",
      })
    );
    expect(onQueryChange).toHaveBeenCalledWith("");
    expect(document.activeElement).toBe(screen.getByRole("searchbox", { name: "Search notes" }));
  });

  it("keeps the notes it has when the next page fails", () => {
    const onLoadMore = vi.fn();
    const view = render(pane({ items: [item("a")], hasMore: true, loadingMore: true, onLoadMore }));
    expect((screen.getByRole("button", { name: "Loading…" }) as HTMLButtonElement).disabled).toBe(true);
    view.rerender(pane({ items: [item("a")], hasMore: true, moreError: "timeout", onLoadMore }));
    expect(screen.getByRole("button", { name: /^Note a/ })).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Ultra couldn’t load more notes");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onLoadMore).toHaveBeenCalledOnce();
  });

  it("says in one line where notes are kept, and the rest behind a button that a key or a finger opens", () => {
    render(pane());
    expect(screen.getByText("Kept in your Ultra account")).toBeTruthy();
    const more = screen.getByRole("button", { name: "Details about where notes are kept" });
    expect(document.body.textContent).not.toContain("30 days");
    fireEvent.click(more);
    const details = screen.getByRole("dialog", { name: "Where notes are kept" }).textContent;
    expect(details).toContain("stay on this device for up to 30 days");
    expect(details).toContain("cleared when you sign out");
    expect(details).toContain("Ultra reads a note only when you use it or ask it to search.");
  });

  it("says instead that chat cannot use notes when it cannot", () => {
    render(pane({ usableInChat: false }));
    fireEvent.click(screen.getByRole("button", { name: "Details about where notes are kept" }));
    const details = screen.getByRole("dialog", { name: "Where notes are kept" }).textContent;
    expect(details).toContain("Using Notes in chat is currently unavailable.");
    expect(details).not.toContain("Ultra reads a note");
  });
});
