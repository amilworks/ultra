import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { QueuedFollowup } from "./QueuedFollowup";

const props = {
  text: "Then write it up",
  notes: [] as { note_id: string; title: string }[],
  searchesNotes: false,
  onCancel: vi.fn(),
  onRemoveNote: vi.fn(),
  onRemoveNoteSearch: vi.fn(),
};

describe("QueuedFollowup", () => {
  it("shows the words that will be sent, when, and a way to take them back", () => {
    const onCancel = vi.fn();
    render(<QueuedFollowup {...props} onCancel={onCancel} />);
    expect(screen.getByText("Then write it up")).toBeInTheDocument();
    expect(screen.getByText("Queued — sends when this run finishes")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Notes for queued message" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Cancel queued follow-up" }));
    expect(onCancel).toHaveBeenCalledOnce();
  });

  it("lists the notes it will take along, each removable by its own name", () => {
    const onRemoveNote = vi.fn();
    const onRemoveNoteSearch = vi.fn();
    render(
      <QueuedFollowup
        {...props}
        notes={[{ note_id: "n1", title: "Field protocol" }]}
        searchesNotes
        onRemoveNote={onRemoveNote}
        onRemoveNoteSearch={onRemoveNoteSearch}
      />
    );
    const notes = within(screen.getByRole("group", { name: "Notes for queued message" }));
    expect(notes.getByText("Search Notes")).toBeInTheDocument();
    fireEvent.click(
      notes.getByRole("button", { name: "Remove Note Field protocol from queued message" })
    );
    expect(onRemoveNote).toHaveBeenCalledWith("n1");
    fireEvent.click(notes.getByRole("button", { name: "Don’t search Notes for queued message" }));
    expect(onRemoveNoteSearch).toHaveBeenCalledOnce();
  });
});
