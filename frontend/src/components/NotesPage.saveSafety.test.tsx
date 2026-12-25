/* The page with the real editor in it. The other suites put a textarea there, which reports every key; the
   editor waits for a pause in the typing, and it tidies up a text while it opens it. Neither may cost a word,
   and neither may count as writing. */

import { useState } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { EditorView } from "@milkdown/kit/prose/view";
import { TextSelection } from "@milkdown/kit/prose/state";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { NotesPage } from "./NotesPage";
import type { ApiClient, NoteRecord, NoteWritePayload } from "@/lib/api";

const at = "2026-08-08T18:00:00.000Z";

const note = (noteId: string, overrides: Partial<NoteRecord> = {}): NoteRecord => ({
  note_id: noteId,
  title: `Note ${noteId}`,
  body_markdown: `Body ${noteId}`,
  pinned: false,
  editor_mode: "markdown",
  revision: 1,
  content_digest: "",
  created_at: at,
  updated_at: at,
  ...overrides,
});

const written = (noteId: string, payload: NoteWritePayload, revision: number) =>
  note(noteId, {
    title: payload.title ?? "",
    body_markdown: payload.body_markdown ?? "",
    editor_mode: payload.editor_mode ?? "markdown",
    revision,
  });

const apiFor = (records: NoteRecord[]) => {
  const mocks = {
    listNotes: vi.fn().mockResolvedValue({
      notes: records.map((record) => ({ ...record, snippet: record.body_markdown })),
      total_count: records.length,
    }),
    getNote: vi.fn(async (noteId: string) => records.find((record) => record.note_id === noteId)!),
    createNote: vi.fn(async (payload: NoteWritePayload) => written("created", payload, 1)),
    updateNote: vi.fn(async (noteId: string, payload: NoteWritePayload) =>
      written(noteId, payload, (payload.expected_revision ?? 0) + 1)
    ),
    resourceDownloadUrl: (fileId: string) => `/resources/${fileId}`,
  };
  return { api: mocks as unknown as ApiClient, mocks };
};

/** Lets React render as it goes, which one long act would put off to the end. */
const pass = async (milliseconds: number) => {
  const end = Date.now() + milliseconds;
  while (Date.now() < end) {
    await act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 5));
    });
  }
};

/** The editor's own document. jsdom has no typing into contenteditable. */
const editorView = () =>
  (window as unknown as { __notesEditorView?: () => EditorView | undefined }).__notesEditorView?.();

const type = (text: string) =>
  act(() => {
    const view = editorView()!;
    view.focus();
    view.dispatch(view.state.tr.insertText(text, 1));
  });

/** The app keeps the open note in the address, and hands it back. */
function Page({ api, refreshVersion = 0 }: { api: ApiClient; refreshVersion?: number }) {
  const [noteId, setNoteId] = useState<string | null>("a");
  return (
    <NotesPage
      apiClient={api}
      initialNoteId={noteId}
      onActiveNoteChange={setNoteId}
      refreshVersion={refreshVersion}
    />
  );
}

const openPage = async (api: ApiClient) => {
  const view = render(<Page api={api} />);
  await waitFor(() => expect(editorView()).toBeDefined());
  await pass(20);
  return view;
};

const originalWidth = window.innerWidth;
const originalRects = Object.getOwnPropertyDescriptor(Range.prototype, "getClientRects");
const originalRect = Object.getOwnPropertyDescriptor(Range.prototype, "getBoundingClientRect");

beforeAll(async () => {
  // The page loads the editor when it is needed. Load it first, so no test waits for the module.
  await import("./notes/MarkdownNoteEditor");
  Object.defineProperty(Range.prototype, "getClientRects", {
    configurable: true,
    value: () => [new DOMRect()],
  });
  Object.defineProperty(Range.prototype, "getBoundingClientRect", {
    configurable: true,
    value: () => new DOMRect(),
  });
  Object.defineProperty(window, "innerWidth", { configurable: true, value: 1440 });
}, 60_000);

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});

afterEach(() => vi.unstubAllGlobals());

afterAll(() => {
  const restore = (name: "getClientRects" | "getBoundingClientRect", was?: PropertyDescriptor) =>
    was
      ? Object.defineProperty(Range.prototype, name, was)
      : Reflect.deleteProperty(Range.prototype, name);
  restore("getClientRects", originalRects);
  restore("getBoundingClientRect", originalRect);
  Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
});

describe("a note that was only opened", () => {
  it.each([
    ["ends in a table", "| Plot | GSD |\n| --- | --- |\n| 3 | 1.1 cm |"],
    ["ends in code", "```py\nx = 1\n```"],
    ["is written in another dialect", "Title\n=====\n\n* one\n* two\n\n__bold__\n\n***"],
    ["has a table with a short row", "| a | b |\n| --- | --- |\n| 1 |"],
    ["numbers its list by hand", "1. one\n1. two\n1. three"],
  ])("is not saved when it %s", async (_case, body) => {
    const { api, mocks } = apiFor([note("a", { body_markdown: body }), note("b")]);
    const view = await openPage(api);
    act(() => {
      const editor = editorView()!;
      editor.focus();
      editor.dispatch(editor.state.tr.setSelection(TextSelection.atEnd(editor.state.doc)));
    });
    await pass(250);
    act(() => screen.getByRole("searchbox", { name: "Search notes" }).focus());
    await pass(750);
    view.unmount();
    await pass(20);
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });
});

describe("words typed in the last moment", () => {
  it("are saved to their own note when another one is opened", async () => {
    const { api, mocks } = apiFor([note("a"), note("b")]);
    await openPage(api);
    type("Late ");
    fireEvent.click(screen.getByRole("button", { name: /^Note b/ }));
    await pass(300);
    expect(mocks.updateNote.mock.calls.map(([noteId, payload]) => [noteId, payload.body_markdown])).toEqual([
      ["a", "Late Body a"],
    ]);
    expect(screen.getByLabelText("Note body")).toHaveTextContent("Body b");
  });

  it("are saved when the answer to an earlier save was still on its way", async () => {
    const { api, mocks } = apiFor([note("a"), note("b")]);
    let answer!: () => void;
    mocks.updateNote.mockImplementationOnce(
      (noteId, payload) =>
        new Promise((resolve) => {
          answer = () => resolve(written(noteId, payload, 2));
        })
    );
    await openPage(api);
    type("First ");
    fireEvent.click(screen.getByRole("button", { name: /^Note b/ }));
    await pass(20);
    type("Then ");
    act(() => answer());
    await pass(300);
    expect(mocks.updateNote.mock.calls.map(([noteId, payload]) => [noteId, payload.body_markdown])).toEqual([
      ["a", "First Body a"],
      ["a", "Then First Body a"],
    ]);
  });

  it("are saved when a new note is started, and stay out of it", async () => {
    const { api, mocks } = apiFor([note("a")]);
    await openPage(api);
    type("Late ");
    fireEvent.keyDown(window, { key: "n", metaKey: true });
    await pass(300);
    expect(mocks.updateNote).toHaveBeenCalledWith("a", expect.objectContaining({ body_markdown: "Late Body a" }));
    expect(mocks.createNote).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Note body").textContent).toBe("");
  });

  it("keep a new note from counting as blank", async () => {
    const { api, mocks } = apiFor([note("a")]);
    await openPage(api);
    fireEvent.keyDown(window, { key: "n", metaKey: true });
    await pass(50);
    type("First words");
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: /^Note a/ }));
    await pass(50);
    expect(mocks.createNote).toHaveBeenCalledWith(
      expect.objectContaining({ body_markdown: "First words" }),
      expect.any(String)
    );
  });

  it("are saved when the page closes", async () => {
    const { api, mocks } = apiFor([note("a")]);
    const view = await openPage(api);
    type("Late ");
    view.unmount();
    expect(mocks.updateNote).toHaveBeenCalledWith("a", expect.objectContaining({ body_markdown: "Late Body a" }));
  });

  it("are there when the source takes the editor's place", async () => {
    const { api, mocks } = apiFor([note("a")]);
    await openPage(api);
    type("Late ");
    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Edit Markdown source" }));
    await pass(50);
    expect(screen.getByLabelText("Note body")).toHaveValue("Late Body a");
    expect(mocks.updateNote).toHaveBeenLastCalledWith(
      "a",
      expect.objectContaining({ body_markdown: "Late Body a", editor_mode: "plaintext" })
    );
  });

  it("outlast a version of the note that was fetched in the background", async () => {
    const { api, mocks } = apiFor([note("a")]);
    const view = await openPage(api);
    let answer!: () => void;
    mocks.getNote.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          answer = () => resolve(note("a", { body_markdown: "From elsewhere", revision: 2 }));
        })
    );
    view.rerender(<Page api={api} refreshVersion={1} />);
    await pass(20);
    type("Late ");
    await act(async () => answer());
    await pass(20);
    expect(screen.getByLabelText("Note body")).toHaveTextContent("Late Body a");
  });
});
