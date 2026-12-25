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
import { readNoteDraftRecovery } from "@/lib/noteDraftRecovery";
import { stopTimersAfterTests } from "@/test/stopTimersAfterTests";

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
    listResources: vi.fn().mockResolvedValue({ count: 0, resources: [] }),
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

// ProseMirror knows Escape and Enter by their number.
const press = (key: string) =>
  fireEvent.keyDown(editorView()!.dom, { key, keyCode: { Enter: 13, Escape: 27 }[key] });

/** Writes at the caret, a letter at a time, as a person does. */
const write = async (text: string) => {
  for (const letter of text) {
    act(() => {
      const view = editorView()!;
      view.dispatch(view.state.tr.insertText(letter));
    });
  }
};

/** The editor keeps a line free after a last block, which the note then ends with. */
const lastBody = (mocks: ReturnType<typeof apiFor>["mocks"]) =>
  mocks.updateNote.mock.lastCall?.[1].body_markdown?.trimEnd();

const saved = (mocks: ReturnType<typeof apiFor>["mocks"], body: string) =>
  waitFor(() => expect(lastBody(mocks)).toBe(body), { timeout: 3000 });

const bodyField = () => screen.getByLabelText("Note body");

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

stopTimersAfterTests();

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

  it("are saved once in a title that ends in a space, which the account keeps without it", async () => {
    const { api, mocks } = apiFor([note("a")]);
    mocks.updateNote.mockImplementation(async (noteId, payload) => {
      await new Promise((resolve) => window.setTimeout(resolve, 10));
      return written(noteId, { ...payload, title: payload.title?.trim() }, (payload.expected_revision ?? 0) + 1);
    });
    await openPage(api);
    const title = screen.getByLabelText("Note title, optional");
    fireEvent.change(title, { target: { value: "Two " } });
    await waitFor(() => expect(screen.getByText("Saved")).toBeInTheDocument(), { timeout: 3000 });
    await pass(100);
    expect(mocks.updateNote).toHaveBeenCalledOnce();
    expect(title).toHaveValue("Two ");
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

describe("words typed at an open menu", () => {
  const openAtNewLine = async (body = "") => {
    const page = apiFor([note("a", { body_markdown: body }), note("b")]);
    const view = await openPage(page.api);
    act(() => {
      const editor = editorView()!;
      editor.focus();
      editor.dispatch(editor.state.tr.setSelection(TextSelection.atEnd(editor.state.doc)));
    });
    return { ...page, view };
  };

  const search = () => screen.findByRole("searchbox", { name: "Search Ultra resources" });

  const clickOn = (element: HTMLElement) => {
    fireEvent.pointerDown(element);
    element.focus();
    fireEvent.click(element);
  };

  const waysOut: [string, (view: ReturnType<typeof render>) => void][] = [
    ["a click on the title", () => clickOn(screen.getByLabelText("Note title, optional"))],
    ["a click in the text", () => clickOn(bodyField())],
    ["Escape", () => fireEvent.keyDown(document.activeElement!, { key: "Escape" })],
    ["a scroll", () => fireEvent.scroll(bodyField().closest(".notes-scroll")!)],
    ["a new window size", () => fireEvent(window, new Event("resize"))],
    ["another note", () => fireEvent.click(screen.getByRole("button", { name: /^Note b/ }))],
    ["a new note", () => fireEvent.keyDown(document.activeElement!, { key: "n", metaKey: true })],
    ["another screen", (view) => view.unmount()],
  ];

  it.each(waysOut)("are in the note after %s, with the slash", async (_way, leave) => {
    const { mocks, view } = await openAtNewLine();
    press("/");
    await write("ta");
    expect(screen.getByRole("option", { name: /^Table/ })).toBeInTheDocument();
    await pass(10);
    act(() => leave(view));
    await saved(mocks, "/ta");
    await waitFor(() => expect(screen.queryByRole("listbox")).not.toBeInTheDocument());
  });

  it.each(waysOut)("are in the note after %s, with the at sign", async (_way, leave) => {
    const { mocks, view } = await openAtNewLine();
    press("@");
    fireEvent.change(await search(), { target: { value: "maria" } });
    await pass(10);
    act(() => leave(view));
    await saved(mocks, "@maria");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("are saved, and kept on the device, when the page closes on them", async () => {
    window.localStorage.clear();
    const { api, mocks } = apiFor([note("a", { body_markdown: "" })]);
    mocks.updateNote.mockRejectedValue(new TypeError("network"));
    render(<NotesPage apiClient={api} initialNoteId="a" recoveryScope="researcher" />);
    await waitFor(() => expect(editorView()).toBeDefined());
    await pass(20);
    act(() => bodyField().focus());
    press("/");
    await write("ta");
    fireEvent(window, new Event("pagehide"));
    expect(lastBody(mocks)).toBe("/ta");
    const { record } = readNoteDraftRecovery(window.localStorage, "researcher", "a");
    expect(record?.body_markdown).toBe("/ta");
    window.localStorage.clear();
  });

  it("are text at once when no block is meant, and are saved like any other", async () => {
    const { mocks } = await openAtNewLine();
    press("/");
    expect(screen.getByRole("listbox", { name: "Insert block" })).toBeInTheDocument();
    await write("data/run7 holds the raw frames");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    await saved(mocks, "/data/run7 holds the raw frames");
  });

  it("go on in the text when no resource is meant", async () => {
    const { mocks } = await openAtNewLine();
    press("@");
    fireEvent.change(await search(), { target: { value: "maria please" } });
    await pass(250);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(bodyField()).toHaveFocus();
    await write(" check");
    await saved(mocks, "@maria please check");
  });

  it("go on under it when Enter is pressed in the search", async () => {
    const { mocks } = await openAtNewLine();
    press("@");
    fireEvent.change(await search(), { target: { value: "maria" } });
    fireEvent.keyDown(await search(), { key: "Enter" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(bodyField()).toHaveFocus();
    await write("next");
    await saved(mocks, "@maria\n\nnext");
  });

  it("go on in the text when a file that was being uploaded arrives", async () => {
    const { api, mocks } = apiFor([note("a", { body_markdown: "" })]);
    let answer!: () => void;
    const uploadFiles = vi.fn(
      () =>
        new Promise((resolve) => {
          answer = () => resolve({ uploaded: [{ file_id: "f1", original_name: "scan.csv", resource_kind: "table" }] });
        })
    );
    const view = await openPage({ ...api, uploadFiles } as unknown as ApiClient);
    act(() => bodyField().focus());
    fireEvent.change(view.container.querySelector('input[type="file"]')!, {
      target: { files: [new File(["a"], "scan.csv", { type: "text/csv" })] },
    });
    press("@");
    fireEvent.change(await search(), { target: { value: "ma" } });
    await act(async () => answer());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(bodyField()).toHaveFocus();
    await write("Q");
    await waitFor(() => expect(lastBody(mocks)).toMatch(/@ma[^]*scan\.csv[^]*Q/), { timeout: 3000 });
  });

  it.each([
    ["to-do", "- [ ] Q"],
    ["divider", "---\n\nQ"],
    ["heading", "## Q"],
    ["quote", "> Q"],
  ])("make way for the %s that is chosen, and the next word goes into it", async (query, markdown) => {
    const { mocks } = await openAtNewLine("");
    press("/");
    await write(query);
    press("Enter");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    await write("Q");
    await saved(mocks, markdown);
  });

  it("make way for the block that is chosen on a new line of a to-do list, under the item", async () => {
    const { mocks } = await openAtNewLine("- [ ] one");
    act(() => {
      const editor = editorView()!;
      const words = editor.state.doc.textBetween(0, editor.state.doc.content.size).length;
      editor.dispatch(editor.state.tr.setSelection(TextSelection.create(editor.state.doc, 3 + words)));
    });
    press("Enter");
    press("/");
    await write("to-do");
    press("Enter");
    await write("Q");
    await saved(mocks, "- [ ] one\n-\n  - [ ] Q");
  });

  it("make way for the resource that is chosen, and the next word is not part of its link", async () => {
    const { mocks } = await openAtNewLine();
    mocks.listResources.mockResolvedValue({
      count: 1,
      resources: [{ file_id: "f1", original_name: "scan.csv", resource_kind: "table", created_at: at }],
    });
    press("@");
    fireEvent.change(await search(), { target: { value: "sc" } });
    fireEvent.click(await screen.findByRole("button", { name: /scan\.csv/ }));
    expect(bodyField()).toHaveFocus();
    await write(" Q");
    await saved(mocks, "[scan.csv](ultra://resource/f1/scan.csv) Q");
  });
});

describe("an open formula", () => {
  const openFormula = async () => {
    const page = apiFor([note("a", { body_markdown: "Energy $E=mc^2$ here" }), note("b")]);
    const view = await openPage(page.api);
    act(() => bodyField().focus());
    fireEvent.mouseDown(bodyField().querySelector(".notes-math-inline")!);
    const field = screen.getByLabelText<HTMLInputElement>("LaTeX source");
    expect(field).toHaveFocus();
    return { ...page, view, field };
  };

  it("is saved while it is written", async () => {
    const { mocks, field } = await openFormula();
    fireEvent.input(field, { target: { value: "a+b" } });
    await saved(mocks, "Energy $a+b$ here");
    expect(field).toHaveFocus();
    expect(field).toHaveValue("a+b");
  });

  it.each<[string, (view: ReturnType<typeof render>, field: HTMLElement) => void]>([
    ["the page closes", () => fireEvent(window, new Event("pagehide"))],
    ["another screen opens", (view) => view.unmount()],
    ["it is saved by hand", (_view, field) => fireEvent.keyDown(field, { key: "s", metaKey: true })],
    ["a new note is started", (_view, field) => fireEvent.keyDown(field, { key: "n", metaKey: true })],
  ])("is saved at once when %s", async (_way, leave) => {
    const { mocks, view, field } = await openFormula();
    fireEvent.input(field, { target: { value: "a+b" } });
    leave(view, field);
    await pass(50);
    expect(lastBody(mocks)).toBe("Energy $a+b$ here");
  });

  it("goes back to what it was on Escape, and to the text", async () => {
    const { mocks, field } = await openFormula();
    fireEvent.input(field, { target: { value: "a+b" } });
    fireEvent.keyDown(field, { key: "Escape" });
    expect(bodyField()).toHaveFocus();
    await pass(1000);
    expect(bodyField().querySelector("annotation")).toHaveTextContent("E=mc^2");
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("on a line of its own stays when the next words are typed", async () => {
    const page = apiFor([note("a", { body_markdown: "" })]);
    await openPage(page.api);
    act(() => bodyField().focus());
    await write("$$");
    // The space that makes a formula of it. A dispatched transaction would pass the input rules by.
    act(() => {
      const view = editorView()!;
      const { from, to } = view.state.selection;
      view.someProp("handleTextInput", (handle) => handle(view, from, to, " ", () => view.state.tr));
    });
    fireEvent.mouseDown(bodyField().querySelector(".notes-math-block")!);
    const field = screen.getByLabelText("LaTeX source");
    fireEvent.input(field, { target: { value: "a+b" } });
    fireEvent.keyDown(field, { key: "Enter", metaKey: true });
    expect(bodyField()).toHaveFocus();
    await write("words");
    await saved(page.mocks, "$$\na+b\n$$\n\nwords");
  });

  it("does not take the focus back from the title", async () => {
    const { mocks, field } = await openFormula();
    fireEvent.input(field, { target: { value: "a+b" } });
    const title = screen.getByLabelText("Note title, optional");
    const onBodyFocus = vi.fn();
    bodyField().addEventListener("focus", onBodyFocus);
    act(() => title.focus());
    expect(onBodyFocus).not.toHaveBeenCalled();
    expect(title).toHaveFocus();
    await saved(mocks, "Energy $a+b$ here");
    expect(title).toHaveFocus();
  });
});

describe("the caret", () => {
  it("stays where it was when the note is fetched anew", async () => {
    const { api, mocks } = apiFor([note("a", { body_markdown: "Counts done" })]);
    const view = await openPage(api);
    act(() => {
      const editor = editorView()!;
      editor.focus();
      editor.dispatch(editor.state.tr.setSelection(TextSelection.create(editor.state.doc, 7)));
    });
    const before = editorView();
    mocks.getNote.mockResolvedValueOnce(note("a", { body_markdown: "Counts done, by hand", revision: 2 }));
    view.rerender(<Page api={api} refreshVersion={1} />);
    await waitFor(() => expect(editorView()).not.toBe(before));
    await pass(50);
    expect(bodyField()).toHaveFocus();
    await write(" are");
    expect(bodyField()).toHaveTextContent("Counts are done, by hand");
  });

  it("is not taken from the search when the note is fetched anew", async () => {
    const { api, mocks } = apiFor([note("a")]);
    const view = await openPage(api);
    act(() => screen.getByRole("searchbox", { name: "Search notes" }).focus());
    mocks.getNote.mockResolvedValueOnce(note("a", { body_markdown: "From elsewhere", revision: 2 }));
    view.rerender(<Page api={api} refreshVersion={1} />);
    await waitFor(() => expect(bodyField()).toHaveTextContent("From elsewhere"));
    await pass(50);
    expect(screen.getByRole("searchbox", { name: "Search notes" })).toHaveFocus();
  });
});

describe("Escape in the text", () => {
  it("leaves focus mode, and the note stays open", async () => {
    const { api } = apiFor([note("a")]);
    await openPage(api);
    fireEvent.click(screen.getByRole("button", { name: "Focus on this note" }));
    act(() => bodyField().focus());
    press("Escape");
    expect(await screen.findByRole("button", { name: "Focus on this note" })).toBeInTheDocument();
    expect(bodyField()).toHaveFocus();
  });

  it("closes a new note that nothing was written in", async () => {
    const { api, mocks } = apiFor([note("a")]);
    await openPage(api);
    fireEvent.keyDown(window, { key: "n", metaKey: true });
    await pass(50);
    expect(bodyField()).toHaveFocus();
    press("Escape");
    await pass(50);
    expect(screen.queryByLabelText("Note body")).not.toBeInTheDocument();
    expect(mocks.createNote).not.toHaveBeenCalled();
  });
});
