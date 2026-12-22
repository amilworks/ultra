import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { NotesEditorAnchor } from "./notes/MarkdownNoteEditor";
import { NotesPage } from "./NotesPage";
import { PhoneBarActionProvider, PhoneBarLeadingProvider } from "@/components/layout/ScreenHeader";
import { ApiError, type ApiClient, type NoteRecord, type NoteWritePayload } from "@/lib/api";
import { readNoteDraftRecovery, writeNoteDraftRecovery } from "@/lib/noteDraftRecovery";

const editorSelection = vi.hoisted(() => ({
  change: null as ((anchor: NotesEditorAnchor | null) => void) | null,
}));

const editorReadiness = vi.hoisted(() => ({ delay: 0 }));

vi.mock("@/components/notes/MarkdownNoteEditor", async () => {
  const React = await import("react");

  function MarkdownNoteEditor({
    defaultMarkdown,
    onMarkdownChange,
    onBlur,
    onSelectionAnchorChange,
    onMenuRequest,
    onMenuTextChange,
    onMenuKeyDown,
    bindApi,
  }: {
    defaultMarkdown: string;
    onMarkdownChange: (markdown: string) => void;
    onBlur: (event: FocusEvent) => void;
    onSelectionAnchorChange: (anchor: NotesEditorAnchor | null) => void;
    onMenuRequest: (request: { kind: "blocks" | "resources"; anchor: NotesEditorAnchor }) => void;
    onMenuTextChange: (text: string | null) => void;
    onMenuKeyDown: (event: KeyboardEvent) => boolean;
    bindApi: (api: {
      exec: () => void;
      applyLink: () => void;
      removeLink: () => void;
      insertMarkdown: (markdown: string) => void;
      replaceMenuText: (text: string) => void;
      caret: () => number | null;
      settle: () => void;
      focus: () => void;
    } | null) => void;
  }) {
    editorSelection.change = onSelectionAnchorChange;
    const [value, setValue] = React.useState(defaultMarkdown);
    const valueRef = React.useRef(defaultMarkdown);
    const bodyRef = React.useRef<HTMLTextAreaElement | null>(null);
    // Where the "/" or "@" of an open menu stands. What is typed after it is reported as well as written.
    const menuFromRef = React.useRef<number | null>(null);

    React.useEffect(() => {
      const write = (next: string) => {
        valueRef.current = next;
        setValue(next);
        onMarkdownChange(`${next}\n`);
      };
      const bind = () => bindApi({
        exec: () => undefined,
        applyLink: () => undefined,
        removeLink: () => undefined,
        insertMarkdown: (markdown) => write(valueRef.current + markdown),
        replaceMenuText: (text) => {
          if (menuFromRef.current === null) return;
          write(valueRef.current.slice(0, menuFromRef.current) + text);
          onMenuTextChange(text || null);
        },
        caret: () => null,
        // This one reports every key, so nothing is ever left to say.
        settle: () => undefined,
        focus: () => bodyRef.current?.focus(),
      });
      const timer = editorReadiness.delay > 0 ? setTimeout(bind, editorReadiness.delay) : null;
      if (timer === null) bind();
      return () => {
        if (timer !== null) clearTimeout(timer);
        bindApi(null);
      };
    }, [bindApi, onMarkdownChange, onMenuTextChange]);

    // Milkdown reports the text once as it opens it, before anything was typed.
    const openedRef = React.useRef(false);
    React.useEffect(() => {
      if (openedRef.current) return;
      openedRef.current = true;
      onMarkdownChange(`${valueRef.current}\n`);
    }, [onMarkdownChange]);

    return (
      <textarea
        ref={bodyRef}
        aria-label="Note body"
        value={value}
        onSelect={({ currentTarget: { selectionStart, selectionEnd } }) =>
          onSelectionAnchorChange(
            selectionStart === selectionEnd ? null : { left: 100, top: 100, bottom: 120 }
          )
        }
        onBlur={(event) => onBlur(event.nativeEvent)}
        onKeyDown={(event) => {
          // An open menu takes the keys first; "/" and "@" open one, and are written like any other.
          if (onMenuKeyDown(event.nativeEvent)) {
            event.preventDefault();
          } else if (event.key === "/" || event.key === "@") {
            event.preventDefault();
            menuFromRef.current = valueRef.current.length;
            valueRef.current += event.key;
            setValue(valueRef.current);
            onMarkdownChange(`${valueRef.current}\n`);
            onMenuRequest({
              kind: event.key === "/" ? "blocks" : "resources",
              anchor: { left: 40, top: 100, bottom: 124 },
            });
          }
        }}
        onChange={(event) => {
          const next = event.target.value;
          valueRef.current = next;
          setValue(next);
          // Milkdown's serializer appends a trailing newline; the page owns
          // trimming it without rewriting the durable Markdown source.
          onMarkdownChange(`${next}\n`);
          if (menuFromRef.current !== null) onMenuTextChange(next.slice(menuFromRef.current) || null);
        }}
      />
    );
  }

  return { MarkdownNoteEditor };
});

const now = "2026-08-08T18:00:00.000Z";

const note = (noteId: string, overrides: Partial<NoteRecord> = {}): NoteRecord => ({
  note_id: noteId,
  title: `Note ${noteId}`,
  body_markdown: `Body ${noteId}`,
  pinned: false,
  editor_mode: "markdown",
  revision: 1,
  content_digest: `digest-${noteId}`,
  created_at: now,
  updated_at: now,
  ...overrides,
});

const apiFor = (records: NoteRecord[] = []) => {
  const byId = new Map(records.map((record) => [record.note_id, record]));
  const api = {
    listNotes: vi.fn().mockResolvedValue({
      notes: records.map((record) => ({
        note_id: record.note_id,
        title: record.title,
        snippet: record.body_markdown,
        pinned: record.pinned,
        revision: record.revision,
        content_updated_at: record.content_updated_at,
        updated_at: record.updated_at,
      })),
      total_count: records.length,
    }),
    createNote: vi.fn(async (payload: NoteWritePayload, idempotencyKey?: string) => {
      void idempotencyKey;
      return note("created", {
        title: payload.title ?? "",
        body_markdown: payload.body_markdown ?? "",
        pinned: payload.pinned ?? false,
        editor_mode: payload.editor_mode ?? "markdown",
      });
    }),
    getNote: vi.fn(async (noteId: string) => byId.get(noteId) ?? note(noteId)),
    updateNote: vi.fn(async (noteId: string, payload: NoteWritePayload) =>
      note(noteId, {
        title: payload.title ?? "",
        body_markdown: payload.body_markdown ?? "",
        pinned: payload.pinned ?? false,
        editor_mode: payload.editor_mode ?? "markdown",
        revision: (payload.expected_revision ?? 0) + 1,
        content_digest: `updated-${noteId}`,
      })
    ),
    deleteNote: vi.fn().mockResolvedValue(undefined),
    listResources: vi.fn().mockResolvedValue({ count: 0, resources: [] }),
    uploadFiles: vi.fn().mockResolvedValue({ uploaded: [] }),
    resourceDownloadUrl: vi.fn((fileId: string) => `/resources/${fileId}`),
  };
  return { api: api as unknown as ApiClient, mocks: api };
};

const advance = async (milliseconds = 0) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(milliseconds);
    await Promise.resolve();
  });
};

const installMemoryStorage = (): Storage => {
  const values = new Map<string, string>();
  const storage = {
    get length() {
      return values.size;
    },
    clear: () => values.clear(),
    getItem: (key: string) => values.get(key) ?? null,
    key: (index: number) => [...values.keys()][index] ?? null,
    removeItem: (key: string) => {
      values.delete(key);
    },
    setItem: (key: string, value: string) => {
      values.set(key, value);
    },
  } as Storage;
  Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
  return storage;
};

/** The page takes its form from the window: two panes from 1080, one below that, and a phone below 720. */
const TWO_PANES = 1440;
const ONE_PANE = 800;
const PHONE = 390;
const originalWidth = window.innerWidth;
const setWidth = (width: number) => {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
};

const rowTitles = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-slot="list-row"]')].map(
    (row) => row.firstElementChild?.textContent
  );

/** The server's own words are folded behind Details. */
const problemDetails = () => {
  const problem = screen.getByRole("alert");
  fireEvent.click(within(problem).getByRole("button", { name: "Details" }));
  return problem;
};

const startDraft = async () => {
  fireEvent.click(screen.getByRole("button", { name: "New note" }));
  await advance();
  await advance();
  return screen.getByLabelText("Note body") as HTMLTextAreaElement;
};

const selectWords = () => {
  const body = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Note body" });
  act(() => body.focus());
  body.setSelectionRange(0, 4);
  fireEvent.select(body);
  return body;
};

/** jsdom lays nothing out. This gives the bar over a selection a size and the window its width. */
const measureToolbar = (viewport: number, size: { width: number; height: number }) => {
  setWidth(viewport);
  const holdsToolbar = (element: HTMLElement) =>
    element.matches('[role="toolbar"], :has([role="toolbar"])') && element !== document.body;
  const spies = [
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (this: HTMLElement) {
      return holdsToolbar(this) ? size.width : 0;
    }),
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
      return holdsToolbar(this) ? size.height : 0;
    }),
    vi.spyOn(document.documentElement, "clientWidth", "get").mockReturnValue(viewport),
    vi.spyOn(document.documentElement, "clientHeight", "get").mockReturnValue(800),
  ];
  return () => spies.forEach((spy) => spy.mockRestore());
};

const toolbarPlace = () => {
  const placed = screen
    .getByRole("toolbar", { name: "Text formatting" })
    .closest<HTMLElement>("[data-radix-popper-content-wrapper]")!;
  const [left, top] = placed.style.transform.match(/-?[\d.]+(?=px)/g)!.map(Number);
  return { left, top };
};

describe("NotesPage writing flow", () => {
  beforeEach(() => {
    editorReadiness.delay = 0;
    vi.useFakeTimers();
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    });
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    installMemoryStorage();
    setWidth(TWO_PANES);
  });

  afterEach(() => {
    setWidth(originalWidth);
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("keeps the selection toolbar mounted while keyboard focus moves through its controls", async () => {
    const { api, mocks } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    selectWords();

    const bold = screen.getByRole("button", { name: "Bold" });
    act(() => bold.focus());
    expect(bold).toHaveFocus();
    expect(screen.getByRole("toolbar", { name: "Text formatting" })).toBeVisible();
    const italic = screen.getByRole("button", { name: "Italic" });
    act(() => italic.focus());
    expect(italic).toHaveFocus();
    expect(mocks.updateNote).not.toHaveBeenCalled();

    const search = screen.getByRole("searchbox", { name: "Search notes" });
    act(() => search.focus());
    expect(search).toHaveFocus();
    expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
  });

  it("returns toolbar Escape to the editor without leaving note focus mode", async () => {
    const { api } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Focus on this note" }));
    const body = selectWords();
    const bold = screen.getByRole("button", { name: "Bold" });
    act(() => bold.focus());
    fireEvent.keyDown(bold, { key: "Escape" });
    expect(body).toHaveFocus();
    expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Show note list" })).toBeInTheDocument();
  });

  it("walks Tab from a selection into its toolbar, unless the editor had a use for Tab", async () => {
    const { api } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    const body = selectWords();
    const indents = (event: KeyboardEvent) => event.preventDefault();
    body.addEventListener("keydown", indents);
    fireEvent.keyDown(body, { key: "Tab" });
    expect(body).toHaveFocus();
    body.removeEventListener("keydown", indents);
    fireEvent.keyDown(body, { key: "Tab", shiftKey: true });
    expect(body).toHaveFocus();
    expect(fireEvent.keyDown(body, { key: "Tab" })).toBe(false);
    expect(screen.getByRole("button", { name: "Bold" })).toHaveFocus();
    expect(screen.getByRole("toolbar", { name: "Text formatting" })).toBeVisible();
  });

  it("gives focus back to the text when scrolling takes the toolbar away", async () => {
    const { api } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    const body = selectWords();
    act(() => screen.getByRole("button", { name: "Bold" }).focus());
    fireEvent.scroll(body.closest(".notes-scroll")!);
    expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
    expect(body).toHaveFocus();
  });

  it("does not bring the toolbar back when a link opened from it is left", async () => {
    const { api } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    selectWords();
    const link = screen.getByRole("button", { name: "Link" });
    act(() => link.focus());
    fireEvent.click(link);
    await advance();
    expect(screen.getByRole("textbox", { name: "Link URL" })).toHaveFocus();
    const title = screen.getByLabelText("Note title, optional");
    act(() => title.focus());
    expect(screen.queryByRole("textbox", { name: "Link URL" })).not.toBeInTheDocument();
    expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
    expect(title).toHaveFocus();
  });

  it("dismisses selection controls when focus leaves the editor for another field", async () => {
    const { api } = apiFor([note("toolbar")]);
    render(<NotesPage apiClient={api} initialNoteId="toolbar" />);
    await advance();
    selectWords();
    const title = screen.getByRole("textbox", { name: "Note title, optional" });
    act(() => title.focus());
    expect(title).toHaveFocus();
    expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
  });

  it.each([
    { label: "phone left edge", viewport: 390, width: 238, height: 54, anchor: { left: 55, top: 240, bottom: 260 } },
    { label: "phone right edge", viewport: 390, width: 238, height: 54, anchor: { left: 380, top: 240, bottom: 260 } },
    { label: "desktop center", viewport: 1280, width: 178, height: 42, anchor: { left: 640, top: 240, bottom: 260 } },
    { label: "near top edge", viewport: 390, width: 238, height: 54, anchor: { left: 55, top: 60, bottom: 80 } },
  ])("places the measured formatting toolbar within the $label", async ({ viewport, width, height, anchor }) => {
    const restore = measureToolbar(viewport, { width, height });
    try {
      const { api } = apiFor([note("first")]);
      render(<NotesPage apiClient={api} initialNoteId="first" />);
      await advance();
      await advance();
      act(() => editorSelection.change!(anchor));
      await advance();
      const { left, top } = toolbarPlace();
      expect(left).toBeGreaterThanOrEqual(8);
      expect(left + width).toBeLessThanOrEqual(viewport - 8);
      if (anchor.top >= height + 16) {
        expect(top + height).toBe(anchor.top - 8);
      } else {
        expect(top).toBe(anchor.bottom + 8);
      }
    } finally {
      restore();
    }
  });

  it("repositions when the rendered toolbar grows and stops observing when dismissed", async () => {
    const watching = new Map<Element, () => void>();
    vi.stubGlobal("ResizeObserver", class {
      private seen: Element[] = [];
      constructor(private callback: (entries: unknown[]) => void) {}
      observe(element: Element) {
        this.seen.push(element);
        watching.set(element, () => this.callback([]));
      }
      unobserve(element: Element) { watching.delete(element); }
      disconnect() { this.seen.forEach((element) => watching.delete(element)); }
    });
    const size = { width: 178, height: 42 };
    const restore = measureToolbar(390, size);
    try {
      const { api } = apiFor([note("first")]);
      render(<NotesPage apiClient={api} initialNoteId="first" />);
      await advance();
      await advance();
      act(() => editorSelection.change!({ left: 55, top: 240, bottom: 260 }));
      await advance();
      const placed = screen
        .getByRole("toolbar", { name: "Text formatting" })
        .closest("[data-radix-popper-content-wrapper]")!;
      expect(toolbarPlace().top + 42).toBe(232);
      size.width = 238;
      size.height = 54;
      act(() => watching.get(placed)!());
      await advance();
      expect(toolbarPlace().left).toBe(8);
      expect(toolbarPlace().top + size.height).toBe(232);
      act(() => editorSelection.change!(null));
      expect(screen.queryByRole("toolbar", { name: "Text formatting" })).not.toBeInTheDocument();
      expect(watching.has(placed)).toBe(false);
    } finally {
      restore();
    }
  });

  const openLinkEditor = async () => {
    const body = screen.getByLabelText("Note body");
    act(() => body.focus());
    fireEvent.keyDown(body, { key: "k", metaKey: true });
    // The popover starts to listen for a press outside once the one that opened it is over.
    await advance();
    return screen.getByRole("textbox", { name: "Link URL" });
  };

  it("dismisses the link editor on an outside pointer without stealing destination focus", async () => {
    const { api, mocks } = apiFor([note("a")]);
    render(<NotesPage apiClient={api} initialNoteId="a" />);
    await advance();
    await openLinkEditor();
    const title = screen.getByLabelText("Note title, optional");

    fireEvent.pointerDown(title);
    act(() => title.focus());

    expect(screen.queryByRole("textbox", { name: "Link URL" })).not.toBeInTheDocument();
    expect(title).toHaveFocus();
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("dismisses the link editor when keyboard focus leaves its controls", async () => {
    const { api, mocks } = apiFor([note("a")]);
    render(<NotesPage apiClient={api} initialNoteId="a" />);
    await advance();
    await openLinkEditor();
    const search = screen.getByRole("searchbox", { name: "Search notes" });

    act(() => search.focus());

    expect(screen.queryByRole("textbox", { name: "Link URL" })).not.toBeInTheDocument();
    expect(search).toHaveFocus();
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("dismisses the link editor on a non-focusable outside surface", async () => {
    const { api } = apiFor([note("a")]);
    render(<NotesPage apiClient={api} initialNoteId="a" />);
    await advance();
    await openLinkEditor();

    fireEvent.pointerDown(screen.getByRole("heading", { name: "Notes" }));

    expect(screen.queryByRole("textbox", { name: "Link URL" })).not.toBeInTheDocument();
  });

  it("keeps the link editor open for internal pointer and focus changes and restores the body on Escape", async () => {
    const { api } = apiFor([note("a")]);
    render(<NotesPage apiClient={api} initialNoteId="a" />);
    await advance();
    const input = await openLinkEditor();
    fireEvent.change(input, { target: { value: "https://example.org/research" } });
    fireEvent.pointerDown(input);
    const apply = screen.getByRole("button", { name: "Apply" });
    fireEvent.pointerDown(apply);
    act(() => apply.focus());

    expect(input).toHaveValue("https://example.org/research");
    expect(apply).toHaveFocus();
    fireEvent.keyDown(apply, { key: "Escape" });
    expect(screen.queryByRole("textbox", { name: "Link URL" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Note body")).toHaveFocus();
  });

  it("focuses the body and creates nothing until the draft has meaningful text", async () => {
    const { api, mocks } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();

    const body = await startDraft();
    expect(body).toHaveFocus();
    expect(mocks.createNote).not.toHaveBeenCalled();

    await advance(800);
    expect(mocks.createNote).not.toHaveBeenCalled();

    fireEvent.change(body, { target: { value: "First observation" } });
    expect(screen.queryByLabelText("Note title, optional")).not.toBeInTheDocument();

    await advance(699);
    expect(mocks.createNote).not.toHaveBeenCalled();
    await advance(1);

    expect(mocks.createNote).toHaveBeenCalledWith(
      {
        title: "",
        body_markdown: "First observation",
        pinned: false,
        editor_mode: "markdown",
      },
      expect.stringMatching(/^note-create:/)
    );
    const row = screen.getByRole("button", { name: /First observation/ });
    expect(row).toBeInTheDocument();
    // Its one line is its name. The row does not say it a second time under itself.
    expect(row).toHaveTextContent(/^First observation(just now|[A-Z][a-z]{2} \d+(, \d{4})?)$/);
    expect(body).toHaveFocus();
  });

  it("discards an untouched local draft with Escape and never calls the API", async () => {
    const { api, mocks } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();
    await startDraft();

    fireEvent.keyDown(window, { key: "Escape" });
    await advance();

    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
    expect(mocks.createNote).not.toHaveBeenCalled();
    expect(mocks.deleteNote).not.toHaveBeenCalled();
  });

  it("only exposes Use in chat when the caller enables model Notes context", async () => {
    const first = note("first", { title: "Field protocol", revision: 7 });
    const { api } = apiFor([first]);
    const disabledView = render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    expect(screen.queryByRole("menuitem", { name: "Use in chat" })).not.toBeInTheDocument();
    disabledView.unmount();

    const onUseInChat = vi.fn();
    render(<NotesPage apiClient={api} onUseInChat={onUseInChat} />);
    await advance();
    await advance();
    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Use in chat" }));
    await advance();

    expect(onUseInChat).toHaveBeenCalledWith({
      note_id: "first",
      title: "Field protocol",
      revision: 7,
    });
  });

  it("keeps the title optional until the writer explicitly asks for it", async () => {
    const { api, mocks } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();
    await startDraft();

    expect(screen.queryByLabelText("Note title, optional")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add a title" }));
    await advance();

    const title = screen.getByLabelText("Note title, optional");
    expect(title).toHaveFocus();
    fireEvent.change(title, { target: { value: "Treatment response" } });
    await advance(700);

    expect(mocks.createNote).toHaveBeenCalledWith(
      {
        title: "Treatment response",
        body_markdown: "",
        pinned: false,
        editor_mode: "markdown",
      },
      expect.stringMatching(/^note-create:/)
    );
  });

  it("lets Shift+Tab leave the title backwards and Escape then Tab leave raw source", async () => {
    const first = note("first", {
      title: "Protocol",
      body_markdown: "Raw body",
      editor_mode: "plaintext",
    });
    const { api } = apiFor([first]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const title = screen.getByLabelText("Note title, optional");
    const body = screen.getByLabelText("Note body") as HTMLTextAreaElement;
    title.focus();
    expect(fireEvent.keyDown(title, { key: "Tab", shiftKey: true })).toBe(true);
    expect(body).not.toHaveFocus();

    title.focus();
    expect(fireEvent.keyDown(title, { key: "Tab" })).toBe(false);
    expect(body).toHaveFocus();

    body.setSelectionRange(0, 0);
    expect(fireEvent.keyDown(body, { key: "Tab" })).toBe(false);
    expect(body).toHaveValue("  Raw body");
    fireEvent.keyDown(body, { key: "Escape" });
    expect(fireEvent.keyDown(body, { key: "Tab" })).toBe(true);
    expect(body).toHaveValue("  Raw body");
  });

  it("does not reclaim focus moved away while a new formatted note initializes", async () => {
    const { api } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();
    editorReadiness.delay = 100;
    await startDraft();
    const search = screen.getByRole("searchbox", { name: "Search notes" });
    search.focus();
    await advance(100);
    expect(search).toHaveFocus();
  });

  it.each([0, 100])("focuses the formatted body after returning from source with %i ms initialization", async (delay) => {
    const { api, mocks } = apiFor([note("first", { editor_mode: "plaintext" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    editorReadiness.delay = delay;

    const exit = screen.getByRole("button", { name: "Return to formatted editor" });
    exit.focus();
    fireEvent.click(exit);
    await advance(delay);

    expect(screen.getByLabelText("Note body")).toHaveFocus();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body first");
    expect(mocks.updateNote).toHaveBeenCalledWith("first", expect.objectContaining({
      editor_mode: "markdown", body_markdown: "Body first",
    }));
  });

  it.each([false, true])("preserves moved focus while the formatted editor initializes (blur: %s)", async (blur) => {
    const { api } = apiFor([note("first", { editor_mode: "plaintext" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    editorReadiness.delay = 100;

    const exit = screen.getByRole("button", { name: "Return to formatted editor" });
    exit.focus();
    fireEvent.click(exit);
    await advance();
    const title = screen.getByLabelText("Note title, optional");
    title.focus();
    if (blur) title.blur();
    await advance(100);

    expect(screen.getByLabelText("Note body")).not.toHaveFocus();
    expect(blur ? document.body : title).toHaveFocus();
  });

  it("does not carry source-return focus into another note", async () => {
    const { api } = apiFor([
      note("first", { editor_mode: "plaintext" }), note("second"),
    ]);
    const { rerender } = render(<NotesPage apiClient={api} initialNoteId="first" />);
    await advance();
    await advance();
    editorReadiness.delay = 100;
    const exit = screen.getByRole("button", { name: "Return to formatted editor" });
    exit.focus();
    fireEvent.click(exit);
    await advance();
    rerender(<NotesPage apiClient={api} initialNoteId="second" />);
    await advance();
    await advance(100);

    expect(screen.getByLabelText("Note body")).toHaveValue("Body second");
    expect(screen.getByLabelText("Note body")).not.toHaveFocus();
  });

  it("does not focus the body when simply opening a saved formatted note", async () => {
    const { api } = apiFor([note("first")]);
    render(<NotesPage apiClient={api} initialNoteId="first" />);
    await advance();
    await advance();
    expect(screen.getByLabelText("Note body")).not.toHaveFocus();
  });

  it("updates the visible Edited time from content_updated_at after autosave", async () => {
    const first = note("first", {
      title: "Protocol",
      body_markdown: "Original",
      content_updated_at: "2026-01-01T00:00:00.000Z",
    });
    const { api, mocks } = apiFor([first]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const savedAt = new Date(Date.now()).toISOString();
    mocks.updateNote.mockResolvedValueOnce(
      note("first", {
        title: "Protocol",
        body_markdown: "Updated",
        revision: 2,
        content_updated_at: savedAt,
        updated_at: savedAt,
      })
    );
    fireEvent.change(screen.getByLabelText("Note body"), {
      target: { value: "Updated" },
    });
    await advance(700);

    expect(screen.getByText("Edited just now")).toBeInTheDocument();
  });

  it("serializes a create followed by edits so the newest draft wins", async () => {
    const { api, mocks } = apiFor();
    let resolveCreate: ((record: NoteRecord) => void) | null = null;
    mocks.createNote.mockImplementation(
      () =>
        new Promise<NoteRecord>((resolve) => {
          resolveCreate = resolve;
        })
    );
    render(<NotesPage apiClient={api} />);
    await advance();
    const body = await startDraft();

    fireEvent.change(body, { target: { value: "Initial finding" } });
    await advance(700);
    expect(mocks.createNote).toHaveBeenCalledTimes(1);
    expect(mocks.updateNote).not.toHaveBeenCalled();

    fireEvent.change(body, { target: { value: "Revised finding" } });
    await act(async () => {
      resolveCreate?.(
        note("created", { title: "", body_markdown: "Initial finding" })
      );
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(mocks.updateNote).toHaveBeenCalledWith("created", {
      title: "",
      body_markdown: "Revised finding",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 1,
    });
  });

  it.each([
    ["lost transport response", new TypeError("response lost")],
    ["server error", new ApiError("temporarily unavailable", 503, { code: "unavailable" })],
  ])("replays an uncertain create after a %s with the same key and original payload before saving newer edits", async (_case, failure) => {
    const { api, mocks } = apiFor();
    mocks.createNote
      .mockRejectedValueOnce(failure)
      .mockResolvedValueOnce(note("created", { title: "", body_markdown: "Initial finding" }));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();

    fireEvent.change(body, { target: { value: "Initial finding" } });
    await advance(700);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();
    fireEvent.change(body, { target: { value: "Revised after uncertain response" } });
    fireEvent.blur(body);
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    const firstCreate = mocks.createNote.mock.calls[0];
    const replayCreate = mocks.createNote.mock.calls[1];
    expect(replayCreate[1]).toBe(firstCreate[1]);
    expect(replayCreate[0]).toEqual(firstCreate[0]);
    expect(mocks.updateNote).toHaveBeenCalledWith("created", {
      title: "",
      body_markdown: "Revised after uncertain response",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 1,
    });
  });

  it("keeps an uncertain create frozen when its exact replay meets a current 401", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote
      .mockRejectedValueOnce(new TypeError("response lost"))
      .mockRejectedValueOnce(
        new ApiError("sign in again", 401, { error: "unauthorized" })
      )
      .mockResolvedValueOnce(
        note("created", { title: "", body_markdown: "Initial finding" })
      );
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();

    fireEvent.change(body, { target: { value: "Initial finding" } });
    await advance(700);
    fireEvent.change(body, { target: { value: "Edit after uncertainty" } });
    fireEvent.blur(body);
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    expect(mocks.createNote.mock.calls[1]).toEqual(mocks.createNote.mock.calls[0]);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();

    fireEvent.change(body, { target: { value: "Latest local edit" } });
    fireEvent.blur(body);
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(3);
    expect(mocks.createNote.mock.calls[2]).toEqual(mocks.createNote.mock.calls[0]);
    expect(mocks.updateNote).toHaveBeenCalledWith("created", {
      title: "",
      body_markdown: "Latest local edit",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 1,
    });
  });

  it("releases a restored uncertain create after stable validation so it can be corrected", async () => {
    const { api, mocks } = apiFor();
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "__ultra_local_note_draft__",
      title: "",
      body_markdown: "Frozen invalid payload",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 0,
      create_key: "frozen-create-key",
      create_attempt: {
        title: "",
        body_markdown: "Frozen invalid payload",
        pinned: false,
        editor_mode: "markdown",
      },
    });
    mocks.createNote
      .mockRejectedValueOnce(
        new ApiError("create did not commit", 400, {
          code: "note_create_not_committed",
        })
      )
      .mockResolvedValueOnce(
        note("created", { title: "", body_markdown: "Corrected payload" })
      );

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance(700);

    expect(mocks.createNote).toHaveBeenCalledWith(
      {
        title: "",
        body_markdown: "Frozen invalid payload",
        pinned: false,
        editor_mode: "markdown",
      },
      "frozen-create-key"
    );
    const body = screen.getByLabelText("Note body");
    expect(body).toBeEnabled();
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();

    fireEvent.change(body, { target: { value: "Corrected payload" } });
    fireEvent.blur(body);
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    expect(mocks.createNote.mock.calls[1]?.[0]).toMatchObject({
      body_markdown: "Corrected payload",
    });
    expect(mocks.createNote.mock.calls[1]?.[1]).not.toBe("frozen-create-key");
  });

  it("starts a fresh create with corrected content after a deterministic rejection", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote
      .mockRejectedValueOnce(new ApiError("title is too long", 400, { error: "title is too long" }))
      .mockResolvedValueOnce(note("created", { title: "", body_markdown: "Corrected finding" }));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();

    fireEvent.change(body, { target: { value: "Rejected finding" } });
    await advance(700);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();

    fireEvent.change(body, { target: { value: "Corrected finding" } });
    fireEvent.blur(body);
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    const firstCreate = mocks.createNote.mock.calls[0];
    const correctedCreate = mocks.createNote.mock.calls[1];
    expect(correctedCreate[0]).toEqual({
      title: "",
      body_markdown: "Corrected finding",
      pinned: false,
      editor_mode: "markdown",
    });
    expect(correctedCreate[1]).not.toBe(firstCreate[1]);
    expect(mocks.updateNote).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Note body")).toHaveValue("Corrected finding");
  });

  it("restores an exact same-revision draft before autosave and acknowledges it only after save", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Server copy", revision: 4 });
    const { api, mocks } = apiFor([first]);
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "first",
      title: "Protocol",
      body_markdown: "Recovered unsaved copy",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 4,
    });

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Recovered unsaved copy");
    expect(screen.getByText("Recovered unsaved changes")).toBeInTheDocument();
    expect(mocks.updateNote).not.toHaveBeenCalled();
    await advance(700);
    expect(mocks.updateNote).toHaveBeenCalledWith("first", {
      title: "Protocol",
      body_markdown: "Recovered unsaved copy",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 4,
    });
    expect(window.localStorage.length).toBe(0);
  });

  it("clears only the copy it kept itself, and leaves another tab's", async () => {
    const { api, mocks } = apiFor([note("first")]);
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    const kept = () => readNoteDraftRecovery(window.localStorage, "researcher", "first").record;
    const fromAnotherTab = (body: string) =>
      writeNoteDraftRecovery(window.localStorage, "researcher", {
        copy: "another tab",
        note_id: "first",
        title: "Note first",
        body_markdown: body,
        pinned: false,
        editor_mode: "markdown",
        expected_revision: 1,
      });
    const body = screen.getByLabelText("Note body");

    // Kept beside ours, before our save is answered.
    fireEvent.change(body, { target: { value: "One" } });
    await advance(450);
    expect(kept()?.body_markdown).toBe("One");
    fromAnotherTab("Theirs");
    await advance(250);
    expect(screen.getByText("Saved")).toBeInTheDocument();
    expect(kept()?.body_markdown).toBe("Theirs");

    // Ours is the newer one now.
    fireEvent.change(body, { target: { value: "One two" } });
    await advance(450);
    expect(kept()?.body_markdown).toBe("One two");
    expect(
      readNoteDraftRecovery(window.localStorage, "researcher", "first").older.map((copy) => copy.body_markdown)
    ).toEqual(["Theirs"]);
    await advance(250);
    expect(mocks.updateNote).toHaveBeenCalledTimes(2);
    expect(kept()?.body_markdown).toBe("Theirs");
  });

  it("offers what two closed tabs kept of one note, the newest first and each once", async () => {
    let record = note("first", { body_markdown: "Start" });
    const { api, mocks } = apiFor([record]);
    mocks.getNote.mockImplementation(async () => record);
    mocks.updateNote.mockRejectedValue(new TypeError("network"));
    const closeWith = async (body: string) => {
      const page = render(<NotesPage apiClient={api} recoveryScope="researcher" />);
      await advance();
      await advance();
      return async () => {
        fireEvent.change(within(page.container).getByLabelText("Note body"), { target: { value: body } });
        await advance(700);
        page.unmount();
        await advance();
      };
    };
    // Both are open at the same time, and neither can save.
    const closeFirst = await closeWith("Start one");
    const closeSecond = await closeWith("Start two");
    await closeFirst();
    await closeSecond();

    mocks.updateNote.mockImplementation(async (_noteId, payload) => {
      record = { ...record, body_markdown: payload.body_markdown ?? "", revision: record.revision + 1 };
      return record;
    });
    const again = render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Start two");
    await advance(700);
    expect(record.body_markdown).toBe("Start two");
    again.unmount();
    await advance();

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Start one");
    fireEvent.click(screen.getByRole("button", { name: "Save my version" }));
    await advance(700);
    expect(record.body_markdown).toBe("Start one");
    expect(window.localStorage.length).toBe(0);
  });

  it("keeps what it could not save when the page closes, also after another tab took its place", async () => {
    const { api, mocks } = apiFor([note("first")]);
    mocks.updateNote.mockRejectedValue(new TypeError("network"));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "Mine" } });
    await advance(700);
    window.localStorage.clear();
    fireEvent(window, new Event("pagehide"));
    expect(
      readNoteDraftRecovery(window.localStorage, "researcher", "first").record?.body_markdown
    ).toBe("Mine");
  });

  it("does not bring back a new note that was picked up again and saved", async () => {
    const { api, mocks } = apiFor([]);
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "__ultra_local_note_draft__",
      title: "",
      body_markdown: "Written before",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 0,
    });
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Written before");
    await advance(700);
    expect(mocks.createNote).toHaveBeenCalledOnce();
    expect(window.localStorage.length).toBe(0);
  });

  it("keeps recovered writing open for review when the server revision advanced", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Server changed", revision: 5 });
    const { api, mocks } = apiFor([first]);
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "first",
      title: "Protocol",
      body_markdown: "Recovered revision four",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 4,
    });

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Recovered revision four");
    expect(screen.getByRole("alert")).toHaveTextContent("Your edits are safe in this editor");
    await advance(1000);
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("acknowledges an old-revision recovery when its content already matches the server", async () => {
    const first = note("first", {
      title: "Protocol",
      body_markdown: "Already committed",
      revision: 5,
    });
    const { api, mocks } = apiFor([first]);
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "first",
      title: "Protocol",
      body_markdown: "Already committed",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 4,
    });

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Already committed");
    expect(screen.queryByText(/changed elsewhere/i)).not.toBeInTheDocument();
    expect(mocks.updateNote).not.toHaveBeenCalled();
    expect(window.localStorage.length).toBe(0);
  });

  it("turns recovered edits into a new draft when the original Note was deleted", async () => {
    const first = note("first", { title: "Deleted protocol" });
    const { api, mocks } = apiFor([first]);
    writeNoteDraftRecovery(window.localStorage, "researcher", {
      note_id: "first",
      title: "Recovered protocol",
      body_markdown: "Exact offline edits",
      pinned: true,
      editor_mode: "markdown",
      expected_revision: 1,
    });
    mocks.getNote.mockRejectedValue(
      new ApiError("not found", 404, { error: "not found" })
    );

    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Exact offline edits");
    expect(screen.getByText("Recovered edits are ready as a new note.")).toBeInTheDocument();
    expect(screen.queryByText("Deleted protocol")).not.toBeInTheDocument();
    await advance(700);
    expect(mocks.createNote).toHaveBeenCalledWith(
      {
        title: "Recovered protocol",
        body_markdown: "Exact offline edits",
        pinned: true,
        editor_mode: "markdown",
      },
      expect.stringMatching(/^note-create:/)
    );
  });

  it("uses the explicit recent endpoint to open the newest content instead of a pinned browse row", async () => {
    const pinnedOld = note("old", {
      title: "Pinned old",
      pinned: true,
      content_updated_at: "2026-08-01T00:00:00Z",
    });
    const newest = note("newest", {
      title: "Newest content",
      content_updated_at: "2026-08-27T00:00:00Z",
    });
    const { api, mocks } = apiFor([pinnedOld, newest]);
    mocks.listNotes.mockImplementation(async (options?: { sort?: string }) => ({
      notes: (options?.sort === "recent" ? [newest] : [pinnedOld, newest]).map((record) => ({
        note_id: record.note_id,
        title: record.title,
        snippet: record.body_markdown,
        pinned: record.pinned,
        revision: record.revision,
        content_updated_at: record.content_updated_at,
        updated_at: record.updated_at,
      })),
      total_count: 2,
    }));

    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    expect(mocks.listNotes).toHaveBeenCalledWith({ sort: "recent", limit: 1, offset: 0 });
    expect(mocks.getNote).toHaveBeenCalledWith("newest");
    expect(screen.getByLabelText("Note body")).toHaveValue("Body newest");
  });

  it("does not let a delayed recent-note lookup override an explicit row choice", async () => {
    const recent = note("recent", { title: "Recent note" });
    const chosen = note("chosen", { title: "Chosen note" });
    const { api, mocks } = apiFor([recent, chosen]);
    let resolveRecent: ((value: { notes: NoteRecord[]; total_count: number }) => void) | null = null;
    let resolveChosen: ((value: NoteRecord) => void) | null = null;
    mocks.listNotes.mockImplementation(
      (options?: { sort?: string }) =>
        options?.sort === "recent"
          ? new Promise((resolve) => {
              resolveRecent = resolve;
            })
          : Promise.resolve({
              notes: [recent, chosen].map((record) => ({
                note_id: record.note_id,
                title: record.title,
                snippet: record.body_markdown,
                pinned: record.pinned,
                revision: record.revision,
                updated_at: record.updated_at,
              })),
              total_count: 2,
            })
    );
    mocks.getNote.mockImplementation(
      (noteId: string) =>
        noteId === "chosen"
          ? new Promise((resolve) => {
              resolveChosen = resolve;
            })
          : Promise.resolve(recent)
    );
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    fireEvent.click(screen.getByRole("button", { name: /Chosen note/ }));
    await advance();
    expect(mocks.getNote).toHaveBeenCalledWith("chosen");

    await act(async () => {
      resolveRecent?.({ notes: [recent], total_count: 2 });
      await Promise.resolve();
    });
    expect(mocks.getNote).not.toHaveBeenCalledWith("recent");

    await act(async () => {
      resolveChosen?.(chosen);
      await Promise.resolve();
    });
    expect(screen.getByLabelText("Note body")).toHaveValue("Body chosen");
  });

  it("keeps server relevance order flat and paginates an active search", async () => {
    const browse = note("browse", { title: "Browse note" });
    const firstResult = note("result_b", { title: "Second alphabetically" });
    const secondResult = note("result_a", { title: "First alphabetically" });
    const thirdResult = note("result_c", { title: "Third result" });
    const { api, mocks } = apiFor([browse, firstResult, secondResult, thirdResult]);
    mocks.listNotes.mockImplementation(async (options?: { query?: string; offset?: number; sort?: string }) => {
      const rows = options?.query
        ? options.offset === 4
          ? [thirdResult]
          : options.offset
            ? [secondResult, thirdResult]
            : [firstResult, secondResult]
        : options?.sort === "recent"
          ? [browse]
          : [browse];
      return {
        notes: rows.map((record) => ({
          note_id: record.note_id,
          title: record.title,
          snippet: record.body_markdown,
          pinned: record.pinned,
          revision: record.revision,
          content_updated_at: record.content_updated_at,
          updated_at: record.updated_at,
        })),
        total_count: options?.query ? 5 : 1,
      };
    });
    const { container } = render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    fireEvent.change(screen.getByRole("searchbox", { name: "Search notes" }), {
      target: { value: "protocol" },
    });
    await advance(180);
    expect(rowTitles(container)).toEqual(["Second alphabetically", "First alphabetically"]);

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    await advance();
    expect(rowTitles(container)).toEqual(["Second alphabetically", "First alphabetically", "Third result"]);
    expect(mocks.listNotes).toHaveBeenLastCalledWith({
      query: "protocol",
      limit: 50,
      offset: 2,
    });
    expect(screen.getByRole("button", { name: "Load more" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    await advance();
    expect(rowTitles(container)).toEqual(["Second alphabetically", "First alphabetically", "Third result"]);
    expect(mocks.listNotes).toHaveBeenLastCalledWith({
      query: "protocol",
      limit: 50,
      offset: 4,
    });
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });

  it("never shows browse or prior-query rows as matches after the active search fails", async () => {
    setWidth(ONE_PANE);
    const browse = note("browse", { title: "Browse result" });
    const alpha = note("alpha", { title: "Alpha match" });
    const { api, mocks } = apiFor([browse, alpha]);
    mocks.listNotes.mockImplementation(async (options?: { query?: string }) => {
      if (options?.query === "broken" || options?.query === "beta") {
        throw new Error(`Search failed for ${options.query}`);
      }
      const rows = options?.query === "alpha" ? [alpha] : [browse];
      return {
        notes: rows.map((record) => ({
          note_id: record.note_id,
          title: record.title,
          snippet: record.body_markdown,
          pinned: record.pinned,
          revision: record.revision,
          updated_at: record.updated_at,
        })),
        total_count: rows.length,
      };
    });
    render(<NotesPage apiClient={api} />);
    await advance();
    expect(screen.getByText("Browse result")).toBeInTheDocument();

    const search = screen.getByRole("searchbox", { name: "Search notes" });
    fireEvent.change(search, { target: { value: "broken" } });
    expect(screen.queryByText("Browse result")).not.toBeInTheDocument();
    await advance(180);
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t search your notes");
    expect(problemDetails()).toHaveTextContent("Search failed for broken");
    expect(screen.queryByText("Browse result")).not.toBeInTheDocument();

    fireEvent.change(search, { target: { value: "alpha" } });
    await advance(180);
    expect(screen.getByText("Alpha match")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "beta" } });
    expect(screen.queryByText("Alpha match")).not.toBeInTheDocument();
    await advance(180);
    expect(problemDetails()).toHaveTextContent("Search failed for beta");
    expect(screen.queryByText("Alpha match")).not.toBeInTheDocument();
  });

  it("decrements the consumed browse offset when deleting a loaded row", async () => {
    setWidth(ONE_PANE);
    const first = note("first", { title: "First loaded" });
    const second = note("second", { title: "Second loaded" });
    const third = note("third", { title: "Third page" });
    const { api, mocks } = apiFor([first, second, third]);
    let serverRows = [first, second, third];
    mocks.listNotes.mockImplementation(async (options?: { offset?: number }) => {
      const offset = options?.offset ?? 0;
      const rows = offset === 0 ? serverRows.slice(0, 2) : serverRows.slice(offset, offset + 2);
      return {
        notes: rows.map((record) => ({
          note_id: record.note_id,
          title: record.title,
          snippet: record.body_markdown,
          pinned: record.pinned,
          revision: record.revision,
          updated_at: record.updated_at,
        })),
        total_count: serverRows.length,
      };
    });
    mocks.deleteNote.mockImplementation(async (noteId: string) => {
      serverRows = serverRows.filter((record) => record.note_id !== noteId);
    });
    render(<NotesPage apiClient={api} />);
    await advance();

    fireEvent.click(screen.getByRole("button", { name: /First loaded/ }));
    await advance();
    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Delete note" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
    await advance();

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    await advance();
    expect(mocks.listNotes).toHaveBeenLastCalledWith({
      query: undefined,
      limit: 50,
      offset: 1,
    });
    expect(screen.getByText("Third page")).toBeInTheDocument();
  });

  it.each([
    ["lost transport response", new TypeError("response lost")],
    [
      "malformed successful response",
      new Error(
        "Ultra received an incomplete Note delete receipt. The result is uncertain; retry the exact request before continuing."
      ),
    ],
  ])("treats retry 404 as successful deletion reconciliation after a %s", async (_label, firstError) => {
    const existing = note("existing", { title: "Delete me" });
    const { api, mocks } = apiFor([existing]);
    mocks.deleteNote
      .mockRejectedValueOnce(firstError)
      .mockRejectedValueOnce(new ApiError("not found", 404, { error: "not found" }));
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    for (let attempt = 0; attempt < 2; attempt += 1) {
      fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
        button: 0,
        ctrlKey: false,
      });
      await advance();
      fireEvent.click(screen.getByRole("menuitem", { name: "Delete note" }));
      await advance();
      fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
      await advance();
    }

    expect(mocks.deleteNote).toHaveBeenNthCalledWith(1, "existing");
    expect(mocks.deleteNote).toHaveBeenNthCalledWith(2, "existing");
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
    expect(screen.queryByText("Delete me")).not.toBeInTheDocument();
  });

  it("treats a first delete 404 as successful concurrent deletion", async () => {
    const existing = note("existing", { title: "Already gone" });
    const { api, mocks } = apiFor([existing]);
    mocks.deleteNote.mockRejectedValueOnce(
      new ApiError("not found", 404, { error: "not found" })
    );
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Delete note" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
    await advance();

    expect(mocks.deleteNote).toHaveBeenCalledOnce();
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
    expect(screen.queryByText("Already gone")).not.toBeInTheDocument();
  });

  it("restarts browse pagination after unpinning moves a row across the boundary", async () => {
    setWidth(ONE_PANE);
    const pinned = note("pinned", {
      title: "Pinned old",
      pinned: true,
      content_updated_at: "2026-08-01T00:00:00Z",
    });
    const second = note("second", {
      title: "Newest unpinned",
      content_updated_at: "2026-08-27T00:00:00Z",
    });
    const third = note("third", {
      title: "Middle unpinned",
      content_updated_at: "2026-08-20T00:00:00Z",
    });
    const { api, mocks } = apiFor([pinned, second, third]);
    let serverRows = [pinned, second, third];
    mocks.listNotes.mockImplementation(async (options?: { offset?: number }) => {
      const offset = options?.offset ?? 0;
      const rows = serverRows.slice(offset, offset + 2);
      return {
        notes: rows.map((record) => ({
          note_id: record.note_id,
          title: record.title,
          snippet: record.body_markdown,
          pinned: record.pinned,
          revision: record.revision,
          content_updated_at: record.content_updated_at,
          updated_at: record.updated_at,
        })),
        total_count: serverRows.length,
      };
    });
    mocks.updateNote.mockImplementation(async (noteId: string, payload: NoteWritePayload) => {
      const updated = note(noteId, {
        title: payload.title,
        body_markdown: payload.body_markdown,
        pinned: payload.pinned,
        editor_mode: payload.editor_mode,
        revision: (payload.expected_revision ?? 0) + 1,
        content_updated_at: pinned.content_updated_at,
      });
      serverRows = [second, third, updated];
      return updated;
    });
    render(<NotesPage apiClient={api} />);
    await advance();

    fireEvent.click(screen.getByRole("button", { name: /Pinned, Pinned old/ }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Unpin note" }));
    await advance();
    expect(mocks.listNotes).toHaveBeenLastCalledWith({
      query: undefined,
      limit: 50,
      offset: 0,
    });

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    await advance();
    expect(mocks.listNotes).toHaveBeenLastCalledWith({
      query: undefined,
      limit: 50,
      offset: 2,
    });
    expect(screen.getByRole("button", { name: /^Pinned old/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Middle unpinned/ })).toBeInTheDocument();
  });

  it("orders deletion after an in-flight create so no server note is stranded", async () => {
    const { api, mocks } = apiFor();
    let resolveCreate: ((record: NoteRecord) => void) | null = null;
    mocks.createNote.mockImplementation(
      () =>
        new Promise<NoteRecord>((resolve) => {
          resolveCreate = resolve;
        })
    );
    render(<NotesPage apiClient={api} />);
    await advance();
    const body = await startDraft();

    fireEvent.change(body, { target: { value: "Temporary finding" } });
    await advance(700);
    expect(mocks.createNote).toHaveBeenCalledTimes(1);

    const more = screen.getByRole("button", { name: "More note actions" });
    fireEvent.pointerDown(more, { button: 0, ctrlKey: false });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Discard draft" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
    await advance();

    expect(mocks.deleteNote).not.toHaveBeenCalled();
    await act(async () => {
      resolveCreate?.(note("created", { title: "", body_markdown: "Temporary finding" }));
      await Promise.resolve();
      await Promise.resolve();
    });
    await advance();

    expect(mocks.deleteNote).toHaveBeenCalledWith("created");
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
  });

  it("reconciles an uncertain create before discarding so a committed server Note is deleted", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote
      .mockRejectedValueOnce(new TypeError("response lost"))
      .mockResolvedValueOnce(note("created", { title: "", body_markdown: "Temporary finding" }));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();
    fireEvent.change(body, { target: { value: "Temporary finding" } });
    await advance(700);

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Discard draft" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    expect(mocks.createNote.mock.calls[1]).toEqual(mocks.createNote.mock.calls[0]);
    expect(mocks.deleteNote).toHaveBeenCalledWith("created");
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
  });

  it("retains an uncertain local draft when discard reconciliation is still offline", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote.mockRejectedValue(new TypeError("offline"));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();
    fireEvent.change(body, { target: { value: "Keep this exact draft" } });
    await advance(700);

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Discard draft" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(2);
    expect(mocks.deleteNote).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Note body")).toHaveValue("Keep this exact draft");
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Ultra couldn’t discard this draft yet"
    );
    expect(window.localStorage.length).toBeGreaterThan(0);
  });

  it("discards a local draft immediately after a deterministic create rejection", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote.mockRejectedValue(
      new ApiError("title is too long", 400, { error: "title is too long" })
    );
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    const body = await startDraft();
    fireEvent.change(body, { target: { value: "Rejected draft" } });
    await advance(700);

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Discard draft" }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
    await advance();

    expect(mocks.createNote).toHaveBeenCalledTimes(1);
    expect(mocks.deleteNote).not.toHaveBeenCalled();
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeInTheDocument();
    expect(window.localStorage.length).toBe(0);
  });

  it("does not attach a slow upload to a different note after navigation", async () => {
    const first = note("first", { title: "First note", body_markdown: "First body" });
    const second = note("second", { title: "Second note", body_markdown: "Second body" });
    const { api, mocks } = apiFor([first, second]);
    let resolveUpload: ((value: { uploaded: unknown[] }) => void) | null = null;
    mocks.uploadFiles.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveUpload = resolve;
        })
    );
    const { container } = render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const input = container.querySelector<HTMLInputElement>('input[type="file"]');
    expect(input).not.toBeNull();
    fireEvent.change(input!, {
      target: { files: [new File(["pixels"], "capture.tif", { type: "image/tiff" })] },
    });
    expect(mocks.uploadFiles).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /Second note/ }));
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Second body");

    await act(async () => {
      resolveUpload?.({ uploaded: [{}] });
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.getByLabelText("Note body")).toHaveValue("Second body");
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("keeps a failed note load selected and offers an in-place retry", async () => {
    const first = note("first", { title: "First note", body_markdown: "Recovered body" });
    const { api, mocks } = apiFor([first]);
    mocks.getNote.mockRejectedValueOnce(new Error("request timed out")).mockResolvedValue(first);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t open this note");
    expect(problemDetails()).toHaveTextContent("request timed out");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Recovered body");
    expect(mocks.getNote).toHaveBeenCalledTimes(2);
  });

  it.each([true, false])("returns Back focus to the departed row (listed: %s)", async (listed) => {
    setWidth(ONE_PANE);
    const first = note("first");
    const { api } = apiFor(listed ? [first] : []);
    const onActiveNoteChange = vi.fn();
    render(<NotesPage apiClient={api} initialNoteId="first" onActiveNoteChange={onActiveNoteChange} />);
    await advance();

    const back = screen.getByRole("button", { name: "Notes" });
    back.focus();
    fireEvent.click(back);
    await advance();

    expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");
    expect(listed
      ? screen.getByRole("button", { name: /^Note first,/ })
      : screen.getByRole("searchbox", { name: "Search notes" })
    ).toHaveFocus();
    expect(onActiveNoteChange).toHaveBeenLastCalledWith(null);
  });

  it.each(["saved", "failed", "moved"])("respects a pending save when returning Back focus: %s", async (outcome) => {
    setWidth(ONE_PANE);
    const first = note("first");
    const { api, mocks } = apiFor([first]);
    let resolveSave!: (record: NoteRecord) => void;
    let rejectSave!: (error: Error) => void;
    mocks.updateNote.mockImplementationOnce(() => new Promise<NoteRecord>((resolve, reject) => {
      resolveSave = resolve;
      rejectSave = reject;
    }));
    const onActiveNoteChange = vi.fn();
    render(<><button>Outside Notes</button><NotesPage apiClient={api} initialNoteId="first" onActiveNoteChange={onActiveNoteChange} /></>);
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "Edited body" } });
    const back = screen.getByRole("button", { name: "Notes" });
    back.focus();
    fireEvent.click(back);
    await advance();
    expect(mocks.updateNote).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("notes-page")).not.toHaveAttribute("data-mobile-list");
    expect(back).toHaveFocus();

    const outside = screen.getByRole("button", { name: "Outside Notes" });
    if (outcome === "moved") outside.focus();
    await act(async () => {
      if (outcome === "failed") rejectSave(new Error("offline"));
      else resolveSave(note("first", { body_markdown: "Edited body", revision: 2 }));
    });
    await advance();
    if (outcome === "failed") {
      expect(screen.getByTestId("notes-page")).not.toHaveAttribute("data-mobile-list");
      expect(back).toHaveFocus();
      expect(onActiveNoteChange).not.toHaveBeenCalledWith(null);
    } else {
      expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");
      expect(outcome === "moved" ? outside : screen.getByRole("button", { name: /^Note first,/ })).toHaveFocus();
    }
  });

  it("says that a note is gone, takes it off the list, and does not offer to try again", async () => {
    const { api, mocks } = apiFor([note("first"), note("gone")]);
    mocks.getNote.mockImplementation(async (noteId: string) => {
      if (noteId === "gone") throw new ApiError("not found", 404, { error: "not found" });
      return note(noteId);
    });
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    fireEvent.click(screen.getByRole("button", { name: /^Note gone/ }));
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent(/^This note isn’t in your account any more\.$/);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Note gone/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Note first/ }));
    await advance();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body first");
  });

  it("returns Back focus to the row of a note that could not be opened", async () => {
    setWidth(ONE_PANE);
    const { api, mocks } = apiFor([note("first")]);
    mocks.getNote.mockRejectedValue(new Error("offline"));
    render(<NotesPage apiClient={api} initialNoteId="first" />);
    await advance();
    const back = screen.getByRole("button", { name: "Notes" });
    back.focus();
    fireEvent.click(back);
    await advance();
    expect(screen.getByRole("button", { name: /^Note first,/ })).toHaveFocus();
  });

  it.each([true, false])("returns Back focus after a new draft (meaningful: %s)", async (meaningful) => {
    setWidth(ONE_PANE);
    const { api, mocks } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();
    const body = await startDraft();
    if (meaningful) fireEvent.change(body, { target: { value: "New finding" } });
    const back = screen.getByRole("button", { name: "Notes" });
    back.focus();
    fireEvent.click(back);
    await advance();
    expect(mocks.createNote).toHaveBeenCalledTimes(meaningful ? 1 : 0);
    expect(meaningful
      ? screen.getByRole("button", { name: /^New finding,/ })
      : screen.getByRole("searchbox", { name: "Search notes" })
    ).toHaveFocus();
  });

  it.each([false, true])("hands focus from the row to the way back while a note opens (load fails: %s)", async (fails) => {
    setWidth(ONE_PANE);
    const first = note("first", { title: "First note" });
    const { api, mocks } = apiFor([first]);
    let resolveLoad!: (record: NoteRecord) => void;
    let rejectLoad!: (error: Error) => void;
    mocks.getNote.mockReturnValue(new Promise((resolve, reject) => {
      resolveLoad = resolve;
      rejectLoad = reject;
    }));
    render(<NotesPage apiClient={api} />);
    await advance();

    const row = screen.getByRole("button", { name: /First note/ });
    row.focus();
    fireEvent.click(row);
    await advance();

    const reader = screen.getByRole("region", { name: "Note" });
    const back = within(reader).getByRole("button", { name: "Notes" });
    expect(back).toHaveFocus();
    expect(reader).toHaveAttribute("aria-busy", "true");
    await act(async () => {
      if (fails) rejectLoad(new Error("request timed out"));
      else resolveLoad(first);
    });
    await advance();
    expect(back).toHaveFocus();
    expect(reader).toHaveAttribute("aria-busy", "false");
    if (fails) expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t open this note");
    else expect(screen.getByLabelText("Note body")).toHaveValue("Body first");
  });

  it("hands focus to the way back when reopening the warm note without another fetch", async () => {
    setWidth(ONE_PANE);
    const { api, mocks } = apiFor([note("first", { title: "First note" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    fireEvent.click(screen.getByRole("button", { name: /First note/ }));
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Notes" }));
    await advance();
    const row = screen.getByRole("button", { name: /First note/ });
    row.focus();
    fireEvent.click(row);
    await advance();

    expect(screen.getByRole("button", { name: "Notes" })).toHaveFocus();
    expect(mocks.getNote).toHaveBeenCalledTimes(1);
  });

  it("does not reclaim focus when a pending note load completes", async () => {
    setWidth(ONE_PANE);
    const first = note("first", { title: "First note" });
    const { api, mocks } = apiFor([first]);
    let resolveLoad!: (record: NoteRecord) => void;
    mocks.getNote.mockReturnValue(new Promise((resolve) => { resolveLoad = resolve; }));
    render(<><button>Outside Notes</button><NotesPage apiClient={api} /></>);
    await advance();
    const row = screen.getByRole("button", { name: /First note/ });
    row.focus();
    fireEvent.click(row);
    await advance();
    expect(screen.getByRole("button", { name: "Notes" })).toHaveFocus();
    const outside = screen.getByRole("button", { name: "Outside Notes" });
    outside.focus();
    await act(async () => { resolveLoad(first); });
    await advance();
    expect(outside).toHaveFocus();
  });

  it("preserves desktop row focus when selecting a different note", async () => {
    const { api } = apiFor([note("first"), note("second")]);
    render(<NotesPage apiClient={api} />);
    await advance();
    const row = screen.getByRole("button", { name: /Note second/ });
    row.focus();
    fireEvent.click(row);
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body second");
    expect(row).toHaveFocus();
  });

  it("preserves existing focus when a note opens through a deep link", async () => {
    setWidth(ONE_PANE);
    const { api } = apiFor([note("first")]);
    const view = render(<><button>Outside Notes</button><NotesPage apiClient={api} /></>);
    await advance();
    const outside = screen.getByRole("button", { name: "Outside Notes" });
    outside.focus();
    view.rerender(<><button>Outside Notes</button><NotesPage apiClient={api} initialNoteId="first" /></>);
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body first");
    expect(outside).toHaveFocus();
  });

  it("clears the specific-note deep link when mobile navigation returns to the list", async () => {
    setWidth(ONE_PANE);
    const first = note("first", { title: "First note", body_markdown: "First body" });
    const { api } = apiFor([first]);
    const onActiveNoteChange = vi.fn();

    render(
      <NotesPage
        apiClient={api}
        initialNoteId="first"
        onActiveNoteChange={onActiveNoteChange}
      />
    );
    await advance();
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("First body");
    fireEvent.click(screen.getByRole("button", { name: "Notes" }));
    await advance();

    expect(onActiveNoteChange).toHaveBeenLastCalledWith(null);
  });

  it("mirrors browser Back and Forward between the mobile list and a warm Note", async () => {
    setWidth(ONE_PANE);
    const first = note("first", { title: "First note", body_markdown: "First body" });
    const { api } = apiFor([first]);
    const view = render(
      <NotesPage apiClient={api} initialNoteId="first" listRequestVersion={0} />
    );
    await advance();
    await advance();
    expect(screen.getByTestId("notes-page")).not.toHaveAttribute("data-mobile-list");

    view.rerender(
      <NotesPage apiClient={api} initialNoteId={null} listRequestVersion={1} />
    );
    await advance();
    expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");

    view.rerender(
      <NotesPage apiClient={api} initialNoteId="first" listRequestVersion={1} />
    );
    await advance();
    expect(screen.getByTestId("notes-page")).not.toHaveAttribute("data-mobile-list");
  });

  it("keeps the current note open when sync fails instead of navigating away", async () => {
    const first = note("first", { title: "First note", body_markdown: "First body" });
    const second = note("second", { title: "Second note", body_markdown: "Second body" });
    const { api, mocks } = apiFor([first, second]);
    mocks.updateNote.mockRejectedValue(new Error("network unavailable"));
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "Unsynced finding" } });
    await advance(700);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Second note/ }));
    await advance();

    expect(mocks.getNote).not.toHaveBeenCalledWith("second");
    expect(screen.getByLabelText("Note body")).toHaveValue("Unsynced finding");
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();
  });

  it("does not consume a captured New note until a blocked draft saves, then retries once", async () => {
    const first = note("first", { title: "First note", body_markdown: "First body" });
    const { api, mocks } = apiFor([first]);
    mocks.updateNote
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce(
        note("first", {
          title: "First note",
          body_markdown: "Unsynced current draft",
          revision: 2,
        })
      );
    const onInitialDraftConsumed = vi.fn();
    const view = render(
      <NotesPage apiClient={api} onInitialDraftConsumed={onInitialDraftConsumed} />
    );
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), {
      target: { value: "Unsynced current draft" },
    });

    view.rerender(
      <NotesPage
        apiClient={api}
        initialDraft={{ key: "capture_1", bodyMarkdown: "Exact captured text" }}
        onInitialDraftConsumed={onInitialDraftConsumed}
      />
    );
    await advance();
    expect(mocks.updateNote).toHaveBeenCalledTimes(1);
    expect(onInitialDraftConsumed).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Note body")).toHaveValue("Unsynced current draft");
    await advance(1000);
    expect(mocks.updateNote).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await advance();
    await advance();

    expect(mocks.updateNote).toHaveBeenCalledTimes(2);
    expect(onInitialDraftConsumed).toHaveBeenCalledWith("capture_1");
    expect(screen.getByLabelText("Note body")).toHaveValue("Exact captured text");
  });

  it("creates a captured New note after one pause without another keystroke", async () => {
    const { api, mocks } = apiFor();
    const onInitialDraftConsumed = vi.fn();
    render(
      <NotesPage
        apiClient={api}
        initialDraft={{ key: "capture_1", bodyMarkdown: "Exact captured text" }}
        onInitialDraftConsumed={onInitialDraftConsumed}
      />
    );
    await advance();

    expect(screen.getByLabelText("Note body")).toHaveValue("Exact captured text");
    expect(onInitialDraftConsumed).toHaveBeenCalledWith("capture_1");
    expect(mocks.createNote).not.toHaveBeenCalled();
    await advance(700);

    expect(mocks.createNote).toHaveBeenCalledTimes(1);
    expect(mocks.createNote.mock.calls[0][0]).toMatchObject({
      body_markdown: "Exact captured text",
    });
  });

  it("keeps a captured New note local after one failed automatic create", async () => {
    const { api, mocks } = apiFor();
    mocks.createNote.mockRejectedValue(new TypeError("offline"));
    render(
      <NotesPage
        apiClient={api}
        recoveryScope="researcher"
        initialDraft={{ key: "capture_1", bodyMarkdown: "Keep this capture" }}
      />
    );
    await advance(700);
    await advance(2_000);

    expect(mocks.createNote).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Note body")).toHaveValue("Keep this capture");
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();
  });

  it("preserves local writing on a revision conflict and requires an explicit choice", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const latest = note("first", {
      title: "Protocol",
      body_markdown: "Updated elsewhere",
      revision: 2,
      content_digest: "latest",
    });
    const { api, mocks } = apiFor([first]);
    mocks.updateNote.mockRejectedValueOnce(
      new ApiError("note revision conflict", 409, { code: "note_revision_conflict" })
    );
    mocks.getNote.mockResolvedValueOnce(first).mockResolvedValueOnce(latest);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "My unsaved revision" } });
    await advance(700);

    expect(body).toHaveValue("My unsaved revision");
    expect(screen.getByRole("alert")).toHaveTextContent("This note changed elsewhere");
    expect(screen.getByRole("button", { name: "Use latest" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save my version" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Use latest" }));
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Updated elsewhere");
  });

  it("reconciles a lost PATCH response when the latest server content matches exactly", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const committed = note("first", {
      title: "Protocol",
      body_markdown: "Committed exact edit",
      revision: 2,
      content_digest: "committed",
    });
    const { api, mocks } = apiFor([first]);
    mocks.updateNote
      .mockRejectedValueOnce(new TypeError("response lost"))
      .mockRejectedValueOnce(
        new ApiError("note revision conflict", 409, { code: "note_revision_conflict" })
      );
    mocks.getNote.mockResolvedValueOnce(first).mockResolvedValueOnce(committed);
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "Committed exact edit" } });
    await advance(700);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();

    fireEvent.blur(body);
    await advance();
    expect(mocks.updateNote).toHaveBeenCalledTimes(2);
    expect(screen.queryByText(/changed elsewhere/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("Saved")).toBeInTheDocument();
    expect(window.localStorage.length).toBe(0);
  });

  it("goes on from a save whose answer was lost, with the words typed since", async () => {
    let record = note("first", { title: "Protocol", body_markdown: "Original" });
    const { api, mocks } = apiFor([record]);
    mocks.getNote.mockImplementation(async () => record);
    let answers = 0;
    mocks.updateNote.mockImplementation(async (_noteId, payload) => {
      if (payload.expected_revision !== record.revision) {
        throw new ApiError("note revision conflict", 409, { code: "note_revision_conflict" });
      }
      record = { ...record, body_markdown: payload.body_markdown ?? "", revision: record.revision + 1 };
      if (answers++ === 0) throw new TypeError("response lost");
      return record;
    });
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "Original one" } });
    await advance(700);
    expect(screen.getByText("Ultra couldn’t save this note")).toBeInTheDocument();
    fireEvent.change(body, { target: { value: "Original one two" } });
    await advance(700);

    expect(screen.queryByText(/changed elsewhere/i)).not.toBeInTheDocument();
    expect(body).toHaveValue("Original one two");
    expect(record.body_markdown).toBe("Original one two");
    expect(screen.getByText("Saved")).toBeInTheDocument();
    expect(window.localStorage.length).toBe(0);
  });

  it("asks when somebody else wrote after a save whose answer was lost", async () => {
    let record = note("first", { title: "Protocol", body_markdown: "Original" });
    const { api, mocks } = apiFor([record]);
    mocks.getNote.mockImplementation(async () => record);
    mocks.updateNote
      .mockRejectedValueOnce(new TypeError("response lost"))
      .mockRejectedValue(new ApiError("note revision conflict", 409, { code: "note_revision_conflict" }));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "Original one" } });
    await advance(700);
    record = { ...record, body_markdown: "Original one, and theirs", revision: 3 };
    fireEvent.change(body, { target: { value: "Original one two" } });
    await advance(700);

    expect(screen.getByRole("button", { name: "Save my version" })).toBeInTheDocument();
    expect(body).toHaveValue("Original one two");
  });

  it("saves edits as a new Note when the original is deleted during autosave", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const { api, mocks } = apiFor([first]);
    mocks.updateNote.mockRejectedValueOnce(
      new ApiError("not found", 404, { error: "not found" })
    );
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();

    fireEvent.change(screen.getByLabelText("Note body"), {
      target: { value: "Edits after another tab deleted it" },
    });
    await advance(700);

    expect(mocks.updateNote).toHaveBeenCalledOnce();
    expect(mocks.createNote).toHaveBeenCalledWith(
      {
        title: "Protocol",
        body_markdown: "Edits after another tab deleted it",
        pinned: false,
        editor_mode: "markdown",
      },
      expect.stringMatching(/^note-create:/)
    );
    expect(screen.getByText("Recovered edits are ready as a new note.")).toBeInTheDocument();
    expect(screen.getByLabelText("Note body")).toHaveValue(
      "Edits after another tab deleted it"
    );
  });

  it("flushes the freshest local draft before account departure", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const { api, mocks } = apiFor([first]);
    let flushForLogout: (() => Promise<boolean>) | null = null;
    render(
      <NotesPage
        apiClient={api}
        recoveryScope="researcher"
        onLogoutFlushReady={(flush) => {
          flushForLogout = flush;
        }}
      />
    );
    await advance();
    await advance();

    fireEvent.change(screen.getByLabelText("Note body"), {
      target: { value: "Typed immediately before sign-out" },
    });
    expect(mocks.updateNote).not.toHaveBeenCalled();
    let confirmed = false;
    await act(async () => {
      confirmed = (await flushForLogout?.()) ?? false;
    });

    expect(confirmed).toBe(true);
    expect(mocks.updateNote).toHaveBeenCalledWith("first", {
      title: "Protocol",
      body_markdown: "Typed immediately before sign-out",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 1,
    });
    expect(window.localStorage.length).toBe(0);
  });

  it("hands an in-flight unmount save to account departure after switching panels", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const { api, mocks } = apiFor([first]);
    let resolveUpdate: ((record: NoteRecord) => void) | null = null;
    mocks.updateNote.mockImplementation(
      () =>
        new Promise<NoteRecord>((resolve) => {
          resolveUpdate = resolve;
        })
    );
    let flushHandoff: (() => Promise<boolean>) | null = null;
    const view = render(
      <NotesPage
        apiClient={api}
        recoveryScope="researcher"
        onLogoutFlushReady={(flush) => {
          // Mirrors App: a lazy-panel cleanup must not erase the last writer.
          if (flush) flushHandoff = flush;
        }}
      />
    );
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), {
      target: { value: "Typed, then switched to Chat" },
    });

    view.unmount();
    expect(mocks.updateNote).toHaveBeenCalledOnce();
    let departureSettled = false;
    const departure = flushHandoff!().then((confirmed) => {
      departureSettled = true;
      return confirmed;
    });
    await advance();
    expect(departureSettled).toBe(false);

    await act(async () => {
      resolveUpdate?.(
        note("first", {
          title: "Protocol",
          body_markdown: "Typed, then switched to Chat",
          revision: 2,
        })
      );
      await Promise.resolve();
    });
    expect(await departure).toBe(true);
  });

  it("freezes automatic writes after conflict and overwrites only after explicit approval", async () => {
    const first = note("first", { title: "Protocol", body_markdown: "Original" });
    const latest = note("first", {
      title: "Protocol",
      body_markdown: "Updated elsewhere",
      revision: 2,
      content_digest: "latest",
    });
    const { api, mocks } = apiFor([first]);
    mocks.updateNote.mockRejectedValueOnce(
      new ApiError("note revision conflict", 409, { code: "note_revision_conflict" })
    );
    mocks.getNote.mockResolvedValueOnce(first).mockResolvedValueOnce(latest);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();

    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "My reviewed version" } });
    await advance(700);
    expect(mocks.updateNote).toHaveBeenCalledTimes(1);

    fireEvent.blur(body);
    await advance(1000);
    expect(mocks.updateNote).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Save my version" }));
    await advance();
    expect(mocks.updateNote).toHaveBeenCalledTimes(2);
    expect(mocks.updateNote).toHaveBeenLastCalledWith("first", {
      title: "Protocol",
      body_markdown: "My reviewed version",
      pinned: false,
      editor_mode: "markdown",
      expected_revision: 2,
    });
  });

  it("opens recent Ultra resources from the quiet paperclip action", async () => {
    const { api, mocks } = apiFor();
    render(<NotesPage apiClient={api} />);
    await advance();
    await startDraft();

    fireEvent.click(screen.getByRole("button", { name: "Link an Ultra resource" }));
    await advance(160);

    expect(screen.getByRole("dialog", { name: "Link an Ultra resource" })).toBeInTheDocument();
    expect(mocks.listResources).toHaveBeenCalledWith({ limit: 10, query: undefined });
  });
});

describe("NotesPage form", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    });
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    installMemoryStorage();
    setWidth(TWO_PANES);
  });

  afterEach(() => {
    setWidth(originalWidth);
    vi.restoreAllMocks();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const renderOnPhone = (api: ApiClient) => {
    setWidth(PHONE);
    const leading = document.createElement("div");
    const action = document.createElement("div");
    document.body.append(leading, action);
    const view = render(
      <PhoneBarLeadingProvider value={leading}>
        <PhoneBarActionProvider value={action}>
          <NotesPage apiClient={api} />
        </PhoneBarActionProvider>
      </PhoneBarLeadingProvider>
    );
    return {
      leading,
      action,
      done: () => {
        view.unmount();
        leading.remove();
        action.remove();
      },
    };
  };

  it.each([
    ["two panes", 1440],
    ["one pane", 800],
  ])("offers New note once and only once (%s)", async (_form, width) => {
    setWidth(width);
    const empty = render(<NotesPage apiClient={apiFor().api} />);
    await advance();
    const only = screen.getByRole("button", { name: "New note" });
    expect(only.closest('[data-slot="empty-state"]')).not.toBeNull();
    empty.unmount();

    render(<NotesPage apiClient={apiFor([note("first")]).api} />);
    await advance();
    await advance();
    const header = screen.getByRole("button", { name: "New note" });
    expect(header.closest("header")).not.toBeNull();
    expect(screen.queryByText("No notes yet")).not.toBeInTheDocument();
  });

  it("puts New note in the header after the first note is saved, and back in the empty state after the last is deleted", async () => {
    render(<NotesPage apiClient={apiFor().api} />);
    await advance();
    fireEvent.change(await startDraft(), { target: { value: "First observation" } });
    await advance(700);
    expect(screen.getByRole("button", { name: "New note" }).closest("header")).not.toBeNull();

    fireEvent.pointerDown(screen.getByRole("button", { name: "More note actions" }), {
      button: 0,
      ctrlKey: false,
    });
    await advance();
    fireEvent.click(screen.getByRole("menuitem", { name: "Delete note" }));
    await advance();
    expect(screen.getByRole("alertdialog")).toHaveTextContent("You can’t undo this.");
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
    await advance();
    expect(
      screen.getByRole("button", { name: "New note" }).closest('[data-slot="empty-state"]')
    ).not.toBeNull();
  });

  it("still lets somebody write when the list could not be read", async () => {
    const { api, mocks } = apiFor();
    mocks.listNotes.mockRejectedValue(new Error("gateway"));
    render(<NotesPage apiClient={api} />);
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t load your notes");
    await startDraft();
    expect(screen.getByLabelText("Note body")).toBeInTheDocument();
  });

  it("puts New note and the way back in the phone's top bar", async () => {
    const { leading, action, done } = renderOnPhone(apiFor([note("first")]).api);
    await advance();
    expect(within(action).getByRole("button", { name: "New note" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "New note" })).toHaveLength(1);
    // On the list the bar keeps its sidebar button: there is nothing to go back to.
    expect(leading).toBeEmptyDOMElement();

    fireEvent.click(screen.getByRole("button", { name: /^Note first/ }));
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body first");
    fireEvent.click(within(leading).getByRole("button", { name: "Back to notes" }));
    await advance();
    expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");
    expect(leading).toBeEmptyDOMElement();
    // The list on its own has no note beside it to point at.
    expect(screen.getByRole("button", { name: /^Note first/ })).not.toHaveAttribute("aria-current");
    done();
  });

  it("hands the focus on when one pane covers the other", async () => {
    setWidth(ONE_PANE);
    render(<NotesPage apiClient={apiFor([note("first"), note("second")]).api} />);
    await advance();
    const row = screen.getByRole("button", { name: /^Note second/ });
    row.focus();
    fireEvent.click(row);
    await advance();
    const back = screen.getByRole("button", { name: "Notes" });
    expect(back).toHaveFocus();
    fireEvent.click(back);
    await advance();
    expect(screen.getByRole("button", { name: /^Note second/ })).toHaveFocus();
  });

  it("says the name of the screen also where the list that carries it is out of sight", async () => {
    setWidth(ONE_PANE);
    const { container } = render(<NotesPage apiClient={apiFor([note("first")]).api} />);
    await advance();
    // The styles, which these tests do not have, hide the list itself while a note is over it.
    const saidByThePage = () => container.querySelector("h1.sr-only");
    expect(saidByThePage()).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /^Note first/ }));
    await advance();
    expect(saidByThePage()).toHaveTextContent("Notes");
    fireEvent.click(screen.getByRole("button", { name: "Notes" }));
    await advance();
    expect(saidByThePage()).toBeNull();
  });

  it("leaves the search alone after a tap, which would raise the phone's keyboard", async () => {
    document.documentElement.dataset.focusSource = "pointer";
    try {
      const { leading, done } = renderOnPhone(apiFor([note("first")]).api);
      await advance();
      await startDraft();
      fireEvent.click(within(leading).getByRole("button", { name: "Back to notes" }));
      await advance();
      expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");
      expect(screen.getByRole("searchbox", { name: "Search notes" })).not.toHaveFocus();
      done();
    } finally {
      delete document.documentElement.dataset.focusSource;
    }
  });

  it("hands the focus to and from the phone's top bar, and to the search when the draft came to nothing", async () => {
    const { leading, done } = renderOnPhone(apiFor([note("first")]).api);
    await advance();
    const row = screen.getByRole("button", { name: /^Note first/ });
    row.focus();
    fireEvent.click(row);
    await advance();
    const back = within(leading).getByRole("button", { name: "Back to notes" });
    expect(back).toHaveFocus();
    fireEvent.click(back);
    await advance();
    expect(screen.getByRole("button", { name: /^Note first/ })).toHaveFocus();

    await startDraft();
    expect(screen.getByLabelText("Note body")).toHaveFocus();
    fireEvent.click(within(leading).getByRole("button", { name: "Back to notes" }));
    await advance();
    expect(screen.getByRole("searchbox", { name: "Search notes" })).toHaveFocus();
    done();
  });

  it("leaves the focus alone when the window gets narrower with no note open", async () => {
    let resized: (() => void)[] = [];
    vi.stubGlobal("matchMedia", (media: string) => ({
      matches: false,
      media,
      addEventListener: (_type: string, listener: () => void) => resized.push(listener),
      removeEventListener: (_type: string, listener: () => void) => {
        resized = resized.filter((other) => other !== listener);
      },
    }));
    render(<NotesPage apiClient={apiFor().api} />);
    await advance();
    act(() => {
      setWidth(ONE_PANE);
      resized.forEach((listener) => listener());
    });
    expect(screen.getByTestId("notes-page")).toHaveAttribute("data-mobile-list", "true");
    expect(document.body).toHaveFocus();
  });

  it("does not take the focus when a link opens a note by itself", async () => {
    setWidth(ONE_PANE);
    render(<NotesPage apiClient={apiFor([note("first")]).api} initialNoteId="first" />);
    await advance();
    await advance();
    expect(screen.getByLabelText("Note body")).toBeInTheDocument();
    expect(document.body).toHaveFocus();
  });

  it("says nothing in the phone's bar while the account is empty: the empty state has the button", async () => {
    const { action, done } = renderOnPhone(apiFor().api);
    await advance();
    expect(action).toBeEmptyDOMElement();
    expect(screen.getAllByRole("button", { name: "New note" })).toHaveLength(1);
    done();
  });

  it("opens a note without pretending to save it", async () => {
    const { api, mocks } = apiFor([note("first")]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    expect(screen.getByText("Saved")).toBeInTheDocument();
    await advance(2_000);
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });

  it("says Saving, then Saved, in the same place", async () => {
    const { api } = apiFor([note("first")]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    const status = screen.getByText("Saved").closest('[role="status"]');
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "More" } });
    await advance();
    expect(status).toHaveTextContent("Saving…");
    await advance(700);
    expect(status).toHaveTextContent("Saved");
  });

  it("stays calm offline and saves by itself when the connection is back", async () => {
    const { api, mocks } = apiFor([note("first")]);
    const online = vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
    mocks.updateNote.mockRejectedValueOnce(new TypeError("network"));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "Field entry" } });
    await advance(700);
    expect(screen.getByText("Offline, kept on this device")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    online.mockReturnValue(true);
    fireEvent(window, new Event("online"));
    await advance();
    expect(mocks.updateNote).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Saved")).toBeInTheDocument();
  });

  it("does not promise a copy on this device when there is none", async () => {
    const { api, mocks } = apiFor([note("first")]);
    vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
    mocks.updateNote.mockRejectedValue(new TypeError("network"));
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "Field entry" } });
    await advance(700);
    expect(screen.getByText("Offline, not saved yet")).toBeInTheDocument();
  });

  it("keeps a failed save in view while the writer types on, until one succeeds", async () => {
    const { api, mocks } = apiFor([note("first")]);
    mocks.updateNote.mockRejectedValueOnce(new Error("500 from the gateway"));
    render(<NotesPage apiClient={api} recoveryScope="researcher" />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    fireEvent.change(body, { target: { value: "One" } });
    await advance(700);
    expect(screen.getByRole("alert")).toHaveTextContent("kept on this device");
    expect(problemDetails()).toHaveTextContent("500 from the gateway");

    fireEvent.change(body, { target: { value: "One two" } });
    await advance(300);
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t save this note");
    await advance(400);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("Saved")).toBeInTheDocument();
  });

  it.each([
    ["researcher", "Not saved yet, kept on this device"],
    [undefined, "Not saved yet"],
  ])("says in the bar that a save failed, whatever else is on the page (copy for: %s)", async (scope, words) => {
    const { api, mocks } = apiFor([note("first")]);
    mocks.uploadFiles.mockRejectedValue(new Error("503"));
    mocks.updateNote.mockRejectedValue(new Error("503"));
    const view = render(<NotesPage apiClient={api} recoveryScope={scope} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    fireEvent.paste(body, { clipboardData: { files: [new File(["x"], "plot.csv")] } });
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t upload this file");
    expect(screen.queryByText(words)).not.toBeInTheDocument();
    fireEvent.change(body, { target: { value: "Words" } });
    await advance(700);
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t upload this file");
    expect(screen.getByText(words)).toBeInTheDocument();
    fireEvent.change(body, { target: { value: "Words and more" } });
    await advance(100);
    expect(screen.getByText(words)).toBeInTheDocument();

    // Another upload on its way does not take the place of it.
    mocks.uploadFiles.mockReturnValue(new Promise(() => undefined));
    fireEvent.paste(body, { clipboardData: { files: [new File(["x"], "plot.csv")] } });
    await advance();
    expect(screen.getByText(words)).toBeInTheDocument();
    view.unmount();
  });

  it("says offline why the note does not close, and keeps its address", async () => {
    const { api, mocks } = apiFor([note("first"), note("second")]);
    const online = vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
    mocks.updateNote.mockRejectedValueOnce(new TypeError("network")).mockRejectedValueOnce(new TypeError("network"));
    const onActiveNoteChange = vi.fn();
    render(
      <NotesPage apiClient={api} recoveryScope="researcher" onActiveNoteChange={onActiveNoteChange} />
    );
    await advance();
    await advance();
    fireEvent.change(screen.getByLabelText("Note body"), { target: { value: "Field entry" } });
    await advance(700);
    const reason = "This note stays open until it is saved.";
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
    onActiveNoteChange.mockClear();
    fireEvent.click(screen.getByRole("button", { name: /^Note second/ }));
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Field entry");
    expect(screen.getByText(reason)).toBeInTheDocument();
    expect(onActiveNoteChange.mock.calls).toEqual([["first"]]);

    online.mockReturnValue(true);
    fireEvent(window, new Event("online"));
    await advance();
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Note second/ }));
    await advance();
    expect(screen.getByLabelText("Note body")).toHaveValue("Body second");
  });

  it("keeps the name one line of text, however it is put in", async () => {
    render(<NotesPage apiClient={apiFor([note("first")]).api} />);
    await advance();
    await advance();
    const title = screen.getByLabelText("Note title, optional");
    fireEvent.change(title, { target: { value: "Transects,\n  second pass" } });
    expect(title).toHaveValue("Transects, second pass");
  });

  it("inserts a block from the menu, and leaves what was typed on Escape", async () => {
    render(<NotesPage apiClient={apiFor([note("first", { body_markdown: "" })]).api} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    body.focus();
    fireEvent.keyDown(body, { key: "/" });
    await advance();
    const menu = screen.getByRole("listbox", { name: "Insert block" });
    expect(within(menu).getAllByRole("option")[0]).toHaveAttribute("aria-selected", "true");
    expect(body).toHaveFocus();

    expect(body).toHaveValue("/");
    fireEvent.change(body, { target: { value: "/he" } });
    await advance();
    expect(within(menu).getAllByRole("option").map((row) => row.textContent)).toEqual([
      "Hypothesis",
      "Heading##",
    ]);
    fireEvent.keyDown(body, { key: "Escape" });
    await advance();
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(body).toHaveValue("/he");
    expect(body).toHaveFocus();

    fireEvent.change(body, { target: { value: "" } });
    fireEvent.keyDown(body, { key: "/" });
    await advance();
    fireEvent.keyDown(body, { key: "ArrowUp" });
    fireEvent.keyDown(body, { key: "ArrowUp" });
    fireEvent.keyDown(body, { key: "ArrowUp" });
    await advance();
    fireEvent.keyDown(body, { key: "Enter" });
    await advance();
    expect(body).toHaveValue("> ");
  });

  it("closes the source's block menu on Escape without leaving the note", async () => {
    const source = note("first", { body_markdown: "", editor_mode: "plaintext" });
    render(<NotesPage apiClient={apiFor([source]).api} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    body.focus();
    fireEvent.keyDown(body, { key: "/" });
    fireEvent.change(body, { target: { value: "/" } });
    await advance();
    expect(screen.getByRole("listbox", { name: "Insert block" })).toBeInTheDocument();
    fireEvent.keyDown(body, { key: "Escape" });
    await advance();
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(body).toHaveValue("/");
  });

  it("takes text no block answers to out of the menu, and leaves it in the note", async () => {
    const { api, mocks } = apiFor([note("first", { body_markdown: "" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    body.focus();
    fireEvent.keyDown(body, { key: "/" });
    fireEvent.change(body, { target: { value: "/d" } });
    await advance();
    expect(screen.getByRole("listbox", { name: "Insert block" })).toBeInTheDocument();
    fireEvent.change(body, { target: { value: "/data/run7" } });
    await advance();
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(body).toHaveValue("/data/run7");
    expect(body).toHaveFocus();
    await advance(700);
    expect(mocks.updateNote).toHaveBeenLastCalledWith(
      "first",
      expect.objectContaining({ body_markdown: "/data/run7" })
    );
  });

  it("links a resource from @, writes the search into the note, and leaves it there on Escape", async () => {
    const { api, mocks } = apiFor([note("first", { body_markdown: "See " })]);
    const scan = { file_id: "f1", original_name: "scan.csv", resource_kind: "table", created_at: now };
    mocks.listResources.mockResolvedValue({ count: 1, resources: [scan] });
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    body.focus();
    fireEvent.keyDown(body, { key: "@" });
    await advance(160);
    const search = screen.getByRole("searchbox", { name: "Search Ultra resources" });
    expect(search).toHaveFocus();
    expect(body).toHaveValue("See @");
    fireEvent.change(search, { target: { value: "scan" } });
    expect(body).toHaveValue("See @scan");
    await advance(160);
    expect(mocks.listResources).toHaveBeenLastCalledWith({ limit: 10, query: "scan" });

    fireEvent.keyDown(search, { key: "Escape" });
    await advance();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(body).toHaveValue("See @scan");
    expect(body).toHaveFocus();

    fireEvent.keyDown(body, { key: "@" });
    await advance(160);
    fireEvent.change(screen.getByRole("searchbox", { name: "Search Ultra resources" }), {
      target: { value: "sc" },
    });
    await advance(160);
    fireEvent.click(screen.getByRole("button", { name: /scan\.csv/ }));
    await advance();
    expect(body).toHaveValue("See @scan\n[scan.csv](ultra://resource/f1/scan.csv)\n");
    expect(body).toHaveFocus();
  });

  it("goes on in the note when @ and a name find no resource", async () => {
    const { api } = apiFor([note("first", { body_markdown: "" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    const body = screen.getByLabelText("Note body");
    body.focus();
    fireEvent.keyDown(body, { key: "@" });
    await advance(160);
    const search = screen.getByRole("searchbox", { name: "Search Ultra resources" });
    expect(screen.getByText("No resources yet")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "maria please" } });
    await advance(160);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(body).toHaveValue("@maria please");
    expect(body).toHaveFocus();
  });

  it("leaves nothing in the note from a search the paperclip opened", async () => {
    const { api, mocks } = apiFor([note("first", { body_markdown: "See" })]);
    render(<NotesPage apiClient={api} />);
    await advance();
    await advance();
    fireEvent.click(screen.getByRole("button", { name: "Link an Ultra resource" }));
    await advance(160);
    const search = screen.getByRole("searchbox", { name: "Search Ultra resources" });
    fireEvent.change(search, { target: { value: "scan" } });
    await advance(160);
    expect(screen.getByText("Nothing matches “scan”")).toBeInTheDocument();
    fireEvent.keyDown(search, { key: "Escape" });
    await advance(700);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Note body")).toHaveValue("See");
    expect(mocks.updateNote).not.toHaveBeenCalled();
  });
});
