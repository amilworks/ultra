import {
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent as ReactClipboardEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MutableRefObject,
} from "react";
import {
  ChevronLeft,
  Maximize2,
  Minimize2,
  MoreHorizontal,
  Paperclip,
  Pin,
} from "lucide-react";

import { usePhoneForm } from "@/components/layout/ScreenHeader";
import { domCaretAnchor, textareaCaretAnchor } from "@/components/notes/noteAnchors";
import {
  LinkPopover,
  ResourcePicker,
  SelectionToolbar,
  SlashMenu,
  TableToolbar,
} from "@/components/notes/NoteFloats";
import {
  noteContentUpdatedAt,
  relativeTime,
  sortBrowseNotes,
  titleFromBody,
} from "@/components/notes/noteText";
import { NoNotesYet, NotesListPane } from "@/components/notes/NotesListPane";
import { matchingSlashBlocks, SLASH_BLOCKS, type SlashBlock } from "@/components/notes/slashBlocks";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Status } from "@/components/ui/status";
import { Tip } from "@/components/ui/tooltip";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { FileUpload, useFileUploadContext } from "@/components/prompt-kit";
import { useBreakpoint } from "@/hooks/use-breakpoint";
import {
  ApiError,
  isDefinitiveNoteWriteReplayRejection,
  isDeterministicNoteWriteRejection,
  isNoteRevisionConflict,
  type ApiClient,
  type NoteEditorMode,
  type NoteListItem,
  type NoteRecord,
} from "@/lib/api";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import { lazyNamedWithRetry } from "@/lib/lazy-retry";
import {
  clearNoteDraftRecovery,
  enableNoteDraftRecoveryScope,
  readLatestNoteDraftRecovery,
  readNoteDraftRecovery,
  resolveBrowserLocalStorage,
  writeNoteDraftRecovery,
  type NoteDraftRecoveryWriteResult,
  type NoteDraftRecoveryRecord,
} from "@/lib/noteDraftRecovery";
import { markdownForUpload } from "@/lib/ultraResource";
import type { ResourceRecord } from "@/types";
/* Types only — the editor chunk (ProseMirror + remark) must never ride the
   main bundle; the value import below is the lazy one. */
import type {
  NotesActiveStates,
  NotesEditorAnchor,
  NotesEditorAction,
  NotesEditorHandle,
  NotesEditorMenuRequest,
} from "@/components/notes/MarkdownNoteEditor";

const LazyMarkdownNoteEditor = lazyNamedWithRetry(
  () => import("@/components/notes/MarkdownNoteEditor"),
  "MarkdownNoteEditor"
);

/* eslint react-hooks/set-state-in-effect: "off", react-hooks/immutability: "off" --
   This page is a flow state machine: its effects ARE the drivers (initial
   list fetch, debounced search, auto-open of the latest note), and state
   advancing inside them is the mechanism, not
   derived state. It is also an imperative bridge hub: the file picker and
   the markdown editor hand their APIs up through bind callbacks that write
   refs (never during render), and plaintext caret splices write the
   textarea DOM directly. The compiler's immutability inference flags those
   ref bridges positionally (the same write pattern passes elsewhere), so
   per-line disables are whack-a-mole. */

/* Notes — the personal writing layer of the workbench.
 *
 * Markdown remains the only durable body format. The default surface behaves
 * like a quiet document; raw Markdown is a per-note expert preference behind
 * the overflow menu. Formatting appears at the selection, blocks appear on
 * "/", and Ultra resources appear on "@" or the paperclip.
 *
 * New note is a client-only, body-focused draft. It reaches the API only after
 * meaningful input, then autosaves through one serialized channel. Blank
 * drafts disappear without creating list clutter; failures remain visible and
 * retryable instead of being described as saved.
 */

const AUTOSAVE_DEBOUNCE_MS = 700;
const NOTES_LIST_PAGE_SIZE = 50;
const LOCAL_DRAFT_ID = "__ultra_local_note_draft__";
/** The list and the note stand side by side from here. Below it one covers the other. */
const TWO_PANES_FROM = 1080;

type SaveState = "idle" | "draft" | "dirty" | "saving" | "saved" | "conflict" | "error";
type DeviceRecoveryState = "available" | Exclude<NoteDraftRecoveryWriteResult, "stored" | "scope_disabled">;

/** What went wrong, what to do about it, and the server's own words, folded. */
type NoteProblem = { title: string; help?: string; details?: string | null };

const NOTE_GONE: NoteProblem = { title: "This note isn’t in your account any more." };

/* Media references are stored as portable ultra:// URIs (shared helpers in
   lib/ultraResource): notes stay exportable, environments stay swappable,
   and both editing surfaces resolve the same scheme at render time. */

/* Editor-state idle snapshot. Deliberately a local literal — importing a value
   from MarkdownNoteEditor would pull the editor chunk into the main bundle. */
const EDITOR_IDLE: NotesActiveStates = {
  bold: false,
  italic: false,
  strike: false,
  code: false,
  highlight: false,
  link: false,
  linkHref: null,
  block: "body",
  inTable: false,
};

type NoteDraft = {
  noteId: string;
  title: string;
  body: string;
  pinned: boolean;
  editorMode: NoteEditorMode;
  revision: number;
  createKey: string | null;
  createAttempt: {
    title: string;
    body: string;
    pinned: boolean;
    editorMode: NoteEditorMode;
  } | null;
};

type SavedDraft = Pick<NoteDraft, "title" | "body" | "pinned" | "editorMode" | "revision">;

const meaningfulDraft = (draft: NoteDraft): boolean =>
  draft.title.trim().length > 0 || draft.body.trim().length > 0;

const freshNoteCreateKey = (): string =>
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? `note-create:${crypto.randomUUID()}`
    : `note-create:${Date.now()}:${Math.random().toString(16).slice(2)}`;

const draftMatchesSaved = (draft: NoteDraft, saved: SavedDraft | null): boolean =>
  Boolean(
    saved &&
      saved.title === draft.title &&
      saved.body === draft.body &&
      saved.pinned === draft.pinned &&
      saved.editorMode === draft.editorMode
  );

const noteRecordMatchesDraftContent = (record: NoteRecord, draft: NoteDraft): boolean =>
  record.title === draft.title &&
  record.body_markdown === draft.body &&
  record.pinned === draft.pinned &&
  record.editor_mode === draft.editorMode;

const errorDetails = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

const deleteProblem = (error: unknown): NoteProblem => ({
  title: "Ultra couldn’t delete this note",
  help: "It is still here. Try again in a moment.",
  details: errorDetails(error),
});

const noteRecordForLocalDraft = (): NoteRecord => {
  const now = new Date().toISOString();
  return {
    note_id: LOCAL_DRAFT_ID,
    title: "",
    body_markdown: "",
    pinned: false,
    editor_mode: "markdown",
    revision: 0,
    content_digest: "",
    created_at: now,
    updated_at: now,
  };
};

/* Captures the FileUpload context's picker opener for the slash menu, which
   renders outside the place the hook can be called. */
function FilePickerBridge({
  openRef,
}: {
  openRef: MutableRefObject<(() => void) | null>;
}) {
  const { openFilePicker } = useFileUploadContext();
  // The ref write lives in an effect, where mutation is legal — the previous
  // bind-callback shape did the same write but through a useCallback argument,
  // which react-hooks/immutability rightly cannot prove safe.
  useEffect(() => {
    openRef.current = openFilePicker;
    return () => {
      openRef.current = null;
    };
  }, [openRef, openFilePicker]);
  return null;
}

export type NotesPageProps = {
  apiClient: ApiClient;
  recoveryScope?: string | null;
  initialNoteId?: string | null;
  refreshVersion?: number;
  listRequestVersion?: number;
  initialDraft?: { key: string; bodyMarkdown: string } | null;
  onInitialDraftConsumed?: (key: string) => void;
  onActiveNoteChange?: (noteId: string | null) => void;
  onUseInChat?: (note: { note_id: string; title: string; revision: number }) => void;
  onLogoutFlushReady?: (flush: (() => Promise<boolean>) | null) => void;
};

export function NotesPage({
  apiClient,
  recoveryScope = null,
  initialNoteId = null,
  refreshVersion = 0,
  listRequestVersion = 0,
  initialDraft = null,
  onInitialDraftConsumed,
  onActiveNoteChange,
  onUseInChat,
  onLogoutFlushReady,
}: NotesPageProps) {
  const [items, setItems] = useState<NoteListItem[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [listLoadingMore, setListLoadingMore] = useState(false);
  const [totalCount, setTotalCount] = useState(0);
  const [listNextOffset, setListNextOffset] = useState(0);
  const [listHasMore, setListHasMore] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [listMoreError, setListMoreError] = useState<string | null>(null);
  // Whether the account holds any note, whatever the search shows. Null until the list has answered.
  const [hasNotes, setHasNotes] = useState<boolean | null>(null);
  const [editorError, setEditorError] = useState<NoteProblem | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeNoteId, setActiveNoteId] = useState<string | null>(null);
  const [activeNote, setActiveNote] = useState<NoteRecord | null>(null);
  const [titleEditing, setTitleEditing] = useState(false);
  const [editorSessionKey, setEditorSessionKey] = useState(0);
  const [noteLoading, setNoteLoading] = useState(false);
  const [saveState, setSaveState] = useState<SaveState>("idle");
  // Kept from the first failed save until one succeeds, so it stands still while the writer types on.
  const [saveProblem, setSaveProblem] = useState<
    { kind: "offline"; leaving?: boolean } | { kind: "failed"; details: string } | null
  >(null);
  const [conflictError, setConflictError] = useState<string | null>(null);
  const [recoveredChanges, setRecoveredChanges] = useState(false);
  const [recoveredMissingOriginal, setRecoveredMissingOriginal] = useState(false);
  const [deviceRecoveryState, setDeviceRecoveryState] =
    useState<DeviceRecoveryState>("available");
  const [conflictRecord, setConflictRecord] = useState<NoteRecord | null>(null);
  const [slashOpen, setSlashOpen] = useState(false);
  const [slashIndex, setSlashIndex] = useState(0);
  const [slashQuery, setSlashQuery] = useState("");
  const [slashAnchor, setSlashAnchor] = useState<NotesEditorAnchor | null>(null);
  const [selectionAnchor, setSelectionAnchor] = useState<NotesEditorAnchor | null>(null);
  const [caretAnchor, setCaretAnchor] = useState<NotesEditorAnchor | null>(null);
  const [tableAnchor, setTableAnchor] = useState<NotesEditorAnchor | null>(null);
  const [editorActive, setEditorActive] = useState<NotesActiveStates>(EDITOR_IDLE);
  const [linkOpen, setLinkOpen] = useState(false);
  const [linkValue, setLinkValue] = useState("");
  const [linkAnchor, setLinkAnchor] = useState<NotesEditorAnchor | null>(null);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  // Opened at a place in the text, or (no anchor) from the paperclip. `mention` is a typed "@": it and
  // the search after it stand in the note too, until a choice takes their place.
  const [resourcePicker, setResourcePicker] = useState<{
    anchor: NotesEditorAnchor | null;
    mention: boolean;
  } | null>(null);
  const resourcePickerOpen = resourcePicker !== null;
  const mentioning = Boolean(resourcePicker?.mention);
  const [resourceQuery, setResourceQuery] = useState("");
  const [resourceItems, setResourceItems] = useState<ResourceRecord[]>([]);
  const [resourceLoading, setResourceLoading] = useState(false);
  const [resourceError, setResourceError] = useState<string | null>(null);
  const [resourceRefreshKey, setResourceRefreshKey] = useState(0);
  const isPhone = usePhoneForm();
  const compact = useBreakpoint(TWO_PANES_FROM);
  // One pane begins with navigation instead of dropping people into an
  // arbitrary recent note. Selecting or creating a note swaps panes.
  const [mobileListOpen, setMobileListOpen] = useState(compact);

  const pageRef = useRef<HTMLDivElement | null>(null);
  const listShownRef = useRef(mobileListOpen);
  const titleRef = useRef<HTMLTextAreaElement | null>(null);
  const bodyRef = useRef<HTMLTextAreaElement | null>(null);
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const resourceButtonRef = useRef<HTMLButtonElement | null>(null);
  const selectionToolbarRef = useRef<HTMLDivElement | null>(null);
  const plaintextTabExitArmedRef = useRef(false);
  const itemsRef = useRef(items);
  useLayoutEffect(() => {
    itemsRef.current = items;
  }, [items]);
  const saveTimerRef = useRef<number | null>(null);
  const saveInFlightRef = useRef<Promise<boolean> | null>(null);
  const saveQueuedRef = useRef(false);
  const recoveryTimerRef = useRef<number | null>(null);
  const pendingRecoveryRef = useRef<NoteDraft | null>(null);
  // Every tab keeps its copy of a note in the same place. These say which one there is ours, by the time it
  // was stored, and what another tab had there before.
  const ownRecoveryRef = useRef(new Map<string, number>());
  const othersRecoveryRef = useRef(new Map<string, NoteDraftRecoveryRecord>());
  // State drives the banner; this synchronous guard drives the write channel.
  // It prevents blur/unmount flushes from retrying a known-stale revision
  // before the writer has explicitly chosen which version to keep.
  const saveBlockedByConflictRef = useRef(false);
  // Once a create response is uncertain, passive blur/unmount flushes must not
  // keep replaying it behind the writer's back. Recovery stays durable until
  // an explicit retry, discard, or fresh edit resumes the same idempotent
  // attempt.
  const createReconciliationRequiredRef = useRef(false);
  // A typed client rejection proves that create did not commit, but passive
  // blur/unmount flushes must not resubmit the same rejected draft forever.
  // Editing or an explicit Retry sync reopens the write channel; Discard stays
  // local because there is no uncertain server-side create to reconcile.
  const createRetryBlockedUntilEditRef = useRef(false);
  const deleteReconciliationNoteIdRef = useRef<string | null>(null);
  const draftRef = useRef<NoteDraft | null>(null);
  const savedRef = useRef<SavedDraft | null>(null);
  const searchGenerationRef = useRef(0);
  const searchQueryRef = useRef("");
  const noteGenerationRef = useRef(0);
  const resourceGenerationRef = useRef(0);
  const initialOpenHandledRef = useRef(false);
  const editorApiRef = useRef<NotesEditorHandle | null>(null);
  const editorSessionRef = useRef(0);
  const editorActiveRef = useRef<NotesActiveStates>(EDITOR_IDLE);
  /** Whether the editor takes the focus once it is there. A number is the place its caret goes back to. */
  const pendingBodyFocusRef = useRef<boolean | number>(false);
  const pendingFormattedFocusRef = useRef<{
    generation: number;
    origin: Element | null;
  } | null>(null);

  // The editor arrives a moment later. Focus that has moved on by then stays where it is.
  useLayoutEffect(() => {
    const cancelMovedFocus = (event: FocusEvent) => {
      pendingBodyFocusRef.current = false;
      if (event.target !== pendingFormattedFocusRef.current?.origin) {
        pendingFormattedFocusRef.current = null;
      }
    };
    document.addEventListener("focusin", cancelMovedFocus);
    return () => {
      document.removeEventListener("focusin", cancelMovedFocus);
      pendingFormattedFocusRef.current = null;
    };
  }, [editorSessionKey, recoveryScope]);
  const refreshVersionRef = useRef(refreshVersion);
  const listRequestVersionRef = useRef(listRequestVersion);

  /* The editor reports a pause in the typing, not each key. Whoever saves the draft, or lets go of it, asks
     for the rest first. */
  const settledDraft = useCallback((): NoteDraft | null => {
    editorApiRef.current?.settle();
    return draftRef.current;
  }, []);

  /* A new text for the editor. What the one before it still has to say belongs to the text before. */
  const startEditorSession = useCallback(() => {
    editorSessionRef.current += 1;
    setEditorSessionKey(editorSessionRef.current);
  }, []);

  useEffect(() => {
    enableNoteDraftRecoveryScope(recoveryScope);
  }, [recoveryScope]);

  const cancelPendingRecovery = useCallback((noteId?: string): void => {
    if (noteId && pendingRecoveryRef.current?.noteId !== noteId) return;
    pendingRecoveryRef.current = null;
    if (recoveryTimerRef.current !== null) {
      window.clearTimeout(recoveryTimerRef.current);
      recoveryTimerRef.current = null;
    }
  }, []);

  const readRecovery = useCallback(
    (noteId: string): NoteDraftRecoveryRecord | null => {
      const storage = resolveBrowserLocalStorage();
      if (!storage) {
        setDeviceRecoveryState("unavailable");
        return null;
      }
      const result = readNoteDraftRecovery(storage, recoveryScope, noteId);
      if (result.status === "unavailable") setDeviceRecoveryState("unavailable");
      if (result.record) ownRecoveryRef.current.set(noteId, result.record.stored_at);
      return result.record;
    },
    [recoveryScope]
  );

  const readLatestRecovery = useCallback((): NoteDraftRecoveryRecord | null => {
    const storage = resolveBrowserLocalStorage();
    if (!storage) {
      setDeviceRecoveryState("unavailable");
      return null;
    }
    const result = readLatestNoteDraftRecovery(storage, recoveryScope);
    if (result.status === "unavailable") setDeviceRecoveryState("unavailable");
    if (result.record) ownRecoveryRef.current.set(result.record.note_id, result.record.stored_at);
    return result.record;
  }, [recoveryScope]);

  /* Clears what was kept from here. Words another tab has not saved yet stay, or go back where they were,
     unless the note itself is deleted. */
  const clearRecovery = useCallback(
    (noteId: string, deleted = false): void => {
      cancelPendingRecovery(noteId);
      const storage = resolveBrowserLocalStorage();
      if (!storage) return;
      const { record } = readNoteDraftRecovery(storage, recoveryScope, noteId);
      const other = othersRecoveryRef.current.get(noteId);
      othersRecoveryRef.current.delete(noteId);
      if (!deleted && record?.stored_at !== ownRecoveryRef.current.get(noteId)) return;
      if (other && !deleted) writeNoteDraftRecovery(storage, recoveryScope, other, other.stored_at);
      else clearNoteDraftRecovery(storage, recoveryScope, noteId);
    },
    [cancelPendingRecovery, recoveryScope]
  );

  const persistRecovery = useCallback(
    (draft: NoteDraft | null): void => {
      if (!draft) return;
      cancelPendingRecovery(draft.noteId);
      // A pristine local draft is disposable. Emptying an existing Note (or
      // changing only pin/mode) is a real unsaved edit and must remain durable.
      if (
        draft.noteId === LOCAL_DRAFT_ID &&
        !meaningfulDraft(draft) &&
        !draft.createAttempt
      ) {
        clearRecovery(draft.noteId);
        return;
      }
      const storage = resolveBrowserLocalStorage();
      if (!storage) {
        setDeviceRecoveryState("unavailable");
        return;
      }
      const { record: found } = readNoteDraftRecovery(storage, recoveryScope, draft.noteId);
      const storedAt = Date.now();
      const result = writeNoteDraftRecovery(storage, recoveryScope, {
        note_id: draft.noteId,
        title: draft.title,
        body_markdown: draft.body,
        pinned: draft.pinned,
        editor_mode: draft.editorMode,
        expected_revision: draft.revision,
        ...(draft.createKey ? { create_key: draft.createKey } : {}),
        ...(draft.createAttempt
          ? {
              create_attempt: {
                title: draft.createAttempt.title,
                body_markdown: draft.createAttempt.body,
                pinned: draft.createAttempt.pinned,
                editor_mode: draft.createAttempt.editorMode,
              },
            }
          : {}),
      }, storedAt);
      if (result === "stored") {
        if (found && found.stored_at !== ownRecoveryRef.current.get(draft.noteId)) {
          othersRecoveryRef.current.set(draft.noteId, found);
        }
        ownRecoveryRef.current.set(draft.noteId, storedAt);
        setDeviceRecoveryState("available");
      } else if (result !== "scope_disabled") setDeviceRecoveryState(result);
    },
    [cancelPendingRecovery, clearRecovery, recoveryScope]
  );

  const scheduleRecovery = useCallback(
    (draft: NoteDraft): void => {
      pendingRecoveryRef.current = {
        ...draft,
        createAttempt: draft.createAttempt ? { ...draft.createAttempt } : null,
      };
      if (recoveryTimerRef.current !== null) return;
      recoveryTimerRef.current = window.setTimeout(() => {
        recoveryTimerRef.current = null;
        const pending = pendingRecoveryRef.current;
        pendingRecoveryRef.current = null;
        if (pending) persistRecovery(pending);
      }, 400);
    },
    [persistRecovery]
  );

  /* Whatever is not saved yet, written before or not: another tab may have taken its place since. */
  const flushRecoveryNow = useCallback((): void => {
    const draft = settledDraft();
    if (draft && !draftMatchesSaved(draft, savedRef.current)) persistRecovery(draft);
  }, [persistRecovery, settledDraft]);

  /** A note that is gone leaves the list, and the count if it was in it. */
  const dropFromList = useCallback((noteId: string): void => {
    if (!itemsRef.current.some((item) => item.note_id === noteId)) return;
    setItems((current) => current.filter((item) => item.note_id !== noteId));
    setTotalCount((current) => Math.max(0, current - 1));
    setListNextOffset((current) => Math.max(0, current - 1));
  }, []);

  const refreshList = useCallback(
    async (query: string, offset = 0, quiet = false) => {
      const generation = ++searchGenerationRef.current;
      if (offset === 0 && !quiet) setListLoading(true);
      if (offset > 0) setListLoadingMore(true);
      if (offset === 0) {
        setListError(null);
        setListMoreError(null);
      }
      else setListMoreError(null);
      try {
        const page = await apiClient.listNotes({
          query: query || undefined,
          limit: NOTES_LIST_PAGE_SIZE,
          offset,
        });
        if (generation !== searchGenerationRef.current) {
          return;
        }
        const consumed = offset + page.notes.length;
        setItems((current) => {
          if (offset === 0) return page.notes;
          const seen = new Set(current.map((note) => note.note_id));
          return [...current, ...page.notes.filter((note) => !seen.has(note.note_id))];
        });
        setTotalCount(page.total_count);
        if (!query) setHasNotes(page.total_count > 0);
        setListNextOffset(consumed);
        setListHasMore(page.notes.length > 0 && consumed < page.total_count);
        if (!quiet) setListLoading(false);
        if (offset > 0) setListLoadingMore(false);
      } catch (error) {
        if (generation !== searchGenerationRef.current) {
          return;
        }
        const message = errorDetails(error);
        if (offset === 0) {
          setItems([]);
          setListError(message);
        }
        else setListMoreError(message);
        if (!quiet) setListLoading(false);
        if (offset > 0) setListLoadingMore(false);
      }
    },
    [apiClient]
  );

  // Search-as-you-type with a light debounce. The first list request starts
  // immediately; subsequent queries wait just long enough to avoid a request
  // per keystroke. The generation counter rejects stale responses.
  useEffect(() => {
    searchQueryRef.current = searchQuery.trim();
    const delay = searchGenerationRef.current === 0 ? 0 : 180;
    // Invalidate any old request as soon as the visible query changes, not
    // after the debounce. Rows from browse/query A must never appear clickable
    // as if they matched query B.
    ++searchGenerationRef.current;
    setItems([]);
    setListError(null);
    setListMoreError(null);
    setListLoading(true);
    const handle = window.setTimeout(() => {
      void refreshList(searchQuery.trim(), 0);
    }, delay);
    return () => window.clearTimeout(handle);
  }, [searchQuery, refreshList]);

  useEffect(() => {
    if (!compact) setMobileListOpen(false);
    else if (!draftRef.current) {
      // The window got narrower with no note open, so there is no focus to hand on.
      listShownRef.current = true;
      setMobileListOpen(true);
    }
  }, [compact]);

  // With one pane, the other goes away with whatever had the focus in it. Focus goes on from the matching
  // place: from a row to the way back, and from there to that row. If the row is not listed it goes to the
  // search, but only for a keyboard: after a tap that would raise a phone's keyboard over the list.
  // Before paint, because the browser lets go of a focused element as soon as it is hidden.
  useLayoutEffect(() => {
    if (listShownRef.current === mobileListOpen) return;
    listShownRef.current = mobileListOpen;
    const page = pageRef.current;
    if (!compact || !page) return;
    const focused = document.activeElement;
    if (mobileListOpen) {
      if (focused === document.body || focused?.closest(".notes-editor")) {
        const row = page.querySelector<HTMLElement>("[data-last-open]");
        if (row) row.focus();
        else if (focusCameFromKeyboard()) {
          page.querySelector<HTMLElement>('.notes-list input[type="search"]')?.focus();
        }
      }
    } else if (pendingBodyFocusRef.current === false && focused?.closest(".notes-list")) {
      document.querySelector<HTMLElement>("[data-notes-back]")?.focus();
    }
  }, [compact, mobileListOpen]);

  useEffect(() => {
    if (titleEditing) {
      titleRef.current?.focus();
    }
  }, [titleEditing]);

  const closeResourcePicker = useCallback((returnToText: boolean) => {
    setResourcePicker(null);
    setResourceQuery("");
    if (returnToText) (editorApiRef.current ?? bodyRef.current)?.focus();
  }, []);

  const closeSlashMenu = useCallback(() => {
    setSlashOpen(false);
    setSlashQuery("");
    setSlashAnchor(null);
  }, []);

  useEffect(() => {
    if (!resourcePickerOpen) {
      return;
    }
    const generation = ++resourceGenerationRef.current;
    setResourceLoading(true);
    setResourceError(null);
    const handle = window.setTimeout(() => {
      void apiClient
        .listResources({ limit: 10, query: resourceQuery.trim() || undefined })
        .then((page) => {
          if (generation !== resourceGenerationRef.current) {
            return;
          }
          setResourceItems(page.resources);
          setResourceLoading(false);
          // "@maria, please check": no resource, so words like any others.
          if (mentioning && resourceQuery.trim() && page.resources.length === 0) {
            closeResourcePicker(true);
          }
        })
        .catch((error: unknown) => {
          if (generation !== resourceGenerationRef.current) {
            return;
          }
          setResourceError(errorDetails(error));
          setResourceLoading(false);
        });
    }, 160);
    return () => window.clearTimeout(handle);
  }, [
    apiClient,
    closeResourcePicker,
    mentioning,
    resourcePickerOpen,
    resourceQuery,
    resourceRefreshKey,
  ]);

  const flushSave = useCallback(async (
    options: { reconcileCreate?: boolean } = {}
  ): Promise<boolean> => {
    settledDraft();
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (saveBlockedByConflictRef.current) {
      return false;
    }
    if (
      createRetryBlockedUntilEditRef.current &&
      draftRef.current?.noteId === LOCAL_DRAFT_ID &&
      !options.reconcileCreate
    ) {
      return false;
    }
    if (
      createReconciliationRequiredRef.current &&
      draftRef.current?.noteId === LOCAL_DRAFT_ID &&
      draftRef.current.createAttempt &&
      !options.reconcileCreate
    ) {
      return false;
    }
    if (saveInFlightRef.current) {
      saveQueuedRef.current = true;
      return await saveInFlightRef.current;
    }

    const run = async (): Promise<boolean> => {
      do {
        saveQueuedRef.current = false;
        const currentDraft = draftRef.current;
        if (!currentDraft) {
          return true;
        }
        if (
          currentDraft.noteId === LOCAL_DRAFT_ID &&
          !meaningfulDraft(currentDraft) &&
          !currentDraft.createAttempt
        ) {
          clearRecovery(currentDraft.noteId);
          setRecoveredChanges(false);
          setSaveState("draft");
          setSaveProblem(null);
          return true;
        }
        if (currentDraft.noteId !== LOCAL_DRAFT_ID && draftMatchesSaved(currentDraft, savedRef.current)) {
          clearRecovery(currentDraft.noteId);
          setRecoveredChanges(false);
          setSaveState("saved");
          setSaveProblem(null);
          return true;
        }

        const snapshot = { ...currentDraft };
        setSaveState("saving");
        try {
          if (snapshot.noteId === LOCAL_DRAFT_ID) {
            const createKey = snapshot.createKey ?? freshNoteCreateKey();
            const createAttempt = snapshot.createAttempt ?? {
              title: snapshot.title,
              body: snapshot.body,
              pinned: snapshot.pinned,
              editorMode: snapshot.editorMode,
            };
            if (!snapshot.createKey || !snapshot.createAttempt) {
              const latest = draftRef.current;
              if (latest?.noteId === LOCAL_DRAFT_ID) {
                draftRef.current = { ...latest, createKey, createAttempt };
                persistRecovery(draftRef.current);
              }
            }
            const record = await apiClient.createNote({
              title: createAttempt.title,
              body_markdown: createAttempt.body,
              pinned: createAttempt.pinned,
              editor_mode: createAttempt.editorMode,
            }, createKey);
            const latest = settledDraft();
            if (!latest || latest.noteId !== LOCAL_DRAFT_ID) {
              return true;
            }
            const persistedLatest: NoteDraft = {
              ...latest,
              noteId: record.note_id,
              revision: record.revision,
              createKey: null,
              createAttempt: null,
            };
            createReconciliationRequiredRef.current = false;
            createRetryBlockedUntilEditRef.current = false;
            clearRecovery(LOCAL_DRAFT_ID);
            draftRef.current = persistedLatest;
            savedRef.current = {
              title: record.title,
              body: record.body_markdown,
              pinned: record.pinned,
              editorMode: record.editor_mode,
              revision: record.revision,
            };
            setActiveNoteId(record.note_id);
            onActiveNoteChange?.(record.note_id);
            setActiveNote((current) =>
              current && current.note_id === LOCAL_DRAFT_ID
                ? {
                    ...record,
                    title: persistedLatest.title,
                    body_markdown: persistedLatest.body,
                    pinned: persistedLatest.pinned,
                    editor_mode: persistedLatest.editorMode,
                  }
                : current
            );
            if (searchQueryRef.current) {
              void refreshList(searchQueryRef.current, 0, true);
            } else {
              setItems((current) =>
                sortBrowseNotes([
                  {
                    note_id: record.note_id,
                    title: persistedLatest.title,
                    snippet: persistedLatest.body.slice(0, 300),
                    pinned: persistedLatest.pinned,
                    revision: record.revision,
                    content_updated_at: record.content_updated_at ?? record.updated_at,
                    updated_at: record.updated_at,
                  },
                  ...current.filter((item) => item.note_id !== record.note_id),
                ])
              );
              setTotalCount((current) => current + 1);
              setListNextOffset((current) => current + 1);
            }
            setHasNotes(true);
            if (!draftMatchesSaved(persistedLatest, savedRef.current)) {
              persistRecovery(persistedLatest);
              saveQueuedRef.current = true;
            } else {
              clearRecovery(record.note_id);
            }
          } else {
            const record = await apiClient.updateNote(snapshot.noteId, {
              title: snapshot.title,
              body_markdown: snapshot.body,
              pinned: snapshot.pinned,
              editor_mode: snapshot.editorMode,
              expected_revision: snapshot.revision,
            });
            const latest = settledDraft();
            if (latest && latest.noteId === record.note_id) {
              const revisedLatest = { ...latest, revision: record.revision };
              draftRef.current = revisedLatest;
              savedRef.current = {
                title: record.title,
                body: record.body_markdown,
                pinned: record.pinned,
                editorMode: record.editor_mode,
                revision: record.revision,
              };
              setItems((current) => {
                const existing = current.find((item) => item.note_id === record.note_id);
                if (!existing) {
                  return current;
                }
                const updated: NoteListItem = {
                  ...existing,
                  title: latest.title,
                  snippet: latest.body.slice(0, 300),
                  pinned: latest.pinned,
                  revision: record.revision,
                  content_updated_at: record.content_updated_at ?? record.updated_at,
                  updated_at: record.updated_at,
                };
                const next = current.map((item) =>
                  item.note_id === record.note_id ? updated : item
                );
                return searchQueryRef.current ? next : sortBrowseNotes(next);
              });
              setActiveNote((current) =>
                current && current.note_id === record.note_id
                  ? {
                      ...current,
                      revision: record.revision,
                      content_digest: record.content_digest,
                      content_updated_at: record.content_updated_at ?? record.updated_at,
                      updated_at: record.updated_at,
                    }
                  : current
              );
              if (searchQueryRef.current) {
                void refreshList(searchQueryRef.current, 0, true);
              }
              if (!draftMatchesSaved(revisedLatest, savedRef.current)) {
                persistRecovery(revisedLatest);
                saveQueuedRef.current = true;
              } else {
                clearRecovery(record.note_id);
              }
            }
          }
        } catch (error) {
          if (snapshot.noteId === LOCAL_DRAFT_ID) {
            const replayingUncertainCreate = Boolean(
              snapshot.createKey && snapshot.createAttempt
            );
            if (
              (!replayingUncertainCreate &&
                isDeterministicNoteWriteRejection(error)) ||
              (replayingUncertainCreate &&
                isDefinitiveNoteWriteReplayRejection(error, "create"))
            ) {
              // A current-call deterministic rejection, or the endpoint's
              // receipt-first post-lookup terminal proof, establishes that
              // this exact create did not commit. Retire its frozen request so
              // a corrected draft gets a fresh key and payload.
              const latest = draftRef.current;
              if (latest?.noteId === LOCAL_DRAFT_ID) {
                const retryableDraft: NoteDraft = {
                  ...latest,
                  createKey: freshNoteCreateKey(),
                  createAttempt: null,
                };
                draftRef.current = retryableDraft;
                persistRecovery(retryableDraft);
              }
              createReconciliationRequiredRef.current = false;
              createRetryBlockedUntilEditRef.current = true;
            } else {
              // A transport failure, malformed success response, or 5xx may
              // follow a committed transaction. Preserve the exact key and
              // payload until an idempotent replay resolves that ambiguity.
              createReconciliationRequiredRef.current = true;
              createRetryBlockedUntilEditRef.current = false;
            }
          }
          if (
            snapshot.noteId !== LOCAL_DRAFT_ID &&
            error instanceof ApiError &&
            error.status === 404
          ) {
            const latest = draftRef.current;
            if (latest?.noteId === snapshot.noteId) {
              const recoveredAsNew: NoteDraft = {
                ...latest,
                noteId: LOCAL_DRAFT_ID,
                revision: 0,
                createKey: freshNoteCreateKey(),
                createAttempt: null,
              };
              clearRecovery(snapshot.noteId);
              draftRef.current = recoveredAsNew;
              savedRef.current = null;
              persistRecovery(recoveredAsNew);
              createReconciliationRequiredRef.current = false;
              createRetryBlockedUntilEditRef.current = false;
              saveBlockedByConflictRef.current = false;
              setConflictRecord(null);
              setActiveNoteId(LOCAL_DRAFT_ID);
              onActiveNoteChange?.(null);
              setActiveNote((current) =>
                current
                  ? {
                      ...noteRecordForLocalDraft(),
                      title: recoveredAsNew.title,
                      body_markdown: recoveredAsNew.body,
                      pinned: recoveredAsNew.pinned,
                      editor_mode: recoveredAsNew.editorMode,
                    }
                  : current
              );
              dropFromList(snapshot.noteId);
              setRecoveredChanges(true);
              setRecoveredMissingOriginal(true);
              saveQueuedRef.current = true;
              continue;
            }
          }
          if (snapshot.noteId !== LOCAL_DRAFT_ID && isNoteRevisionConflict(error)) {
            try {
              const latestRecord = await apiClient.getNote(snapshot.noteId);
              if (noteRecordMatchesDraftContent(latestRecord, snapshot)) {
                const latest = draftRef.current;
                if (latest?.noteId === snapshot.noteId) {
                  const revisedLatest = { ...latest, revision: latestRecord.revision };
                  draftRef.current = revisedLatest;
                  savedRef.current = {
                    title: latestRecord.title,
                    body: latestRecord.body_markdown,
                    pinned: latestRecord.pinned,
                    editorMode: latestRecord.editor_mode,
                    revision: latestRecord.revision,
                  };
                  setItems((current) => {
                    const next = current.map((item) =>
                      item.note_id === latestRecord.note_id
                        ? {
                            ...item,
                            title: latestRecord.title,
                            snippet: latestRecord.body_markdown.slice(0, 300),
                            pinned: latestRecord.pinned,
                            revision: latestRecord.revision,
                            content_updated_at:
                              latestRecord.content_updated_at ?? latestRecord.updated_at,
                            updated_at: latestRecord.updated_at,
                          }
                        : item
                    );
                    return searchQueryRef.current ? next : sortBrowseNotes(next);
                  });
                  setActiveNote((current) =>
                    current?.note_id === latestRecord.note_id ? latestRecord : current
                  );
                  saveBlockedByConflictRef.current = false;
                  setConflictRecord(null);
                  if (draftMatchesSaved(revisedLatest, savedRef.current)) {
                    clearRecovery(latestRecord.note_id);
                  } else {
                    persistRecovery(revisedLatest);
                    saveQueuedRef.current = true;
                  }
                }
                continue;
              }
              saveBlockedByConflictRef.current = true;
              if (draftRef.current?.noteId === snapshot.noteId) {
                setConflictRecord(latestRecord);
                setSaveState("conflict");
              }
            } catch {
              saveBlockedByConflictRef.current = true;
              setSaveState("conflict");
            }
            setSaveProblem(null);
            setConflictError(null);
            return false;
          }
          setSaveState("error");
          setSaveProblem(
            navigator.onLine ? { kind: "failed", details: errorDetails(error) } : { kind: "offline" }
          );
          return false;
        }
      } while (saveQueuedRef.current);

      setSaveState("saved");
      setSaveProblem(null);
      setRecoveredChanges(false);
      return true;
    };

    const promise = run();
    saveInFlightRef.current = promise;
    try {
      return await promise;
    } finally {
      if (saveInFlightRef.current === promise) {
        saveInFlightRef.current = null;
      }
    }
  }, [
    apiClient,
    clearRecovery,
    dropFromList,
    onActiveNoteChange,
    persistRecovery,
    refreshList,
    settledDraft,
  ]);

  useEffect(() => {
    if (!onLogoutFlushReady) return;
    const flushForLogout = async (): Promise<boolean> => {
      flushRecoveryNow();
      return await flushSave({ reconcileCreate: true });
    };
    onLogoutFlushReady(flushForLogout);
    return () => onLogoutFlushReady(null);
  }, [flushRecoveryNow, flushSave, onLogoutFlushReady]);

  const scheduleSave = useCallback(() => {
    if (saveBlockedByConflictRef.current) {
      setSaveState("conflict");
      return;
    }
    setSaveState(draftRef.current?.noteId === LOCAL_DRAFT_ID ? "draft" : "dirty");
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
    }
    saveTimerRef.current = window.setTimeout(() => {
      saveTimerRef.current = null;
      void flushSave();
    }, AUTOSAVE_DEBOUNCE_MS);
  }, [flushSave]);

  // Note switches await this same save channel. Unmount gets a best-effort
  // flush too, without claiming offline or browser-shutdown durability.
  useEffect(() => {
    return () => {
      flushRecoveryNow();
      void flushSave();
    };
  }, [flushRecoveryNow, flushSave]);

  useEffect(() => {
    const handlePageHide = () => {
      flushRecoveryNow();
      void flushSave();
    };
    window.addEventListener("pagehide", handlePageHide);
    return () => window.removeEventListener("pagehide", handlePageHide);
  }, [flushRecoveryNow, flushSave]);

  // "Offline" is a promise to try again: the first moment the connection is back, once.
  const heldOffline = saveProblem?.kind === "offline";
  useEffect(() => {
    if (!heldOffline) return;
    const handleOnline = () => void flushSave({ reconcileCreate: true });
    window.addEventListener("online", handleOnline);
    return () => window.removeEventListener("online", handleOnline);
  }, [flushSave, heldOffline]);

  /* A note is not left before it is saved. A failed save is on the page by then. Offline is calmer than
     that, so there the page also says why nothing opened. */
  const stayWithNote = useCallback((): void => {
    setSaveProblem((problem) =>
      problem?.kind === "offline" ? { kind: "offline", leaving: true } : problem
    );
    // Back and Forward change the address first.
    const noteId = draftRef.current?.noteId ?? null;
    onActiveNoteChange?.(noteId === LOCAL_DRAFT_ID ? null : noteId);
  }, [onActiveNoteChange]);

  const openNote = useCallback(
    async (noteId: string) => {
      if (settledDraft()?.noteId === noteId) {
        setMobileListOpen(false);
        return;
      }
      if (draftRef.current && draftRef.current.noteId !== noteId) {
        const localBlank =
          draftRef.current.noteId === LOCAL_DRAFT_ID && !meaningfulDraft(draftRef.current);
        if (!localBlank && !(await flushSave())) {
          stayWithNote();
          return;
        }
      }
      const generation = ++noteGenerationRef.current;
      draftRef.current = null;
      savedRef.current = null;
      setActiveNoteId(noteId);
      onActiveNoteChange?.(noteId);
      setActiveNote(null);
      setNoteLoading(true);
      setSlashOpen(false);
      setSlashQuery("");
      setSlashAnchor(null);
      setSelectionAnchor(null);
      setCaretAnchor(null);
      setLinkOpen(false);
      setLinkAnchor(null);
      setResourcePicker(null);
      setEditorActive(EDITOR_IDLE);
      setEditorError(null);
      setSaveProblem(null);
      setRecoveredMissingOriginal(false);
      setMobileListOpen(false);
      const recovery = readRecovery(noteId);
      try {
        const record = await apiClient.getNote(noteId);
        if (generation !== noteGenerationRef.current) {
          return;
        }
        const serverDraft: NoteDraft = {
          noteId: record.note_id,
          title: record.title,
          body: record.body_markdown,
          pinned: record.pinned,
          editorMode: record.editor_mode === "plaintext" ? "plaintext" : "markdown",
          revision: record.revision,
          createKey: null,
          createAttempt: null,
        };
        const recoveredDraft: NoteDraft | null = recovery
          ? {
              noteId: record.note_id,
              title: recovery.title,
              body: recovery.body_markdown,
              pinned: recovery.pinned,
              editorMode: recovery.editor_mode,
              revision: recovery.expected_revision,
              createKey: null,
              createAttempt: null,
            }
          : null;
        const hasRecoveredChanges = Boolean(
          recoveredDraft && !draftMatchesSaved(recoveredDraft, {
            title: serverDraft.title,
            body: serverDraft.body,
            pinned: serverDraft.pinned,
            editorMode: serverDraft.editorMode,
            revision: serverDraft.revision,
          })
        );
        if (recovery && !hasRecoveredChanges) clearRecovery(noteId);
        draftRef.current = hasRecoveredChanges && recoveredDraft ? recoveredDraft : serverDraft;
        savedRef.current = {
          title: record.title,
          body: record.body_markdown,
          pinned: record.pinned,
          editorMode: serverDraft.editorMode,
          revision: record.revision,
        };
        setActiveNote(
          hasRecoveredChanges && recoveredDraft
            ? {
                ...record,
                title: recoveredDraft.title,
                body_markdown: recoveredDraft.body,
                pinned: recoveredDraft.pinned,
                editor_mode: recoveredDraft.editorMode,
              }
            : record
        );
        setTitleEditing(false);
        startEditorSession();
        setRecoveredChanges(hasRecoveredChanges);
        if (hasRecoveredChanges && recoveredDraft?.revision !== record.revision) {
          saveBlockedByConflictRef.current = true;
          setConflictRecord(record);
          setSaveState("conflict");
          setConflictError(null);
        } else {
          saveBlockedByConflictRef.current = false;
          setConflictRecord(null);
          if (hasRecoveredChanges) scheduleSave();
          else setSaveState("idle");
        }
      } catch (error) {
        if (generation !== noteGenerationRef.current) {
          return;
        }
        if (recovery && error instanceof ApiError && error.status === 404) {
          const recoveredDraft: NoteDraft = {
            noteId: LOCAL_DRAFT_ID,
            title: recovery.title,
            body: recovery.body_markdown,
            pinned: recovery.pinned,
            editorMode: recovery.editor_mode,
            revision: 0,
            createKey: freshNoteCreateKey(),
            createAttempt: null,
          };
          clearRecovery(noteId);
          draftRef.current = recoveredDraft;
          savedRef.current = null;
          persistRecovery(recoveredDraft);
          createReconciliationRequiredRef.current = false;
          createRetryBlockedUntilEditRef.current = false;
          saveBlockedByConflictRef.current = false;
          setConflictRecord(null);
          setActiveNoteId(LOCAL_DRAFT_ID);
          onActiveNoteChange?.(null);
          setActiveNote({
            ...noteRecordForLocalDraft(),
            title: recoveredDraft.title,
            body_markdown: recoveredDraft.body,
            pinned: recoveredDraft.pinned,
            editor_mode: recoveredDraft.editorMode,
          });
          dropFromList(noteId);
          startEditorSession();
          setRecoveredChanges(true);
          setRecoveredMissingOriginal(true);
          setSaveState("draft");
          setEditorError(null);
          scheduleSave();
          return;
        }
        if (error instanceof ApiError && error.status === 404) {
          dropFromList(noteId);
          setEditorError(NOTE_GONE);
        } else {
          setEditorError({ title: "Ultra couldn’t open this note", details: errorDetails(error) });
        }
        setActiveNote(null);
      } finally {
        if (generation === noteGenerationRef.current) {
          setNoteLoading(false);
        }
      }
    },
    [
      apiClient,
      clearRecovery,
      dropFromList,
      flushSave,
      onActiveNoteChange,
      persistRecovery,
      readRecovery,
      scheduleSave,
      settledDraft,
      startEditorSession,
      stayWithNote,
    ]
  );

  const startNewNote = useCallback(async (
    initialBody = "",
    recovery: NoteDraftRecoveryRecord | null = null
  ): Promise<boolean> => {
    const current = settledDraft();
    const disposableBlank =
      current?.noteId === LOCAL_DRAFT_ID && !meaningfulDraft(current);
    if (current && !disposableBlank && !(await flushSave())) {
      stayWithNote();
      return false;
    }
    ++noteGenerationRef.current;
    const nextDraft: NoteDraft = {
      noteId: LOCAL_DRAFT_ID,
      title: recovery?.title ?? "",
      body: recovery?.body_markdown ?? initialBody,
      pinned: recovery?.pinned ?? false,
      editorMode: recovery?.editor_mode ?? "markdown",
      revision: 0,
      createKey: recovery?.create_key ?? freshNoteCreateKey(),
      createAttempt: recovery?.create_attempt
        ? {
            title: recovery.create_attempt.title,
            body: recovery.create_attempt.body_markdown,
            pinned: recovery.create_attempt.pinned,
            editorMode: recovery.create_attempt.editor_mode,
          }
        : null,
    };
    const record = {
      ...noteRecordForLocalDraft(),
      title: nextDraft.title,
      body_markdown: nextDraft.body,
      pinned: nextDraft.pinned,
      editor_mode: nextDraft.editorMode,
    };
    draftRef.current = nextDraft;
    // Installing a recovered/prefilled draft is a fresh, visible resume point.
    // Give its stable create key one automatic attempt; a failure flips the
    // reconciliation guard so blur/unmount cannot hot-loop it afterward.
    createReconciliationRequiredRef.current = false;
    createRetryBlockedUntilEditRef.current = false;
    persistRecovery(nextDraft);
    savedRef.current = null;
    pendingBodyFocusRef.current = true;
    setActiveNoteId(LOCAL_DRAFT_ID);
    onActiveNoteChange?.(null);
    setActiveNote(record);
    setTitleEditing(false);
    startEditorSession();
    setNoteLoading(false);
    setSaveState("draft");
    setSaveProblem(null);
    setRecoveredChanges(Boolean(recovery));
    setRecoveredMissingOriginal(false);
    saveBlockedByConflictRef.current = false;
    setConflictRecord(null);
    setEditorError(null);
    setSlashOpen(false);
    setSlashQuery("");
    setSlashAnchor(null);
    setSelectionAnchor(null);
    setCaretAnchor(null);
    setLinkOpen(false);
    setLinkAnchor(null);
    setResourcePicker(null);
    setEditorActive(EDITOR_IDLE);
    setSearchQuery("");
    setMobileListOpen(false);
    if (meaningfulDraft(nextDraft) || nextDraft.createAttempt) {
      scheduleSave();
    }
    return true;
  }, [
    flushSave,
    onActiveNoteChange,
    persistRecovery,
    scheduleSave,
    settledDraft,
    startEditorSession,
    stayWithNote,
  ]);

  const consumedInitialDraftKeyRef = useRef<string | null>(null);
  const installingInitialDraftKeyRef = useRef<string | null>(null);
  const failedInitialDraftKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if (
      !initialDraft ||
      consumedInitialDraftKeyRef.current === initialDraft.key ||
      installingInitialDraftKeyRef.current === initialDraft.key
    ) return;
    if (failedInitialDraftKeyRef.current === initialDraft.key) {
      if (saveState !== "saved" && saveState !== "idle" && saveState !== "dirty") {
        return;
      }
      failedInitialDraftKeyRef.current = null;
    }
    installingInitialDraftKeyRef.current = initialDraft.key;
    void startNewNote(initialDraft.bodyMarkdown).then((installed) => {
      if (installed) {
        consumedInitialDraftKeyRef.current = initialDraft.key;
        failedInitialDraftKeyRef.current = null;
        onInitialDraftConsumed?.(initialDraft.key);
      } else {
        failedInitialDraftKeyRef.current = initialDraft.key;
      }
    }).finally(() => {
      if (installingInitialDraftKeyRef.current === initialDraft.key) {
        installingInitialDraftKeyRef.current = null;
      }
    });
  }, [initialDraft, onInitialDraftConsumed, saveState, startNewNote]);

  // Desktop opens the most recently edited content. Browse ordering is pinned
  // first, so resolve this with the explicit recent endpoint rather than
  // guessing from the first (possibly paginated) browse page. Phones stay on
  // the list until the user chooses a note.
  useEffect(() => {
    if (listLoading || initialDraft || initialOpenHandledRef.current) {
      return;
    }
    initialOpenHandledRef.current = true;
    if (initialNoteId?.trim()) {
      void openNote(initialNoteId.trim());
    } else if (!activeNoteId) {
      const recovery = readLatestRecovery();
      if (recovery?.note_id === LOCAL_DRAFT_ID) {
        void startNewNote("", recovery);
      } else if (recovery) {
        void openNote(recovery.note_id);
      } else if (compact) {
        setMobileListOpen(true);
      } else if (items.length > 0) {
        const navigationGeneration = noteGenerationRef.current;
        const stillWaiting = () =>
          navigationGeneration === noteGenerationRef.current && !draftRef.current;
        // A note is on its way, so its shape stands here rather than an invitation to choose one.
        setNoteLoading(true);
        void apiClient
          .listNotes({ sort: "recent", limit: 1, offset: 0 })
          .then((page) => {
            if (!stillWaiting()) return;
            const mostRecent = page.notes[0];
            if (mostRecent) void openNote(mostRecent.note_id);
            else setNoteLoading(false);
          })
          .catch(() => {
            // The browse list remains fully usable if this convenience request
            // fails; do not replace it with a second, unrelated error state.
            if (stillWaiting()) setNoteLoading(false);
          });
      }
    }
  }, [
    activeNoteId,
    apiClient,
    compact,
    initialDraft,
    initialNoteId,
    items.length,
    listLoading,
    openNote,
    readLatestRecovery,
    startNewNote,
  ]);

  useEffect(() => {
    const requestedNoteId = initialNoteId?.trim();
    if (!requestedNoteId || listLoading) {
      return;
    }
    if (requestedNoteId === activeNoteId) {
      // Forward navigation may target the Note that remains warm behind the
      // mobile list. Reopen the pane without refetching or remounting it.
      setMobileListOpen(false);
      return;
    }
    void openNote(requestedNoteId);
  }, [activeNoteId, initialNoteId, listLoading, openNote]);

  const updateDraft = useCallback(
    (patch: Partial<Omit<NoteDraft, "noteId">>) => {
      const draft = draftRef.current;
      if (!draft) {
        return;
      }
      const nextDraft = { ...draft, ...patch };
      // The editor also reports a text it has only opened. Nothing changed, so there is nothing to save.
      if (
        draftMatchesSaved(draft, savedRef.current) &&
        draftMatchesSaved(nextDraft, savedRef.current)
      ) {
        return;
      }
      draftRef.current = nextDraft;
      createReconciliationRequiredRef.current = false;
      createRetryBlockedUntilEditRef.current = false;
      scheduleRecovery(nextDraft);
      scheduleSave();
    },
    [scheduleRecovery, scheduleSave]
  );

  /* The mode is a deliberate, sticky choice — flip the surface immediately
     and persist without waiting for the debounce. */
  const switchEditorMode = useCallback(
    (nextMode: NoteEditorMode, restoreBodyFocus = false) => {
      const draft = settledDraft();
      if (!draft || draft.editorMode === nextMode) {
        return;
      }
      draftRef.current = { ...draft, editorMode: nextMode };
      createReconciliationRequiredRef.current = false;
      createRetryBlockedUntilEditRef.current = false;
      persistRecovery(draftRef.current);
      setActiveNote((current) => (current ? { ...current, editor_mode: nextMode } : current));
      setEditorActive(EDITOR_IDLE);
      editorActiveRef.current = EDITOR_IDLE;
      setLinkOpen(false);
      setLinkAnchor(null);
      setSlashOpen(false);
      setSlashQuery("");
      void flushSave();
      // Only the button over the source goes away with its own press. The actions menu keeps its trigger,
      // and focus returns there.
      pendingFormattedFocusRef.current =
        restoreBodyFocus && nextMode === "markdown"
          ? { generation: noteGenerationRef.current, origin: document.activeElement }
          : null;
    },
    [flushSave, persistRecovery, settledDraft]
  );

  const togglePinned = useCallback(async () => {
    const draft = draftRef.current;
    if (!draft) {
      return;
    }
    const nextPinned = !draft.pinned;
    draftRef.current = { ...draft, pinned: nextPinned };
    createReconciliationRequiredRef.current = false;
    createRetryBlockedUntilEditRef.current = false;
    persistRecovery(draftRef.current);
    setActiveNote((current) => (current ? { ...current, pinned: nextPinned } : current));
    setItems((current) => {
      const next = current.map((item) =>
        item.note_id === draft.noteId ? { ...item, pinned: nextPinned } : item
      );
      return searchQueryRef.current ? next : sortBrowseNotes(next);
    });
    const saved = await flushSave();
    if (saved && !searchQueryRef.current) {
      // Pinning changes the browse sort tuple and can move a row across the
      // current offset boundary. Restart browse pagination from the server so
      // a later Load more cannot skip or duplicate shifted rows.
      void refreshList("", 0, true);
    }
  }, [flushSave, persistRecovery, refreshList]);

  const deleteActiveNote = useCallback(async () => {
    const requestedNoteId = draftRef.current?.noteId ?? activeNoteId;
    if (!requestedNoteId) {
      return;
    }

    // A delete must be ordered after any mutation already in flight. This is
    // especially important for a local draft whose create request may be
    // resolving: deleting the temporary id first would strand the newly
    // created server note. Pending debounce work is intentionally discarded.
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    const generation = noteGenerationRef.current;
    if (saveInFlightRef.current) {
      await saveInFlightRef.current;
    }
    if (generation !== noteGenerationRef.current) {
      return;
    }
    if (
      draftRef.current?.noteId === LOCAL_DRAFT_ID &&
      draftRef.current.createAttempt &&
      !(await flushSave({ reconcileCreate: true }))
    ) {
      setDeleteDialogOpen(false);
      setEditorError({
        title: "Ultra couldn’t discard this draft yet",
        help: "It may already have reached your account, so it is still here. Discard it again when you are back online.",
      });
      return;
    }
    const noteId = draftRef.current?.noteId ?? requestedNoteId;
    ++noteGenerationRef.current;

    if (noteId === LOCAL_DRAFT_ID) {
      clearRecovery(noteId);
      createReconciliationRequiredRef.current = false;
      createRetryBlockedUntilEditRef.current = false;
      draftRef.current = null;
      savedRef.current = null;
      setDeleteDialogOpen(false);
      setActiveNoteId(null);
      setActiveNote(null);
      setSaveState("idle");
      setSaveProblem(null);
      setRecoveredChanges(false);
      saveBlockedByConflictRef.current = false;
      setConflictRecord(null);
      setEditorError(null);
      setMobileListOpen(true);
      onActiveNoteChange?.(null);
      return;
    }
    try {
      await apiClient.deleteNote(noteId);
    } catch (error) {
      const reconciledMissing = error instanceof ApiError && error.status === 404;
      if (!reconciledMissing) {
        deleteReconciliationNoteIdRef.current = isDeterministicNoteWriteRejection(error)
          ? null
          : noteId;
        setDeleteDialogOpen(false);
        setEditorError(deleteProblem(error));
        return;
      }
    }
    deleteReconciliationNoteIdRef.current = null;
    try {
      clearRecovery(noteId, true);
      createReconciliationRequiredRef.current = false;
      createRetryBlockedUntilEditRef.current = false;
      draftRef.current = null;
      savedRef.current = null;
      setDeleteDialogOpen(false);
      setActiveNoteId(null);
      setActiveNote(null);
      setSaveState("idle");
      setSaveProblem(null);
      setRecoveredChanges(false);
      saveBlockedByConflictRef.current = false;
      setConflictRecord(null);
      setEditorError(null);
      const removedLoadedNote = items.some((item) => item.note_id === noteId);
      setItems((current) => current.filter((item) => item.note_id !== noteId));
      setTotalCount((current) => Math.max(0, current - 1));
      if (removedLoadedNote) {
        setListNextOffset((current) => Math.max(0, current - 1));
      }
      if (searchQueryRef.current) {
        void refreshList(searchQueryRef.current, 0, true);
      } else {
        setHasNotes(totalCount > 1);
      }
      setMobileListOpen(true);
      onActiveNoteChange?.(null);
    } catch (error) {
      // Local cleanup should not normally throw, but retain a visible failure
      // rather than allowing a render exception to strand the page.
      setDeleteDialogOpen(false);
      setEditorError(deleteProblem(error));
    }
  }, [
    activeNoteId,
    apiClient,
    clearRecovery,
    flushSave,
    items,
    onActiveNoteChange,
    refreshList,
    totalCount,
  ]);

  const adoptNoteRecord = useCallback((record: NoteRecord) => {
    clearRecovery(record.note_id);
    createReconciliationRequiredRef.current = false;
    createRetryBlockedUntilEditRef.current = false;
    const editorMode = record.editor_mode === "plaintext" ? "plaintext" : "markdown";
    draftRef.current = {
      noteId: record.note_id,
      title: record.title,
      body: record.body_markdown,
      pinned: record.pinned,
      editorMode,
      revision: record.revision,
      createKey: null,
      createAttempt: null,
    };
    savedRef.current = {
      title: record.title,
      body: record.body_markdown,
      pinned: record.pinned,
      editorMode,
      revision: record.revision,
    };
    setActiveNote(record);
    setItems((current) => {
      const next = current.map((item) =>
        item.note_id === record.note_id
          ? {
              ...item,
              title: record.title,
              snippet: record.body_markdown.slice(0, 300),
              pinned: record.pinned,
              revision: record.revision,
              content_updated_at: record.content_updated_at ?? record.updated_at,
              updated_at: record.updated_at,
            }
          : item
      );
      return searchQueryRef.current ? next : sortBrowseNotes(next);
    });
    startEditorSession();
    saveBlockedByConflictRef.current = false;
    setConflictRecord(null);
    setSaveProblem(null);
    setRecoveredChanges(false);
    setSaveState("saved");
  }, [clearRecovery, startEditorSession]);

  const useLatestConflictVersion = useCallback(() => {
    const record = conflictRecord;
    if (!record || draftRef.current?.noteId !== record.note_id) {
      return;
    }
    adoptNoteRecord(record);
  }, [adoptNoteRecord, conflictRecord]);

  const saveConflictVersion = useCallback(async () => {
    const record = conflictRecord;
    const draft = draftRef.current;
    if (!record || !draft || draft.noteId !== record.note_id) {
      return;
    }
    draftRef.current = { ...draft, revision: record.revision };
    persistRecovery(draftRef.current);
    setActiveNote((current) =>
      current?.note_id === record.note_id ? { ...current, revision: record.revision } : current
    );
    saveBlockedByConflictRef.current = false;
    setConflictRecord(null);
    setSaveState("dirty");
    await flushSave();
  }, [conflictRecord, flushSave, persistRecovery]);

  const retryConflictLoad = useCallback(async () => {
    const noteId = draftRef.current?.noteId;
    if (!noteId || noteId === LOCAL_DRAFT_ID) {
      return;
    }
    try {
      const latest = await apiClient.getNote(noteId);
      if (draftRef.current?.noteId === noteId) {
        setConflictError(null);
        setConflictRecord(latest);
      }
    } catch (error) {
      if (draftRef.current?.noteId === noteId) {
        setConflictError(errorDetails(error));
      }
    }
  }, [apiClient]);

  const sendActiveNoteToChat = useCallback(async () => {
    if (!onUseInChat) return;
    if (!(await flushSave())) {
      stayWithNote();
      return;
    }
    const draft = draftRef.current;
    if (!draft || draft.noteId === LOCAL_DRAFT_ID || draft.revision < 1) {
      return;
    }
    onUseInChat({
      note_id: draft.noteId,
      title: draft.title.trim() || titleFromBody(draft.body) || "Untitled",
      revision: draft.revision,
    });
  }, [flushSave, onUseInChat, stayWithNote]);

  // A committed proposal or Undo may update the Note while this page remains
  // mounted. Refresh only a clean editor; a local draft must never disappear
  // because another surface changed the same Note.
  useEffect(() => {
    if (refreshVersionRef.current === refreshVersion) {
      return;
    }
    refreshVersionRef.current = refreshVersion;
    const cleanNoteId = () => {
      const draft = settledDraft();
      return draft && draftMatchesSaved(draft, savedRef.current) ? draft.noteId : null;
    };
    const noteId = cleanNoteId();
    if (
      !noteId ||
      noteId === LOCAL_DRAFT_ID ||
      saveBlockedByConflictRef.current ||
      conflictRecord
    ) {
      return;
    }
    let cancelled = false;
    void apiClient
      .getNote(noteId)
      .then((record) => {
        // Asked again, because somebody may have written on while the answer was on its way.
        if (!cancelled && cleanNoteId() === record.note_id) {
          // The editor is built anew around that text. Somebody who has the caret in it keeps it.
          const caret = editorApiRef.current?.caret() ?? false;
          adoptNoteRecord(record);
          pendingBodyFocusRef.current = caret;
        }
      })
      .catch(() => {
        // The normal open/save paths surface actionable errors. A background
        // freshness check stays silent so it cannot interrupt writing.
      });
    return () => {
      cancelled = true;
    };
  }, [adoptNoteRecord, apiClient, conflictRecord, refreshVersion, settledDraft]);

  const insertSlashBlock = useCallback(
    (block: SlashBlock) => {
      const textarea = bodyRef.current;
      const draft = draftRef.current;
      if (!draft) {
        return;
      }
      if (block.id === "media" || block.id === "resource") {
        // Remove what opened the menu, then hand off to the picker; the
        // upload path inserts the reference at this caret.
        if (textarea && draft.editorMode === "plaintext") {
          const caret = textarea.selectionStart;
          const value =
            textarea.value.slice(0, Math.max(0, caret - 1)) + textarea.value.slice(caret);
          textarea.value = value;
          textarea.setSelectionRange(Math.max(0, caret - 1), Math.max(0, caret - 1));
          updateDraft({ body: value });
          setActiveNote((current) => (current ? { ...current, body_markdown: value } : current));
        } else {
          editorApiRef.current?.replaceMenuText("");
        }
        closeSlashMenu();
        if (block.id === "resource") {
          setResourceQuery("");
          setResourcePicker({ anchor: slashAnchor, mention: false });
        } else {
          filePickerRef.current?.();
        }
        return;
      }
      if (draft.editorMode === "markdown") {
        editorApiRef.current?.replaceMenuText("");
        if (block.action) editorApiRef.current?.exec(block.action);
        else editorApiRef.current?.insertMarkdown(block.insert);
        closeSlashMenu();
        return;
      }
      if (!textarea) {
        return;
      }
      const start = textarea.selectionStart;
      // Replace the "/" that opened the menu.
      const before = textarea.value.slice(0, Math.max(0, start - 1));
      const after = textarea.value.slice(start);
      const nextValue = before + block.insert + after;
      const caret = before.length + (block.cursorOffset ?? block.insert.length);
      textarea.value = nextValue;
      textarea.setSelectionRange(caret, caret);
      updateDraft({ body: nextValue });
      setActiveNote((current) => (current ? { ...current, body_markdown: nextValue } : current));
      closeSlashMenu();
      textarea.focus();
    },
    [closeSlashMenu, slashAnchor, updateDraft]
  );

  const [uploadingCount, setUploadingCount] = useState(0);
  const filePickerRef = useRef<(() => void) | null>(null);

  const insertAtCaret = useCallback(
    (text: string) => {
      const draft = draftRef.current;
      if (!draft) {
        return;
      }
      if (draft.editorMode === "markdown") {
        const api = editorApiRef.current;
        if (api) {
          // The editor's markdownUpdated listener syncs the draft.
          api.insertMarkdown(text);
          return;
        }
      }
      const textarea = bodyRef.current;
      let nextValue: string;
      if (textarea && draft.editorMode === "plaintext") {
        const start = textarea.selectionStart;
        const end = textarea.selectionEnd;
        nextValue = textarea.value.slice(0, start) + text + textarea.value.slice(end);
        const caret = start + text.length;
        textarea.value = nextValue;
        textarea.setSelectionRange(caret, caret);
        textarea.focus();
      } else {
        // Editor chunk still loading (or surface unmounted): append — an
        // upload that raced the mount is never lost.
        const body = draft.body;
        nextValue = body.length === 0 || body.endsWith("\n") ? body + text : body + "\n" + text;
      }
      updateDraft({ body: nextValue });
      setActiveNote((current) => (current ? { ...current, body_markdown: nextValue } : current));
    },
    [updateDraft]
  );

  const insertResource = useCallback(
    (resource: ResourceRecord) => {
      if (mentioning) editorApiRef.current?.replaceMenuText("");
      insertAtCaret(`\n${markdownForUpload(resource)}\n`);
      closeResourcePicker(true);
    },
    [closeResourcePicker, insertAtCaret, mentioning]
  );

  /* Dropped/pasted/picked files ride the SAME upload pipeline as chat
     attachments, so every file cataloged here appears in Resources — one
     central place to find real data. The note stores only the reference. */
  const handleNoteFilesAdded = useCallback(
    async (files: File[]) => {
      if (!draftRef.current || files.length === 0) {
        return;
      }
      const noteGeneration = noteGenerationRef.current;
      setUploadingCount((count) => count + files.length);
      try {
        const response = await apiClient.uploadFiles(files);
        if (
          noteGeneration !== noteGenerationRef.current ||
          !draftRef.current ||
          response.uploaded.length === 0
        ) {
          return;
        }
        const block = response.uploaded.map(markdownForUpload).join("\n");
        insertAtCaret(`\n${block}\n`);
      } catch (error) {
        if (noteGeneration === noteGenerationRef.current) {
          setEditorError({
            title: files.length === 1 ? "Ultra couldn’t upload this file" : "Ultra couldn’t upload these files",
            help: "Nothing was added to the note. Try again.",
            details: errorDetails(error),
          });
        }
      } finally {
        setUploadingCount((count) => Math.max(0, count - files.length));
      }
    },
    [apiClient, insertAtCaret]
  );

  const handleBodyPaste = useCallback(
    (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
      const files = Array.from(event.clipboardData?.files ?? []);
      if (files.length > 0) {
        event.preventDefault();
        void handleNoteFilesAdded(files);
      }
    },
    [handleNoteFilesAdded]
  );

  /* The Markdown surface resolves ultra://resource media through the same
     download endpoint Resources uses (node views inside the editor). */
  const resolveResourceUrl = useCallback(
    (fileId: string) => apiClient.resourceDownloadUrl(fileId),
    [apiClient]
  );

  const bindEditorApi = useCallback((api: NotesEditorHandle | null) => {
    editorApiRef.current = api;
    if (api && pendingFormattedFocusRef.current) {
      const intent = pendingFormattedFocusRef.current;
      pendingFormattedFocusRef.current = null;
      if (
        intent.generation === noteGenerationRef.current &&
        draftRef.current?.editorMode === "markdown" &&
        (document.activeElement === document.body || document.activeElement === intent.origin)
      ) {
        api.focus();
      }
    }
    if (api && pendingBodyFocusRef.current !== false) {
      const caret = pendingBodyFocusRef.current;
      pendingBodyFocusRef.current = false;
      api.focus(caret === true ? undefined : caret);
    }
  }, []);

  const handleActiveStates = useCallback((states: NotesActiveStates) => {
    editorActiveRef.current = states;
    setEditorActive(states);
  }, []);

  const handleSelectionAnchor = useCallback((anchor: NotesEditorAnchor | null) => {
    setSelectionAnchor(anchor);
    if (anchor) closeSlashMenu();
  }, [closeSlashMenu]);

  const handleCaretAnchor = useCallback(
    (anchor: NotesEditorAnchor | null, table: NotesEditorAnchor | null) => {
      setCaretAnchor(anchor);
      // A table that starts above the visible part keeps its bar at the top of what can be seen.
      const visibleTop = scrollerRef.current?.getBoundingClientRect().top ?? 0;
      setTableAnchor(table ? { ...table, top: Math.max(table.top, visibleTop + 48) } : null);
    },
    []
  );

  const handleEditorMenuRequest = useCallback((request: NotesEditorMenuRequest) => {
    setSelectionAnchor(null);
    setLinkOpen(false);
    setLinkAnchor(null);
    if (request.kind === "resources") {
      closeSlashMenu();
      setResourceQuery("");
      setResourcePicker({ anchor: request.anchor, mention: true });
    } else {
      setResourcePicker(null);
      setSlashAnchor(request.anchor);
      setSlashIndex(0);
      setSlashQuery("");
      setSlashOpen(true);
    }
  }, [closeSlashMenu]);

  const handleMarkdownChange = useCallback(
    (markdown: string) => {
      if (editorSessionKey !== editorSessionRef.current) return;
      // The serializer always appends one newline; trimming it here is what
      // makes open → edit → open round-trips byte-stable (fidelity suite).
      const body = markdown.replace(/\n$/, "");
      setActiveNote((current) =>
        current ? { ...current, body_markdown: body } : current
      );
      updateDraft({ body });
    },
    [editorSessionKey, updateDraft]
  );

  const handleEditorBlur = useCallback((event: FocusEvent) => {
    // The bar over a selection stays while the keyboard is on its way into it.
    if (
      !(event.relatedTarget instanceof Node) ||
      !selectionToolbarRef.current?.contains(event.relatedTarget)
    ) {
      setSelectionAnchor(null);
    }
    flushRecoveryNow();
    void flushSave();
  }, [flushRecoveryNow, flushSave]);

  /* File pastes in Markdown mode are caught before ProseMirror sees them and
     ride the one upload pipeline; text pastes pass straight through to the
     editor's markdown-aware clipboard handling. */
  const handleMarkdownShellPaste = useCallback(
    (event: ReactClipboardEvent<HTMLDivElement>) => {
      const files = Array.from(event.clipboardData?.files ?? []);
      if (files.length > 0) {
        event.preventDefault();
        event.stopPropagation();
        void handleNoteFilesAdded(files);
      }
    },
    [handleNoteFilesAdded]
  );

  const openLink = useCallback(() => {
    setLinkValue(editorActiveRef.current.linkHref ?? "");
    // Scrolling lets go of both anchors; the caret itself is still where it was.
    setLinkAnchor(selectionAnchor ?? caretAnchor ?? domCaretAnchor(scrollerRef.current));
    setSelectionAnchor(null);
    setLinkOpen(true);
  }, [caretAnchor, selectionAnchor]);

  const handleMarkdownShellKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (
        (event.metaKey || event.ctrlKey) &&
        event.shiftKey &&
        event.key.toLowerCase() === "h"
      ) {
        event.preventDefault();
        event.stopPropagation();
        editorApiRef.current?.exec("highlight");
        return;
      }
      if ((event.metaKey || event.ctrlKey) && !event.shiftKey && event.key.toLowerCase() === "k") {
        event.preventDefault();
        event.stopPropagation();
        openLink();
      }
    },
    [openLink]
  );

  /* The bar over a selection is at the end of the page, so Tab from the text is walked there by hand. Where
     the editor has its own use for Tab, in a list or a table, it has taken it already. */
  const handleMarkdownShellTab = useCallback((event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "Tab" || event.shiftKey || event.defaultPrevented) return;
    const firstTool = selectionToolbarRef.current?.querySelector("button");
    if (!firstTool) return;
    event.preventDefault();
    firstTool.focus();
  }, []);

  const execEditorAction = useCallback((action: NotesEditorAction) => {
    editorApiRef.current?.exec(action);
  }, []);

  const applyLink = useCallback(() => {
    const raw = linkValue.trim();
    if (raw.length === 0) {
      setLinkOpen(false);
      setLinkAnchor(null);
      window.requestAnimationFrame(() => editorApiRef.current?.focus());
      return;
    }
    const href =
      /^[a-z][a-z0-9+.-]*:/i.test(raw) || raw.startsWith("/") || raw.startsWith("#")
        ? raw
        : `https://${raw}`;
    editorApiRef.current?.applyLink(href);
    setLinkOpen(false);
    setLinkAnchor(null);
  }, [linkValue]);

  const removeLink = useCallback(() => {
    editorApiRef.current?.removeLink();
    setLinkOpen(false);
    setLinkAnchor(null);
  }, []);

  const handleBodyKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
      // Escape that closed the block menu has done its work.
      if (event.defaultPrevented) return;
      const textarea = event.currentTarget;
      if (slashOpen) {
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          setSlashIndex((current) => {
            const delta = event.key === "ArrowDown" ? 1 : -1;
            return (current + delta + SLASH_BLOCKS.length) % SLASH_BLOCKS.length;
          });
          return;
        }
        if (event.key === "Enter" || event.key === "Tab") {
          event.preventDefault();
          insertSlashBlock(SLASH_BLOCKS[slashIndex]);
          return;
        }
        if (event.key.length === 1 || event.key === "Backspace") {
          // Any real typing dismisses the menu and lands in the note.
          setSlashOpen(false);
        }
        return;
      }
      if (event.key === "Escape") {
        plaintextTabExitArmedRef.current = true;
        return;
      }
      if (event.key === "Tab" && plaintextTabExitArmedRef.current) {
        // One explicit Escape hands the next Tab back to the browser so a
        // keyboard user can leave the raw-source editor without a pointer.
        plaintextTabExitArmedRef.current = false;
        return;
      }
      plaintextTabExitArmedRef.current = false;
      if (event.key === "Tab" && !event.shiftKey) {
        // Sublime-grade plaintext: Tab indents until the user explicitly
        // arms the browser's normal focus traversal with Escape.
        event.preventDefault();
        const start = textarea.selectionStart;
        const end = textarea.selectionEnd;
        const nextValue = textarea.value.slice(0, start) + "  " + textarea.value.slice(end);
        textarea.value = nextValue;
        textarea.setSelectionRange(start + 2, start + 2);
        updateDraft({ body: nextValue });
        setActiveNote((current) => (current ? { ...current, body_markdown: nextValue } : current));
        return;
      }
      if (event.key === "/") {
        const caret = textarea.selectionStart;
        const lineStart = textarea.value.lastIndexOf("\n", caret - 1) + 1;
        if (caret === lineStart) {
          setSlashAnchor(textareaCaretAnchor(textarea));
          setSlashOpen(true);
          setSlashIndex(0);
        }
      }
    },
    [insertSlashBlock, slashIndex, slashOpen, updateDraft]
  );

  const returnToList = useCallback(async () => {
    const draft = settledDraft();
    if (draft?.noteId === LOCAL_DRAFT_ID && !meaningfulDraft(draft)) {
      clearRecovery(draft.noteId);
      draftRef.current = null;
      savedRef.current = null;
      setActiveNoteId(null);
      setActiveNote(null);
      setSaveState("idle");
      setSaveProblem(null);
      setRecoveredChanges(false);
    } else if (draft && !(await flushSave())) {
      stayWithNote();
      return;
    }
    setSlashOpen(false);
    setSlashQuery("");
    setSlashAnchor(null);
    setSelectionAnchor(null);
    setCaretAnchor(null);
    setLinkOpen(false);
    setLinkAnchor(null);
    setResourcePicker(null);
    setMobileListOpen(true);
    onActiveNoteChange?.(null);
  }, [clearRecovery, flushSave, onActiveNoteChange, settledDraft, stayWithNote]);

  // App-level Back/Forward owns the URL, while this component owns the mobile
  // split-pane state. A monotonic request bridges “?view=notes” back to the
  // list without remounting (and therefore without dropping an unsaved draft).
  useEffect(() => {
    if (listRequestVersionRef.current === listRequestVersion) {
      return;
    }
    listRequestVersionRef.current = listRequestVersion;
    if (compact) {
      void returnToList();
    }
  }, [compact, listRequestVersion, returnToList]);

  /* Escape leaves focus mode, or a new note nothing was written in. */
  const leaveOnEscape = useCallback((): boolean => {
    if (focusMode) {
      setFocusMode(false);
      return true;
    }
    const draft = settledDraft();
    if (draft?.noteId !== LOCAL_DRAFT_ID || meaningfulDraft(draft)) return false;
    void returnToList();
    return true;
  }, [focusMode, returnToList, settledDraft]);

  const handleRichMenuKeyDown = useCallback(
    (event: KeyboardEvent): boolean => {
      if (!slashOpen) {
        return event.key === "Escape" && leaveOnEscape();
      }
      const matches = matchingSlashBlocks(slashQuery);
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        const delta = event.key === "ArrowDown" ? 1 : -1;
        setSlashIndex((current) => (current + delta + matches.length) % matches.length);
        return true;
      }
      if (event.key === "Enter" || event.key === "Tab") {
        insertSlashBlock(matches[slashIndex]);
        return true;
      }
      return false;
    },
    [insertSlashBlock, leaveOnEscape, slashIndex, slashOpen, slashQuery]
  );

  /* The menus read what they look for from the text. Text no block answers to is not a question. */
  const handleMenuTextChange = useCallback(
    (text: string | null) => {
      if (slashOpen) {
        const query = text?.slice(1) ?? null;
        if (query === null || matchingSlashBlocks(query).length === 0) {
          closeSlashMenu();
        } else {
          setSlashQuery(query);
          setSlashIndex(0);
        }
      } else if (mentioning) {
        if (text === null) closeResourcePicker(false);
        else setResourceQuery(text.slice(1));
      }
    },
    [closeResourcePicker, closeSlashMenu, mentioning, slashOpen]
  );

  const closeLink = useCallback((returnToText: boolean) => {
    setLinkOpen(false);
    setLinkAnchor(null);
    if (returnToText) editorApiRef.current?.focus();
  }, []);

  const dismissFloatingTools = useCallback(() => {
    // Whoever was typing in one of them types on in the text.
    if (document.activeElement?.closest('[data-slot="popover-content"]')) {
      (editorApiRef.current ?? bodyRef.current)?.focus();
    }
    setSelectionAnchor(null);
    setCaretAnchor(null);
    closeSlashMenu();
    setLinkOpen(false);
    setLinkAnchor(null);
    closeResourcePicker(false);
  }, [closeResourcePicker, closeSlashMenu]);

  useEffect(() => {
    window.addEventListener("resize", dismissFloatingTools);
    return () => window.removeEventListener("resize", dismissFloatingTools);
  }, [dismissFloatingTools]);

  // Keyboard paths stay complete without turning the UI into a shortcut
  // legend. Raw Markdown remains an explicit expert preference.
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.defaultPrevented) {
        return;
      }
      const modifier = event.metaKey || event.ctrlKey;
      if (modifier && !event.shiftKey && event.key.toLowerCase() === "n") {
        event.preventDefault();
        void startNewNote();
        return;
      }
      if (modifier && !event.shiftKey && event.key.toLowerCase() === "s") {
        event.preventDefault();
        if (saveTimerRef.current !== null) {
          window.clearTimeout(saveTimerRef.current);
          saveTimerRef.current = null;
        }
        flushRecoveryNow();
        void flushSave();
        return;
      }
      // An open menu has already taken its own Escape (NoteFloats).
      if (event.key === "Escape") leaveOnEscape();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [flushRecoveryNow, flushSave, leaveOnEscape, startNewNote]);

  const richSlashBlocks = useMemo(() => matchingSlashBlocks(slashQuery), [slashQuery]);
  const isPlaintext = activeNote?.editor_mode === "plaintext";
  const isLocalDraft = activeNote?.note_id === LOCAL_DRAFT_ID;
  const draftHasContent = Boolean(
    activeNote && (activeNote.title.trim() || activeNote.body_markdown.trim())
  );
  const showTitleInput = Boolean(activeNote?.title.trim()) || titleEditing;
  const openFailed = !activeNote && !noteLoading && Boolean(editorError && activeNoteId);
  // Until the list has answered, a note may still be about to open here.
  const waitingForNote =
    !activeNote && !openFailed && (noteLoading || (listLoading && hasNotes === null));
  const focused = focusMode && !compact && Boolean(activeNote);
  const keptOnDevice = deviceRecoveryState === "available" && Boolean(recoveryScope);

  // A save that failed is said here until one succeeds, whatever else the page has to say.
  const syncStatus: { tone: "quiet" | "live" | "warn"; words: string } | null =
    activeNote && heldOffline
      ? { tone: "warn", words: keptOnDevice ? "Offline, kept on this device" : "Offline, not saved yet" }
      : activeNote && saveProblem
        ? { tone: "warn", words: keptOnDevice ? "Not saved yet, kept on this device" : "Not saved yet" }
        : uploadingCount > 0
          ? {
              tone: "live",
              words: `Uploading ${uploadingCount} file${uploadingCount === 1 ? "" : "s"} to Resources…`,
            }
          : !activeNote || saveState === "conflict" || (isLocalDraft && !draftHasContent)
            ? null
            : saveState === "saved" || saveState === "idle"
              ? { tone: "quiet", words: "Saved" }
              : recoveredChanges && saveState !== "saving"
                ? { tone: "quiet", words: "Recovered unsaved changes" }
                : { tone: "quiet", words: "Saving…" };

  const deviceRecoveryMessage =
    deviceRecoveryState === "unavailable"
      ? "This browser can’t keep a copy on this device. Ultra still saves as you write."
      : deviceRecoveryState === "too_large"
        ? "This note is too long to keep a copy on this device. Ultra still saves as you write."
        : deviceRecoveryState === "budget_exceeded"
          ? "There is no room left for a copy on this device. Ultra still saves as you write."
          : null;

  /* One of these at a time, between the bar and the text: what needs an answer, then what came of the last
     thing the writer asked for, then a save that is still failing, then what is only worth knowing. */
  const noteMessage = !activeNote ? null : saveState === "conflict" ? (
    <Problem
      title="This note changed elsewhere"
      details={conflictRecord ? null : conflictError}
      actions={
        conflictRecord ? (
          <>
            <Button type="button" variant="outline" onClick={useLatestConflictVersion}>
              Use latest
            </Button>
            <Button type="button" variant="outline" onClick={() => void saveConflictVersion()}>
              Save my version
            </Button>
          </>
        ) : (
          <Button type="button" variant="outline" onClick={() => void retryConflictLoad()}>
            Load latest
          </Button>
        )
      }
    >
      {conflictRecord
        ? "Your edits are safe in this editor. Use the latest saved note, or save your version over it."
        : "Your edits are safe in this editor. Load the latest saved note, then choose which one to keep."}
    </Problem>
  ) : saveProblem?.kind === "offline" && saveProblem.leaving ? (
    <Notice title="This note stays open until it is saved.">
      You are offline. Ultra saves it when you are back online, and then you can leave it.
    </Notice>
  ) : editorError ? (
    <Problem
      title={editorError.title}
      details={editorError.details}
      actions={
        <Button type="button" variant="outline" onClick={() => setEditorError(null)}>
          Dismiss
        </Button>
      }
    >
      {editorError.help}
    </Problem>
  ) : saveProblem?.kind === "failed" ? (
    <Problem
      title="Ultra couldn’t save this note"
      details={saveProblem.details}
      actions={
        <Button
          type="button"
          variant="outline"
          disabled={saveState === "saving"}
          onClick={() => void flushSave({ reconcileCreate: true })}
        >
          {saveState === "saving" ? "Saving…" : "Try again"}
        </Button>
      }
    >
      {keptOnDevice
        ? "Your text is safe in this editor and kept on this device."
        : "Your text is still open in this editor. Keep this page open until it is saved."}
    </Problem>
  ) : recoveredMissingOriginal ? (
    <Notice title="Recovered edits are ready as a new note.">
      The original note is gone. Ultra kept your copy and saves it as a new one.
    </Notice>
  ) : deviceRecoveryMessage ? (
    <Notice>{deviceRecoveryMessage}</Notice>
  ) : null;

  const usableInChat = Boolean(onUseInChat);

  return (
    <div
      ref={pageRef}
      className="notes-page"
      data-testid="notes-page"
      data-mobile-list={mobileListOpen ? "true" : undefined}
      data-focus-mode={focused ? "true" : undefined}
    >
      <NotesListPane
        items={items}
        loading={listLoading}
        loadingMore={listLoadingMore}
        hasMore={listHasMore && listNextOffset < totalCount}
        error={listError}
        moreError={listMoreError}
        hasNotes={hasNotes}
        onlyPane={compact}
        // On its own, the list has no note open beside it to point at.
        currentNoteId={compact && mobileListOpen ? null : activeNoteId}
        lastOpenNoteId={activeNoteId}
        query={searchQuery}
        usableInChat={usableInChat}
        onQueryChange={setSearchQuery}
        onOpen={(noteId) => void openNote(noteId)}
        onNew={() => void startNewNote()}
        onBack={mobileListOpen ? undefined : () => void returnToList()}
        onRetry={() => void refreshList(searchQuery.trim())}
        onLoadMore={() => void refreshList(searchQuery.trim(), listNextOffset)}
      />

      <section className="notes-editor" aria-label="Note" aria-busy={noteLoading}>
        <FileUpload
          onFilesAdded={(files) => void handleNoteFilesAdded(files)}
          multiple
          className="notes-editor-drop"
        >
          <FilePickerBridge openRef={filePickerRef} />
          {activeNote || waitingForNote || openFailed ? (
            <div className="flex min-h-(--control-lg) shrink-0 items-center gap-1 pr-1 pl-(--gutter) max-md:pt-1 md:h-(--head) md:pr-5">
              {compact && !isPhone ? (
                <Button
                  type="button"
                  variant="ghost"
                  className="-ml-3 text-ink-secondary"
                  data-notes-back=""
                  onClick={() => void returnToList()}
                >
                  <ChevronLeft aria-hidden="true" />
                  Notes
                </Button>
              ) : null}
              <span role="status" aria-live="polite" className="flex min-w-0 flex-1 md:justify-end md:pr-2">
                {syncStatus ? (
                  <Status tone={syncStatus.tone} className="min-w-0">
                    <span className="min-w-0 truncate">{syncStatus.words}</span>
                  </Status>
                ) : null}
              </span>
              {activeNote ? (
                <>
                  <Tip label={activeNote.pinned ? "Unpin note" : "Pin note"} side="bottom">
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      aria-label={activeNote.pinned ? "Unpin note" : "Pin note"}
                      aria-pressed={activeNote.pinned}
                      onClick={() => void togglePinned()}
                    >
                      <Pin aria-hidden="true" />
                    </Button>
                  </Tip>
                  <Tip label="Link an Ultra resource" side="bottom">
                    <Button
                      ref={resourceButtonRef}
                      type="button"
                      variant="ghost"
                      size="icon"
                      aria-label="Link an Ultra resource"
                      aria-haspopup="dialog"
                      aria-expanded={resourcePicker !== null && resourcePicker.anchor === null}
                      onClick={() => {
                        if (resourcePickerOpen) {
                          closeResourcePicker(true);
                        } else {
                          setResourceQuery("");
                          setResourcePicker({ anchor: null, mention: false });
                        }
                      }}
                    >
                      <Paperclip aria-hidden="true" />
                    </Button>
                  </Tip>
                  {compact ? null : (
                    <Tip label={focusMode ? "Show note list" : "Focus on this note"} side="bottom">
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        aria-label={focusMode ? "Show note list" : "Focus on this note"}
                        aria-pressed={focusMode}
                        onClick={() => setFocusMode((current) => !current)}
                      >
                        {focusMode ? <Minimize2 aria-hidden="true" /> : <Maximize2 aria-hidden="true" />}
                      </Button>
                    </Tip>
                  )}
                  <DropdownMenu>
                    <Tip label="More note actions" side="bottom" align="end">
                      <DropdownMenuTrigger asChild>
                        <Button type="button" variant="ghost" size="icon" aria-label="More note actions">
                          <MoreHorizontal aria-hidden="true" />
                        </Button>
                      </DropdownMenuTrigger>
                    </Tip>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        onSelect={() => switchEditorMode(isPlaintext ? "markdown" : "plaintext")}
                      >
                        {isPlaintext ? "Return to formatted editor" : "Edit Markdown source"}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        onSelect={() => {
                          setResourcePicker(null);
                          filePickerRef.current?.();
                        }}
                      >
                        Upload a file
                      </DropdownMenuItem>
                      {onUseInChat ? (
                        <DropdownMenuItem
                          disabled={isLocalDraft && !draftHasContent}
                          onSelect={() => void sendActiveNoteToChat()}
                        >
                          Use in chat
                        </DropdownMenuItem>
                      ) : null}
                      <DropdownMenuSeparator />
                      <DropdownMenuItem variant="destructive" onSelect={() => setDeleteDialogOpen(true)}>
                        {isLocalDraft ? "Discard draft" : "Delete note"}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </>
              ) : null}
            </div>
          ) : null}

          {noteMessage ? <div className="notes-column shrink-0 py-2">{noteMessage}</div> : null}

          {activeNote ? (
            <div ref={scrollerRef} className="notes-scroll" onScroll={dismissFloatingTools}>
              <div className="notes-column flex min-h-full flex-col pt-3 md:pt-6">
                {showTitleInput ? (
                  // A textarea only so that a long name wraps. It is one line of text all the same.
                  <textarea
                    ref={titleRef}
                    className="notes-title-input"
                    rows={1}
                    value={activeNote.title}
                    placeholder="Add a title"
                    aria-label="Note title, optional"
                    onFocus={() => setTitleEditing(true)}
                    onBlur={() => {
                      setTitleEditing(false);
                      flushRecoveryNow();
                      void flushSave();
                    }}
                    onChange={(event) => {
                      const title = event.target.value.replace(/\s*\n\s*/g, " ");
                      setActiveNote((current) => (current ? { ...current, title } : current));
                      updateDraft({ title });
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || (event.key === "Tab" && !event.shiftKey)) {
                        event.preventDefault();
                        setTitleEditing(false);
                        if (draftRef.current?.editorMode === "markdown") {
                          editorApiRef.current?.focus();
                        } else {
                          bodyRef.current?.focus();
                        }
                      }
                    }}
                  />
                ) : null}

                <div className="flex min-h-(--control-in) flex-wrap items-center gap-x-3 text-caption text-muted-foreground">
                  {isLocalDraft ? null : (
                    <span>
                      Edited {relativeTime(noteContentUpdatedAt(activeNote))}
                      {/* On a phone the button beside it says so, and both fit on one line. */}
                      {isPlaintext && !isPhone ? " · Markdown source" : ""}
                    </span>
                  )}
                  {showTitleInput ? null : (
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      className="-mx-2 text-ink-secondary"
                      aria-label="Add a title"
                      onClick={() => setTitleEditing(true)}
                    >
                      Add title
                    </Button>
                  )}
                  {isPlaintext ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      className="-mr-2 ml-auto text-ink-secondary"
                      onClick={() => switchEditorMode("markdown", true)}
                    >
                      Return to formatted editor
                    </Button>
                  ) : null}
                </div>

                {isPlaintext ? (
                  <textarea
                    ref={bodyRef}
                    className="notes-body-input"
                    value={activeNote.body_markdown}
                    placeholder="Write in Markdown. Type / for blocks, or drop in images and videos."
                    aria-label="Note body"
                    onPaste={handleBodyPaste}
                    onChange={(event) => {
                      const body = event.target.value;
                      setActiveNote((current) =>
                        current ? { ...current, body_markdown: body } : current
                      );
                      updateDraft({ body });
                    }}
                    onKeyDown={handleBodyKeyDown}
                    onBlur={() => {
                      flushRecoveryNow();
                      void flushSave();
                    }}
                  />
                ) : (
                  <div
                    className="notes-md-shell"
                    onPasteCapture={handleMarkdownShellPaste}
                    onKeyDownCapture={handleMarkdownShellKeyDown}
                    onKeyDown={handleMarkdownShellTab}
                    onPointerDownCapture={dismissFloatingTools}
                  >
                    {activeNote.body_markdown.trim() === "" ? (
                      <p className="notes-editor-placeholder" aria-hidden="true">
                        Start writing. Type / for blocks, @ for Ultra resources.
                      </p>
                    ) : null}
                    <Suspense fallback={<NoteBodyShape label="Opening the editor" />}>
                      <LazyMarkdownNoteEditor
                        key={editorSessionKey}
                        defaultMarkdown={activeNote.body_markdown}
                        resourceUrl={resolveResourceUrl}
                        onMarkdownChange={handleMarkdownChange}
                        onBlur={handleEditorBlur}
                        onActiveStatesChange={handleActiveStates}
                        onSelectionAnchorChange={handleSelectionAnchor}
                        onCaretAnchorChange={handleCaretAnchor}
                        onMenuRequest={handleEditorMenuRequest}
                        onMenuTextChange={handleMenuTextChange}
                        onMenuKeyDown={handleRichMenuKeyDown}
                        bindApi={bindEditorApi}
                      />
                    </Suspense>
                  </div>
                )}
              </div>
            </div>
          ) : waitingForNote ? (
            <div className="notes-column pt-3 md:pt-6">
              <Skeleton className="mb-8 h-8 w-1/2" />
              {/* Before the list has answered, the list pane says what is being waited for. */}
              <NoteBodyShape label={noteLoading ? "Opening the note" : undefined} />
            </div>
          ) : openFailed && activeNoteId ? (
            <div className="notes-column pt-3 md:pt-6">
              {editorError === NOTE_GONE ? (
                <Problem title={NOTE_GONE.title} />
              ) : (
                <Problem
                  title={editorError?.title}
                  details={editorError?.details}
                  actions={
                    <Button type="button" variant="outline" onClick={() => void openNote(activeNoteId)}>
                      Try again
                    </Button>
                  }
                >
                  The note itself is not affected. Check your connection, then try again.
                </Problem>
              )}
            </div>
          ) : compact ? null : hasNotes === false ? (
            <NoNotesYet
              usableInChat={usableInChat}
              onNew={() => void startNewNote()}
              className="flex-1"
            />
          ) : (
            <EmptyState title="No note open" className="flex-1">
              {items.length > 0 ? "Choose one from the list, or start a new one." : null}
            </EmptyState>
          )}
        </FileUpload>
      </section>

      {activeNote && !isPlaintext && selectionAnchor && !linkOpen ? (
        <SelectionToolbar
          ref={selectionToolbarRef}
          anchor={selectionAnchor}
          active={editorActive}
          onAction={execEditorAction}
          onLink={openLink}
          onEscape={() => {
            editorApiRef.current?.focus();
            setSelectionAnchor(null);
          }}
          onLeave={() => setSelectionAnchor(null)}
        />
      ) : activeNote && !isPlaintext && editorActive.inTable && caretAnchor && tableAnchor && !linkOpen ? (
        <TableToolbar
          anchor={tableAnchor}
          onAction={execEditorAction}
          onLeave={() => setCaretAnchor(null)}
        />
      ) : null}

      {activeNote && linkOpen && linkAnchor ? (
        <LinkPopover
          anchor={linkAnchor}
          value={linkValue}
          linked={editorActive.link}
          onChange={setLinkValue}
          onApply={applyLink}
          onRemove={removeLink}
          onEscape={() => closeLink(true)}
          onLeave={() => closeLink(false)}
        />
      ) : null}

      {activeNote && slashOpen && slashAnchor ? (
        <SlashMenu
          anchor={slashAnchor}
          blocks={isPlaintext ? SLASH_BLOCKS : richSlashBlocks}
          index={slashIndex}
          query={slashQuery}
          onHighlight={setSlashIndex}
          onPick={insertSlashBlock}
          onEscape={closeSlashMenu}
          onLeave={closeSlashMenu}
        />
      ) : null}

      {activeNote && resourcePicker ? (
        <ResourcePicker
          anchor={resourcePicker.anchor ?? resourceButtonRef}
          query={resourceQuery}
          resources={resourceItems}
          loading={resourceLoading}
          error={resourceError}
          onQueryChange={(query) => {
            setResourceQuery(query);
            if (mentioning) editorApiRef.current?.replaceMenuText(`@${query}`);
          }}
          onRetry={() => setResourceRefreshKey((value) => value + 1)}
          onPick={insertResource}
          onUpload={() => {
            if (mentioning) editorApiRef.current?.replaceMenuText("");
            closeResourcePicker(false);
            filePickerRef.current?.();
          }}
          onEscape={() => closeResourcePicker(true)}
          onLeave={() => closeResourcePicker(false)}
        />
      ) : null}

      <AlertDialog open={deleteDialogOpen} onOpenChange={setDeleteDialogOpen}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{isLocalDraft ? "Discard this draft?" : "Delete this note?"}</AlertDialogTitle>
            <AlertDialogDescription>
              {isLocalDraft
                ? "It is not in your account yet. Its text goes for good."
                : "It leaves your account and this device. You can’t undo this."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{isLocalDraft ? "Keep draft" : "Keep note"}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => void deleteActiveNote()}>
              {isLocalDraft ? "Discard draft" : "Delete note"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

/* The shape of a paragraph, for a note or an editor that is still on its way. */
function NoteBodyShape({ label }: { label?: string }) {
  const lines = (
    <>
      <Skeleton className="h-3.5 w-full" />
      <Skeleton className="h-3.5 w-11/12" />
      <Skeleton className="h-3.5 w-full" />
      <Skeleton className="h-3.5 w-2/5" />
    </>
  );
  return label ? (
    <Loading label={label} className="gap-3">
      {lines}
    </Loading>
  ) : (
    <div className="grid gap-3">{lines}</div>
  );
}
