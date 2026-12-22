import { useEffect, useRef, useState } from "react";
import { Check, Plus } from "lucide-react";

import {
  Command,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  isDefinitiveNoteWriteReplayRejection,
  isDeterministicNoteWriteRejection,
  isNoteRevisionConflict,
  type ApiClient,
  type NoteDirectAppendReceipt,
  type NoteListItem,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";

/* eslint react-hooks/set-state-in-effect: "off" -- opening/query changes intentionally drive a remote Notes list. */

export type SelectedNoteChip = {
  note_id: string;
  title: string;
  revision: number;
};

const noteLabel = (note: Pick<NoteListItem, "title" | "snippet">): string => {
  const title = note.title.trim();
  if (title) return title;
  const firstLine = note.snippet
    .split("\n")
    .map((line) => line.replace(/^#{1,6}\s+/, "").replace(/[*_`~>]/g, "").trim())
    .find(Boolean);
  return firstLine?.slice(0, 72) || "Untitled";
};

/** How a note begins, without the marks that would format it. */
const noteBeginning = (snippet: string): string =>
  snippet
    .replace(/(^|\s)(?:#{1,6}|\[[ xX]\])(?=\s)/g, " ")
    .replace(/\*\*|==|~~|`/g, "")
    .replace(/\s+/g, " ")
    .trim();

const messageOf = (error: unknown): string | null =>
  error instanceof Error ? error.message : null;

const appendUniqueNotes = (
  current: readonly NoteListItem[],
  incoming: readonly NoteListItem[]
): NoteListItem[] => {
  const seen = new Set(current.map((note) => note.note_id));
  return [
    ...current,
    ...incoming.filter((note) => {
      if (seen.has(note.note_id)) return false;
      seen.add(note.note_id);
      return true;
    }),
  ];
};

/** A note on one line: its title, then how it begins. A phone puts them on two. */
function NoteWords({ note }: { note: NoteListItem }) {
  const snippet = noteBeginning(note.snippet);
  // An untitled note is already called by its first line.
  const beginning = snippet ? (note.title.trim() ? snippet : "") : "Empty note";
  return (
    <span className="flex min-w-0 flex-1 items-baseline gap-3 max-md:flex-col max-md:gap-0">
      <span className="max-w-full min-w-0 truncate md:max-w-3/5 md:shrink-0">{noteLabel(note)}</span>
      {beginning ? (
        <span className="max-w-full min-w-0 truncate text-caption text-muted-foreground">
          {beginning}
        </span>
      ) : null}
    </span>
  );
}

function NotesLoading() {
  return (
    <Loading label="Loading Notes…" className="gap-0 p-1">
      {["w-2/5", "w-3/5", "w-1/2"].map((width) => (
        <div key={width} className="flex min-h-(--control) items-center px-3">
          <Skeleton className={`h-3 ${width}`} />
        </div>
      ))}
    </Loading>
  );
}

function NoNotes({ query }: { query: string }) {
  return (
    <p className="px-4 py-3 text-body text-muted-foreground">
      {query.trim() ? "No matching Notes." : "You have no Notes yet."}
    </p>
  );
}

function LoadMoreNotes({ loading, onLoad }: { loading: boolean; onLoad: () => void }) {
  return (
    <div className="flex justify-center p-1">
      <Button type="button" variant="ghost" disabled={loading} onClick={onLoad}>
        {loading ? "Loading…" : "Load more"}
      </Button>
    </div>
  );
}

export function NoteContextPicker({
  apiClient,
  open,
  selectedNoteIds,
  onOpenChange,
  onSelect,
  onReturnFocus,
}: {
  apiClient: ApiClient;
  open: boolean;
  selectedNoteIds: readonly string[];
  onOpenChange: (open: boolean) => void;
  onSelect: (note: SelectedNoteChip) => void;
  /** The menu this opens from is closed by then, so the dialog has no button to give focus back to. */
  onReturnFocus: () => void;
}) {
  const [query, setQuery] = useState("");
  const [notes, setNotes] = useState<NoteListItem[]>([]);
  const [nextOffset, setNextOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const generationRef = useRef(0);
  const selected = new Set(selectedNoteIds);

  useEffect(() => {
    if (!open) return;
    const generation = ++generationRef.current;
    setLoading(true);
    setError(null);
    const timer = window.setTimeout(() => {
      void apiClient
        .listNotes({
          query: query.trim() || undefined,
          sort: query.trim() ? undefined : "recent",
          limit: 20,
          offset: 0,
        })
        .then((page) => {
          if (generation !== generationRef.current) return;
          const consumed = page.notes.length;
          setNotes(appendUniqueNotes([], page.notes));
          setNextOffset(consumed);
          setHasMore(consumed > 0 && consumed < page.total_count);
          setLoading(false);
        })
        .catch((requestError: unknown) => {
          if (generation !== generationRef.current) return;
          setError(requestError instanceof Error ? requestError.message : "Couldn’t load Notes.");
          setLoading(false);
        });
    }, query ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [apiClient, open, query, refreshKey]);

  const loadMore = async (): Promise<void> => {
    if (loadingMore || !hasMore) return;
    const generation = generationRef.current;
    setLoadingMore(true);
    try {
      const page = await apiClient.listNotes({
        query: query.trim() || undefined,
        sort: query.trim() ? undefined : "recent",
        limit: 20,
        offset: nextOffset,
      });
      if (generation === generationRef.current) {
        const consumed = nextOffset + page.notes.length;
        setNotes((current) => appendUniqueNotes(current, page.notes));
        setNextOffset(consumed);
        setHasMore(page.notes.length > 0 && consumed < page.total_count);
      }
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Couldn’t load more Notes.");
    } finally {
      setLoadingMore(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        onOpenChange(nextOpen);
        if (!nextOpen) setQuery("");
      }}
    >
      <DialogContent
        className="gap-0 overflow-hidden p-0 max-md:p-0"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          onReturnFocus();
        }}
      >
        <DialogHeader className="px-4 pt-5 pr-16 pb-4 max-md:pt-4 max-md:pr-14">
          <DialogTitle>Use a note</DialogTitle>
          <DialogDescription>
            Ultra can read it for this message. Content used in chat becomes part of this conversation.
          </DialogDescription>
        </DialogHeader>
        <Command shouldFilter={false} className="rounded-none border-t bg-transparent">
          <CommandInput
            value={query}
            onValueChange={setQuery}
            placeholder="Search Notes"
            aria-label="Search Notes to use"
          />
          <CommandList className="max-h-[min(22rem,55vh)]">
            {loading ? (
              <NotesLoading />
            ) : error ? (
              <Problem
                className="p-4"
                title="Notes did not load."
                details={error}
                actions={
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => setRefreshKey((value) => value + 1)}
                  >
                    Try again
                  </Button>
                }
              />
            ) : notes.length === 0 ? (
              <NoNotes query={query} />
            ) : (
              <>
                <CommandGroup heading={query.trim() ? "Results" : "Recent"}>
                  {notes.map((note) => {
                    const isSelected = selected.has(note.note_id);
                    const selectionFull = selected.size >= 8 && !isSelected;
                    return (
                      <CommandItem
                        key={note.note_id}
                        value={note.note_id}
                        disabled={isSelected || selectionFull}
                        onSelect={() => {
                          onSelect({
                            note_id: note.note_id,
                            title: noteLabel(note),
                            revision: note.revision,
                          });
                          onOpenChange(false);
                          setQuery("");
                        }}
                      >
                        <NoteWords note={note} />
                        {isSelected ? (
                          <Check className="size-4 shrink-0" aria-label="Already added" />
                        ) : null}
                      </CommandItem>
                    );
                  })}
                </CommandGroup>
                {hasMore ? (
                  <LoadMoreNotes loading={loadingMore} onLoad={() => void loadMore()} />
                ) : null}
              </>
            )}
          </CommandList>
          {selected.size >= 8 ? (
            <p className="border-t px-4 py-3 text-small text-ink-secondary" role="status">
              Eight Notes are attached. Remove one before adding another.
            </p>
          ) : null}
        </Command>
      </DialogContent>
    </Dialog>
  );
}

export type NoteSelectionCapture = {
  text: string;
  idempotencyKey: string;
  attempt?: {
    note_id: string;
    note_title: string;
    expected_revision: number;
    idempotency_key: string;
    /**
     * `pending` and `uncertain` both require an exact replay before this
     * attempt can be forgotten. `rejected` is a typed 4xx that proves no
     * append committed, so Discard can remain local.
     */
    status?: "pending" | "uncertain" | "rejected";
  };
};

const appendAttemptKey = (
  captureKey: string,
  noteId: string,
  revision: number
): string => {
  const value = `${captureKey}\u0000${noteId}\u0000${revision}`;
  let first = 0x811c9dc5;
  let second = 0x9e3779b9;
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    first = Math.imul(first ^ code, 0x01000193);
    second = Math.imul(second ^ code, 0x85ebca6b);
  }
  return `note-capture:${(first >>> 0).toString(36)}:${(second >>> 0).toString(36)}:${revision.toString(36)}`;
};

type AddProblem = { title: string; next?: string; details?: string | null };

/** Nothing proves what became of the write. The same key makes trying again safe. */
const uncertainAdd = (title: string, details?: string | null): AddProblem => ({
  title,
  next: "Try again to find out. It cannot be added twice.",
  details,
});

export function AddSelectionToNoteDialog({
  apiClient,
  open,
  capture,
  onOpenChange,
  onAttemptChange,
  onDiscardAttempt,
  onAdded,
  onNewNote,
  onReturnFocus,
}: {
  apiClient: ApiClient;
  open: boolean;
  capture: NoteSelectionCapture | null;
  onOpenChange: (open: boolean) => void;
  onAttemptChange: (
    attempt: NonNullable<NoteSelectionCapture["attempt"]>
  ) => boolean | void;
  onDiscardAttempt: () => void | Promise<void>;
  onAdded: (
    receipt: NoteDirectAppendReceipt,
    attempt: NonNullable<NoteSelectionCapture["attempt"]>
  ) => void;
  onNewNote: (text: string) => void;
  /** The button over the selection went with the selection, so it cannot take focus back. */
  onReturnFocus: () => void;
}) {
  const [query, setQuery] = useState("");
  const [notes, setNotes] = useState<NoteListItem[]>([]);
  const [nextOffset, setNextOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [problem, setProblem] = useState<AddProblem | null>(null);
  const [failedTarget, setFailedTarget] = useState<NoteListItem | null>(null);
  const [revisionConflict, setRevisionConflict] = useState(false);
  const [savingNoteId, setSavingNoteId] = useState<string | null>(null);
  const generationRef = useRef(0);
  const dialogInitializedRef = useRef(false);
  const writeInFlightRef = useRef(false);

  useEffect(() => {
    if (!open) {
      dialogInitializedRef.current = false;
      return;
    }
    if (!capture || dialogInitializedRef.current) return;
    dialogInitializedRef.current = true;
    setFailedTarget(null);
    setRevisionConflict(false);
    if (capture.attempt) {
      setFailedTarget({
        note_id: capture.attempt.note_id,
        title: capture.attempt.note_title,
        snippet: "",
        pinned: false,
        revision: capture.attempt.expected_revision,
        updated_at: "",
      });
      const name = capture.attempt.note_title || "Untitled";
      setProblem(
        capture.attempt.status === "rejected"
          ? {
              title: `The selection was not added to “${name}”.`,
              next: "Press Discard to choose another note.",
            }
          : uncertainAdd(`Your selection may already be in “${name}”`)
      );
    } else {
      setProblem(null);
    }
  }, [capture, open]);

  useEffect(() => {
    if (!open) return;
    const generation = ++generationRef.current;
    if (capture?.attempt) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setProblem(null);
    // The query shown in the input and the targets shown below it must always
    // describe the same completed request. Never leave prior-query rows
    // clickable while a new search is pending or after it fails.
    setNotes([]);
    setNextOffset(0);
    setHasMore(false);
    const handle = window.setTimeout(() => {
      void apiClient
        .listNotes({
          query: query.trim() || undefined,
          sort: query.trim() ? undefined : "recent",
          limit: 20,
          offset: 0,
        })
        .then((page) => {
          if (generation !== generationRef.current) return;
          const consumed = page.notes.length;
          setNotes(appendUniqueNotes([], page.notes));
          setNextOffset(consumed);
          setHasMore(consumed > 0 && consumed < page.total_count);
          setLoading(false);
        })
        .catch((requestError: unknown) => {
          if (generation !== generationRef.current) return;
          setNotes([]);
          setNextOffset(0);
          setHasMore(false);
          setProblem({ title: "Your Notes did not load.", details: messageOf(requestError) });
          setLoading(false);
        });
    }, query ? 180 : 0);
    return () => window.clearTimeout(handle);
  }, [apiClient, capture?.attempt, open, query]);

  const commit = async (target: NoteListItem, forceFreshAttempt = false): Promise<void> => {
    if (!capture || writeInFlightRef.current) return;
    const existingAttempt = forceFreshAttempt ? undefined : capture.attempt;
    const replayingUncertainAttempt = existingAttempt?.status === "uncertain";
    if (capture.attempt && capture.attempt.note_id !== target.note_id) {
      return;
    }
    const attempt =
      existingAttempt && existingAttempt.note_id === target.note_id
        ? existingAttempt
        : {
            note_id: target.note_id,
            note_title: noteLabel(target),
            expected_revision: target.revision,
            idempotency_key: appendAttemptKey(
              capture.idempotencyKey,
              target.note_id,
              target.revision
            ),
            status: "pending" as const,
          };
    const pendingAttempt = { ...attempt, status: "pending" as const };
    if (onAttemptChange(pendingAttempt) === false) {
      setFailedTarget(target);
      setProblem({
        title: "This browser can’t keep your selection if the page reloads",
        next: "Keep it as a new note instead.",
      });
      return;
    }
    writeInFlightRef.current = true;
    setSavingNoteId(target.note_id);
    setFailedTarget(null);
    setRevisionConflict(false);
    setProblem(null);
    try {
      const receipt = await apiClient.appendToNote(
        attempt.note_id,
        { body_markdown: capture.text, expected_revision: attempt.expected_revision },
        attempt.idempotency_key
      );
      onAdded(receipt, pendingAttempt);
    } catch (requestError) {
      if (isNoteRevisionConflict(requestError)) {
        onAttemptChange({ ...attempt, status: "rejected" });
        try {
          const latest = await apiClient.getNote(target.note_id);
          const current = {
            ...target,
            title: latest.title,
            snippet: latest.body_markdown.slice(0, 300),
            pinned: latest.pinned,
            revision: latest.revision,
            content_updated_at: latest.content_updated_at,
            updated_at: latest.updated_at,
          };
          setFailedTarget(current);
          setRevisionConflict(true);
          setProblem({
            title: `“${noteLabel(current)}” changed since the list loaded.`,
            next: "Check that it is still the right Note.",
          });
        } catch {
          setFailedTarget(target);
          setRevisionConflict(true);
          setProblem({
            title: `“${noteLabel(target)}” changed, and the latest version did not load.`,
            next: "Your selection is still here.",
          });
        }
      } else {
        const definitelyRejected = replayingUncertainAttempt
          ? isDefinitiveNoteWriteReplayRejection(requestError, "append")
          : isDeterministicNoteWriteRejection(requestError);
        onAttemptChange({
          ...attempt,
          status: definitelyRejected ? "rejected" : "uncertain",
        });
        setFailedTarget(target);
        const details = messageOf(requestError);
        setProblem(
          definitelyRejected
            ? { title: `The selection was not added to “${noteLabel(target)}”.`, details }
            : uncertainAdd(`Ultra can’t tell whether “${noteLabel(target)}” got the selection.`, details)
        );
      }
    } finally {
      writeInFlightRef.current = false;
      setSavingNoteId(null);
    }
  };

  const discardAttempt = async (): Promise<void> => {
    const attempt = capture?.attempt;
    if (!capture || !attempt || writeInFlightRef.current) return;
    writeInFlightRef.current = true;
    setSavingNoteId(attempt.note_id);
    setProblem(null);
    try {
      await onDiscardAttempt();
      setFailedTarget(null);
      setRevisionConflict(false);
    } catch (requestError) {
      setFailedTarget({
        note_id: attempt.note_id,
        title: attempt.note_title,
        snippet: "",
        pinned: false,
        revision: attempt.expected_revision,
        updated_at: "",
      });
      setProblem({
        title: "Couldn’t discard this",
        next: "Your selection is still here. Discard it again, or try again to add it.",
        details: messageOf(requestError),
      });
    } finally {
      writeInFlightRef.current = false;
      setSavingNoteId(null);
    }
  };

  const loadMore = async (): Promise<void> => {
    if (loadingMore || !hasMore) return;
    const generation = generationRef.current;
    setLoadingMore(true);
    try {
      const page = await apiClient.listNotes({
        query: query.trim() || undefined,
        sort: query.trim() ? undefined : "recent",
        limit: 20,
        offset: nextOffset,
      });
      if (generation === generationRef.current) {
        const consumed = nextOffset + page.notes.length;
        setNotes((current) => appendUniqueNotes(current, page.notes));
        setNextOffset(consumed);
        setHasMore(page.notes.length > 0 && consumed < page.total_count);
      }
    } catch (requestError) {
      setProblem({ title: "The next Notes did not load.", details: messageOf(requestError) });
    } finally {
      setLoadingMore(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        onOpenChange(nextOpen);
        if (!nextOpen) setQuery("");
      }}
    >
      <DialogContent
        className="gap-0 overflow-hidden p-0 max-md:p-0"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          onReturnFocus();
        }}
      >
        <DialogHeader className="px-4 pt-5 pr-16 pb-4 max-md:pt-4 max-md:pr-14">
          <DialogTitle>Add to note</DialogTitle>
          <DialogDescription>Choose where to keep this exact selection.</DialogDescription>
        </DialogHeader>
        {capture ? (
          <blockquote className="mx-4 mb-4 rounded-row bg-sunk px-3 py-2 text-small text-ink-secondary">
            <p className="line-clamp-3 whitespace-pre-wrap [overflow-wrap:anywhere]">{capture.text}</p>
          </blockquote>
        ) : null}
        {problem ? (
          <Problem
            className="px-4 pb-4"
            title={problem.title}
            details={problem.details}
            actions={
              failedTarget ? (
                <>
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => {
                      void commit(failedTarget, revisionConflict);
                    }}
                  >
                    {revisionConflict ? "Add to the latest version" : "Try again"}
                  </Button>
                  {capture?.attempt ? (
                    <Button
                      type="button"
                      variant="ghost"
                      disabled={savingNoteId !== null}
                      onClick={() => void discardAttempt()}
                    >
                      {savingNoteId !== null ? "Discarding…" : "Discard"}
                    </Button>
                  ) : null}
                </>
              ) : undefined
            }
          >
            {problem.next}
          </Problem>
        ) : null}
        {savingNoteId && !problem ? (
          <p className="px-4 pb-4 text-body text-ink-secondary" role="status">
            Adding to {capture?.attempt?.note_title || "Note"}…
          </p>
        ) : null}
        {!capture?.attempt ? (
          <Command shouldFilter={false} className="rounded-none border-t bg-transparent">
            <CommandInput
              value={query}
              onValueChange={setQuery}
              placeholder="Search Notes"
              aria-label="Search Notes to add to"
            />
            <CommandList className="max-h-[min(22rem,48vh)]">
              <CommandGroup>
                <CommandItem
                  value="__new_note__"
                  onSelect={() => {
                    if (!capture) return;
                    onNewNote(capture.text);
                    onOpenChange(false);
                  }}
                >
                  <Plus className="size-4 text-ink-secondary" aria-hidden="true" />
                  New note
                </CommandItem>
              </CommandGroup>
              {loading ? (
                <NotesLoading />
              ) : notes.length === 0 ? (
                problem ? null : <NoNotes query={query} />
              ) : (
                <>
                  <CommandGroup heading={query.trim() ? "Results" : "Recent"}>
                    {notes.map((note) => (
                      <CommandItem
                        key={note.note_id}
                        value={note.note_id}
                        disabled={savingNoteId !== null}
                        onSelect={() => {
                          void commit(note);
                        }}
                      >
                        <NoteWords note={note} />
                      </CommandItem>
                    ))}
                  </CommandGroup>
                  {hasMore ? (
                    <LoadMoreNotes loading={loadingMore} onLoad={() => void loadMore()} />
                  ) : null}
                </>
              )}
            </CommandList>
          </Command>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
