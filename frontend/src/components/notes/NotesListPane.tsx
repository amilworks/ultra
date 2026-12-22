import { useRef } from "react";
import { ChevronLeft, Pin, Plus } from "lucide-react";

import { ScreenHeader, ScreenToolbar } from "@/components/layout/ScreenHeader";
import { relativeTime, listSnippet, listTitle, noteContentUpdatedAt } from "@/components/notes/noteText";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { SearchField } from "@/components/ui/field";
import { ListRow } from "@/components/ui/list-row";
import { Loading } from "@/components/ui/loading";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import type { NoteListItem } from "@/lib/api";

const READING_RULE = "Ultra reads a note only when you use it or ask it to search.";

export function NoNotesYet({
  usableInChat,
  onNew,
  className,
}: {
  usableInChat: boolean;
  onNew: () => void;
  className?: string;
}) {
  return (
    <EmptyState
      title="No notes yet"
      className={className}
      action={
        <Button type="button" variant="outline" onClick={onNew}>
          <Plus aria-hidden="true" />
          New note
        </Button>
      }
    >
      {usableInChat ? READING_RULE : null}
    </EmptyState>
  );
}

/* The list pane. The title is on the gutter and the rows' words line up under it, so a row's fill reaches
   12 further out on each side. */
export function NotesListPane({
  items,
  loading,
  loadingMore,
  hasMore,
  error,
  moreError,
  hasNotes,
  onlyPane,
  currentNoteId,
  lastOpenNoteId = null,
  query,
  usableInChat,
  onQueryChange,
  onOpen,
  onNew,
  onBack,
  onRetry,
  onLoadMore,
}: {
  items: readonly NoteListItem[];
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  error: string | null;
  moreError: string | null;
  /** Whether the account holds any note at all. Null until the first answer. */
  hasNotes: boolean | null;
  /** There is no note beside the list, so an empty account is said here. */
  onlyPane: boolean;
  currentNoteId: string | null;
  /** The row to go on from when a note that covered the list is closed. */
  lastOpenNoteId?: string | null;
  query: string;
  usableInChat: boolean;
  onQueryChange: (query: string) => void;
  onOpen: (noteId: string) => void;
  onNew: () => void;
  /** Given while a note covers the list: a phone's top bar then leads back here. */
  onBack?: () => void;
  onRetry: () => void;
  onLoadMore: () => void;
}) {
  const searchRef = useRef<HTMLInputElement | null>(null);
  const searching = query.trim().length > 0;
  const clearSearch = () => {
    onQueryChange("");
    searchRef.current?.focus();
  };
  // One New note at a time: with no notes it is in the empty state. If the list could not be read,
  // writing is still possible, so it stays here.
  const offersNew = hasNotes === true || (hasNotes === null && Boolean(error));

  return (
    <aside className="notes-list" aria-label="Notes list">
      <ScreenHeader
        title="Notes"
        className="px-(--gutter) lg:pr-5"
        actions={
          offersNew ? (
            <Button type="button" variant="outline" onClick={onNew}>
              <Plus aria-hidden="true" />
              New note
            </Button>
          ) : null
        }
        phoneAction={
          offersNew ? (
            <Button type="button" variant="ghost" size="icon-lg" aria-label="New note" onClick={onNew}>
              <Plus aria-hidden="true" />
            </Button>
          ) : null
        }
        phoneLeading={
          onBack ? (
            <Button type="button" variant="ghost" size="icon-lg" aria-label="Back to notes" data-notes-back="" onClick={onBack}>
              <ChevronLeft aria-hidden="true" />
            </Button>
          ) : null
        }
      />
      <ScreenToolbar className="px-(--gutter) max-md:pt-3 lg:pr-5">
        <SearchField
          ref={searchRef}
          className="flex-1"
          value={query}
          placeholder="Search notes"
          aria-label="Search notes"
          onChange={(event) => onQueryChange(event.target.value)}
          onClear={clearSearch}
        />
      </ScreenToolbar>

      <div className="mt-3 flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto px-1 pb-3 md:px-5">
        {loading ? (
          <Loading label={searching ? "Searching your notes" : "Loading your notes"} className="gap-0.5 px-3">
            {["w-3/5", "w-2/5", "w-1/2", "w-2/3"].map((width) => (
              <div key={width} className="flex h-(--control-lg) flex-col justify-center gap-2">
                <Skeleton className={`h-3.5 ${width}`} />
                <Skeleton className="h-3 w-4/5" />
              </div>
            ))}
          </Loading>
        ) : error ? (
          <Problem
            className="px-3 py-2"
            title={searching ? "Ultra couldn’t search your notes" : "Ultra couldn’t load your notes"}
            details={error}
            actions={
              <Button type="button" variant="outline" onClick={onRetry}>
                Try again
              </Button>
            }
          >
            Nothing is lost. Check your connection, then try again.
          </Problem>
        ) : items.length === 0 ? (
          searching ? (
            <EmptyState
              title={`Nothing matches “${query.trim()}”`}
              className="[overflow-wrap:anywhere]"
              action={
                <Button type="button" variant="outline" onClick={clearSearch}>
                  Clear search
                </Button>
              }
            >
              Check the spelling, or try a word from the note.
            </EmptyState>
          ) : onlyPane ? (
            <NoNotesYet usableInChat={usableInChat} onNew={onNew} className="flex-1" />
          ) : null
        ) : (
          <>
            {items.map((item) => {
              const title = listTitle(item);
              const when = relativeTime(noteContentUpdatedAt(item));
              return (
                <ListRow
                  key={item.note_id}
                  title={title}
                  end={
                    item.pinned ? (
                      <>
                        <Pin aria-hidden="true" className="mr-1 inline size-3 align-[-0.125em]" />
                        {when}
                      </>
                    ) : (
                      when
                    )
                  }
                  current={item.note_id === currentNoteId}
                  className="shrink-0 select-none"
                  data-last-open={item.note_id === lastOpenNoteId ? "" : undefined}
                  aria-label={`${item.pinned ? "Pinned, " : ""}${title}, ${when}`}
                  onClick={() => onOpen(item.note_id)}
                >
                  {listSnippet(item)}
                </ListRow>
              );
            })}
            {hasMore ? (
              moreError ? (
                <Problem
                  className="px-3 py-2"
                  title="Ultra couldn’t load more notes"
                  details={moreError}
                  actions={
                    <Button type="button" variant="outline" onClick={onLoadMore}>
                      Try again
                    </Button>
                  }
                />
              ) : (
                <Button
                  type="button"
                  variant="ghost"
                  className="mt-2 self-start text-ink-secondary"
                  disabled={loadingMore}
                  onClick={onLoadMore}
                >
                  {loadingMore ? "Loading…" : "Load more"}
                </Button>
              )
            ) : null}
          </>
        )}
      </div>

      <div className="flex shrink-0 items-center justify-between gap-2 px-(--gutter) pb-5 text-caption text-muted-foreground max-md:pb-3 lg:pr-5">
        <p>Kept in your Ultra account</p>
        <Popover>
          <PopoverTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              className="-mr-2 text-muted-foreground"
              aria-label="Details about where notes are kept"
            >
              Details
            </Button>
          </PopoverTrigger>
          <PopoverContent
            side="top"
            align="end"
            aria-label="Where notes are kept"
            className="grid gap-2 text-ink-secondary"
          >
            <p>
              Edits that have not reached your account also stay on this device for up to 30 days. They are
              cleared when you sign out.
            </p>
            <p>{usableInChat ? READING_RULE : "Using Notes in chat is currently unavailable."}</p>
          </PopoverContent>
        </Popover>
      </div>
    </aside>
  );
}
