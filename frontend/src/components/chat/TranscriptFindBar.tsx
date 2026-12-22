import { forwardRef } from "react";
import { ChevronDown, ChevronUp, Search, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";

type TranscriptFindBarProps = {
  query: string;
  matchCount: number;
  /** Zero-based; rendered one-based. */
  currentIndex: number;
  onQueryChange: (value: string) => void;
  onNext: () => void;
  onPrevious: () => void;
  onClose: () => void;
};

/**
 * The ⌘F bar for find-within-conversation. Presentational — matching,
 * navigation and highlighting live in App, which owns the message data.
 *
 * The ref exposes the input so ⌘F can focus-and-select it — pressing ⌘F with
 * the bar already open re-selects the query, matching browser find.
 */
export const TranscriptFindBar = forwardRef<HTMLInputElement, TranscriptFindBarProps>(
  function TranscriptFindBar(
    { query, matchCount, currentIndex, onQueryChange, onNext, onPrevious, onClose },
    inputRef
  ) {
    return (
      <div
        className="chat-find-bar"
        role="search"
        aria-label="Find in conversation"
        /* On the container, not the input: Escape must close the bar from the
           chevrons and close button too (keydown bubbles here). Enter is only
           honoured from the input — from a button it would run onNext while
           the button's own click ran something else. */
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) {
            return;
          }
          if (event.key === "Escape") {
            event.preventDefault();
            onClose();
            return;
          }
          if (event.key === "Enter" && event.target instanceof HTMLInputElement) {
            event.preventDefault();
            if (event.shiftKey) {
              onPrevious();
            } else {
              onNext();
            }
          }
        }}
      >
        <Search className="chat-find-icon size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          placeholder="Find in conversation"
          aria-label="Find in conversation"
          spellCheck={false}
          autoComplete="off"
          onChange={(event) => onQueryChange(event.target.value)}
        />
        {/* Mounted unconditionally: a live region inserted WITH its content is
            not reliably announced — it must exist before its first update. */}
        <span className="chat-find-count" aria-live="polite">
          {query.trim()
            ? matchCount > 0
              ? `${currentIndex + 1} of ${matchCount}`
              : "Not found"
            : ""}
        </span>
        <Tip label="Previous" side="bottom">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Previous match"
            disabled={matchCount === 0}
            onClick={onPrevious}
          >
            <ChevronUp aria-hidden="true" />
          </Button>
        </Tip>
        <Tip label="Next" side="bottom">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Next match"
            disabled={matchCount === 0}
            onClick={onNext}
          >
            <ChevronDown aria-hidden="true" />
          </Button>
        </Tip>
        <Tip label="Close" side="bottom">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Close find"
            onClick={onClose}
          >
            <X aria-hidden="true" />
          </Button>
        </Tip>
      </div>
    );
  }
);
