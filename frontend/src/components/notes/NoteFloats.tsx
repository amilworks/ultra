/* What floats over a note: the block menu, the bar over a selection, the table's own bar, the link field
   and the resource picker. All of them are the shared Popover, opened at a place in the text.

   The writer keeps the caret. The two bars and the block menu do not take focus when they open, and a press
   on them is caught before the editor could lose its selection. Tab walks from a selection into its bar.
   Escape, or Tab past either end, walks back. The link field and the picker are typed into, so they take focus and the page hands it
   back. */

import { useEffect, useMemo, useRef, type ComponentProps, type MouseEvent, type ReactNode, type Ref } from "react";
import { Bold, Code, Highlighter, Italic, Link as LinkIcon } from "lucide-react";

import { usePhoneForm } from "@/components/layout/ScreenHeader";
import type {
  NotesActiveStates,
  NotesEditorAction,
  NotesEditorAnchor,
} from "@/components/notes/MarkdownNoteEditor";
import { relativeTime } from "@/components/notes/noteText";
import type { SlashBlock } from "@/components/notes/slashBlocks";
import { Button } from "@/components/ui/button";
import { SearchField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { ListRow } from "@/components/ui/list-row";
import { Loading } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Tip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { ResourceRecord } from "@/types";

type Place = { getBoundingClientRect: () => DOMRect };

const keepEditorFocus = (event: MouseEvent) => event.preventDefault();

function AnchoredPopover({
  anchor,
  onEscape,
  onLeave,
  takesFocus = false,
  className,
  ...props
}: Omit<ComponentProps<typeof PopoverContent>, "onEscapeKeyDown"> & {
  /** A place in the text, or the control that opened it. */
  anchor: NotesEditorAnchor | { current: HTMLElement | null };
  onEscape: () => void;
  /** A press somewhere else, or focus going there. */
  onLeave: () => void;
  takesFocus?: boolean;
}) {
  const place = useMemo<{ current: Place | null }>(
    () =>
      "current" in anchor
        ? anchor
        : {
            current: {
              getBoundingClientRect: () =>
                new DOMRect(anchor.left, anchor.top, 0, anchor.bottom - anchor.top),
            },
          },
    [anchor]
  );
  return (
    <Popover open onOpenChange={(open) => (open ? undefined : onLeave())}>
      <PopoverAnchor virtualRef={place as { current: Place }} />
      <PopoverContent
        align="start"
        sideOffset={8}
        collisionPadding={8}
        className={cn("max-w-[calc(100vw-1rem)]", className)}
        onOpenAutoFocus={takesFocus ? undefined : (event) => event.preventDefault()}
        onFocusOutside={takesFocus ? undefined : (event) => event.preventDefault()}
        // Radix settles Escape before the editor or the page sees it, so what Escape means is said here.
        onEscapeKeyDown={(event) => {
          event.preventDefault();
          onEscape();
        }}
        {...props}
      />
    </Popover>
  );
}

export function SlashMenu({
  anchor,
  blocks,
  index,
  query,
  onHighlight,
  onPick,
  onEscape,
  onLeave,
}: {
  anchor: NotesEditorAnchor;
  blocks: readonly SlashBlock[];
  index: number;
  query: string;
  onHighlight: (index: number) => void;
  onPick: (block: SlashBlock) => void;
  onEscape: () => void;
  onLeave: () => void;
}) {
  const highlightedRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    highlightedRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [index, blocks]);
  return (
    <AnchoredPopover
      anchor={anchor}
      onEscape={onEscape}
      onLeave={onLeave}
      role="presentation"
      className="max-h-[min(24rem,var(--radix-popover-content-available-height))] w-64 overflow-y-auto p-1"
      onMouseDown={keepEditorFocus}
    >
      <p className="px-3 pt-2 pb-1 text-caption font-medium text-muted-foreground">
        {query ? `Insert /${query}` : "Insert a block"}
      </p>
      <div role="listbox" aria-label="Insert block">
        {blocks.map((block, position) => (
          <div
            key={block.id}
            ref={position === index ? highlightedRef : undefined}
            role="option"
            aria-selected={position === index}
            className="flex min-h-(--control) cursor-default scroll-my-1 items-center gap-2 rounded-row px-3 py-1 text-body select-none aria-selected:bg-(--fill-2)"
            onMouseMove={() => (position === index ? undefined : onHighlight(position))}
            onClick={() => onPick(block)}
          >
            {block.label}
            {block.hint ? (
              <span aria-hidden="true" className="ml-auto font-mono text-caption text-ink-secondary">
                {block.hint}
              </span>
            ) : null}
          </div>
        ))}
      </div>
    </AnchoredPopover>
  );
}

function FloatingToolbar({
  label,
  children,
  className,
  ...props
}: ComponentProps<typeof AnchoredPopover> & { label: string; children: ReactNode }) {
  return (
    <AnchoredPopover
      side="top"
      role="toolbar"
      aria-label={label}
      className={cn("flex w-auto gap-0.5 p-1", className)}
      onMouseDown={keepEditorFocus}
      {...props}
    >
      {children}
    </AnchoredPopover>
  );
}

const FORMATS = [
  { action: "bold", label: "Bold", shortcut: "⌘B", icon: Bold },
  { action: "italic", label: "Italic", shortcut: "⌘I", icon: Italic },
  { action: "highlight", label: "Highlight", shortcut: "⌘⇧H", icon: Highlighter },
  { action: "code", label: "Inline code", shortcut: "⌘E", icon: Code },
] as const;

export function SelectionToolbar({
  ref,
  anchor,
  active,
  onAction,
  onLink,
  onEscape,
  onLeave,
}: {
  ref?: Ref<HTMLDivElement>;
  anchor: NotesEditorAnchor;
  active: NotesActiveStates;
  onAction: (action: NotesEditorAction) => void;
  onLink: () => void;
  onEscape: () => void;
  onLeave: () => void;
}) {
  const size = usePhoneForm() ? "icon" : "icon-sm";
  return (
    <FloatingToolbar
      ref={ref}
      label="Text formatting"
      align="center"
      anchor={anchor}
      onEscape={onEscape}
      onLeave={onLeave}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) onLeave();
      }}
      // A button's tip takes the first Escape for itself. One press is enough to be back in the text.
      // The popover would send Tab round from the last button to the first, with no way out.
      onKeyDown={(event) => {
        const buttons = event.currentTarget.querySelectorAll("button");
        const end = buttons[event.shiftKey ? 0 : buttons.length - 1];
        const pastTheEnd = event.key === "Tab" && document.activeElement === end;
        if (pastTheEnd) event.preventDefault();
        if (pastTheEnd || event.key === "Escape") onEscape();
      }}
    >
      {FORMATS.map(({ action, label, shortcut, icon: Icon }) => (
        <Tip key={action} label={label} shortcut={shortcut}>
          <Button
            type="button"
            variant="ghost"
            size={size}
            aria-label={label}
            aria-pressed={active[action]}
            onClick={() => onAction(action)}
          >
            <Icon aria-hidden="true" />
          </Button>
        </Tip>
      ))}
      <Tip label="Link" shortcut="⌘K">
        <Button
          type="button"
          variant="ghost"
          size={size}
          aria-label="Link"
          aria-pressed={active.link}
          onClick={onLink}
        >
          <LinkIcon aria-hidden="true" />
        </Button>
      </Tip>
    </FloatingToolbar>
  );
}

const TABLE_ACTIONS = [
  { action: "rowBelow", label: "Add row" },
  { action: "rowDelete", label: "Delete row" },
  { action: "colRight", label: "Add column" },
  { action: "colDelete", label: "Delete column" },
  { action: "tableDelete", label: "Delete table" },
] as const;

export function TableToolbar({
  anchor,
  onAction,
  onLeave,
}: {
  anchor: NotesEditorAnchor;
  onAction: (action: NotesEditorAction) => void;
  onLeave: () => void;
}) {
  const size = usePhoneForm() ? "default" : "sm";
  return (
    <FloatingToolbar
      label="Table actions"
      className="flex-wrap"
      anchor={anchor}
      onEscape={onLeave}
      onLeave={onLeave}
    >
      {TABLE_ACTIONS.map(({ action, label }) => (
        <Button key={action} type="button" variant="ghost" size={size} onClick={() => onAction(action)}>
          {label}
        </Button>
      ))}
    </FloatingToolbar>
  );
}

export function LinkPopover({
  anchor,
  value,
  linked,
  onChange,
  onApply,
  onRemove,
  onEscape,
  onLeave,
}: {
  anchor: NotesEditorAnchor;
  value: string;
  linked: boolean;
  onChange: (value: string) => void;
  onApply: () => void;
  onRemove: () => void;
  onEscape: () => void;
  onLeave: () => void;
}) {
  return (
    <AnchoredPopover
      anchor={anchor}
      takesFocus
      aria-label="Link"
      className="w-96 p-2"
      onEscape={onEscape}
      onLeave={onLeave}
    >
      <form
        className="flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          onApply();
        }}
      >
        <Input
          type="text"
          inputMode="url"
          autoCapitalize="none"
          autoCorrect="off"
          spellCheck={false}
          value={value}
          placeholder="Paste or type a link"
          aria-label="Link URL"
          onChange={(event) => onChange(event.target.value)}
        />
        <Button type="submit" variant="outline">
          Apply
        </Button>
        {linked ? (
          <Button type="button" variant="ghost" onClick={onRemove}>
            Remove
          </Button>
        ) : null}
      </form>
    </AnchoredPopover>
  );
}

const KIND_WORDS: Record<string, string> = {
  document: "Document",
  image: "Image",
  table: "Data",
  video: "Video",
};

const resourceKind = (kind: string): string => KIND_WORDS[kind.trim().toLocaleLowerCase()] ?? "File";

export function ResourcePicker({
  anchor,
  query,
  resources,
  loading,
  error,
  onQueryChange,
  onEnter,
  onRetry,
  onPick,
  onUpload,
  onEscape,
  onLeave,
}: {
  anchor: NotesEditorAnchor | { current: HTMLElement | null };
  query: string;
  resources: readonly ResourceRecord[];
  loading: boolean;
  error: string | null;
  onQueryChange: (query: string) => void;
  /** Enter in the search, where the search is also text in the note. */
  onEnter?: () => void;
  onRetry: () => void;
  onPick: (resource: ResourceRecord) => void;
  onUpload: () => void;
  onEscape: () => void;
  onLeave: () => void;
}) {
  const searchRef = useRef<HTMLInputElement | null>(null);
  const searching = query.trim().length > 0;
  return (
    <AnchoredPopover
      anchor={anchor}
      takesFocus
      aria-label="Link an Ultra resource"
      className="flex max-h-[min(28rem,var(--radix-popover-content-available-height))] w-88 flex-col p-1"
      onEscape={onEscape}
      onLeave={onLeave}
      onInteractOutside={(event) => {
        // The button that opened it closes it by itself.
        if ("current" in anchor && anchor.current?.contains(event.target as Node)) {
          event.preventDefault();
        }
      }}
    >
      <SearchField
        ref={searchRef}
        className="m-1 shrink-0"
        value={query}
        placeholder="Search your resources"
        aria-label="Search Ultra resources"
        onChange={(event) => onQueryChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key !== "Enter" || event.nativeEvent.isComposing || !onEnter) return;
          event.preventDefault();
          onEnter();
        }}
        onClear={() => {
          onQueryChange("");
          searchRef.current?.focus();
        }}
      />
      <div className="flex min-h-0 flex-col gap-0.5 overflow-y-auto" aria-busy={loading}>
        {error ? (
          <Problem
            className="px-3 py-2"
            title="Ultra couldn’t load your resources"
            details={error}
            actions={
              <Button type="button" variant="outline" onClick={onRetry}>
                Try again
              </Button>
            }
          />
        ) : resources.length > 0 ? (
          resources.map((resource) => (
            <ListRow
              key={resource.file_id}
              className="shrink-0"
              title={<MiddleTruncate>{resource.original_name}</MiddleTruncate>}
              onClick={() => onPick(resource)}
            >
              {resourceKind(resource.resource_kind)} · {relativeTime(resource.created_at)}
            </ListRow>
          ))
        ) : loading ? (
          <Loading label="Loading your resources" className="gap-0.5 px-3">
            {["w-3/5", "w-1/2", "w-2/3"].map((width) => (
              <div key={width} className="flex h-(--control-lg) flex-col justify-center gap-2">
                <Skeleton className={`h-3.5 ${width}`} />
                <Skeleton className="h-3 w-1/3" />
              </div>
            ))}
          </Loading>
        ) : (
          <p role="status" className="px-3 py-2 text-body [overflow-wrap:anywhere] text-ink-secondary">
            {searching ? `Nothing matches “${query.trim()}”` : "No resources yet"}
          </p>
        )}
      </div>
      <div className="mt-1 shrink-0 border-t border-line pt-1">
        <ListRow title="Upload a new file" onClick={onUpload} />
      </div>
    </AnchoredPopover>
  );
}
