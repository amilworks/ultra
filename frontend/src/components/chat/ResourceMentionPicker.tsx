import { type CSSProperties, type MouseEvent } from "react";

import { Button } from "@/components/ui/button";
import { resourceMentionOptionId } from "@/features/chat/resource-mention";
import { cn } from "@/lib/utils";
import type { ResourceRecord } from "@/types";

import {
  ComposerFile,
  ComposerMenuList,
  ComposerMenuLoading,
  ComposerMenuProblem,
} from "./ComposerMenuParts";

/**
 * The @ picker: the user's library, opened at the caret.
 *
 * Deliberately a dumb listbox. The composer owns the query (it IS the text
 * after the @), the results, the active row, and every keystroke; this
 * component only draws them and reports pointer intent. On desktop it floats
 * at the caret; on phones it lays under the line as a sheet.
 */

export type ResourceMentionPickerProps = {
  variant: "popover" | "sheet";
  /** Popover only: horizontal offset within the positioned parent, in px. The
   *  popover always opens UPWARD from the composer (CSS anchors its bottom), so
   *  no vertical offset is needed and nothing can clip under the actions row. */
  anchor?: { left: number } | null;
  listboxId: string;
  query: string;
  results: readonly ResourceRecord[];
  loading: boolean;
  error?: string | null;
  activeFileId: string | null;
  onActivate: (fileId: string) => void;
  onPick: (resource: ResourceRecord) => void;
  onUploadInstead?: () => void;
};

export function ResourceMentionPicker({
  variant,
  anchor,
  listboxId,
  query,
  results,
  loading,
  error,
  activeFileId,
  onActivate,
  onPick,
  onUploadInstead,
}: ResourceMentionPickerProps) {
  const style: CSSProperties | undefined =
    variant === "popover" && anchor ? { left: anchor.left } : undefined;
  const preventBlur = (event: MouseEvent) => event.preventDefault();
  const trimmedQuery = query.trim();

  return (
    <div
      className={cn("composer-menu composer-mention-picker", `composer-mention-picker-${variant}`)}
      style={style}
      data-testid="composer-mention-picker"
      onMouseDown={preventBlur}
    >
      <ComposerMenuList id={listboxId} aria-label="Files in your library" count={results.length}>
        {results.map((resource) => {
          const active = resource.file_id === activeFileId;
          return (
            <div
              key={resource.file_id}
              id={resourceMentionOptionId(listboxId, resource.file_id)}
              role="option"
              aria-selected={active}
              className={cn("composer-menu-row", active && "composer-menu-row-active")}
              // Only a moving pointer arms a row: mouseenter also fires when
              // the list changes under a pointer that has not moved.
              onMouseMove={() => {
                if (!active) {
                  onActivate(resource.file_id);
                }
              }}
              onClick={() => onPick(resource)}
            >
              <ComposerFile resource={resource} query={trimmedQuery} />
            </div>
          );
        })}
        {results.length > 0 ? null : error ? (
          <ComposerMenuProblem>Keep typing to try again.</ComposerMenuProblem>
        ) : loading ? (
          <ComposerMenuLoading label="Searching your library…" />
        ) : (
          <div className="composer-menu-empty" role="presentation">
            {trimmedQuery
              ? `Nothing in your library matches “${trimmedQuery}”.`
              : "Your library is empty."}
          </div>
        )}
      </ComposerMenuList>
      <div className="composer-menu-footer">
        {results.length > 0 ? (
          <span className="composer-menu-hint" aria-hidden="true">
            ↵ bring in · ↑↓ move · esc
          </span>
        ) : null}
        {onUploadInstead ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="md:ml-auto"
            onClick={onUploadInstead}
            tabIndex={-1}
          >
            Upload instead…
          </Button>
        ) : null}
      </div>
    </div>
  );
}
