import { FileUp, FolderUp, Library, NotebookPen, Plus, Slash } from "lucide-react";
import { useRef } from "react";

import { useFileUploadContext } from "@/components/prompt-kit/file-upload";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

import { ComposerTooltip } from "./ComposerTooltip";
import { ComposerMenuContent } from "./ComposerMenuContent";

/* ONE attach affordance. The browser forces two hidden inputs (webkitdirectory
   is exclusive), but the user sees a single +: format intelligence (zarr
   re-rooting, junk, caps) lives in the shared upload funnel, not in which
   button was pressed. Library and workflow lead the list because they are the
   two things the + used to hide. */
export function ComposerAttachMenu({
  disabled,
  onOpenChange,
  onCloseAutoFocus,
  onOpenNotes,
  onOpenResources,
  onStartWorkflow,
}: {
  disabled: boolean;
  onOpenChange?: (open: boolean) => void;
  onCloseAutoFocus?: (event: Event) => void;
  onOpenNotes?: () => void;
  onOpenResources: () => void;
  onStartWorkflow: () => void;
}) {
  const { openFilePicker, openFolderPicker, allowDirectories } = useFileUploadContext();
  const nextSurfaceRef = useRef<(() => void) | null>(null);
  const addLabel = onOpenNotes ? "Attach files, folders, or a Note" : "Attach files or a folder";
  return (
    <DropdownMenu onOpenChange={onOpenChange}>
      <ComposerTooltip label={addLabel} disabled={disabled}>
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={addLabel}
            data-testid="composer-attach-menu"
            className="composer-control composer-attach"
            disabled={disabled}
            onMouseDown={(event) => event.preventDefault()}
          >
            <Plus size={18} />
            <span className="composer-attach-label">Attach</span>
          </Button>
        </DropdownMenuTrigger>
      </ComposerTooltip>
      <ComposerMenuContent
        align="start"
        className="app-composer-attach-menu"
        onCloseAutoFocus={(event) => {
          const nextSurface = nextSurfaceRef.current;
          nextSurfaceRef.current = null;
          if (nextSurface) {
            // Let the menu release its focus scope before opening a picker.
            event.preventDefault();
            window.requestAnimationFrame(nextSurface);
          } else {
            onCloseAutoFocus?.(event);
          }
        }}
      >
        <DropdownMenuItem
          onSelect={() => { nextSurfaceRef.current = onOpenResources; }}
          data-testid="composer-attach-resources"
        >
          <Library data-icon="inline-start" aria-hidden="true" />
          <div className="app-composer-attach-menu-item">
            <span>From your Resources</span>
            <span className="app-composer-attach-menu-detail">Files already in your library</span>
          </div>
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={() => { nextSurfaceRef.current = onStartWorkflow; }}
          data-testid="composer-attach-workflow"
        >
          <Slash data-icon="inline-start" aria-hidden="true" />
          <div className="app-composer-attach-menu-item">
            <span>Start from a workflow</span>
            <span className="app-composer-attach-menu-detail">The same list as typing /</span>
          </div>
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => openFilePicker()}>
          <FileUp data-icon="inline-start" aria-hidden="true" />
          <div className="app-composer-attach-menu-item">
            <span>Files</span>
            <span className="app-composer-attach-menu-detail">Images, tables, documents</span>
          </div>
        </DropdownMenuItem>
        {allowDirectories ? (
          <DropdownMenuItem onSelect={() => openFolderPicker()}>
            <FolderUp data-icon="inline-start" aria-hidden="true" />
            <div className="app-composer-attach-menu-item">
              <span>Folder</span>
              <span className="app-composer-attach-menu-detail">OME-Zarr uploads as one dataset</span>
            </div>
          </DropdownMenuItem>
        ) : null}
        {onOpenNotes ? (
          <DropdownMenuItem onSelect={() => { nextSurfaceRef.current = onOpenNotes; }}>
            <NotebookPen data-icon="inline-start" aria-hidden="true" />
            <div className="app-composer-attach-menu-item">
              <span>Use a note</span>
              <span className="app-composer-attach-menu-detail">Use for this message</span>
            </div>
          </DropdownMenuItem>
        ) : null}
      </ComposerMenuContent>
    </DropdownMenu>
  );
}
