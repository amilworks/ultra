import { FileUp, FolderUp, Library, Plus, Slash } from "lucide-react";
import { useRef } from "react";

import { MeridianNotesIcon } from "@/components/icons/MeridianIcons";
import { useFileUploadContext } from "@/components/prompt-kit/file-upload";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

import { ComposerMenuContent } from "./ComposerMenuContent";

/** The key that opens the same thing from the text. */
function TypedShortcut({ children }: { children: string }) {
  return (
    <kbd className="ml-auto pl-4 font-mono text-caption text-muted-foreground" aria-hidden="true">
      {children}
    </kbd>
  );
}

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
  return (
    <DropdownMenu onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          className="composer-attach text-muted-foreground aria-expanded:text-foreground max-md:w-(--control) max-md:px-0"
          aria-label={onOpenNotes ? "Attach files, folders, or a Note" : "Attach files or a folder"}
          data-testid="composer-attach-menu"
          disabled={disabled}
          onMouseDown={(event) => event.preventDefault()}
        >
          <Plus aria-hidden="true" />
          <span className="max-md:hidden">Attach</span>
        </Button>
      </DropdownMenuTrigger>
      <ComposerMenuContent
        align="start"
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
          <Library aria-hidden="true" />
          From your Resources
          <TypedShortcut>@</TypedShortcut>
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={() => { nextSurfaceRef.current = onStartWorkflow; }}
          data-testid="composer-attach-workflow"
        >
          <Slash aria-hidden="true" />
          Start from a workflow
          <TypedShortcut>/</TypedShortcut>
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => openFilePicker()}>
          <FileUp aria-hidden="true" />
          Files
        </DropdownMenuItem>
        {allowDirectories ? (
          <DropdownMenuItem onSelect={() => openFolderPicker()}>
            <FolderUp aria-hidden="true" />
            Folder or OME-Zarr
          </DropdownMenuItem>
        ) : null}
        {onOpenNotes ? (
          <DropdownMenuItem onSelect={() => { nextSurfaceRef.current = onOpenNotes; }}>
            <MeridianNotesIcon />
            Use a note
          </DropdownMenuItem>
        ) : null}
      </ComposerMenuContent>
    </DropdownMenu>
  );
}
