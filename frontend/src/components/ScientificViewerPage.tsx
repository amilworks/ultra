import type { ApiClient } from "@/lib/api";
import { ScreenHeader } from "./layout/ScreenHeader";
import { Button } from "./ui/button";
import { EmptyState } from "./ui/empty-state";
import { Notice } from "./ui/notice";
import type { UploadedFileRecord } from "../types";
import {
  UploadViewerWorkspace,
  type BisqueViewerLink,
} from "./UploadViewerSheet";

type ScientificViewerPageProps = {
  uploadedFiles: UploadedFileRecord[];
  bisqueLinksByFileId: Record<string, BisqueViewerLink>;
  apiClient: ApiClient;
  // File ids a deep link or chat link asked for that the catalog answered
  // 404/403/410 for. The backend answers 404 for both "removed" and "not
  // yours", so the copy deliberately names both without guessing which.
  unavailableFileIds?: string[];
  // File ids whose lookup failed for a transient reason (5xx, network).
  // Retryable, so every surface that mentions them offers Try again.
  failedFileIds?: string[];
  onOpenResources?: () => void;
  // Switch to the chat panel; offered in place of "Go back" when this tab has
  // no history entry to return to (a deep link opened in a fresh tab).
  onOpenChat?: () => void;
  // Ask for the same file ids again.
  onRetry?: () => void;
  // The name of the file on screen, for the phone's top bar.
  onFileChange?: (name: string | null) => void;
};

type LensNoticeVariant = "unavailable" | "failed";

const LENS_NOTICE_COPY: Record<LensNoticeVariant, { title: string; body: string }> = {
  unavailable: {
    title: "This resource isn't available",
    body: "It may have been removed, or it isn't shared with you.",
  },
  failed: {
    title: "This resource couldn't be loaded",
    body: "Check your connection and try again.",
  },
};

// "Go back" only when the browser has somewhere to go back to. history.length
// is 1 in a fresh tab, where Back would do nothing and the button would be a lie.
const canGoBack = (): boolean => typeof window !== "undefined" && window.history.length > 1;

function LensEmptyNotice({
  variant,
  onOpenResources,
  onOpenChat,
  onRetry,
}: {
  variant: LensNoticeVariant;
  onOpenResources?: () => void;
  onOpenChat?: () => void;
  onRetry?: () => void;
}) {
  const copy = LENS_NOTICE_COPY[variant];
  // Calm by design: no alert role, no red. Arriving here is an ordinary outcome
  // of following a stale link or a flaky connection, not an error the user caused.
  return (
    <EmptyState
      className="m-auto"
      title={copy.title}
      action={
        <>
          {variant === "failed" ? (
            <Button type="button" variant="outline" onClick={() => onRetry?.()}>
              Try again
            </Button>
          ) : null}
          <Button
            type="button"
            variant={variant === "failed" ? "ghost" : "outline"}
            onClick={() => onOpenResources?.()}
          >
            Open Resources
          </Button>
          {canGoBack() ? (
            <Button type="button" variant="ghost" onClick={() => window.history.back()}>
              Go back
            </Button>
          ) : (
            <Button type="button" variant="ghost" onClick={() => onOpenChat?.()}>
              Open chat
            </Button>
          )}
        </>
      }
    >
      {copy.body}
    </EmptyState>
  );
}

const filesOutOf = (count: number, total: number): string => `${count} of ${total} files`;

// One quiet line for the case where SOME of the requested files opened: the
// workspace stays, the shortfall is named, and a transient failure offers Try again.
function LensPartialStatus({
  openCount,
  unavailableCount,
  failedCount,
  onRetry,
}: {
  openCount: number;
  unavailableCount: number;
  failedCount: number;
  onRetry?: () => void;
}) {
  const total = openCount + unavailableCount + failedCount;
  return (
    <Notice
      action={
        failedCount > 0 ? (
          <Button type="button" variant="ghost" onClick={() => onRetry?.()}>
            Try again
          </Button>
        ) : null
      }
    >
      {[
        unavailableCount > 0
          ? `${filesOutOf(unavailableCount, total)} ${unavailableCount === 1 ? "isn't" : "aren't"} available`
          : null,
        failedCount > 0 ? `${filesOutOf(failedCount, total)} couldn't be loaded` : null,
      ]
        .filter(Boolean)
        .join(" · ")}
    </Notice>
  );
}

export function ScientificViewerPage({
  uploadedFiles,
  bisqueLinksByFileId,
  apiClient,
  unavailableFileIds = [],
  failedFileIds = [],
  onOpenResources,
  onOpenChat,
  onRetry,
  onFileChange,
}: ScientificViewerPageProps) {
  // Nothing opened but something was asked for: say why, in place of the workspace.
  // A transient failure outranks "unavailable" because trying again might still fix it.
  const emptyNoticeVariant: LensNoticeVariant | null =
    uploadedFiles.length > 0
      ? null
      : failedFileIds.length > 0
        ? "failed"
        : unavailableFileIds.length > 0
          ? "unavailable"
          : null;
  if (emptyNoticeVariant) {
    return (
      <div className="viewer-workspace">
        <ScreenHeader title="Lens" />
        <div className="viewer-panes">
          <LensEmptyNotice
            variant={emptyNoticeVariant}
            onOpenResources={onOpenResources}
            onOpenChat={onOpenChat}
            onRetry={onRetry}
          />
        </div>
      </div>
    );
  }
  const missingCount = unavailableFileIds.length + failedFileIds.length;
  return (
    <UploadViewerWorkspace
      uploadedFiles={uploadedFiles}
      bisqueLinksByFileId={bisqueLinksByFileId}
      apiClient={apiClient}
      onOpenResources={onOpenResources}
      onFileChange={onFileChange}
      notice={
        uploadedFiles.length > 0 && missingCount > 0 ? (
          <LensPartialStatus
            openCount={uploadedFiles.length}
            unavailableCount={unavailableFileIds.length}
            failedCount={failedFileIds.length}
            onRetry={onRetry}
          />
        ) : null
      }
    />
  );
}
