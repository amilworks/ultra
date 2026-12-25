import { useCallback, useState } from "react";

import type { UploadProgressEvent } from "@/lib/api";

/** Whole percent sent, for each conversation whose files are on their way up. */
type ComposerUploads = Readonly<Record<string, number>>;

export type ComposerUploadTracker = {
  onProgress: (event: UploadProgressEvent) => void;
  finish: () => void;
};

/** The files of a message upload when it is sent. This adds their bytes up to one line of progress. */
export function useComposerUploads(): {
  uploads: ComposerUploads;
  trackUpload: (conversationId: string, files: readonly File[]) => ComposerUploadTracker;
} {
  const [uploads, setUploads] = useState<ComposerUploads>({});

  const trackUpload = useCallback(
    (conversationId: string, files: readonly File[]): ComposerUploadTracker => {
      const totalBytes = files.reduce((sum, file) => sum + file.size, 0);
      const sentById = new Map<string, number>();
      let sentBytes = 0;
      let percent = 0;
      setUploads((current) => ({ ...current, [conversationId]: 0 }));
      return {
        onProgress: (event) => {
          sentBytes += event.bytesVerified - (sentById.get(event.id) ?? 0);
          sentById.set(event.id, event.bytesVerified);
          const next = totalBytes > 0 ? Math.min(100, Math.floor((sentBytes / totalBytes) * 100)) : 0;
          // A chunk that does not move the number does not draw the app again.
          if (next === percent) {
            return;
          }
          percent = next;
          setUploads((current) => ({ ...current, [conversationId]: next }));
        },
        finish: () => {
          setUploads((current) => {
            const rest = { ...current };
            delete rest[conversationId];
            return rest;
          });
        },
      };
    },
    []
  );

  return { uploads, trackUpload };
}
