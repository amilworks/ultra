import type { UploadProgressEvent } from "./api";
import { bundleRootForRelativePath, type PendingUploadGroup } from "./pendingBundles";

type Report = (event: UploadProgressEvent) => void;

type Bundle = {
  fileIndex: number;
  files: number;
  completedFiles: number;
  totalBytes: number;
  bytesVerified: number;
  bytesVerifiedById: Map<string, number>;
  sessionId?: string;
  /** What was said last. */
  said: string;
};

export type BundleReporter = {
  /** Takes what is said of one file. */
  tell: Report;
  /** Says how the upload has ended. Whatever a file still says after that is not passed on. */
  end: (status: "completed" | "paused" | "failed", error?: string | null) => void;
};

/** What stays the same in all that is said of a bundle. */
const lineOf = (name: string, files: number, totalBytes: number) => {
  // The same folder has the same id when it is chosen again.
  const id = `${name}:${files}:${totalBytes}`;
  return { id, fingerprint: id, fileName: name, fileToken: name, relativePath: name, totalBytes };
};

/** What is said of a bundle that waits until others have gone up. */
export const queuedBundle = (group: PendingUploadGroup): UploadProgressEvent => ({
  ...lineOf(group.name, group.indices.length, group.totalBytes),
  fileIndex: group.indices[0],
  status: "queued",
  bytesVerified: 0,
  bytesCommitted: 0,
});

/**
 * Reports a directory bundle, such as an OME-Zarr store, as if it were one file. It may have tens of
 * thousands of files whose names mean nothing to anybody, and it becomes one resource. What is said of
 * other files is passed on as it is.
 */
export function reportBundlesAsOne(files: readonly File[], report: Report): BundleReporter {
  const bundles = new Map<string, Bundle>();
  files.forEach((file, fileIndex) => {
    const name = bundleRootForRelativePath(file.webkitRelativePath);
    if (!name) {
      return;
    }
    const bundle = bundles.get(name) ?? {
      fileIndex,
      files: 0,
      completedFiles: 0,
      totalBytes: 0,
      bytesVerified: 0,
      bytesVerifiedById: new Map(),
      said: "",
    };
    bundle.files += 1;
    bundle.totalBytes += file.size;
    bundles.set(name, bundle);
  });
  let hasEnded = false;

  const say = (
    name: string,
    bundle: Bundle,
    status: UploadProgressEvent["status"],
    error?: string | null
  ): void => {
    const { fileIndex, files: count, totalBytes, bytesVerified, sessionId } = bundle;
    // Who listens draws a line and writes it down, so only what changes that line is worth saying.
    const percent = Math.floor((100 * bytesVerified) / Math.max(1, totalBytes));
    const words = `${status} ${percent} ${sessionId}`;
    if (words === bundle.said) {
      return;
    }
    bundle.said = words;
    report({
      ...lineOf(name, count, totalBytes),
      fileIndex,
      sessionId,
      status,
      bytesVerified,
      bytesCommitted: status === "completed" ? totalBytes : 0,
      error,
    });
  };

  return {
    tell: (event) => {
      const name = bundleRootForRelativePath(event.relativePath);
      const bundle = name ? bundles.get(name) : undefined;
      if (!name || !bundle) {
        report(event);
        return;
      }
      if (hasEnded) {
        return;
      }
      bundle.sessionId = event.sessionId ?? bundle.sessionId;
      bundle.bytesVerified += event.bytesVerified - (bundle.bytesVerifiedById.get(event.id) ?? 0);
      bundle.bytesVerifiedById.set(event.id, event.bytesVerified);
      if (event.status === "creating") {
        say(name, bundle, "creating");
      } else if (event.status === "uploading" || event.status === "completed") {
        bundle.completedFiles += event.status === "completed" ? 1 : 0;
        // The server still has to put all files together.
        say(name, bundle, bundle.completedFiles === bundle.files ? "verifying" : "uploading");
      }
      // A file that fails or pauses ends the upload of all.
    },
    end: (status, error) => {
      hasEnded = true;
      bundles.forEach((bundle, name) => say(name, bundle, status, error));
    },
  };
}
