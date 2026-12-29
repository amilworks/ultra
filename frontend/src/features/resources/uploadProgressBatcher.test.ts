import { describe, expect, it } from "vitest";

import type { UploadProgressEvent } from "@/lib/api";

import {
  createResourceUploadProgressFrameBatcher,
  mergeResourceUploadProgress,
} from "./uploadProgressBatcher";

const progressEvent = (
  id: string,
  bytesVerified: number,
  status: UploadProgressEvent["status"] = "uploading"
): UploadProgressEvent => ({
  id,
  fileName: `${id}.nii`,
  fileIndex: 0,
  fileToken: id,
  sessionId: "upload_session_large_folder",
  fingerprint: `${id}:1024:1780915200000:application/x-nifti`,
  relativePath: `study/${id}.nii`,
  contentType: "application/x-nifti",
  chunkSizeBytes: 8 * 1024 * 1024,
  status,
  totalBytes: 1024,
  bytesVerified,
  bytesCommitted: status === "completed" ? bytesVerified : 0,
});

describe("resource upload progress frame batcher", () => {
  it("coalesces many upload progress events into one scheduled UI flush", () => {
    const scheduled: Array<() => void> = [];
    const flushes: UploadProgressEvent[][] = [];
    const batcher = createResourceUploadProgressFrameBatcher({
      schedule: (flush) => {
        scheduled.push(flush);
      },
      onFlush: (events) => {
        flushes.push(events);
      },
    });

    batcher.enqueue(progressEvent("file_a", 256));
    batcher.enqueue(progressEvent("file_a", 512));
    batcher.enqueue(progressEvent("file_b", 128));

    expect(scheduled).toHaveLength(1);
    expect(flushes).toHaveLength(0);

    scheduled[0]?.();

    expect(flushes).toHaveLength(1);
    expect(flushes[0]).toHaveLength(2);
    expect(flushes[0]?.find((event) => event.id === "file_a")?.bytesVerified).toBe(512);
    expect(flushes[0]?.find((event) => event.id === "file_b")?.bytesVerified).toBe(128);
  });

  it("can flush synchronously before upload cleanup removes completed rows", () => {
    const scheduled: Array<() => void> = [];
    const flushes: UploadProgressEvent[][] = [];
    const batcher = createResourceUploadProgressFrameBatcher({
      schedule: (flush) => {
        scheduled.push(flush);
      },
      onFlush: (events) => {
        flushes.push(events);
      },
    });

    batcher.enqueue(progressEvent("file_done", 1024, "completed"));
    batcher.flush();
    scheduled[0]?.();

    expect(flushes).toHaveLength(1);
    expect(flushes[0]).toEqual([progressEvent("file_done", 1024, "completed")]);
  });
});

describe("the lines of uploads", () => {
  it("keep their places while the files arrive", () => {
    const lines = ["a", "b", "c"].map((id) => progressEvent(id, 0)).reduce(mergeResourceUploadProgress, []);
    const later = mergeResourceUploadProgress(lines, progressEvent("a", 512));
    expect(later.map(({ id, bytesVerified }) => `${id} ${bytesVerified}`)).toEqual(["c 0", "b 0", "a 512"]);
  });

  it("are twelve at most, of which those that are done with give way first", () => {
    const waiting = Array.from({ length: 12 }, (_, index) => progressEvent(`store_${index}`, 0, "queued"));
    const lines = waiting.reduce(mergeResourceUploadProgress, []);
    const shown = (items: typeof lines) => items.map(({ id, status }) => `${id} ${status}`);

    const oneMore = mergeResourceUploadProgress(lines, progressEvent("store_12", 0, "queued"));
    expect(shown(oneMore)).toEqual([...waiting.slice(1).map(({ id }) => `${id} queued`), "store_12 queued"].reverse());

    const oneDone = mergeResourceUploadProgress(oneMore, progressEvent("store_5", 1024, "completed"));
    const next = mergeResourceUploadProgress(oneDone, progressEvent("store_0", 0, "creating"));
    expect(next).toHaveLength(12);
    expect(shown(next)).toContain("store_1 queued");
    expect(shown(next).some((line) => line.startsWith("store_5"))).toBe(false);
  });
});
