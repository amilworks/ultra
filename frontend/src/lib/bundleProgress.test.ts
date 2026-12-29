import { describe, expect, it } from "vitest";

import type { UploadProgressEvent } from "./api";
import { reportBundlesAsOne } from "./bundleProgress";

const inFolder = (path: string, size: number): File =>
  ({ name: path.split("/").pop(), size, webkitRelativePath: path }) as File;

const said = (path: string, status: UploadProgressEvent["status"], bytesVerified: number) =>
  ({ id: path, fileName: path, relativePath: path, status, bytesVerified, sessionId: "session" }) as UploadProgressEvent;

/** Tells of `files`, and returns the reporter with what it has passed on. */
const report = (files: File[]) => {
  const events: UploadProgressEvent[] = [];
  return { events, ...reportBundlesAsOne(files, (event) => events.push(event)) };
};

const store = [inFolder("a.zarr/0", 600), inFolder("a.zarr/1", 400)];

describe("the progress of a store", () => {
  it("is that of one file with the name of the folder", () => {
    const { events, tell, end } = report(store);
    tell({ ...said("a.zarr/0", "creating", 0), sessionId: undefined });
    tell({ ...said("a.zarr/1", "creating", 0), sessionId: undefined });
    tell(said("a.zarr/1", "uploading", 400));
    tell(said("a.zarr/1", "completed", 400));
    tell(said("a.zarr/0", "uploading", 300));
    tell(said("a.zarr/0", "uploading", 600));
    tell(said("a.zarr/0", "completed", 600));
    end("completed");
    expect(events.map(({ status, bytesVerified }) => `${status} ${bytesVerified}`)).toEqual([
      "creating 0",
      "uploading 400",
      "uploading 700",
      "uploading 1000",
      "verifying 1000",
      "completed 1000",
    ]);
    const [first, ...others] = events;
    expect(first).toMatchObject({ fileName: "a.zarr", relativePath: "a.zarr", totalBytes: 1000 });
    expect(others.every(({ id, sessionId }) => id === first.id && sessionId === "session")).toBe(true);
  });

  it("is told once for each whole percent, however many files there are", () => {
    const files = Array.from({ length: 5000 }, (_, index) => inFolder(`a.zarr/${index}`, 10));
    const { events, tell } = report(files);
    files.forEach(({ webkitRelativePath }) => tell(said(webkitRelativePath, "completed", 10)));
    expect(events).toHaveLength(101);
  });

  it("stays as it ended, whatever a file on its way still says", () => {
    const { events, tell, end } = report(store);
    tell(said("a.zarr/0", "uploading", 600));
    end("failed", "The connection was lost.");
    tell(said("a.zarr/1", "uploading", 400));
    expect(events.map(({ status }) => status)).toEqual(["uploading", "failed"]);
    expect(events[1].error).toBe("The connection was lost.");
  });

  it("is told beside that of files which belong to no store", () => {
    const { events, tell } = report([...store, inFolder("notes/a.txt", 5)]);
    const loose = said("notes/a.txt", "completed", 5);
    tell(loose);
    expect(events).toEqual([loose]);
  });
});
