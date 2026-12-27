import { describe, expect, it } from "vitest";

import { interruptedUploadLine, readUploadLines, writeUploadLines } from "./uploadLines";

describe("the line of an upload that was interrupted", () => {
  it("says that it can go on, unless it had come to an end or was paused", () => {
    const after = (status: string) =>
      interruptedUploadLine({ id: "a", fileName: "a", status, totalBytes: 2, bytesVerified: 1 });
    expect(["queued", "creating", "uploading", "verifying"].map((status) => after(status).status)).toEqual(
      Array.from({ length: 4 }, () => "needs_file")
    );
    expect(["paused", "failed", "completed"].map((status) => after(status).status)).toEqual([
      "paused",
      "failed",
      "completed",
    ]);
    expect(after("uploading").bytesVerified).toBe(1);
  });
});

describe("the lines that the browser keeps", () => {
  it("do not say that something goes up when the page is opened", () => {
    const line = (status: string) => ({ id: status, fileName: status, status, totalBytes: 2, bytesVerified: 1 });
    writeUploadLines("anna", ["queued", "uploading", "verifying", "paused", "failed", "completed"].map(line));
    expect(readUploadLines("anna").map(({ id, status }) => [id, status])).toEqual([
      ["queued", "needs_file"],
      ["uploading", "needs_file"],
      ["verifying", "needs_file"],
      ["paused", "paused"],
      ["failed", "failed"],
      ["completed", "completed"],
    ]);
  });

  it("are for the account that they are about, and for nobody else", () => {
    const line = (fileName: string) => ({ id: "a", fileName, status: "failed", totalBytes: 2, bytesVerified: 1 });
    writeUploadLines("anna", [line("of anna")]);
    writeUploadLines("ben", []);
    writeUploadLines(null, [line("of nobody")]);
    expect(readUploadLines("ben")).toEqual([]);
    expect(readUploadLines(null)).toEqual([]);
    expect(readUploadLines("anna")).toMatchObject([line("of anna")]);
  });
});
