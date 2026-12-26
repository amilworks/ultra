import { describe, expect, it } from "vitest";

import { interruptedUploadLine } from "./uploadLines";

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
