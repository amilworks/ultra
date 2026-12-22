import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

describe("chat submit terminal state", () => {
  it("clears the active streaming message after a successful chat response", () => {
    const successStart = appSource.indexOf(
      "const assistantText =\n        response.response_text?.trim() || streamedText.trim()"
    );
    expect(successStart).toBeGreaterThan(-1);

    const catchStart = appSource.indexOf("} catch (error)", successStart);
    expect(catchStart).toBeGreaterThan(successStart);

    const successHandler = appSource.slice(successStart, catchStart);
    expect(successHandler).toContain("sending: false");
    expect(successHandler).toContain("streamingMessageId:");
    expect(successHandler).toContain("current.streamingMessageId === messageId");
    expect(successHandler).toContain("? null");
  });

  it("tells files that did not get through from an answer that did not finish", () => {
    const start = appSource.indexOf("let filesUploaded = false;");
    expect(start).toBeGreaterThan(-1);
    const turn = appSource.slice(start, appSource.indexOf("} finally {", start));
    // Nothing before the end of the upload counts as the answer's fault.
    expect(turn).toMatch(/await uploadPendingFiles\([^;]*\);\s*filesUploaded = true;/);
    expect(turn).toContain("errorReason: filesUploaded ? message : failureDetail,");
    expect(turn).toContain("uploadFailed: !filesUploaded,");
    // It still reads so after a reload.
    expect(appSource).toContain("uploadFailed: message.uploadFailed,");
    expect(appSource).toContain("uploadFailed: row.uploadFailed === true ? true : undefined,");
  });
});
