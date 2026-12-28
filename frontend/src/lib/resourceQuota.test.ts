import { describe, expect, it } from "vitest";

import { readResourceError } from "@/features/resources/presentation";

import { describeResourceQuota } from "./resourceQuota";

const GB = 1024 ** 3;
const HELP = "Move some files to trash and try again, or ask an administrator for more room.";

const refusal = (quota: Record<string, unknown>) => ({
  error: "resource_quota_exceeded",
  quota: { scope_id: "x", current_resources: 0, current_bytes: 0, requested_bytes: 0, ...quota },
});

describe("describeResourceQuota", () => {
  it.each([
    [
      { scope_type: "user", limit_resources: 5000, current_resources: 4998 },
      `There is not enough room: your account can keep 5,000 files and has 4,998. ${HELP}`,
    ],
    [
      { scope_type: "org", limit_bytes: 200 * GB, current_bytes: 199.5 * GB, requested_bytes: 1.2 * GB },
      `There is not enough room: your organization can keep 200 GB and has 200 GB, and this needs 1.2 GB. ${HELP}`,
    ],
    [
      { scope_type: "project", limit_resources: 100, current_resources: 100 },
      `There is not enough room: this project can keep 100 files and has 100. ${HELP}`,
    ],
    [
      { scope_type: "user", limit_bytes: 10 * GB, requested_bytes: 12 * GB },
      "This needs 12.0 GB, but your account can keep only 10.0 GB. Ask an administrator for more room.",
    ],
  ])("names the limit and what helps: %o", (quota, sentence) => {
    expect(describeResourceQuota(refusal(quota))).toBe(sentence);
    // It is for people, so that no page folds it away with the technical texts.
    expect(readResourceError(sentence)).toEqual({ message: sentence, details: null });
  });

  it.each([null, undefined, "", "upstream error", { error: "not found" }, { error: "resource_quota_exceeded" }])(
    "leaves every other error alone: %o",
    (detail) => {
      expect(describeResourceQuota(detail)).toBeNull();
    }
  );
});
