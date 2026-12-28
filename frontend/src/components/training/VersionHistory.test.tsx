import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { PrairieRetrainRecord, TrainingModelStatus } from "@/types";
import { VersionHistory } from "./VersionHistory";

describe("VersionHistory", () => {
  it("tells everything once, newest first, and marks only what failed", () => {
    const status = {
      recent_events: [
        { ts: "2026-12-05T12:00:00Z", kind: "rejected", version_id: "v3", summary: "v3 set aside" },
        {
          ts: "2026-12-04T12:00:00Z",
          kind: "benchmark_failed",
          version_id: "v3",
          gold_hash_short: "a3f2c9",
          report_uri: "https://reports.example.org/1",
          summary: "v3 failed the checks on the test images",
        },
        { ts: "2026-12-03T12:00:00Z", kind: "added", version_id: "v3", summary: "v3 added" },
        { ts: "2026-12-01T12:00:00Z", kind: "training.assemble.failed", summary: "Ultra couldn’t finish the training" },
      ],
    } as TrainingModelStatus;
    const requests = [
      { status: "completed", created_at: "2026-12-02T12:00:00Z" },
      { status: "failed", created_at: "2026-12-01T12:00:00Z", note: "More burrows", error: "The GPU ran out of memory" },
    ] as unknown as PrairieRetrainRecord[];
    render(<VersionHistory status={status} retrainRequests={requests} />);

    const rows = screen.getAllByRole("definition");
    expect(rows.map((row) => row.textContent)).toEqual([
      "v3 set aside",
      "Failedv3 failed the checks on the test images · Test images a3f2c9 · Report",
      "v3 added",
      "Training completed",
      "FailedTraining · More burrows · The GPU ran out of memory",
    ]);
    expect(within(rows[1]).getByRole("link", { name: "Report" })).toHaveAttribute("href", "https://reports.example.org/1");
  });
});
