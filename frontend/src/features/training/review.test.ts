import { beforeEach, describe, expect, it } from "vitest";
import {
  buildReviewQueue,
  decodeReviewFrame,
  decodeReviewPage,
  decodeReviewReceipt,
  frameCanComplete,
  uncertainty,
  type ReviewFrame,
  type ReviewUpdate,
} from "./review";
import {
  clearPendingReview,
  clearTrainingReviewRecovery,
  readPendingReview,
  readRawPendingReview,
  retainPendingReview,
  ReviewRecoveryError,
  settleTrainingReviewBeforeDeparture,
} from "./reviewRecovery";

export const reviewFixture = (id = "frame-a"): ReviewFrame => ({
  frame_id: id,
  model_key: "yolov5_rarespot",
  resource_id: `resource-${id}`,
  source_name: `${id}.JPG`,
  source_sha256: "a".repeat(64),
  width: 512,
  height: 320,
  provenance: "Imported proposals",
  status: "draft",
  revision: 1,
  created_at: "2026-11-13T00:00:00Z",
  updated_at: "2026-11-13T00:00:00Z",
  proposals: [
    { id: "high", class_name: "burrow", confidence: 0.9, box: { x: 200, y: 90, width: 35, height: 20 } },
    {
      id: "low",
      class_name: "prairie_dog",
      confidence: 0.2,
      box: { x: 21.5, y: 30.25, width: 25.5, height: 17.25 },
    },
  ],
  annotations: [],
});

describe("training review contract", () => {
  beforeEach(() => localStorage.clear());
  it("preserves prediction artifact identity across decoding and pending-save recovery", () => {
    const prediction_source = {
      resource_id: "predictions-a",
      sha256: "b".repeat(64),
      original_name: "predictions.json",
    };
    const frame = decodeReviewFrame({ ...reviewFixture(), prediction_source });
    expect(frame.prediction_source).toEqual(prediction_source);
    retainPendingReview("account-a", {
      ownerId: "owner-a",
      frame,
      request: {
        mutation_id: "pending",
        expected_revision: 1,
        annotations: [],
        status: "draft",
        full_frame_reviewed: false,
      },
    });
    expect(readPendingReview("account-a")?.frame.prediction_source).toEqual(prediction_source);
    expect(() =>
      decodeReviewFrame({ ...frame, prediction_source: { ...prediction_source, sha256: "not-a-digest" } }),
    ).toThrow();
  });
  it("ranks one question per source by uncertainty, and includes empty-frame audits", () => {
    const a = reviewFixture(),
      b = reviewFixture("frame-b"),
      c = reviewFixture("empty");
    c.proposals = [];
    expect(buildReviewQueue([a, b, c]).map((item) => item.key)).toEqual([
      "frame-a/low",
      "frame-b/low",
      "empty/frame",
    ]);
    a.annotations = a.proposals.map((p) => ({ ...p, decision: "rejected" }));
    expect(buildReviewQueue([a])[0].proposal).toBeNull();
    expect(frameCanComplete(a)).toBe(true);
    a.annotations[0].decision = "deferred";
    expect(frameCanComplete(a)).toBe(false);
  });
  it("requires an exact mutation receipt and unchanged source-pixel labels", () => {
    const frame = reviewFixture();
    const request: ReviewUpdate = {
      mutation_id: "save-1",
      expected_revision: 1,
      annotations: [{ ...frame.proposals[1], decision: "accepted" }],
      status: "draft",
      full_frame_reviewed: false,
    };
    const receipt = {
      mutation_id: request.mutation_id,
      frame: { ...frame, annotations: request.annotations, revision: 2 },
    };
    expect(
      decodeReviewReceipt(receipt, frame.frame_id, frame.model_key, request).frame.annotations[0].box.x,
    ).toBe(21.5);
    for (const bad of [
      { ...receipt, mutation_id: "other" },
      { ...receipt, frame: { ...receipt.frame, revision: 3 } },
      { ...receipt, frame: { ...receipt.frame, model_key: "other" } },
      {
        ...receipt,
        frame: { ...receipt.frame, annotations: [{ ...request.annotations[0], decision: "rejected" }] },
      },
    ]) {
      expect(() => decodeReviewReceipt(bad, frame.frame_id, frame.model_key, request)).toThrow();
    }
  });
  it("reserves exploration, gives unstable detections priority and keeps deferred images separate", () => {
    const frames = Array.from({ length: 7 }, (_, i) => reviewFixture("source" + i));
    frames[6].proposals = [];
    expect(buildReviewQueue(frames)[4].frame.frame_id).toBe("source6");
    const proposal = frames[0].proposals[0];
    expect(uncertainty({ ...proposal, confidence: 0.51 })).toBeGreaterThan(
      uncertainty({ ...proposal, confidence: 0.1 }),
    );
    expect(uncertainty({ ...proposal, stability: 0 })).toBeGreaterThan(
      uncertainty({ ...proposal, stability: 1 }),
    );
    frames[0].annotations = [{ ...proposal, decision: "deferred" }];
    expect(buildReviewQueue(frames).some((i) => i.frame === frames[0])).toBe(false);
  });
  it("keeps unknown outcomes owner-scoped until the matching receipt is confirmed", async () => {
    const frame = reviewFixture(),
      request: ReviewUpdate = {
        mutation_id: "pending-1",
        expected_revision: 1,
        annotations: [],
        status: "draft",
        full_frame_reviewed: false,
      };
    retainPendingReview("account-a", { ownerId: "owner-a", frame, request });
    expect(readPendingReview("account-b")).toBeNull();
    clearPendingReview("account-a", "unrelated-receipt");
    await expect(settleTrainingReviewBeforeDeparture("account-a")).rejects.toThrow(/unconfirmed/);
    expect(readPendingReview("account-a")?.request).toEqual(request);
    clearPendingReview("account-a", request.mutation_id);
    await expect(settleTrainingReviewBeforeDeparture("account-a")).resolves.toBeUndefined();
  });
  it("binds a review page and its scoring job to the requested model", () => {
    const page = { owner_id: "owner-a", frames: [reviewFixture()], has_more: false, offset: 0 };
    const job = { job_id: "job-1", model_key: "yolov5_rarespot", job_type: "training.sync", status: "queued" };
    expect(decodeReviewPage({ ...page, scoring_job: job }, "yolov5_rarespot").scoring_job?.job_id).toBe("job-1");
    expect(() => decodeReviewPage(page, "another_model")).toThrow(/different model/);
    expect(() =>
      decodeReviewPage({ ...page, frames: [], scoring_job: { ...job, model_key: "another_model" } }, "yolov5_rarespot"),
    ).toThrow();
  });
  it("never overwrites another unconfirmed save for the same account", () => {
    const frame = reviewFixture(),
      request = (mutation_id: string): ReviewUpdate => ({
        mutation_id,
        expected_revision: 1,
        annotations: [],
        status: "draft",
        full_frame_reviewed: false,
      });
    retainPendingReview("account-a", { ownerId: "owner-a", frame, request: request("tab-a") });
    // A retry of the same mutation replaces its own copy.
    retainPendingReview("account-a", { ownerId: "owner-a", frame, request: request("tab-a") });
    let refused: unknown;
    try {
      retainPendingReview("account-a", { ownerId: "owner-a", frame, request: request("tab-b") });
    } catch (cause) {
      refused = cause;
    }
    expect(refused).toBeInstanceOf(ReviewRecoveryError);
    expect((refused as Error).message).toMatch(/Another tab/);
    expect(readPendingReview("account-a")?.request.mutation_id).toBe("tab-a");
    // Other accounts keep their own slot.
    retainPendingReview("account-b", { ownerId: "owner-b", frame, request: request("tab-b") });
    expect(readPendingReview("account-b")?.request.mutation_id).toBe("tab-b");
  });
  it("reports an unreadable copy as a recovery problem that only an explicit discard clears", async () => {
    localStorage.setItem("ultra.training-review.pending.v1:account-a", "{not json");
    expect(() => readPendingReview("account-a")).toThrow(ReviewRecoveryError);
    expect(readRawPendingReview("account-a")).toBe("{not json");
    await expect(settleTrainingReviewBeforeDeparture("account-a")).rejects.toThrow(ReviewRecoveryError);
    expect(() =>
      retainPendingReview("account-a", {
        ownerId: "owner-a",
        frame: reviewFixture(),
        request: {
          mutation_id: "fresh",
          expected_revision: 1,
          annotations: [],
          status: "draft",
          full_frame_reviewed: false,
        },
      }),
    ).toThrow(ReviewRecoveryError);
    clearTrainingReviewRecovery("account-a");
    expect(readRawPendingReview("account-a")).toBeNull();
    await expect(settleTrainingReviewBeforeDeparture("account-a")).resolves.toBeUndefined();
  });
});
