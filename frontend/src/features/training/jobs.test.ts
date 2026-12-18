import { describe, expect, it } from "vitest";
import { decodeTrainingJobProgress } from "./jobs";

describe("training job progress", () => {
 it("keeps queued work distinct from completed work and checks identity", () => {
  const queued = { job_id: "job-1", model_key: "yolov5_rarespot", job_type: "training.sync", status: "queued" };
  expect(decodeTrainingJobProgress(queued, { modelKey: queued.model_key }).status).toBe("queued");
  expect(decodeTrainingJobProgress({ ...queued, status: "succeeded" }, { modelKey: queued.model_key, jobId: "job-1" }).status).toBe("succeeded");
  expect(() => decodeTrainingJobProgress(queued, { modelKey: queued.model_key, jobId: "another-job" })).toThrow();
  expect(() => decodeTrainingJobProgress(queued, { modelKey: "another-model" })).toThrow();
  expect(() => decodeTrainingJobProgress({ ...queued, status: "finished-maybe" }, { modelKey: queued.model_key })).toThrow();
 });
});
