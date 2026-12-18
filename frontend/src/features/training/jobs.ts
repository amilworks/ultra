export type TrainingJobProgress = {
  job_id: string; model_key: string; job_type: string;
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  error?: string;
};

export function decodeTrainingJobProgress(value: unknown, expected: { modelKey: string; jobId?: string }): TrainingJobProgress {
  if (!value || typeof value !== "object") throw new Error("Invalid training job response.");
  const row = value as Record<string, unknown>;
  if (typeof row.job_id !== "string" || !row.job_id || (expected.jobId && row.job_id !== expected.jobId) || row.model_key !== expected.modelKey ||
    typeof row.job_type !== "string" || !row.job_type.startsWith("training.") || !["queued", "running", "succeeded", "failed", "canceled"].includes(String(row.status)) ||
    (row.error !== undefined && typeof row.error !== "string")) throw new Error("The training job response could not be verified.");
  return row as TrainingJobProgress;
}
