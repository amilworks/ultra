// The statuses of a run and the events that end it, as the control plane and the agent runtime know them.
// backend/shared/run_contract.json is the common list, and a test on each side compares its names with it.

const ACTIVE_RUN_STATUSES: readonly string[] = ["queued", "running", "waiting_for_input", "waiting_for_task"];

export type FinishedRunStatus = "succeeded" | "failed" | "canceled";

const STATUS_AFTER = new Map<string, FinishedRunStatus>([
  ["run.completed", "succeeded"],
  ["run.failed", "failed"],
  ["run.canceled", "canceled"],
]);

export const isActiveRunStatus = (status: string): boolean => ACTIVE_RUN_STATUSES.includes(status);

/** The status that an event of this kind ends its run with, or null when the run goes on. */
export const statusAfterRunEvent = (eventKind: string): FinishedRunStatus | null =>
  STATUS_AFTER.get(eventKind) ?? null;
