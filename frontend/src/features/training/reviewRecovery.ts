import { decodeReviewFrame, type ReviewFrame, type ReviewUpdate } from "./review";

export type PendingReview = { ownerId: string; frame: ReviewFrame; request: ReviewUpdate };

/** A recovery-copy problem the reviewer can act on. Its message is user-facing. */
export class ReviewRecoveryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ReviewRecoveryError";
  }
}

const prefix = "ultra.training-review.pending.v1:";
const key = (scope: string) => prefix + encodeURIComponent(scope);
const maxRecoveryChars = 3_000_000;
const writes = new Map<string, Promise<unknown>>();

// Storage that cannot be opened cannot hold a recovery copy either, so reads
// treat it as empty and writes fail before any request is sent.
const browserStorage = (): Storage | null => {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
};

export function trackReviewWrite<T>(scope: string, work: Promise<T>): Promise<T> {
  writes.set(scope, work);
  void work.finally(() => { if (writes.get(scope) === work) writes.delete(scope); }).catch(() => {});
  return work;
}

export async function settleTrainingReviewBeforeDeparture(scope: string | null) {
  if (!scope) return;
  await writes.get(scope)?.catch(() => {});
  if (readPendingReview(scope))
    throw new ReviewRecoveryError(
      "A Training review save is unconfirmed. Return to Training and retry it before signing out.",
    );
}

/** The stored copy as written, for download even when it no longer decodes. */
export function readRawPendingReview(scope: string): string | null {
  return browserStorage()?.getItem(key(scope)) ?? null;
}

export function readPendingReview(scope: string): PendingReview | null {
  const raw = readRawPendingReview(scope);
  if (!raw) return null;
  if (raw.length > maxRecoveryChars)
    throw new ReviewRecoveryError("The review decision saved on this device is too large to read.");
  try {
    const value = JSON.parse(raw) as PendingReview;
    const frame = decodeReviewFrame(value.frame);
    if (
      !value.ownerId ||
      typeof value.request?.mutation_id !== "string" ||
      value.request.expected_revision !== frame.revision ||
      !Array.isArray(value.request.annotations)
    )
      throw new Error("shape");
    return { ownerId: value.ownerId, frame, request: value.request };
  } catch {
    throw new ReviewRecoveryError("The review decision saved on this device can’t be read.");
  }
}

export function retainPendingReview(scope: string, pending: PendingReview) {
  const raw = JSON.stringify(pending);
  if (raw.length > maxRecoveryChars)
    throw new ReviewRecoveryError(
      "This frame is too large for safe browser recovery. Split the review into smaller source frames.",
    );
  const storage = browserStorage();
  if (!storage) throw new Error("Browser recovery storage is unavailable.");
  // One unconfirmed mutation per account. Another tab's copy (or one this tab
  // could not read) is never overwritten before its receipt is confirmed;
  // a retry of the same mutation replaces its own copy.
  const existing = readPendingReview(scope);
  if (existing && existing.request.mutation_id !== pending.request.mutation_id)
    throw new ReviewRecoveryError(
      "Another tab has an unconfirmed Training review save. Reload this page to confirm it first.",
    );
  storage.setItem(key(scope), raw);
}

export function clearPendingReview(scope: string, mutationId: string) {
  const pending = readPendingReview(scope);
  if (pending?.request.mutation_id === mutationId) browserStorage()?.removeItem(key(scope));
}

/** Explicitly discard the account's recovery copy, whatever its state. */
export function clearTrainingReviewRecovery(scope: string | null) {
  if (!scope) return;
  try {
    browserStorage()?.removeItem(key(scope));
  } catch {
    // Nothing can be retained in storage that refuses access.
  }
}
