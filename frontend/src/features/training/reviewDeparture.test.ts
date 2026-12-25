import { readFileSync } from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReviewFrame } from "./review";
import {
  clearTrainingReviewRecovery,
  retainPendingReview,
  ReviewRecoveryError,
  settleTrainingReviewBeforeDeparture,
} from "./reviewRecovery";

const frame = (): ReviewFrame => ({
  frame_id: "frame-a",
  model_key: "yolov5_rarespot",
  resource_id: "resource-a",
  source_name: "survey.JPG",
  source_sha256: "a".repeat(64),
  width: 512,
  height: 320,
  provenance: "Imported proposals",
  status: "draft",
  revision: 1,
  created_at: "2026-11-13T00:00:00Z",
  updated_at: "2026-11-13T00:00:00Z",
  proposals: [],
  annotations: [],
});
const pending = () => ({
  ownerId: "owner-a",
  frame: frame(),
  request: {
    mutation_id: "unconfirmed",
    expected_revision: 1,
    annotations: [],
    status: "draft" as const,
    full_frame_reviewed: false,
  },
});

// App is not rendered in unit tests; like the other App contracts, the sign-out
// wiring is checked against its source.
const appSource = () => readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

describe("training review departure", () => {
  beforeEach(() => localStorage.clear());
  afterEach(() => vi.restoreAllMocks());

  it("holds departure on an unconfirmed save until the copy is explicitly discarded", async () => {
    retainPendingReview("v1:account:a", pending());
    await expect(settleTrainingReviewBeforeDeparture("v1:account:a")).rejects.toThrow(ReviewRecoveryError);
    await expect(settleTrainingReviewBeforeDeparture("v1:account:a")).rejects.toThrow(ReviewRecoveryError);
    clearTrainingReviewRecovery("v1:account:a");
    await expect(settleTrainingReviewBeforeDeparture("v1:account:a")).resolves.toBeUndefined();
  });

  it("never traps departure when storage refuses access", async () => {
    vi.spyOn(window, "localStorage", "get").mockImplementation(() => {
      throw new DOMException("Storage is disabled.", "SecurityError");
    });
    expect(() => clearTrainingReviewRecovery("v1:account:a")).not.toThrow();
    await expect(settleTrainingReviewBeforeDeparture("v1:account:a")).resolves.toBeUndefined();
    let refused: unknown;
    try {
      retainPendingReview("v1:account:a", pending());
    } catch (cause) {
      refused = cause;
    }
    expect(refused).toBeInstanceOf(Error);
    expect(refused).not.toBeInstanceOf(ReviewRecoveryError);
  });

  it("offers a Training-only discard that keeps the copy until the server confirms departure", () => {
    const source = appSource();
    const start = source.indexOf("const leaveAuthenticatedAccount");
    const departure = source.slice(start, source.indexOf("const logoutBisque", start));
    const settle = departure.indexOf("await settleTrainingReviewBeforeDeparture(logoutScope)");
    const skip = departure.indexOf("if (!discardReview) {", settle);
    const hold = departure.indexOf("setUnsafeTrainingDeparture(departure);", settle);
    const fence = departure.indexOf("if (notesRecoveryScopeRef.current !== logoutScope) return;", settle);
    const notesFlush = departure.indexOf(
      "quiesceOwnerBoundNotes(departure, discardUnconfirmed, discardReview)"
    );
    const signedOut = departure.indexOf("requestAuthenticatedAccountDeparture");
    const cleared = departure.indexOf("clearTrainingReviewRecovery(logoutScope);");
    expect(settle).toBeGreaterThan(-1);
    // The dialog says it. A toast as well would say it twice, and on a phone it once lay over the answers.
    expect(departure.slice(settle, hold)).not.toContain("Toast(");
    // Another account may be here once the review write has settled. It is not asked about this one's copy.
    expect(fence).toBeGreaterThan(settle);
    expect(skip).toBeGreaterThan(fence);
    expect(hold).toBeGreaterThan(skip);
    expect(notesFlush).toBeGreaterThan(hold);
    expect(departure.indexOf("return;", hold)).toBeLessThan(notesFlush);
    // A Notes hold carries the review choice, so its continue doesn't ask again.
    const quiesceStart = source.indexOf("const quiesceOwnerBoundNotes");
    const quiesce = source.slice(quiesceStart, source.indexOf("const purgePreparedOwnerState", quiesceStart));
    expect(quiesce).toContain("const flushNotes = notesLogoutFlushRef.current");
    expect(quiesce).toContain("setUnsafeNotesDeparture({ kind: pendingDeparture, discardReview });");
    // The copy is removed only after the server confirms departure, never earlier.
    expect(cleared).toBeGreaterThan(signedOut);
    expect(departure.indexOf("clearTrainingReviewRecovery")).toBe(cleared);

    const dialogStart = source.indexOf("Discard your review decision?");
    expect(dialogStart).toBeGreaterThan(-1);
    const dialog = source.slice(dialogStart, source.indexOf("</ConfirmDialog>", dialogStart));
    expect(dialog).toContain("Stay signed in");
    expect(dialog).toContain("reload this page and sign in again");
    expect(dialog).not.toContain("clearTrainingReviewRecovery");
    // discardUnconfirmed=true would also skip the Notes flush and purge drafts.
    expect(dialog).toContain("void leaveAuthenticatedAccount(departure, false, true);");

    const notesStart = source.indexOf("Discard unsaved note changes?");
    expect(notesStart).toBeGreaterThan(-1);
    const notesDialog = source.slice(notesStart, source.indexOf("</ConfirmDialog>", notesStart));
    expect(notesDialog).toContain("const { kind: departure, discardReview } = unsafeNotesDeparture;");
    expect(notesDialog).toContain("void leaveAuthenticatedAccount(departure, true, discardReview);");
  });

  it("waits for a review write before a WorkOS account unlinks BisQue, and never discards its copy", () => {
    const source = appSource();
    const start = source.indexOf("const unlinkBisqueAccount = useCallback");
    const unlink = source.slice(start, source.indexOf("const promptBisqueAuthentication", start));
    const settle = unlink.indexOf("await settleTrainingReviewBeforeDeparture(ownerScope)");
    expect(settle).toBeGreaterThan(-1);
    expect(unlink.indexOf("quiesceOwnerBoundNotes(", settle)).toBeGreaterThan(settle);
    expect(unlink).not.toContain("clearTrainingReviewRecovery");
    // Nor do the Notes copies take it along when unlinking turns out to sign the account out.
    const purgeStart = source.indexOf("const purgePreparedOwnerState");
    const purge = source.slice(purgeStart, source.indexOf("const leaveAuthenticatedAccount", purgeStart));
    expect(purge).toContain("purgeAndDisableNoteDraftRecovery(");
    expect(purge).not.toContain("clearTrainingReviewRecovery");
  });
});
