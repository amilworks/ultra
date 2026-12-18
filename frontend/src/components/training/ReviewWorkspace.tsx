import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  CheckCheck,
  Download,
  Grid2X2,
  ImagePlus,
  Pencil,
  Plus,
  RefreshCw,
  ScanSearch,
  SkipForward,
  Undo2,
  X,
} from "lucide-react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiError, type ApiClient } from "@/lib/api";
import type { TrainingJobProgress } from "@/features/training/jobs";
import {
  buildReviewQueue,
  deferredFrame,
  needsScore,
  pendingBoxes,
  frameCanComplete,
  reviewClassName,
  validBox,
  type ReviewAnnotation,
  type ReviewFrame,
  type ReviewProposal,
  type ReviewUpdate,
} from "@/features/training/review";
import {
  clearPendingReview,
  clearTrainingReviewRecovery,
  readPendingReview,
  readRawPendingReview,
  retainPendingReview,
  ReviewRecoveryError,
  trackReviewWrite,
  type PendingReview,
} from "@/features/training/reviewRecovery";
import type { ResourceRecord } from "@/types";
import { AddReviewFrames } from "./AddReviewFrames";
import { ReviewImage, type ReviewEdit } from "./ReviewImage";

const MODEL = "yolov5_rarespot";
type Selection = { frameId: string; proposalId: string | null };
type Undo = { frame: ReviewFrame; revision: number };
// Mutation ids must match the server pattern ^[a-zA-Z0-9_-]{1,128}$; randomUUID
// is missing outside secure contexts (plain-HTTP LAN hosts).
const reviewId = () =>
  typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
const messageForError = (cause: unknown) =>
  cause instanceof Error ? cause.message : "This request could not be completed.";
// A device recovery copy this workspace cannot use: unreadable, or bound to
// another owner. It blocks new decisions until it is downloaded or discarded.
type RecoveryProblem = { message: string; raw: string | null };
// A decision the server refused (404/409) with no in-memory draft to compare.
type LostDecision = { frame_id: string; source_name: string; request: ReviewUpdate };
const jsonHref = (value: unknown) =>
  "data:application/json;charset=utf-8," +
  encodeURIComponent(typeof value === "string" ? value : JSON.stringify(value));

export function ReviewWorkspace({
  apiClient,
  resources,
  ownerScope,
  active,
  onCompletedChange,
  onOpenTraining,
}: {
  apiClient: ApiClient;
  resources: ResourceRecord[];
  resourcesLoading: boolean;
  resourcesError: string | null;
  ownerScope: string;
  active: boolean;
  onCompletedChange?: (count: number) => void;
  onOpenTraining: () => void;
}) {
  const [frames, setFrames] = useState<ReviewFrame[]>([]),
    [ownerId, setOwnerId] = useState("");
  const [loading, setLoading] = useState(true),
    [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [contextChoice, setContext] = useState<"crop" | "frame">("crop"),
    [layout, setLayout] = useState<"focus" | "grid">("focus");
  const [draft, setEditing] = useState<ReviewEdit | null>(null),
    [undo, setUndo] = useState<Undo | null>(null);
  const [saving, setSaving] = useState(false),
    [pending, setPending] = useState<PendingReview | null>(null);
  const [notice, setNotice] = useState("");
  const [conflict, setConflict] = useState<ReviewEdit | null>(null);
  const [lostDecision, setLostDecision] = useState<LostDecision | null>(null);
  const [recoveryProblem, setRecoveryProblem] = useState<RecoveryProblem | null>(null);
  const [discarding, setDiscarding] = useState<"pending" | "problem" | null>(null);
  const [activeVersion, setActiveVersion] = useState<string>();
  const [job, setJob] = useState<TrainingJobProgress | null>(null);
  const [scoreError, setScoreError] = useState(false);
  const scoreLock = useRef(false);
  const [confirmedFrame, setConfirmedFrame] = useState<string | null>(null);
  const [imageState, setImageState] = useState<{ id: string; status: "ready" | "error" } | null>(null);
  const [imageAttempt, setImageAttempt] = useState(0),
    [addDialogOpen, setAddDialogOpen] = useState(false);
  const [visibleFrames, setVisibleFrames] = useState(24);
  const lifecycle = useRef(0),
    writeLock = useRef(false);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const queue = useMemo(() => buildReviewQueue(frames, activeVersion), [frames, activeVersion]);
  const later = frames.filter(deferredFrame);
  const awaiting = frames.filter((f) => needsScore(f, activeVersion));
  const scoring = job?.status === "queued" || job?.status === "running";
  const failedScore = scoreError || job?.status === "failed" || job?.status === "canceled";
  const fallback = queue[0];
  const selected =
    selection && frames.find((f) => f.frame_id === selection.frameId && !needsScore(f, activeVersion));
  const frame = selected || fallback?.frame || null;
  const proposalId = selected ? selection?.proposalId : fallback?.proposal?.id;
  const editing =
    draft &&
    frame &&
    draft.frameId === frame.frame_id &&
    draft.sha === frame.source_sha256 &&
    draft.revision === frame.revision
      ? draft
      : null;
  const recoverable =
    conflict &&
    frames.find(
      (f) =>
        f.frame_id === conflict.frameId &&
        f.source_sha256 === conflict.sha &&
        f.status === "draft" &&
        (conflict.added ||
          f.proposals.some((p) => p.id === conflict.id) ||
          f.annotations.some((a) => a.id === conflict.id)),
    );
  const proposal: ReviewProposal | ReviewAnnotation | null = frame
    ? (frame.proposals.find((p) => p.id === proposalId) ??
      frame.annotations.find((a) => a.id === proposalId) ??
      null)
    : null;
  const chosen = frame && proposal ? (frame.annotations.find((a) => a.id === proposal.id) ?? proposal) : null;
  const context = chosen ? contextChoice : "frame";
  const locked = saving || !!pending || !!recoveryProblem || loading;
  const imageReady = imageState?.id === frame?.frame_id && imageState?.status === "ready";
  const completed = frames.filter((f) => f.status === "complete").length;
  // Derived once per frame revision: frames can carry thousands of boxes.
  const frameIndex = useMemo(
    () =>
      frame && {
        canComplete: frameCanComplete(frame),
        annotations: new Map(frame.annotations.map((a) => [a.id, a])),
        proposalIds: new Set(frame.proposals.map((p) => p.id)),
      },
    [frame],
  );
  const canComplete = !!frameIndex?.canComplete;
  const nextQuestion = (f: ReviewFrame, exclude?: string) => {
    const next = pendingBoxes(f).find((p) => p.id !== exclude);
    return { frameId: f.frame_id, proposalId: next?.id ?? null };
  };
  const reviewLater = () => {
    const f = later.find((r) => r !== frame) ?? later[0];
    if (f)
      select({
        frameId: f.frame_id,
        proposalId: f.annotations.find((a) => a.decision === "deferred")?.id ?? null,
      });
  };

  const refresh = useCallback(async () => {
    const token = lifecycle.current;
    setLoading(true);
    setError(null);
    try {
      const all: ReviewFrame[] = [];
      let offset = 0,
        principal = "";
      let version: string | undefined;
      let score: TrainingJobProgress | null = null;
      for (;;) {
        const page = await apiClient.listTrainingReviewFrames(MODEL, offset);
        if (principal && principal !== page.owner_id)
          throw new Error("Your account changed. Reload the review workspace.");
        principal = page.owner_id;
        if (offset === 0) {
          version = page.active_version;
          score = page.scoring_job ?? null;
        }
        if (page.frames.some((f) => f.model_key !== MODEL))
          throw new Error("The review queue belongs to a different model.");
        all.push(...page.frames);
        if (!page.has_more) break;
        if (!page.frames.length || page.offset !== offset)
          throw new Error("Couldn’t read the next page of images.");
        offset += page.frames.length;
      }
      let saved: PendingReview | null = null,
        problem: RecoveryProblem | null = null;
      try {
        saved = readPendingReview(ownerScope);
      } catch (cause) {
        if (!(cause instanceof ReviewRecoveryError)) throw cause;
        problem = { message: cause.message, raw: readRawPendingReview(ownerScope) };
      }
      if (saved && saved.ownerId !== principal) {
        problem = {
          message: "The review decision saved on this device belongs to another account.",
          raw: readRawPendingReview(ownerScope),
        };
        saved = null;
      }
      if (lifecycle.current !== token) return;
      setActiveVersion(version);
      setJob(score);
      setConfirmedFrame(null);
      setFrames(all);
      setOwnerId(principal);
      setPending(saved);
      setRecoveryProblem(problem);
      setScoreError(false);
      setSelection((previous) =>
        previous &&
        all.some(
          (f) =>
            f.frame_id === previous.frameId &&
            (!previous.proposalId ||
              [...f.annotations, ...f.proposals].some((a) => a.id === previous.proposalId)),
        )
          ? previous
          : null,
      );
      if (saved) {
        setSelection({ frameId: saved.frame.frame_id, proposalId: null });
        setNotice("Retry your earlier save to confirm it.");
      }
    } catch (cause) {
      if (lifecycle.current === token) setError(messageForError(cause));
    } finally {
      if (lifecycle.current === token) setLoading(false);
    }
  }, [apiClient, ownerScope]);

  useEffect(() => {
    const token = ++lifecycle.current;
    const timer = window.setTimeout(() => void refresh(), 0);
    return () => {
      window.clearTimeout(timer);
      lifecycle.current = token + 1;
    };
  }, [refresh]);
  useEffect(() => {
    onCompletedChange?.(completed);
  }, [completed, onCompletedChange]);
  useEffect(() => {
    if (!pending && !saving) return;
    const protect = (event: BeforeUnloadEvent) => {
      // A copy discarded explicitly (at sign-out, before this view unmounts)
      // no longer needs protecting; an in-flight write always does.
      if (!writeLock.current && !readRawPendingReview(ownerScope)) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", protect);
    return () => window.removeEventListener("beforeunload", protect);
  }, [pending, saving, ownerScope]);

  const startScoring = useCallback(async () => {
    if (scoreLock.current) return;
    scoreLock.current = true;
    setScoreError(false);
    try {
      const result = await apiClient.suggestTrainingReviews(MODEL);
      if (result.status === "succeeded") await refresh();
      else setJob(result);
    } catch {
      setScoreError(true);
    } finally {
      scoreLock.current = false;
    }
  }, [apiClient, refresh]);
  const canRefresh = active && !locked && !editing && !addDialogOpen;
  useEffect(() => {
    if (!canRefresh || !awaiting.length || failedScore || scoring || error) return;
    const timer = window.setTimeout(() => void startScoring(), 50);
    return () => window.clearTimeout(timer);
  }, [canRefresh, awaiting.length, failedScore, scoring, startScoring, error]);
  useEffect(() => {
    if (!canRefresh || !job || !scoring) return;
    let canceled = false;
    const timer = window.setTimeout(async () => {
      try {
        const next = await apiClient.getTrainingJobProgress(job.job_id, MODEL);
        if (canceled) return;
        if (next.status === "succeeded") await refresh();
        else setJob(next);
      } catch {
        if (!canceled) {
          setScoreError(true);
          setJob(null);
        }
      }
    }, 2000);
    return () => {
      canceled = true;
      window.clearTimeout(timer);
    };
  }, [apiClient, canRefresh, job, scoring, refresh]);
  // Check the version on return to this browser or after another reviewer
  // promotes. An edit, pending save or dialog must never lose its image.
  const trackingModel = frames.some((f) => f.status === "draft" && f.suggestion?.revision === f.revision);
  useEffect(() => {
    if (!trackingModel || !canRefresh || scoring || !activeVersion) return;
    let canceled = false;
    const check = async () => {
      if (document.visibilityState !== "visible") return;
      try {
        const status = await apiClient.getTrainingModelStatus(MODEL);
        if (!canceled && status.active_model_version && status.active_model_version !== activeVersion)
          await refresh();
      } catch {
        /* Keep the current image available while disconnected. */
      }
    };
    const timer = window.setInterval(check, 60000);
    document.addEventListener("visibilitychange", check);
    return () => {
      canceled = true;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", check);
    };
  }, [trackingModel, canRefresh, activeVersion, apiClient, refresh, scoring]);

  // Recheck the active model when returning from the versions page.
  const wasActive = useRef(active);
  useEffect(() => {
    const returned = active && !wasActive.current;
    wasActive.current = active;
    if (!returned || !canRefresh) return;
    const timer = window.setTimeout(() => void refresh(), 0);
    return () => window.clearTimeout(timer);
  }, [active, canRefresh, refresh]);

  const save = useCallback(
    async (attempt: PendingReview, next?: Selection, isUndo = false) => {
      if (writeLock.current) return;
      const token = lifecycle.current;
      try {
        retainPendingReview(ownerScope, attempt);
      } catch (cause) {
        // Recovery problems carry a specific, user-facing reason. Storage
        // exceptions (quota, access) do not, so they keep the generic text.
        setError(
          cause instanceof ReviewRecoveryError
            ? cause.message
            : "Browser recovery storage is unavailable. Free space or enable storage before saving a review.",
        );
        return;
      }
      writeLock.current = true;
      setSaving(true);
      setPending(attempt);
      setError(null);
      setNotice("Saving…");
      try {
        const receipt = await trackReviewWrite(
          ownerScope,
          apiClient
            .updateTrainingReviewFrame(MODEL, attempt.frame.frame_id, attempt.request)
            .then((receipt) => {
              clearPendingReview(ownerScope, attempt.request.mutation_id);
              return receipt;
            }),
        );
        if (lifecycle.current !== token) return;
        const current = frames.find((f) => f.frame_id === attempt.frame.frame_id);
        if (
          !current ||
          current.source_sha256 !== receipt.frame.source_sha256 ||
          current.revision > receipt.frame.revision
        ) {
          setPending(null);
          setEditing(null);
          setUndo(null);
          setSelection(null);
          setNotice("Earlier save confirmed. Showing the latest review.");
          await refresh();
          return;
        }
        setFrames((previous) =>
          previous.map((f) =>
            f.frame_id === receipt.frame.frame_id && f.revision < receipt.frame.revision ? receipt.frame : f,
          ),
        );
        setPending(null);
        setEditing(null);
        setUndo(isUndo ? null : { frame: attempt.frame, revision: receipt.frame.revision });
        setSelection(
          receipt.frame.status === "complete" || (!next && deferredFrame(receipt.frame))
            ? null
            : (next ?? nextQuestion(receipt.frame)),
        );
        setContext(next && !next.proposalId && receipt.frame.status !== "complete" ? "frame" : "crop");
        setNotice(
          isUndo
            ? "Last change undone."
            : receipt.frame.status === "complete"
              ? "Frame completed"
              : deferredFrame(receipt.frame)
                ? "Saved for later"
                : "Saved",
        );
        workspaceRef.current?.focus({ preventScroll: true });
      } catch (cause) {
        if (lifecycle.current !== token) return;
        // 401 is not applied server-side and is safe to retry with the same
        // mutation_id after signing in again, so its recovery copy is kept.
        const deterministic =
          cause instanceof ApiError && [400, 403, 404, 409, 413, 422].includes(cause.status);
        if (deterministic) {
          clearPendingReview(ownerScope, attempt.request.mutation_id);
          setPending(null);
          if (cause instanceof ApiError && [404, 409].includes(cause.status)) {
            setConflict(editing);
            // Without a draft to compare (a reload, or a plain decision), keep
            // the refused request downloadable instead of dropping it.
            setLostDecision(
              editing
                ? null
                : {
                    frame_id: attempt.frame.frame_id,
                    source_name: attempt.frame.source_name,
                    request: attempt.request,
                  },
            );
            setEditing(null);
            setUndo(null);
            setSelection(null);
            setConfirmedFrame(null);
            setContext("crop");
            await refresh();
            setNotice("");
            // The server keeps a bounded number of receipts per frame, so a 409
            // can also answer a replay of a decision that was applied and then
            // superseded: it does not prove the change was never applied.
            setError(
              cause.status === 409
                ? attempt.frame.source_name +
                    " changed since this decision (it may have been applied and then replaced). Check the current image."
                : attempt.frame.source_name + " changed or was removed. Your change was not applied.",
            );
          } else setError(messageForError(cause));
        } else if (cause instanceof ApiError && cause.status === 401) {
          setNotice("Your decision is saved on this device.");
          setError(
            "Your session has expired. Reload this page and sign in again — your decision stays on this device — then Retry save.",
          );
        } else {
          setNotice("Your decision is saved locally. Retry to confirm it.");
          setError(messageForError(cause));
        }
      } finally {
        writeLock.current = false;
        if (lifecycle.current === token) setSaving(false);
      }
    },
    [apiClient, ownerScope, refresh, frames, editing],
  );

  const submit = (
    annotations: ReviewAnnotation[],
    status: ReviewFrame["status"] = "draft",
    next?: Selection,
    isUndo = false,
    target = frame,
  ) => {
    if (!target || locked || !ownerId) return;
    void save(
      {
        ownerId,
        frame: target,
        request: {
          mutation_id: reviewId(),
          expected_revision: target.revision,
          annotations,
          status,
          full_frame_reviewed: status === "complete",
        },
      },
      next,
      isUndo,
    );
  };
  const select = (next: Selection) => {
    if (locked || editing) return;
    setSelection(next);
    setConfirmedFrame(null);
    setContext(next.proposalId ? "crop" : "frame");
    setLayout("focus");
    setError(null);
  };
  // Explicit, confirmed give-up of an unconfirmed or unusable recovery copy.
  // Only the copy the reviewer saw is removed: another tab may have replaced
  // it since, and refresh then shows that newer copy instead. An applied
  // mutation is already durable server-side; refresh reconciles.
  const discardRecovery = () => {
    try {
      if (discarding === "pending" && pending) clearPendingReview(ownerScope, pending.request.mutation_id);
      else if (readRawPendingReview(ownerScope) === recoveryProblem?.raw) clearTrainingReviewRecovery(ownerScope);
    } catch {
      /* An unreadable copy is reported by the refresh below. */
    }
    setDiscarding(null);
    setPending(null);
    setRecoveryProblem(null);
    setNotice("");
    setError(null);
    void refresh();
  };
  const decide = (decision: ReviewAnnotation["decision"]) => {
    if (
      !frame ||
      !chosen ||
      editing ||
      locked ||
      !imageReady ||
      frame.status === "complete" ||
      needsScore(frame, activeVersion)
    )
      return;
    if (decision === "accepted" && !validBox(chosen.box, frame.width, frame.height)) return;
    const annotation: ReviewAnnotation = {
      id: chosen.id,
      class_name: chosen.class_name,
      box: chosen.box,
      decision,
    };
    const annotations = [...frame.annotations.filter((a) => a.id !== chosen.id), annotation];
    submit(annotations, "draft", decision === "deferred" ? undefined : nextQuestion(frame, chosen.id));
  };
  const startEdit = (added: boolean) => {
    if (!frame || locked || !imageReady || frame.status === "complete" || (!added && !chosen)) return;
    setEditing({
      frameId: frame.frame_id,
      sha: frame.source_sha256,
      revision: frame.revision,
      id: added ? `manual_${reviewId()}` : chosen!.id,
      class_name: chosen?.class_name ?? "prairie_dog",
      box: added ? null : { ...chosen!.box },
      added,
    });
    if (added) setContext("frame");
  };
  const saveEdit = () => {
    if (!frame || !imageReady || !editing?.box || !validBox(editing.box, frame.width, frame.height)) return;
    const annotation: ReviewAnnotation = {
      id: editing.id,
      class_name: editing.class_name,
      box: editing.box,
      decision: "accepted",
    };
    submit(
      [...frame.annotations.filter((a) => a.id !== editing.id), annotation],
      "draft",
      nextQuestion(frame, editing.id),
    );
  };
  const undoLast = () => {
    if (!undo || locked || editing) return;
    const latest = frames.find((f) => f.frame_id === undo.frame.frame_id);
    if (!latest || latest.revision !== undo.revision) {
      setUndo(null);
      setError("This frame has changed since that decision. Open it to review the current annotations.");
      return;
    }
    submit(undo.frame.annotations, undo.frame.status, nextQuestion(undo.frame), true, latest);
  };
  useEffect(() => {
    const keyboard = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.isComposing ||
        document.querySelector('[role="dialog"],[role="alertdialog"],[role="menu"]')
      )
        return;
      if (
        !active ||
        addDialogOpen ||
        event.repeat ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        locked ||
        layout !== "focus"
      )
        return;
      const target = event.target as HTMLElement;
      if (
        !(target instanceof HTMLElement) ||
        (target !== document.body && !workspaceRef.current?.contains(target))
      )
        return;
      const key = event.key.toLowerCase();
      const field = target.closest("input,textarea,select,[contenteditable=true],[role=dialog]");
      // Escape still cancels an edit from the editor's own coordinate fields.
      if (field && !(editing && key === "escape" && field.closest(".training-review-editor"))) return;
      if (editing) {
        if (key === "escape") {
          setEditing(null);
          workspaceRef.current?.focus({ preventScroll: true });
        }
        else if (key === "enter" && !target.closest("button,a,summary,[role=button]")) saveEdit();
        else if (key === "1" || key === "2")
          setEditing({ ...editing, class_name: key === "1" ? "prairie_dog" : "burrow" });
        else return;
      } else if (key === "y") decide("accepted");
      else if (key === "n") decide("rejected");
      else if (key === "s") decide("deferred");
      else if (key === "b") startEdit(false);
      else if (key === "z") undoLast();
      else return;
      event.preventDefault();
    };
    document.addEventListener("keydown", keyboard);
    return () => document.removeEventListener("keydown", keyboard);
  });
  const addFrames = (added: ReviewFrame[]) => {
    setFrames((previous) => {
      const ids = new Set(previous.map((f) => f.frame_id));
      return [
        ...previous,
        ...added.filter((f) => {
          if (ids.has(f.frame_id)) return false;
          ids.add(f.frame_id);
          return true;
        }),
      ];
    });
    setSelection(null);
    setContext("crop");
    setLayout("focus");
    setNotice("");
    setScoreError(false);
    if (added.some((f) => needsScore(f, activeVersion)))
      setJob((previous) => (previous && ["failed", "canceled"].includes(previous.status) ? null : previous));
  };

  return (
    <div ref={workspaceRef} className="training-review" tabIndex={-1}>
      <div className="training-review-heading">
        <div className="review-progress-summary">
          <span>
            {frames.length ? (
              <>
                <strong>
                  {completed} of {frames.length}
                </strong>{" "}
                complete
              </>
            ) : (
              "Survey images"
            )}
          </span>
          {!!frames.length && <progress aria-label="Images completed" max={frames.length} value={completed} />}
          {!!later.length && (
            <Button size="sm" variant="ghost" disabled={locked || !!editing} onClick={reviewLater}>
              Later ({later.length})
            </Button>
          )}
        </div>
        <div className="training-review-toolbar-actions">
          <AddReviewFrames
            apiClient={apiClient}
            modelKey={MODEL}
            resources={resources}
            frames={frames}
            disabled={locked || !!editing}
            ownerScope={ownerScope}
            onAdded={addFrames}
            onOpenChange={setAddDialogOpen}
          />
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Refresh review pool"
            disabled={locked || !!editing}
            onClick={() => void refresh()}
          >
            <RefreshCw aria-hidden />
          </Button>
          <div className="training-review-segment" aria-label="Review layout">
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Focus review"
              aria-pressed={layout === "focus"}
              disabled={locked || !!editing}
              onClick={() => setLayout("focus")}
            >
              <ScanSearch aria-hidden />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Frame grid"
              aria-pressed={layout === "grid"}
              disabled={locked || !!editing}
              onClick={() => setLayout("grid")}
            >
              <Grid2X2 aria-hidden />
            </Button>
          </div>
        </div>
      </div>
      {awaiting.length > 0 && (
        <div role="status" className="review-scoring">
          {failedScore ? (
            <>
              RareSpot couldn’t finish. Your reviews are safe.{" "}
              <Button variant="outline" size="sm" onClick={() => void startScoring()}>
                Try again
              </Button>
            </>
          ) : (
            <>
              Finding suggestions for {awaiting.length} {awaiting.length === 1 ? "image" : "images"}…
            </>
          )}
        </div>
      )}
      {conflict && (
        <div className="training-review-recovery">
          {recoverable && (
            <Button
              variant="outline"
              size="sm"
              disabled={locked || !!editing}
              onClick={() => {
                select({ frameId: recoverable.frame_id, proposalId: conflict.added ? null : conflict.id });
                setEditing({ ...conflict, revision: recoverable.revision });
                setConflict(null);
                setNotice("Check your edit against the latest image before saving.");
              }}
            >
              Compare my edit
            </Button>
          )}
          <a download="unsaved-review.json" href={jsonHref(conflict)}>
            Download unsaved edit
          </a>
          <Button variant="ghost" size="sm" onClick={() => setConflict(null)}>
            Dismiss
          </Button>
        </div>
      )}
      {lostDecision && !conflict && (
        <div className="training-review-recovery">
          <a download="unsaved-review.json" href={jsonHref(lostDecision)}>
            Download unsaved decision
          </a>
          <Button variant="ghost" size="sm" onClick={() => setLostDecision(null)}>
            Dismiss
          </Button>
        </div>
      )}
      {recoveryProblem && (
        <div className="training-review-recovery" role="alert">
          <span>
            {recoveryProblem.message} Download it to keep a copy, or discard it to keep reviewing.
          </span>
          {recoveryProblem.raw && (
            <a download="unconfirmed-review.json" href={jsonHref(recoveryProblem.raw)}>
              Download saved decision
            </a>
          )}
          <Button variant="outline" size="sm" onClick={() => setDiscarding("problem")}>
            Discard saved decision
          </Button>
        </div>
      )}
      {error && (
        <p role="alert" className="training-inline-error">
          {error}
        </p>
      )}
      {pending && !saving && (
        <div className="training-review-recovery" role="status">
          <span>A saved decision needs confirmation before you continue.</span>
          <Button variant="outline" size="sm" onClick={() => void save(pending)}>
            Retry save
          </Button>
          <Button variant="ghost" size="sm" onClick={() => setDiscarding("pending")}>
            Discard this decision
          </Button>
        </div>
      )}
      <AlertDialog
        open={discarding !== null}
        onOpenChange={(open) => {
          if (!open) setDiscarding(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {discarding === "pending" ? "Discard this decision?" : "Discard the saved decision?"}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {discarding === "pending"
                ? "Ultra couldn’t confirm that this decision was saved. If it wasn’t, discarding loses it. Download a copy first to keep it."
                : "This device holds a review decision that can’t be confirmed here. Discarding removes it from this device. Download a copy first to keep it."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            {(discarding === "pending" ? pending : recoveryProblem?.raw) && (
              <Button variant="ghost" asChild>
                <a
                  download="unconfirmed-review.json"
                  href={jsonHref(
                    discarding === "pending" && pending
                      ? {
                          frame_id: pending.frame.frame_id,
                          source_name: pending.frame.source_name,
                          request: pending.request,
                        }
                      : recoveryProblem?.raw,
                  )}
                >
                  <Download aria-hidden />
                  Download a copy
                </a>
              </Button>
            )}
            <AlertDialogCancel>Keep it</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={discardRecovery}>
              Discard decision
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      {loading && !frames.length ? (
        <div className="training-review-empty" role="status">
          <ScanSearch aria-hidden />
          <h3>Loading your review pool…</h3>
        </div>
      ) : (!frame && layout === "focus") || !frames.length ? (
        <div className="training-review-empty">
          {frames.length ? <CheckCheck aria-hidden /> : <ImagePlus aria-hidden />}
          <h3>
            {!frames.length
              ? error
                ? "Couldn’t load your images"
                : "Start with a survey image"
              : later.length
                ? "Take another look"
                : awaiting.length
                  ? "Preparing your images"
                  : "All images reviewed"}
          </h3>
          <p>
            {!frames.length
              ? "Add JPEGs from Resources. Check each suggestion, then look through the whole image for anything missed."
              : later.length
                ? "Images saved for later stay out of training until you finish them."
                : awaiting.length
                  ? "Your images will appear here when RareSpot finishes."
                  : "Your confirmed labels are ready to check for the next model update."}
          </p>
          {!!later.length && (
            <Button disabled={locked} onClick={reviewLater}>
              Review uncertain images
            </Button>
          )}
          {completed > 0 && (
            <Button variant={later.length ? "outline" : "default"} onClick={onOpenTraining}>
              Training &amp; versions
            </Button>
          )}
          {error && (
            <Button variant="outline" onClick={() => void refresh()}>
              Try again
            </Button>
          )}
          {undo && (
            <Button variant="ghost" disabled={locked} onClick={undoLast}>
              <Undo2 aria-hidden />
              Undo last change
            </Button>
          )}
        </div>
      ) : layout === "grid" || !frame ? (
        <>
          <div className="training-review-frame-grid">
            {frames.slice(0, visibleFrames).map((f) => (
              <button
                className="training-review-frame-card"
                key={f.frame_id}
                disabled={needsScore(f, activeVersion)}
                onClick={() => select(nextQuestion(f))}
              >
                <img src={apiClient.resourceThumbnailUrl(f.resource_id)} alt="" loading="lazy" />
                <span>{f.source_name}</span>
                <small>
                  {needsScore(f, activeVersion)
                    ? "Finding suggestions…"
                    : deferredFrame(f)
                      ? "Saved for later"
                      : f.status === "complete"
                        ? "Completed"
                        : `${f.annotations.length} decisions · ${f.proposals.length} proposals`}
                </small>
              </button>
            ))}
          </div>
          {visibleFrames < frames.length && (
            <Button variant="ghost" onClick={() => setVisibleFrames((n) => n + 24)}>
              Show more frames
            </Button>
          )}
        </>
      ) : (
        <div className="training-review-layout">
          <div className="training-review-stage">
            <div className="training-review-source-row">
              <span>{frame.source_name}</span>
              <div className="training-review-segment" aria-label="Image context">
                <Button
                  variant="ghost"
                  size="sm"
                  aria-pressed={context === "crop"}
                  disabled={!chosen || !!editing || locked}
                  onClick={() => setContext("crop")}
                >
                  Close-up
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  aria-pressed={context === "frame"}
                  disabled={!!editing || locked}
                  onClick={() => setContext("frame")}
                >
                  Full frame
                </Button>
              </div>
            </div>
            <ReviewImage
              key={frame.frame_id + frame.source_sha256}
              frame={frame}
              proposal={proposal}
              imageUrl={`${apiClient.trainingReviewImageUrl(MODEL, frame.frame_id)}?attempt=${imageAttempt}`}
              context={context}
              editing={editing}
              locked={locked || !imageReady}
              onEdit={setEditing}
              onLoad={() => setImageState({ id: frame.frame_id, status: "ready" })}
              onError={() => setImageState({ id: frame.frame_id, status: "error" })}
            />
            {imageState?.id === frame.frame_id && imageState.status === "error" && (
              <div className="training-review-image-error" role="alert">
                This source image could not be loaded.
                <Button variant="ghost" size="sm" onClick={() => setImageAttempt((n) => n + 1)}>
                  Retry image
                </Button>
              </div>
            )}
            <div className="training-review-image-caption">
              <span>
                {frame.width.toLocaleString()} × {frame.height.toLocaleString()} px ·{" "}
                {frame.prediction_source || frame.provenance.startsWith("Imported")
                  ? "Imported boxes"
                  : frame.provenance}
              </span>
              {frame.suggestion?.version_id && frame.suggestion.version_id !== activeVersion && (
                <span>Earlier model · review in progress</span>
              )}
            </div>
          </div>
          <aside className="training-review-session" aria-label="Image review">
            <div className="review-decision">
              <div className="review-step">
                {editing
                  ? "Edit label"
                  : frame.status === "complete"
                    ? "Complete"
                    : chosen
                      ? deferredFrame(frame)
                        ? "Saved for later"
                        : "Suggestion " +
                          Math.min(
                            frame.proposals.length,
                            frame.proposals.length - pendingBoxes(frame).length + 1,
                          ) +
                          " of " +
                          frame.proposals.length
                      : "Full image"}
              </div>
              {editing ? (
                <div className="training-review-editor">
                  <div>
                    <h3>{editing.added ? "Mark a missed object" : "Correct this annotation"}</h3>
                    <p>Draw a box or drag its corners. Confirm the class below.</p>
                  </div>
                  <div className="training-review-class-picker">
                    {(["prairie_dog", "burrow"] as const).map((name, i) => (
                      <Button
                        key={name}
                        variant="outline"
                        size="sm"
                        aria-pressed={editing.class_name === name}
                        aria-keyshortcuts={String(i + 1)}
                        disabled={locked}
                        onClick={() => setEditing({ ...editing, class_name: name })}
                      >
                        <span className="training-review-dot" data-class={name} />
                        {reviewClassName(name)}
                        <kbd aria-hidden>{i + 1}</kbd>
                      </Button>
                    ))}
                  </div>
                  <details className="training-review-coordinates">
                    <summary>Edit box coordinates</summary>
                    <div>
                      {(["x", "y", "width", "height"] as const).map((key) => (
                        <div key={key}>
                          <Label htmlFor={`review-${key}`}>
                            {key === "x" || key === "y"
                              ? key.toUpperCase()
                              : key === "width"
                                ? "Width"
                                : "Height"}{" "}
                            · px
                          </Label>
                          <Input
                            id={`review-${key}`}
                            type="number"
                            step="any"
                            min={key === "x" || key === "y" ? 0 : 2}
                            value={editing.box?.[key] ?? ""}
                            disabled={locked}
                            onChange={(event) =>
                              setEditing({
                                ...editing,
                                box: {
                                  ...(editing.box ?? { x: 0, y: 0, width: 2, height: 2 }),
                                  [key]: Number(event.target.value),
                                },
                              })
                            }
                          />
                        </div>
                      ))}
                    </div>
                  </details>
                  {editing.box && !validBox(editing.box, frame.width, frame.height) && (
                    <p role="status">Draw a box at least two pixels wide and tall inside the image.</p>
                  )}
                  <div className="training-review-actions">
                    <Button
                      aria-keyshortcuts="Enter"
                      disabled={
                        locked ||
                        !imageReady ||
                        !editing.box ||
                        !validBox(editing.box, frame.width, frame.height)
                      }
                      onClick={saveEdit}
                    >
                      Save {editing.added ? "annotation" : "correction"}
                      <kbd aria-hidden>↵</kbd>
                    </Button>
                    <Button
                      variant="ghost"
                      aria-keyshortcuts="Escape"
                      disabled={locked}
                      onClick={() => setEditing(null)}
                    >
                      Cancel<kbd aria-hidden>Esc</kbd>
                    </Button>
                  </div>
                </div>
              ) : frame.status === "complete" ? (
                <div className="training-review-complete">
                  <div>
                    <h3>
                      <CheckCheck aria-hidden />
                      Frame reviewed
                    </h3>
                    <p>Only the boxes you confirmed will count.</p>
                  </div>
                  <div className="training-review-actions">
                    <Button variant="outline" asChild>
                      <a href={apiClient.trainingReviewLabelsUrl(MODEL, frame.frame_id)} download>
                        <Download aria-hidden />
                        Download labels
                      </a>
                    </Button>
                    <Button
                      variant="ghost"
                      disabled={locked}
                      onClick={() => submit(frame.annotations, "draft")}
                    >
                      Reopen review
                    </Button>
                  </div>
                </div>
              ) : chosen ? (
                <>
                  <div className="training-review-question">
                    <h2>Is this a {reviewClassName(chosen.class_name).toLowerCase()}?</h2>
                    <p>Choose No if the outlined object isn’t there.</p>
                  </div>
                  <div className="training-review-decisions">
                    <Button
                      size="lg"
                      aria-keyshortcuts="Y"
                      disabled={locked || !imageReady || !validBox(chosen.box, frame.width, frame.height)}
                      onClick={() => decide("accepted")}
                    >
                      <Check aria-hidden />
                      Yes, correct<kbd aria-hidden>Y</kbd>
                    </Button>
                    <Button
                      variant="outline"
                      size="lg"
                      aria-keyshortcuts="N"
                      disabled={locked || !imageReady}
                      onClick={() => decide("rejected")}
                    >
                      <X aria-hidden />
                      No<kbd aria-hidden>N</kbd>
                    </Button>
                  </div>
                  <div className="training-review-secondary-actions">
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-keyshortcuts="B"
                      disabled={locked || !imageReady}
                      onClick={() => startEdit(false)}
                    >
                      <Pencil aria-hidden />
                      Fix box or label<kbd aria-hidden>B</kbd>
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-keyshortcuts="S"
                      disabled={locked || !imageReady}
                      onClick={() => decide("deferred")}
                    >
                      <SkipForward aria-hidden />
                      Can’t tell<kbd aria-hidden>S</kbd>
                    </Button>
                    {canComplete && (
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={locked}
                        onClick={() => select({ frameId: frame.frame_id, proposalId: null })}
                      >
                        Finish this frame
                      </Button>
                    )}
                  </div>
                </>
              ) : (
                <div className="training-review-frame-check">
                  <h3>Check the full source frame</h3>
                  <p>Look for any prairie dogs or burrows without a box.</p>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => startEdit(true)}
                    disabled={locked || !imageReady}
                  >
                    <Plus aria-hidden />
                    Add missed object
                  </Button>
                  <div className="training-review-annotation-list">
                    {[
                      ...frame.proposals,
                      ...frame.annotations.filter((a) => !frameIndex?.proposalIds.has(a.id)),
                    ].map((p) => {
                      const a = frameIndex?.annotations.get(p.id);
                      return (
                        <button
                          key={p.id}
                          disabled={locked}
                          onClick={() => select({ frameId: frame.frame_id, proposalId: p.id })}
                        >
                          <span className="training-review-dot" data-class={a?.class_name ?? p.class_name} />
                          <span>{reviewClassName(a?.class_name ?? p.class_name)}</span>
                          <small>
                            {!a
                              ? "Needs review"
                              : a.decision === "deferred"
                                ? "Can’t tell · resolve"
                                : a.decision === "rejected"
                                  ? "Rejected"
                                  : "Accepted"}
                          </small>
                          <Pencil aria-hidden size={13} />
                        </button>
                      );
                    })}
                  </div>
                  <Label className="training-review-confirm">
                    <Checkbox
                      checked={confirmedFrame === `${frame.frame_id}:${frame.revision}`}
                      disabled={locked || !imageReady || !canComplete}
                      onCheckedChange={(checked) =>
                        setConfirmedFrame(checked === true ? `${frame.frame_id}:${frame.revision}` : null)
                      }
                    />
                    I checked the whole image for both classes.
                  </Label>
                  <Button
                    disabled={
                      locked ||
                      !imageReady ||
                      !canComplete ||
                      confirmedFrame !== `${frame.frame_id}:${frame.revision}`
                    }
                    onClick={() => submit(frame.annotations, "complete")}
                  >
                    <CheckCheck aria-hidden />
                    Complete frame
                  </Button>
                  {!canComplete && (
                    <p className="training-review-help">Open each remaining box above to check it.</p>
                  )}
                </div>
              )}
              <div className="training-review-save" role="status" aria-live="polite">
                <span>{notice}</span>
                {undo && !editing && (
                  <Button
                    variant="ghost"
                    size="sm"
                    aria-keyshortcuts="Z"
                    disabled={locked}
                    onClick={undoLast}
                  >
                    <Undo2 aria-hidden />
                    Undo<kbd aria-hidden>Z</kbd>
                  </Button>
                )}
              </div>
            </div>
            <div className="review-upcoming">
              {queue.some((item) => item.frame !== frame) && (
                <>
                  <div className="training-review-session-title">Up next</div>
                  <div className="training-review-queue">
                    {queue
                      .filter((item) => item.frame !== frame)
                      .slice(0, 4)
                      .map(({ frame: next }) => (
                        <button
                          key={next.frame_id}
                          aria-label={"Open " + next.source_name}
                          title={next.source_name}
                          disabled={locked || !!editing}
                          onClick={() => select(nextQuestion(next))}
                        >
                          <img src={apiClient.resourceThumbnailUrl(next.resource_id)} alt="" loading="lazy" />
                        </button>
                      ))}
                  </div>
                </>
              )}
              <details>
                <summary>How are images chosen?</summary>
                <p>
                  RareSpot brings uncertain boxes and predictions that change with lighting or blur forward. It
                  spaces out similar images and includes some with no detections to help catch misses.
                </p>
                <p>
                  “Can’t tell” sets an image aside. Only completed images count. You decide when to train a new
                  version.
                </p>
              </details>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
