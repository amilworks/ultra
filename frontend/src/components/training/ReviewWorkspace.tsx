import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { Check, Grid2X2, Pencil, Plus, RefreshCw, ScanSearch, SkipForward, X } from "lucide-react";
import { ScreenToolbar } from "@/components/layout/ScreenHeader";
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
import { EmptyState } from "@/components/ui/empty-state";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ListRow } from "@/components/ui/list-row";
import { Loading } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { Status } from "@/components/ui/status";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tip } from "@/components/ui/tooltip";
import { focusHasLeft, useActionFocus } from "@/hooks/use-action-focus";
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
import { cn } from "@/lib/utils";
import type { ResourceRecord } from "@/types";
import { AddReviewFrames, MAX_POOL } from "./AddReviewFrames";
import { ClassName } from "./ClassDot";
import { Fold } from "./Fold";
import { formatCount } from "./format";
import { ReviewImage, type ReviewEdit } from "./ReviewImage";
import { ShortcutKey } from "./ShortcutKey";

const MODEL = "yolov5_rarespot";
type Selection = { frameId: string; proposalId: string | null };
type Undo = { frame: ReviewFrame; revision: number };
// Mutation ids must match the server pattern ^[a-zA-Z0-9_-]{1,128}$; randomUUID
// is missing outside secure contexts (plain-HTTP LAN hosts).
const reviewId = () =>
  typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
/** What went wrong, what to do about it, and the raw message for whoever wants it. */
type Trouble = { title: string; help?: string; details?: string; reload?: boolean };
const rawMessage = (cause: unknown) => (cause instanceof Error ? cause.message : undefined);
/** A failure this workspace can explain in its own words. */
class ReviewTrouble extends Error {}
// A device recovery copy this workspace cannot use: unreadable, or bound to
// another owner. It blocks new decisions until it is downloaded or discarded.
type RecoveryProblem = { message: string; raw: string | null };
// A decision the server refused (404/409) with no in-memory draft to compare.
type LostDecision = { frame_id: string; source_name: string; request: ReviewUpdate };
const jsonHref = (value: unknown) =>
  "data:application/json;charset=utf-8," +
  encodeURIComponent(typeof value === "string" ? value : JSON.stringify(value));
/** The next box of a frame that has no answer yet. Without one, the whole frame is what is left to check. */
const nextQuestion = (f: ReviewFrame, exclude?: string): Selection => ({
  frameId: f.frame_id,
  proposalId: pendingBoxes(f).find((p) => p.id !== exclude)?.id ?? null,
});
/** The box a decision that isn't confirmed is about: the one it answers anew. The next one if it was applied. */
const unconfirmedQuestion = (f: ReviewFrame, { frame: before, request }: PendingReview): Selection => {
  const answer = ({ decision, class_name, box }: ReviewAnnotation) =>
    [decision, class_name, box.x, box.y, box.width, box.height].join();
  const known = new Map(before.annotations.map((a) => [a.id, answer(a)]));
  const proposalId = request.annotations.find((a) => known.get(a.id) !== answer(a))?.id ?? null;
  return f.revision === before.revision && [...f.proposals, ...f.annotations].some((a) => a.id === proposalId)
    ? { frameId: f.frame_id, proposalId }
    : nextQuestion(f);
};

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
    [error, setError] = useState<Trouble | null>(null);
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
  const addButtonRef = useRef<HTMLButtonElement>(null);
  const againRef = useRef<HTMLButtonElement>(null);
  const discardRef = useRef<HTMLButtonElement>(null);
  const tilesRef = useRef<HTMLDivElement>(null);
  // After a save that isn't confirmed the answers stay off, and trying again is the way on. The shortcuts
  // work from the workspace, so that is where the focus goes when nothing else is left.
  const startedBy = useActionFocus(saving || loading, () => againRef.current ?? workspaceRef.current);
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
          throw new ReviewTrouble("Your account changed. Reload this page.");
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
      const undecided = saved && all.find((f) => f.frame_id === saved.frame.frame_id);
      if (saved && undecided) setSelection(unconfirmedQuestion(undecided, saved));
    } catch (cause) {
      if (lifecycle.current === token)
        setError({
          title: "Ultra couldn’t load your images",
          reload: true,
          ...(cause instanceof ReviewTrouble ? { help: cause.message } : { details: rawMessage(cause) }),
        });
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
      startedBy();
      const token = lifecycle.current;
      try {
        retainPendingReview(ownerScope, attempt);
      } catch (cause) {
        // Recovery problems carry a specific, user-facing reason. Storage
        // exceptions (quota, access) do not, so they keep the generic text.
        setError({
          title: "Ultra couldn’t save this decision",
          help:
            cause instanceof ReviewRecoveryError
              ? cause.message
              : "This browser has no storage free to keep a copy while it saves. Free some space or allow storage first.",
        });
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
        // Taken from a field somewhere else, the next letter typed there would be a decision here.
        if (!focusHasLeft(workspaceRef.current)) workspaceRef.current?.focus({ preventScroll: true });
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
                ? {
                    title: attempt.frame.source_name + " changed since this decision",
                    help: "It may have been applied and then replaced. Check the current image.",
                  }
                : {
                    title: attempt.frame.source_name + " changed or was removed",
                    help: "Your change was not applied.",
                  },
            );
          } else {
            setNotice("");
            setError({ title: "Ultra couldn’t save this decision", details: rawMessage(cause) });
          }
        } else if (cause instanceof ApiError && cause.status === 401) {
          setNotice("");
          setError({
            title: "Your session has expired",
            help: "Your decision is kept on this device. Reload this page and sign in again, then try the save again.",
          });
        } else {
          setNotice("");
          setError({
            title: "Ultra couldn’t confirm this decision",
            help: "It’s kept on this device. Try the save again before you continue.",
            details: rawMessage(cause),
          });
        }
      } finally {
        writeLock.current = false;
        if (lifecycle.current === token) setSaving(false);
      }
    },
    [apiClient, ownerScope, refresh, frames, editing, startedBy],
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
    startedBy();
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
    startedBy();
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
    startedBy();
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
  const cancelEdit = () => {
    setEditing(null);
    workspaceRef.current?.focus({ preventScroll: true });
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
      setError({
        title: "This frame has changed since that decision",
        help: "Open it to check the boxes it has now.",
      });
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
        if (key === "escape") cancelEdit();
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

  const openAddDialog = () => setAddDialogOpen(true);
  const reload = () => {
    startedBy();
    void refresh();
  };
  const dismiss = () => {
    startedBy();
    setConflict(null);
    setLostDecision(null);
    setError(null);
  };
  const showMore = () => {
    flushSync(() => setVisibleFrames((n) => n + 24));
    // The button leaves with the last images, so the first one it brought that opens takes the focus from it.
    if (document.activeElement === document.body) {
      const brought = [...(tilesRef.current?.querySelectorAll("button") ?? [])].slice(visibleFrames);
      (brought.find((tile) => !tile.disabled) ?? workspaceRef.current)?.focus({ preventScroll: true });
    }
  };
  const poolFull = frames.length >= MAX_POOL;
  const scoringFailed = awaiting.length > 0 && failedScore;
  const showsImages = layout === "focus" ? !!frame : frames.length > 0;
  const findingSuggestions = `Finding suggestions for ${formatCount(awaiting.length)} ${awaiting.length === 1 ? "image" : "images"}`;
  const editIsValid = !!frame && !!editing?.box && validBox(editing.box, frame.width, frame.height);

  return (
    <div ref={workspaceRef} className="training-review flex flex-col gap-2 outline-none md:gap-3" tabIndex={-1}>
      {frames.length > 0 && (
        <ScreenToolbar className="flex-wrap justify-between">
          <div className="flex items-center gap-1 md:gap-2">
            <Progress
              yours
              inline
              className="text-small text-ink-secondary"
              label={
                <>
                  <span className="font-medium text-foreground tabular-nums">
                    {formatCount(completed)} of {formatCount(frames.length)}
                  </span>{" "}
                  {/* Beside the images saved for later there is no room for the word where it is narrow. */}
                  <span className={cn(later.length && "@max-lg:sr-only")}>complete</span>
                </>
              }
              value={completed}
              max={frames.length}
            />
            {!!later.length && (
              <Button variant="ghost" disabled={locked || !!editing} onClick={reviewLater}>
                Later ({formatCount(later.length)})
              </Button>
            )}
          </div>
          <div className="ml-auto flex items-center gap-2">
            {poolFull && (
              <span className="text-caption text-muted-foreground">
                Full at {formatCount(MAX_POOL)} images
              </span>
            )}
            <Button
              ref={addButtonRef}
              variant="outline"
              className="@max-lg:w-(--control) @max-lg:px-0"
              disabled={locked || !!editing || poolFull}
              onClick={openAddDialog}
            >
              <Plus aria-hidden />
              <span className="@max-lg:sr-only">Add frames</span>
            </Button>
            <Tip label="Refresh">
              <Button
                variant="ghost"
                size="icon"
                aria-label="Refresh review pool"
                disabled={locked || !!editing}
                onClick={reload}
              >
                <RefreshCw aria-hidden />
              </Button>
            </Tip>
            <ToggleGroup
              type="single"
              aria-label="Review layout"
              value={layout}
              disabled={locked || !!editing}
              onValueChange={(next) => next && setLayout(next as typeof layout)}
            >
              <Tip label="One frame">
                <ToggleGroupItem value="focus" aria-label="One frame" className="max-md:has-[>svg:only-child]:w-(--control)">
                  <ScanSearch aria-hidden />
                </ToggleGroupItem>
              </Tip>
              <Tip label="All frames">
                <ToggleGroupItem value="grid" aria-label="All frames" className="max-md:has-[>svg:only-child]:w-(--control)">
                  <Grid2X2 aria-hidden />
                </ToggleGroupItem>
              </Tip>
            </ToggleGroup>
          </div>
        </ScreenToolbar>
      )}
      <AddReviewFrames
        apiClient={apiClient}
        modelKey={MODEL}
        resources={resources}
        frames={frames}
        ownerScope={ownerScope}
        open={addDialogOpen}
        onOpenChange={setAddDialogOpen}
        onAdded={addFrames}
        // The button that opened it may have left with the empty state.
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          (addButtonRef.current ?? workspaceRef.current)?.focus({ preventScroll: true });
        }}
      />
      {recoveryProblem && (
        <Problem
          title={recoveryProblem.message.replace(/\.$/, "")}
          actions={
            <>
              {recoveryProblem.raw && (
                <Button variant="outline" asChild>
                  <a download="unconfirmed-review.json" href={jsonHref(recoveryProblem.raw)}>
                    Download saved decision
                  </a>
                </Button>
              )}
              <Button ref={discardRef} variant="ghost" onClick={() => setDiscarding("problem")}>
                Discard saved decision
              </Button>
            </>
          }
        >
          Download it to keep a copy, or discard it to keep reviewing.
        </Problem>
      )}
      {pending && !saving ? (
        <Problem
          title={error?.title ?? "A saved decision needs confirmation"}
          details={error?.details}
          actions={
            <>
              <Button ref={againRef} variant="outline" onClick={() => void save(pending)}>
                Try again
              </Button>
              <Button ref={discardRef} variant="ghost" onClick={() => setDiscarding("pending")}>
                Discard this decision
              </Button>
            </>
          }
        >
          {error?.help ?? "It’s kept on this device. Try the save again before you continue."}
        </Problem>
      ) : (
        (error || conflict || lostDecision) && (
          <Problem
            className="[overflow-wrap:anywhere]"
            title={error?.title ?? (conflict ? "Your edit was not saved" : "Your decision was not saved")}
            details={error?.details}
            actions={
              conflict || lostDecision ? (
                <>
                  {conflict && recoverable && (
                    <Button
                      variant="outline"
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
                  <Button variant={conflict && recoverable ? "ghost" : "outline"} asChild>
                    <a download="unsaved-review.json" href={jsonHref(conflict ?? lostDecision)}>
                      {conflict ? "Download unsaved edit" : "Download unsaved decision"}
                    </a>
                  </Button>
                  <Button variant="ghost" onClick={dismiss}>
                    Dismiss
                  </Button>
                </>
              ) : error?.reload ? (
                <Button ref={againRef} variant="outline" disabled={loading} onClick={reload}>
                  Try again
                </Button>
              ) : (
                <Button variant="outline" onClick={dismiss}>
                  Dismiss
                </Button>
              )
            }
          >
            {error?.help}
          </Problem>
        )
      )}
      {scoringFailed ? (
        <Problem
          title="RareSpot couldn’t finish"
          details={job?.error}
          actions={
            <Button
              variant="outline"
              onClick={() => {
                startedBy();
                void startScoring();
              }}
            >
              Try again
            </Button>
          }
        >
          Your reviews are safe.
        </Problem>
      ) : (
        awaiting.length > 0 &&
        (showsImages || !!later.length) && (
          <Status tone="live" role="status">
            {findingSuggestions}
          </Status>
        )
      )}
      <AlertDialog
        open={discarding !== null}
        onOpenChange={(open) => {
          if (!open) setDiscarding(null);
        }}
      >
        <AlertDialogContent
          // The button that asked has left with the decision.
          onCloseAutoFocus={(event) => {
            if (discardRef.current) return;
            event.preventDefault();
            workspaceRef.current?.focus({ preventScroll: true });
          }}
        >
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
              <Button variant="outline" className="md:mr-auto" asChild>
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
        <Loading label="Loading your images">
          <div className="flex h-(--control) items-center justify-between">
            <Skeleton className="h-3.5 w-32" />
            <Skeleton className="h-(--control) w-40 rounded-(--corner)" />
          </div>
          <div className="training-review-layout">
            <div className="flex h-(--control) items-center">
              <Skeleton className="h-3.5 w-48" />
            </div>
            <div className="training-review-stage" />
            <div className="training-review-aside">
              <div className="grid gap-3">
                <Skeleton className="h-3.5 w-24" />
                <Skeleton className="h-5 w-40" />
                <Skeleton className="mt-3 h-(--control-lg) w-full rounded-card" />
              </div>
            </div>
          </div>
        </Loading>
      ) : !frames.length ? (
        !error && (
          <EmptyState
            title="Start with a survey image"
            action={
              <Button ref={addButtonRef} disabled={locked} onClick={openAddDialog}>
                Add frames
              </Button>
            }
          >
            Add JPEGs from Resources. Check each suggestion, then look through the whole image for anything missed.
          </EmptyState>
        )
      ) : !showsImages ? (
        later.length || !awaiting.length ? (
          <EmptyState
            title={later.length ? "Take another look" : "All images reviewed"}
            action={
              <>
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
                {undo && (
                  <Button variant="ghost" disabled={locked} onClick={undoLast}>
                    Undo last change
                  </Button>
                )}
              </>
            }
          >
            {later.length
              ? "Images saved for later stay out of training until you finish them."
              : "Your confirmed labels are ready to check for the next model update."}
          </EmptyState>
        ) : (
          !scoringFailed && (
            <EmptyState
              role="status"
              title={findingSuggestions}
              action={
                undo && (
                  <Button variant="ghost" disabled={locked} onClick={undoLast}>
                    Undo last change
                  </Button>
                )
              }
            >
              They appear here when RareSpot finishes.
            </EmptyState>
          )
        )
      ) : layout === "grid" || !frame ? (
        <>
          <div
            ref={tilesRef}
            className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-x-3 gap-y-5 md:grid-cols-[repeat(auto-fill,minmax(12rem,1fr))] md:gap-x-4"
          >
            {frames.slice(0, visibleFrames).map((f) => (
              <FrameTile
                key={f.frame_id}
                frame={f}
                thumbnailUrl={apiClient.resourceThumbnailUrl(f.resource_id)}
                waiting={needsScore(f, activeVersion)}
                onOpen={() => select(nextQuestion(f))}
              />
            ))}
          </div>
          {visibleFrames < frames.length && (
            <Button variant="ghost" className="self-center" onClick={showMore}>
              Show more frames
            </Button>
          )}
        </>
      ) : (
        <div className="training-review-layout">
          <div className="flex min-h-(--control) min-w-0 items-center justify-between gap-2">
            <MiddleTruncate className="text-small text-muted-foreground">{frame.source_name}</MiddleTruncate>
            <ToggleGroup
              type="single"
              className="shrink-0"
              aria-label="Image context"
              value={context}
              disabled={!!editing || locked}
              onValueChange={(next) => next && setContext(next as typeof context)}
            >
              <ToggleGroupItem value="crop" disabled={!chosen}>
                Close-up
              </ToggleGroupItem>
              <ToggleGroupItem value="frame">Full frame</ToggleGroupItem>
            </ToggleGroup>
          </div>
          <div className="min-w-0">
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
              problem={
                imageState?.id === frame.frame_id &&
                imageState.status === "error" && (
                  <Problem
                    title="Ultra couldn’t load this image"
                    actions={
                      <Button
                        variant="outline"
                        onClick={() => {
                          setImageState(null);
                          setImageAttempt((n) => n + 1);
                        }}
                      >
                        Try again
                      </Button>
                    }
                  />
                )
              }
            />
            <div className="mt-2 flex flex-wrap gap-x-4 text-caption text-muted-foreground">
              <span className="max-md:hidden">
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
          <aside className="training-review-aside" aria-label="Image review">
            <div className="grid gap-5">
              {editing ? (
                <div className="training-review-editor grid gap-5">
                  <Question title={editing.added ? "Mark a missed object" : "Correct this annotation"}>
                    Draw a box or drag its corners. Confirm the class below.
                  </Question>
                  <ToggleGroup
                    type="single"
                    aria-label="Class"
                    value={editing.class_name}
                    disabled={locked}
                    onValueChange={(next) =>
                      next && setEditing({ ...editing, class_name: next as ReviewEdit["class_name"] })
                    }
                  >
                    {(["prairie_dog", "burrow"] as const).map((name, i) => (
                      <ToggleGroupItem key={name} value={name} aria-keyshortcuts={String(i + 1)}>
                        <ClassName name={name} />
                        <ShortcutKey>{String(i + 1)}</ShortcutKey>
                      </ToggleGroupItem>
                    ))}
                  </ToggleGroup>
                  <Fold title="Edit box coordinates">
                    <div className="grid grid-cols-2 gap-3">
                      {(["x", "y", "width", "height"] as const).map((key) => (
                        <Field
                          key={key}
                          htmlFor={`review-${key}`}
                          label={`${key === "x" || key === "y" ? key.toUpperCase() : key === "width" ? "Width" : "Height"} · px`}
                        >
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
                        </Field>
                      ))}
                    </div>
                  </Fold>
                  {editing.box && !editIsValid && (
                    <p role="status" className="text-small text-ink-secondary">
                      Draw a box at least two pixels wide and tall inside the image.
                    </p>
                  )}
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      size="lg"
                      aria-keyshortcuts="Enter"
                      disabled={locked || !imageReady || !editIsValid}
                      onClick={saveEdit}
                    >
                      Save {editing.added ? "annotation" : "correction"}
                      <ShortcutKey>↵</ShortcutKey>
                    </Button>
                    <Button
                      size="lg"
                      variant="ghost"
                      aria-keyshortcuts="Escape"
                      disabled={locked}
                      onClick={cancelEdit}
                    >
                      Cancel<ShortcutKey>Esc</ShortcutKey>
                    </Button>
                  </div>
                </div>
              ) : frame.status === "complete" ? (
                <>
                  <Question title="Frame reviewed">Only the boxes you confirmed will count.</Question>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button variant="outline" asChild>
                      <a href={apiClient.trainingReviewLabelsUrl(MODEL, frame.frame_id)} download>
                        Download labels
                      </a>
                    </Button>
                    <Button variant="ghost" disabled={locked} onClick={() => submit(frame.annotations, "draft")}>
                      Reopen review
                    </Button>
                  </div>
                </>
              ) : chosen ? (
                <>
                  <Question
                    step={
                      deferredFrame(frame)
                        ? "Saved for later"
                        : `Suggestion ${Math.min(
                            frame.proposals.length,
                            frame.proposals.length - pendingBoxes(frame).length + 1,
                          )} of ${frame.proposals.length}`
                    }
                    title={`Is this a ${reviewClassName(chosen.class_name).toLowerCase()}?`}
                  >
                    Choose No if the outlined object isn’t there.
                  </Question>
                  <div className="grid gap-1">
                    <div className="grid grid-cols-2 gap-2">
                      <Button
                        size="lg"
                        aria-keyshortcuts="Y"
                        disabled={locked || !imageReady || !validBox(chosen.box, frame.width, frame.height)}
                        onClick={() => decide("accepted")}
                      >
                        <Check aria-hidden />
                        Yes, correct<ShortcutKey>Y</ShortcutKey>
                      </Button>
                      <Button
                        variant="outline"
                        size="lg"
                        aria-keyshortcuts="N"
                        disabled={locked || !imageReady}
                        onClick={() => decide("rejected")}
                      >
                        <X aria-hidden />
                        No<ShortcutKey>N</ShortcutKey>
                      </Button>
                    </div>
                    {/* The words stand on the column's edges; the buttons' padding hangs outside it. */}
                    <div className="-mx-3 flex flex-wrap justify-between gap-x-2">
                      <Button
                        variant="ghost"
                        aria-keyshortcuts="B"
                        disabled={locked || !imageReady}
                        onClick={() => startEdit(false)}
                      >
                        <Pencil aria-hidden />
                        Fix box or label<ShortcutKey>B</ShortcutKey>
                      </Button>
                      <Button
                        variant="ghost"
                        aria-keyshortcuts="S"
                        disabled={locked || !imageReady}
                        onClick={() => decide("deferred")}
                      >
                        <SkipForward aria-hidden />
                        Can’t tell<ShortcutKey>S</ShortcutKey>
                      </Button>
                      {canComplete && (
                        <Button
                          variant="ghost"
                          disabled={locked}
                          onClick={() => select({ frameId: frame.frame_id, proposalId: null })}
                        >
                          Finish this frame
                        </Button>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <Question title="Check the full source frame">
                    Look for any prairie dogs or burrows without a box.
                  </Question>
                  {(frame.proposals.length > 0 || frame.annotations.length > 0) && (
                    // The rows' words stand on the column's edges, and their fill hangs outside.
                    <div className="-mx-3 grid max-h-60 overflow-y-auto">
                      {[
                        ...frame.proposals,
                        ...frame.annotations.filter((a) => !frameIndex?.proposalIds.has(a.id)),
                      ].map((p) => {
                        const a = frameIndex?.annotations.get(p.id);
                        return (
                          <ListRow
                            key={p.id}
                            disabled={locked}
                            title={<ClassName name={a?.class_name ?? p.class_name} />}
                            end={
                              !a
                                ? "Needs review"
                                : a.decision === "deferred"
                                  ? "Can’t tell · resolve"
                                  : a.decision === "rejected"
                                    ? "Rejected"
                                    : "Accepted"
                            }
                            onClick={() => select({ frameId: frame.frame_id, proposalId: p.id })}
                          />
                        );
                      })}
                    </div>
                  )}
                  <Button
                    variant="outline"
                    className="justify-self-start"
                    onClick={() => startEdit(true)}
                    disabled={locked || !imageReady}
                  >
                    <Plus aria-hidden />
                    Add missed object
                  </Button>
                  <div className="grid gap-3">
                    <Label className="min-h-(--control) text-body text-ink-secondary">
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
                      size="lg"
                      disabled={
                        locked ||
                        !imageReady ||
                        !canComplete ||
                        confirmedFrame !== `${frame.frame_id}:${frame.revision}`
                      }
                      onClick={() => submit(frame.annotations, "complete")}
                    >
                      Complete frame
                    </Button>
                    {!canComplete && (
                      <p className="text-small text-muted-foreground">Open each remaining box above to check it.</p>
                    )}
                  </div>
                </>
              )}
              {/* Always there, so a save changes words and not the layout. */}
              <div className="-mt-4 flex min-h-(--control) items-center justify-between gap-2 text-small text-ink-secondary">
                <span role="status" aria-live="polite">
                  {notice}
                </span>
                {undo && !editing && (
                  <Button
                    variant="ghost"
                    className="-mr-3 text-foreground"
                    aria-keyshortcuts="Z"
                    disabled={locked}
                    onClick={undoLast}
                  >
                    Undo<ShortcutKey>Z</ShortcutKey>
                  </Button>
                )}
              </div>
            </div>
            <div>
              {queue.some((item) => item.frame !== frame) && (
                <>
                  <h3 className="text-caption font-medium text-ink-secondary">Up next</h3>
                  <div className="mt-2 mb-4 grid grid-cols-4 gap-2">
                    {queue
                      .filter((item) => item.frame !== frame)
                      .slice(0, 4)
                      .map(({ frame: next }) => (
                        <Tip key={next.frame_id} label={next.source_name}>
                          <button
                            type="button"
                            aria-label={"Open " + next.source_name}
                            className="training-review-tile aspect-4/3 rounded-row"
                            disabled={locked || !!editing}
                            onClick={() => select(nextQuestion(next))}
                          >
                            <img src={apiClient.resourceThumbnailUrl(next.resource_id)} alt="" loading="lazy" />
                          </button>
                        </Tip>
                      ))}
                  </div>
                </>
              )}
              <Fold title="How are images chosen?" className="border-t border-line pt-1.5">
                <p className="text-small text-ink-secondary">
                  RareSpot brings uncertain boxes and predictions that change with lighting or blur forward. It
                  spaces out similar images and includes some with no detections to help catch misses.
                </p>
                <p className="text-small text-ink-secondary">
                  “Can’t tell” sets an image aside. Only completed images count. You decide when to train a new
                  version.
                </p>
              </Fold>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}

/** Where you are, what is asked, and one line of help. */
function Question({ step, title, children }: { step?: string; title: string; children: string }) {
  return (
    <div>
      {step ? <p className="mb-1 text-caption text-muted-foreground tabular-nums">{step}</p> : null}
      <h2 className="text-heading text-foreground">{title}</h2>
      <p className="mt-1 text-small text-ink-secondary">{children}</p>
    </div>
  );
}

function FrameTile({
  frame,
  thumbnailUrl,
  waiting,
  onOpen,
}: {
  frame: ReviewFrame;
  thumbnailUrl: string;
  waiting: boolean;
  onOpen: () => void;
}) {
  const suggestions = frame.proposals.length;
  const state = waiting
    ? "Finding suggestions"
    : deferredFrame(frame)
      ? "Saved for later"
      : frame.status === "complete"
        ? "Complete"
        : suggestions
          ? `${suggestions - pendingBoxes(frame).length} of ${suggestions} checked`
          : "No suggestions";
  return (
    <button
      type="button"
      className="group/tile grid min-w-0 content-start gap-2 rounded-card text-left focus-visible:outline-offset-4 disabled:opacity-(--disabled)"
      aria-label={`${frame.source_name}, ${state.charAt(0).toLowerCase()}${state.slice(1)}`}
      disabled={waiting}
      onClick={onOpen}
    >
      <span className="training-review-tile aspect-4/3 rounded-card">
        <img src={thumbnailUrl} alt="" loading="lazy" />
      </span>
      <span className="grid min-w-0">
        <MiddleTruncate className="text-small text-foreground">{frame.source_name}</MiddleTruncate>
        <span className="text-caption text-muted-foreground">{state}</span>
      </span>
    </button>
  );
}
