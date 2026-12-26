// Existing gated training and release controls, now the secondary workspace.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";

import type { TrainingJobProgress } from "@/features/training/jobs";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Status } from "@/components/ui/status";
import { focusHasLeft, useActionFocus } from "@/hooks/use-action-focus";
import { ApiError, type ApiClient } from "@/lib/api";
import { loadTrainingSnapshot, type TrainingModelSnapshot } from "@/features/training/client";
import {
  LAST_VISIT_STORAGE_PREFIX,
  deriveDigest,
  deriveOverlay,
  deriveTrainingPhase,
  hasCapability,
  type TrainingPhaseState,
} from "@/features/training/state";
import type { TrainingVersionPromoteRequest } from "@/types";
import { FocalCard } from "./FocalCard";
import { Fold } from "./Fold";
import { HowItWorks } from "./HowItWorks";
import { ModelSwitcher } from "./ModelSwitcher";
import { ReviewReadiness } from "./ReviewReadiness";
import { TrainingDialogs, type TrainingDialogKind } from "./RollbackControl";
import { SinceDigest } from "./SinceDigest";
import { TrainingStatTiles } from "./TrainingStatTiles";
import { VersionHistory } from "./VersionHistory";
import { VersionTable } from "./VersionTable";
import { formatCount, formatTimestamp } from "./format";
import type { Trouble } from "./trouble";

type TrainingOperationsProps = {
  apiClient: ApiClient;
  isAdmin: boolean;
  reviewPool?: boolean;
  // False while another Training tab is shown; this view stays mounted.
  active?: boolean;
  // The row above, which this view shares with the choice of training images.
  toolbar?: HTMLElement | null;
  onReview?: () => void;
};

const DEFAULT_MODEL_KEY = "yolov5_rarespot";
const POLL_INTERVAL_MS = 5000;
const POLLING_PHASES = new Set(["gold-freezing", "retrain-running", "benchmark-running", "canary-soaking"]);

const normalizeError = (error: unknown): string => {
  if (error instanceof ApiError) {
    if (typeof error.detail === "string" && error.detail.trim().length > 0) {
      return error.detail.trim();
    }
    if (error.detail && typeof error.detail === "object") {
      const message = String((error.detail as Record<string, unknown>).message ?? "").trim();
      if (message) {
        return message;
      }
      const detail = String((error.detail as Record<string, unknown>).detail ?? "").trim();
      if (detail) {
        return detail;
      }
      const errorText = String((error.detail as Record<string, unknown>).error ?? "").trim();
      if (errorText) {
        return errorText;
      }
    }
    return `Request failed with status ${error.status}`;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  if (typeof error === "string") {
    return error;
  }
  return "Request failed.";
};

export function TrainingOperations({
  apiClient,
  isAdmin,
  reviewPool = false,
  active = true,
  toolbar,
  onReview,
}: TrainingOperationsProps) {
  const [modelKey, setModelKey] = useState(DEFAULT_MODEL_KEY);
  const personal = reviewPool && modelKey === DEFAULT_MODEL_KEY;
  const [syncJob, setSyncJob] = useState<TrainingJobProgress | null>(null);
  const requestGeneration = useRef({ value: 0 });
  const [snapshot, setSnapshot] = useState<TrainingModelSnapshot | null>(null);
  const [error, setError] = useState<Trouble | null>(null);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [transientNote, setTransientNote] = useState<string | null>(null);
  const [dialog, setDialog] = useState<TrainingDialogKind>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const historyRef = useRef<HTMLDivElement | null>(null);
  const focalRef = useRef<HTMLDivElement | null>(null);
  const askedBy = useRef<Element | null>(null);
  const startedBy = useActionFocus(!!busyMessage);
  // Read once per model at render time (pure), written back on unmount.
  const lastVisit = useMemo(
    () => window.localStorage.getItem(LAST_VISIT_STORAGE_PREFIX + modelKey),
    [modelKey],
  );

  const refresh = useCallback(async () => {
    const generation = ++requestGeneration.current.value;
    try {
      const next = await loadTrainingSnapshot(apiClient, modelKey, { reviewPool: personal });
      if (generation !== requestGeneration.current.value) return;
      setSnapshot(next);
      setError(null);
    } catch (cause) {
      if (generation === requestGeneration.current.value)
        setError({ title: "Ultra couldn’t load training", details: normalizeError(cause), reload: true });
    }
  }, [apiClient, modelKey, personal]);
  // An action that resolves after the model switcher moved on must reload the
  // model now selected, not the one captured when the action started.
  const refreshRef = useRef(refresh);
  useEffect(() => {
    refreshRef.current = refresh;
  }, [refresh]);
  // While hidden, this view skips the status poll and the visibility refetch
  // below, so it reloads when the reviewer comes back to it.
  const wasActive = useRef(active);
  useEffect(() => {
    const returned = active && !wasActive.current;
    wasActive.current = active;
    if (returned) void refresh();
  }, [active, refresh]);

  useEffect(() => {
    const requests = requestGeneration.current;
    const timer = window.setTimeout(() => {
      void refresh();
    }, 0);
    return () => {
      window.clearTimeout(timer);
      requests.value++;
    };
  }, [refresh]);

  const activeSync =
    syncJob?.model_key === modelKey && ["queued", "running"].includes(syncJob.status) ? syncJob : null;
  // Tracks an in-flight sync even while this view is hidden.
  useEffect(() => {
    if (!activeSync) return;
    let canceled = false;
    let timer: number;
    const poll = async () => {
      try {
        const job = await apiClient.getTrainingJobProgress(activeSync.job_id, modelKey);
        if (canceled) return;
        if (job.status === "succeeded" || job.status === "failed" || job.status === "canceled") {
          await refresh();
          if (canceled) return;
          setSyncJob(job);
          if (job.status === "succeeded") setTransientNote(null);
          else setError({ title: "Ultra couldn’t finish checking the images", details: job.error });
          return;
        }
      } catch (cause) {
        if (!canceled)
          setError({
            title: "Ultra lost touch with the check",
            help: "It may still be running. Ultra keeps asking.",
            details: normalizeError(cause),
          });
      }
      if (!canceled) timer = window.setTimeout(() => void poll(), 2000);
    };
    timer = window.setTimeout(() => void poll(), 0);
    return () => {
      canceled = true;
      window.clearTimeout(timer);
    };
  }, [activeSync, apiClient, modelKey, refresh]);

  useEffect(() => {
    const storageKey = LAST_VISIT_STORAGE_PREFIX + modelKey;
    return () => {
      window.localStorage.setItem(storageKey, new Date().toISOString());
    };
  }, [modelKey]);

  const state: TrainingPhaseState | null = useMemo(
    () => (snapshot ? deriveTrainingPhase(snapshot) : null),
    [snapshot],
  );
  const overlay = snapshot ? deriveOverlay(snapshot.model) : null;

  // Polling while shown: 5s re-arm only in the in-flight phases + canary soak;
  // a visibility flip refetches once at rest (a second operator may have acted).
  useEffect(() => {
    if (
      !active ||
      !state ||
      (!POLLING_PHASES.has(state.phase) &&
        !["queued", "running"].includes(snapshot?.status.review_job?.status ?? ""))
    ) {
      return;
    }
    const timer = window.setTimeout(() => {
      if (document.visibilityState === "visible") {
        void refresh();
      }
    }, POLL_INTERVAL_MS);
    return () => window.clearTimeout(timer);
  }, [active, state, snapshot, refresh]);

  useEffect(() => {
    if (!active) return;
    const onVisible = () => {
      if (document.visibilityState === "visible") {
        void refresh();
      }
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => document.removeEventListener("visibilitychange", onVisible);
  }, [active, refresh]);

  const ask = (kind: Exclude<TrainingDialogKind, null>) => {
    askedBy.current = document.activeElement;
    setDialog(kind);
  };
  const act = useCallback(
    async (label: string, failure: string, action: () => Promise<unknown>, successNote?: string) => {
      // The question is about to close, so the focus belongs to the button that asked it.
      const answering = document.activeElement?.closest('[role="alertdialog"]');
      startedBy(answering ? askedBy.current : document.activeElement);
      try {
        setBusyMessage(label);
        setError(null);
        await action();
        if (successNote) {
          setTransientNote(successNote);
          window.setTimeout(() => setTransientNote(null), 4000);
        }
        await refreshRef.current();
        if (!focusHasLeft(focalRef.current)) focalRef.current?.focus();
      } catch (cause) {
        setError({ title: failure, details: normalizeError(cause) });
      } finally {
        setBusyMessage(null);
      }
    },
    [startedBy],
  );

  const problem = error ? (
    <Problem
      title={error.title}
      details={error.details}
      actions={
        error.reload ? (
          <Button variant="outline" onClick={() => void refresh()}>
            Try again
          </Button>
        ) : null
      }
    >
      {error.help}
    </Problem>
  ) : null;

  if (!snapshot || !state) {
    return (
      problem ?? (
        <Loading label="Loading training" className="gap-6">
          <div className="flex flex-col gap-2">
            <Skeleton className="h-5 w-56 max-w-full" />
            <Skeleton className="h-3.5 w-96 max-w-full" />
          </div>
          <Skeleton className="h-24 w-full rounded-card" />
        </Loading>
      )
    );
  }

  const { status, versions, retrainRequests, models, model } = snapshot;
  const notConfigured = overlay === "not-configured";
  const canSync = !notConfigured && hasCapability(model, "SYNC");
  const digestEvents = deriveDigest(status.recent_events, lastVisit);
  const activeVersion = state.active;
  const retiredVersion = versions.find((row) => row.status === "retired") ?? null;
  const priorFrames = status.gold?.per_slice_counts?.prior_train ?? status.gold?.qualifying_prior_frames ?? 0;
  const newFrames = status.gold?.per_slice_counts?.held_out_test ?? 0;
  const goldDraftSummary = status.gold?.per_slice_counts
    ? `${formatCount(priorFrames)} images from earlier surveys and ${newFrames ? formatCount(newFrames) : "none yet"} from a new one.`
    : "Ultra uses the independent test survey this workspace is set up with.";
  const releaseInProgress = !!state.canary || !!state.candidate;
  const activeUnused = state.servesBuiltInOnly && !!activeVersion && !activeVersion.metadata?.is_baked;
  const busy = !!busyMessage;

  const confirmDialog = (kind: Exclude<TrainingDialogKind, null>, reason?: string) => {
    if (kind === "rollback" && activeVersion) {
      void act("Rolling back", "Ultra couldn’t roll back", () =>
        apiClient.rollbackTrainingModelVersion(activeVersion.version_id, {
          target_version_id: retiredVersion?.version_id ?? null,
        }),
      );
    }
    if (kind === "override" && state.canary) {
      void act("Switching everyone", "Ultra couldn’t switch to this version", () =>
        apiClient.promoteTrainingModelVersion(state.canary!.version_id, {
          override_reason: reason ?? "",
        } satisfies TrainingVersionPromoteRequest),
      );
    }
    if (kind === "dismiss" && state.candidate) {
      void act("Setting the version aside", "Ultra couldn’t set this version aside", () =>
        apiClient.rejectModelVersion(state.candidate!.version_id, reason),
      );
    }
    if (kind === "freeze") {
      void act("Preparing the test images", "Ultra couldn’t prepare the test images", async () => {
        const draft =
          status.gold?.gold_set_id && ["ready", "failed"].includes(status.gold.freeze_state ?? "")
            ? status.gold
            : await apiClient.createGoldSetDraft(modelKey);
        const goldSetId = String(
          (draft as Record<string, unknown>).gold_set_id ?? status.gold?.gold_set_id ?? "",
        );
        await apiClient.freezeGoldSet(modelKey, goldSetId);
      });
    }
  };

  const lastChecked = status.last_sync_at ? `last checked ${formatTimestamp(status.last_sync_at)}` : undefined;

  return (
    <div className="@container grid grid-cols-[minmax(0,1fr)] gap-8">
      {!personal && toolbar
        ? createPortal(
            <>
              <ModelSwitcher models={models} selected={modelKey} onSelect={setModelKey} />
              {canSync ? (
                <Button
                  variant="outline"
                  disabled={busy || !!activeSync}
                  onClick={() =>
                    void act(
                      "Starting the sync",
                      "Ultra couldn’t start the sync",
                      async () => {
                        setSyncJob(await apiClient.syncTrainingModel(modelKey));
                      },
                      "Sync started",
                    )
                  }
                >
                  {activeSync ? "Syncing…" : "Sync from BisQue"}
                </Button>
              ) : null}
            </>,
            toolbar,
          )
        : null}

      {busyMessage || transientNote || problem || notConfigured || activeUnused || !model ? (
        <div className="grid gap-3">
          {busyMessage ? (
            <Status tone="live" role="status">
              {busyMessage}
            </Status>
          ) : transientNote ? (
            <Status role="status">{transientNote}</Status>
          ) : null}
          {problem}
          {notConfigured ? (
            <Notice title="Training isn’t set up on this server.">You can still read its data and history.</Notice>
          ) : null}
          {activeUnused ? (
            <Notice title="New versions aren’t used on this server yet.">
              Detection still runs on the model Ultra came with.
            </Notice>
          ) : null}
          {!model ? <Notice>{`Ultra has no training record for ${modelKey}.`}</Notice> : null}
        </div>
      ) : null}

      {/* What comes next, and where the focus goes after an action has replaced the button that did it. */}
      <div ref={focalRef} tabIndex={-1} className="grid gap-8 outline-none empty:hidden">
        {/* Your own reviews have their next step below, unless a new version is waiting for a decision. */}
        {notConfigured || (personal && !releaseInProgress) ? null : (
          <FocalCard
            state={state}
            status={status}
            isAdmin={isAdmin}
            busy={busy}
            onFreezeGold={() => ask("freeze")}
            onRunBaseline={() =>
              void act("Starting the test", "Ultra couldn’t test the current version", () =>
                apiClient.runTrainingBenchmark(modelKey, { mode: "canonical_only" }),
              )
            }
            onRequestRetrain={() =>
              void act("Asking for a new version", "Ultra couldn’t start training", () =>
                apiClient.requestTrainingRetrain(modelKey, { review_pool: personal }),
              )
            }
            onRunBenchmark={() =>
              state.candidate
                ? void act("Starting the comparison", "Ultra couldn’t compare the versions", () =>
                    apiClient.runTrainingBenchmark(modelKey, {
                      mode: "promotion_packet",
                      version_id: state.candidate!.version_id,
                    }),
                  )
                : undefined
            }
            onPromoteCanary={() =>
              state.candidate
                ? void act("Starting the live trial", "Ultra couldn’t start the live trial", () =>
                    apiClient.promoteTrainingModelVersion(state.candidate!.version_id, {}),
                  )
                : undefined
            }
            onPromoteActive={() =>
              state.canary
                ? void act("Switching everyone", "Ultra couldn’t switch to this version", () =>
                    apiClient.promoteTrainingModelVersion(state.canary!.version_id, {}),
                  )
                : undefined
            }
            onOverridePromote={() => ask("override")}
            onDismissCandidate={() => ask("dismiss")}
          />
        )}
        {personal && (
          <ReviewReadiness
            status={status}
            onReview={onReview}
            busy={busy || notConfigured}
            reviewing={!!activeSync}
            retraining={state.phase === "retrain-running"}
            releaseInProgress={releaseInProgress}
            onCheck={() =>
              void act("Starting the check", "Ultra couldn’t check your reviews", async () =>
                setSyncJob(await apiClient.syncTrainingModel(modelKey, true)),
              )
            }
            onFreeze={() => ask("freeze")}
            onBaseline={() =>
              void act("Starting the test", "Ultra couldn’t test the current version", () =>
                apiClient.runTrainingBenchmark(modelKey, { mode: "canonical_only" }),
              )
            }
            onTrain={() =>
              void act("Sending images for training", "Ultra couldn’t start training", () =>
                apiClient.requestTrainingRetrain(modelKey, { review_pool: true }),
              )
            }
          />
        )}
      </div>

      {!personal && (
        <SinceDigest
          events={digestEvents}
          // The step above already says that a live trial is in the way.
          demoted={state.demoted.filter(
            (note) => !(state.canarySuppressesPromote && note.state === "canary-soaking"),
          )}
          firstVisit={lastVisit == null}
          onOpenHistory={() => {
            setHistoryOpen(true);
            // Once it is open, so there is something to scroll to.
            window.requestAnimationFrame(() => historyRef.current?.scrollIntoView({ block: "start" }));
          }}
        />
      )}

      <section className="grid gap-1" aria-label="Versions">
        <div className="flex min-h-(--control) items-center justify-between gap-3">
          <h2 className="text-heading text-foreground">Versions</h2>
          {!retiredVersion ? null : isAdmin ? (
            <Button variant="ghost" className="-mr-3" disabled={busy} onClick={() => ask("rollback")}>
              Roll back
            </Button>
          ) : (
            <p className="text-small text-muted-foreground">Only an admin can roll back.</p>
          )}
        </div>
        {versions.length ? (
          <VersionTable versions={versions} state={state} activatedAt={status.active_version_activated_at} />
        ) : (
          <EmptyState title="No versions yet">A new version appears here when training finishes.</EmptyState>
        )}
      </section>

      <div className="grid border-t border-line pt-3">
        <Fold title={personal ? "My reviews" : "Data"} note={lastChecked}>
          <TrainingStatTiles status={status} />
        </Fold>
        <div ref={historyRef}>
          <Fold
            title="History"
            note={
              retrainRequests.length
                ? `${formatCount(retrainRequests.length)} training ${retrainRequests.length === 1 ? "request" : "requests"}`
                : undefined
            }
            open={historyOpen}
            onOpenChange={setHistoryOpen}
          >
            <VersionHistory status={status} versions={versions} retrainRequests={retrainRequests} />
          </Fold>
        </div>
        <Fold title="How this works">
          <HowItWorks reviewPool={personal} />
        </Fold>
      </div>

      <TrainingDialogs
        kind={dialog}
        targetVersionId={
          dialog === "rollback"
            ? (retiredVersion?.version_id ?? "the previous version")
            : (state.candidate?.version_id ?? state.canary?.version_id ?? "")
        }
        activeVersionId={activeVersion?.version_id ?? ""}
        goldDraftSummary={goldDraftSummary}
        onConfirm={confirmDialog}
        onClose={() => setDialog(null)}
      />
    </div>
  );
}
