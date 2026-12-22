// Existing gated training and release controls, now the secondary workspace.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { TrainingJobProgress } from "@/features/training/jobs";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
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
import type { TrainingVersionPromoteRequest } from "../../types";
import { FocalCard } from "./FocalCard";
import { HowItWorks } from "./HowItWorks";
import { ModelSwitcher } from "./ModelSwitcher";
import { ReviewReadiness } from "./ReviewReadiness";
import { TrainingDialogs, type TrainingDialogKind } from "./RollbackControl";
import { SinceDigest } from "./SinceDigest";
import { StatusLine } from "./StatusLine";
import { TrainingStatTiles } from "./TrainingStatTiles";
import { VersionHistory } from "./VersionHistory";
import { formatCount, formatTimestamp } from "./format";

type TrainingOperationsProps = {
  apiClient: ApiClient;
  isAdmin: boolean;
  reviewPool?: boolean;
  // False while another Training tab is shown; this view stays mounted.
  active?: boolean;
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
  onReview,
}: TrainingOperationsProps) {
  void isAdmin; // accepted per the App.tsx contract; the page renders identically
  const [modelKey, setModelKey] = useState(DEFAULT_MODEL_KEY);
  const personal = reviewPool && modelKey === DEFAULT_MODEL_KEY;
  const [syncJob, setSyncJob] = useState<TrainingJobProgress | null>(null);
  const requestGeneration = useRef({ value: 0 });
  const [snapshot, setSnapshot] = useState<TrainingModelSnapshot | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [transientNote, setTransientNote] = useState<string | null>(null);
  const [dialog, setDialog] = useState<TrainingDialogKind>(null);
  const historyRef = useRef<HTMLDetailsElement | null>(null);
  const focalRef = useRef<HTMLDivElement | null>(null);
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
      setErrorMessage(null);
    } catch (cause) {
      if (generation === requestGeneration.current.value) setErrorMessage(normalizeError(cause));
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
          else setErrorMessage(job.error || `Sync ${job.status}.`);
          return;
        }
      } catch (cause) {
        if (!canceled) setErrorMessage(`Sync is still awaiting confirmation: ${normalizeError(cause)}`);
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

  const act = useCallback(
    async (label: string, action: () => Promise<unknown>, successNote?: string) => {
      try {
        setBusyMessage(label);
        setErrorMessage(null);
        await action();
        if (successNote) {
          setTransientNote(successNote);
          window.setTimeout(() => setTransientNote(null), 4000);
        }
        await refreshRef.current();
        focalRef.current?.focus();
      } catch (cause) {
        setErrorMessage(normalizeError(cause));
      } finally {
        setBusyMessage(null);
      }
    },
    [],
  );

  if (!snapshot && !errorMessage) {
    return (
      <section className="mx-auto flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="training-panel">
          <p className="training-gloss">Loading training status…</p>
        </div>
      </section>
    );
  }

  if (!snapshot || !state) {
    return (
      <section className="mx-auto flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="training-panel">
          <p className="training-inline-error">{errorMessage ?? "Training status is unavailable."}</p>
        </div>
      </section>
    );
  }

  const { status, versions, retrainRequests, models, model } = snapshot;
  const notConfigured = overlay === "not-configured";
  const canSync = !notConfigured && hasCapability(model, "SYNC");
  const digestEvents = deriveDigest(status.recent_events, lastVisit);
  const activeVersion = state.active;
  const retiredVersion = versions.find((row) => row.status === "retired") ?? null;
  const goldDraftSummary = status.gold?.per_slice_counts
    ? `${formatCount(status.gold.per_slice_counts?.prior_train ?? status.gold.qualifying_prior_frames ?? 0)} prior-survey frames · ${formatCount(status.gold.per_slice_counts?.held_out_test ?? 0)} held-out frames${(status.gold.per_slice_counts?.held_out_test ?? 0) === 0 ? " — held-out joins at the next post-checkpoint survey." : "."}`
    : "Use the independent test survey configured for this workspace.";

  const confirmDialog = (kind: Exclude<TrainingDialogKind, null>, reason?: string) => {
    if (kind === "rollback" && activeVersion) {
      void act("Rolling back…", () =>
        apiClient.rollbackTrainingModelVersion(activeVersion.version_id, {
          target_version_id: retiredVersion?.version_id ?? null,
        }),
      );
    }
    if (kind === "override" && state.canary) {
      void act("Promoting with override…", () =>
        apiClient.promoteTrainingModelVersion(state.canary!.version_id, {
          override_reason: reason ?? "",
        } satisfies TrainingVersionPromoteRequest),
      );
    }
    if (kind === "dismiss" && state.candidate) {
      void act("Dismissing candidate…", () =>
        apiClient.rejectModelVersion(state.candidate!.version_id, reason),
      );
    }
    if (kind === "freeze") {
      void act("Submitting the gold freeze…", async () => {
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

  return (
    <section className="mx-auto flex-1 overflow-y-auto px-4 py-6 sm:px-6">
      <div className="training-panel">
        {!personal && (
          <div className="training-header-row">
            <div className="training-header-title">
              <h2>Training &amp; versions</h2>
              <ModelSwitcher models={models} selected={modelKey} onSelect={setModelKey} />
            </div>
            {canSync ? (
              <Button
                variant="outline"
                disabled={!!busyMessage || !!activeSync}
                onClick={() =>
                  void act(
                    "Submitting the sync…",
                    async () => {
                      setSyncJob(
                        await apiClient.syncTrainingModel(modelKey),
                      );
                    },
                    "Sync queued.",
                  )
                }
              >
                {activeSync ? "Syncing…" : "Sync from BisQue"}
              </Button>
            ) : null}
          </div>
        )}
        {personal && (
          <ReviewReadiness
            status={status}
            onReview={onReview}
            busy={!!busyMessage || notConfigured}
            reviewing={!!activeSync}
            releaseInProgress={!!state.canary || !!state.candidate}
            onCheck={() =>
              void act("Checking reviews…", async () =>
                setSyncJob(await apiClient.syncTrainingModel(modelKey, true)),
              )
            }
            onFreeze={() => setDialog("freeze")}
            onBaseline={() =>
              void act("Testing the current version…", () =>
                apiClient.runTrainingBenchmark(modelKey, { mode: "canonical_only" }),
              )
            }
            onTrain={() =>
              void act("Sending images for training…", () =>
                apiClient.requestTrainingRetrain(modelKey, { review_pool: true }),
              )
            }
          />
        )}

        {!model ? <p className="training-gloss">lineage not found for {modelKey}</p> : null}

        {(!personal || !!state.canary || !!state.candidate || !!retiredVersion) && (
          <StatusLine
            state={state}
            status={status}
            versions={versions}
            onRollback={() => setDialog("rollback")}
          />
        )}

        {notConfigured ? (
          <p className="training-gloss" style={{ marginTop: "0.9rem" }}>
            Training services aren't configured on this deployment. Data and history are read-only.
          </p>
        ) : null}

        {!personal && (
          <SinceDigest
            events={digestEvents}
            demoted={state.demoted}
            firstVisit={lastVisit == null}
            onOpenHistory={() => {
              if (historyRef.current) {
                historyRef.current.open = true;
                historyRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
              }
            }}
          />
        )}

        <div ref={focalRef} tabIndex={-1}>
          {notConfigured ||
          (personal &&
            !state.phase.startsWith("candidate") &&
            !state.phase.startsWith("canary") &&
            !["benchmark-running", "retrain-running"].includes(state.phase)) ? null : (
            <FocalCard
              state={state}
              status={status}
              onFreezeGold={() => setDialog("freeze")}
              onRetryFreeze={() => setDialog("freeze")}
              onRunBaseline={() =>
                void act("Running the baseline benchmark…", () =>
                  apiClient.runTrainingBenchmark(modelKey, { mode: "canonical_only" }),
                )
              }
              onRequestRetrain={() =>
                void act("Submitting the retraining request…", () =>
                  apiClient.requestTrainingRetrain(modelKey, { review_pool: personal }),
                )
              }
              onRunBenchmark={() =>
                state.candidate
                  ? void act("Running the benchmark…", () =>
                      apiClient.runTrainingBenchmark(modelKey, {
                        mode: "promotion_packet",
                        version_id: state.candidate!.version_id,
                      }),
                    )
                  : undefined
              }
              onPromoteCanary={() =>
                state.candidate
                  ? void act("Promoting to canary…", () =>
                      apiClient.promoteTrainingModelVersion(state.candidate!.version_id, {}),
                    )
                  : undefined
              }
              onPromoteActive={() =>
                state.canary
                  ? void act("Promoting to active…", () =>
                      apiClient.promoteTrainingModelVersion(state.canary!.version_id, {}),
                    )
                  : undefined
              }
              onOverridePromote={() => setDialog("override")}
              onDismissCandidate={() => setDialog("dismiss")}
            />
          )}
        </div>

        {busyMessage ? <p className="training-inline-busy">{busyMessage}</p> : null}
        {transientNote ? <p className="training-inline-busy">{transientNote}</p> : null}
        {errorMessage ? <p className="training-inline-error">{errorMessage}</p> : null}

        <Separator className="mt-5" />

        <details className="training-disclosure">
          <summary>
            <span className="training-disclosure-chevron" aria-hidden="true">
              ›
            </span>
            {personal ? "My reviews" : "Data"} · {formatCount(Number(status.reviewed_images ?? 0))} complete
            {status.last_sync_at ? ` · last checked ${formatTimestamp(status.last_sync_at)}` : ""}
          </summary>
          <div className="training-disclosure-body">
            <TrainingStatTiles status={status} />
          </div>
        </details>

        <details className="training-disclosure" ref={historyRef}>
          <summary>
            <span className="training-disclosure-chevron" aria-hidden="true">
              ›
            </span>
            History
            {retrainRequests.length > 0 ? ` — ${formatCount(retrainRequests.length)} retrain requests` : ""}
          </summary>
          <div className="training-disclosure-body">
            <VersionHistory status={status} versions={versions} retrainRequests={retrainRequests} />
          </div>
        </details>

        <details className="training-disclosure">
          <summary>
            <span className="training-disclosure-chevron" aria-hidden="true">
              ›
            </span>
            How this works
          </summary>
          <div className="training-disclosure-body">
            <HowItWorks reviewPool={personal} />
          </div>
        </details>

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
    </section>
  );
}
