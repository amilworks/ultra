import { useCallback, useEffect, useId, useMemo, useState } from "react";
import { Download, Film } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type {
  ApiClient,
  UploadVideoExportRequest,
  UploadVideoExportResponse,
} from "@/lib/api";

import { downloadBlob, exportFileStem } from "./captureView";
import { ViewerPanelFacts } from "./ViewerPanel";

const PREVIEW_FRAME_LIMIT = 240;
const COMPLETE_FRAME_LIMIT = 1200;
const VIDEO_FPS = 24;

type VolumeVideoExportDialogProps = {
  apiClient: ApiClient;
  fileId: string;
  originalName: string;
  zCount: number;
  tCount: number;
  currentZ: number;
  currentT: number;
  channels: number[];
  channelColors: string[];
  strictScalarSlice: boolean;
  enhancement?: string;
  negative?: boolean;
  scalarRenderMode: "intensity" | "mask";
  scalarThresholdValue?: number;
  portalContainer?: HTMLElement | null;
};

const frameCountFor = (
  sourceFrames: number,
  profile: "preview" | "complete"
): number =>
  profile === "preview"
    ? Math.min(sourceFrames, PREVIEW_FRAME_LIMIT)
    : sourceFrames;

const durationLabel = (frames: number): string => {
  const seconds = frames / VIDEO_FPS;
  return seconds < 10 ? `${seconds.toFixed(1)} s` : `${Math.round(seconds)} s`;
};

type ExportProblem = {
  title: string;
  /** What the request itself said. */
  details?: string;
};

const problemFrom = (title: string, error: unknown): ExportProblem => ({
  title,
  details: error instanceof Error ? error.message : undefined,
});

export function VolumeVideoExportDialog({
  apiClient,
  fileId,
  originalName,
  zCount,
  tCount,
  currentZ,
  currentT,
  channels,
  channelColors,
  strictScalarSlice,
  enhancement,
  negative,
  scalarRenderMode,
  scalarThresholdValue,
  portalContainer,
}: VolumeVideoExportDialogProps) {
  const initialMode = zCount > 1 ? "z_sweep" : "time_series";
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"z_sweep" | "time_series">(
    initialMode
  );
  const [profile, setProfile] = useState<"preview" | "complete">("preview");
  const [statusState, setStatusState] = useState<{
    recipeKey: string;
    value: UploadVideoExportResponse;
  } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [errorState, setErrorState] = useState<{
    recipeKey: string;
    value: ExportProblem;
  } | null>(null);
  const sequenceLabelId = useId();
  const rangeLabelId = useId();

  const sourceFrames = mode === "z_sweep" ? zCount : tCount;
  const completeAllowed = sourceFrames <= COMPLETE_FRAME_LIMIT;
  const effectiveProfile = profile === "complete" && !completeAllowed ? "preview" : profile;
  const outputFrames = frameCountFor(sourceFrames, effectiveProfile);
  const selectedColors = useMemo(
    () => channels.map((channel) => channelColors[channel]).filter(Boolean),
    [channelColors, channels]
  );
  const recipeKey = [
    fileId,
    mode,
    effectiveProfile,
    zCount,
    tCount,
    currentZ,
    currentT,
    channels.join(","),
    selectedColors.join(","),
    strictScalarSlice ? "scalar" : "composite",
    enhancement ?? "",
    negative ? "negative" : "positive",
    scalarRenderMode,
    scalarThresholdValue ?? "",
  ].join("\u0000");
  const status = statusState?.recipeKey === recipeKey ? statusState.value : null;
  const requestProblem = errorState?.recipeKey === recipeKey ? errorState.value : null;
  const problem: ExportProblem | null =
    requestProblem ??
    (status?.status === "failed" ? { title: "The video couldn't be completed" } : null);
  const rendering = submitting || status?.status === "queued" || status?.status === "progress";
  const setCurrentStatus = useCallback((value: UploadVideoExportResponse) => {
    setStatusState({ recipeKey, value });
  }, [recipeKey]);
  const setCurrentProblem = useCallback((value: ExportProblem | null) => {
    setErrorState(value ? { recipeKey, value } : null);
  }, [recipeKey]);

  useEffect(() => {
    if (!open || !status || !["queued", "progress"].includes(status.status)) {
      return;
    }
    const controller = new AbortController();
    let timer = 0;
    const poll = async () => {
      try {
        const next = await apiClient.getUploadVideoExport(
          fileId,
          status.render_id,
          { signal: controller.signal }
        );
        setCurrentStatus(next);
        setCurrentProblem(null);
      } catch (pollError) {
        if (!controller.signal.aborted) {
          setCurrentProblem(problemFrom("The video's progress can't be read just now", pollError));
          timer = window.setTimeout(poll, 2500);
        }
      }
    };
    timer = window.setTimeout(poll, 1500);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [apiClient, fileId, open, setCurrentProblem, setCurrentStatus, status]);

  const startExport = async () => {
    setSubmitting(true);
    setCurrentProblem(null);
    const request: UploadVideoExportRequest = {
      mode,
      profile: effectiveProfile,
      fixed_z: Math.max(0, Math.min(zCount - 1, currentZ)),
      fixed_t: Math.max(0, Math.min(tCount - 1, currentT)),
      channels,
      channel_colors: strictScalarSlice ? undefined : selectedColors,
      enhancement: strictScalarSlice ? enhancement : undefined,
      negative: strictScalarSlice ? Boolean(negative) : undefined,
      scalar_render_mode: scalarRenderMode,
      scalar_threshold_value:
        scalarRenderMode === "mask" ? scalarThresholdValue : undefined,
      scalar_threshold_foreground:
        scalarRenderMode === "mask" ? "above" : undefined,
    };
    try {
      setCurrentStatus(await apiClient.createUploadVideoExport(fileId, request));
    } catch (requestError) {
      setCurrentProblem(problemFrom("The video couldn't be started", requestError));
    } finally {
      setSubmitting(false);
    }
  };

  const downloadExport = async () => {
    if (!status || status.status !== "ready") {
      return;
    }
    setDownloading(true);
    setCurrentProblem(null);
    try {
      const blob = await apiClient.downloadUploadVideoExport(
        fileId,
        status.render_id
      );
      const suffix = status.mode === "z_sweep" ? "z-sweep" : "time-series";
      downloadBlob(blob, status.filename || `${exportFileStem(originalName)}-${suffix}.mp4`);
    } catch (downloadError) {
      setCurrentProblem(problemFrom("The MP4 couldn't be downloaded", downloadError));
    } finally {
      setDownloading(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        setOpen(nextOpen);
        if (nextOpen) {
          setCurrentProblem(null);
        }
      }}
    >
      <DialogTrigger asChild>
        <Button type="button" variant="outline">
          <Film aria-hidden="true" />
          Export video
        </Button>
      </DialogTrigger>
      <DialogContent portalContainer={portalContainer}>
        <DialogHeader>
          <DialogTitle>Export video</DialogTitle>
          <DialogDescription>Create an MP4 from the calibrated planes shown in Lens.</DialogDescription>
        </DialogHeader>

        <div className="grid gap-5 py-2">
          <section className="grid gap-2" aria-labelledby={sequenceLabelId}>
            <h3 id={sequenceLabelId} className="text-action">
              Sequence
            </h3>
            {zCount > 1 && tCount > 1 ? (
              <ToggleGroup
                type="single"
                aria-labelledby={sequenceLabelId}
                value={mode}
                onValueChange={(next) => {
                  if (next !== "z_sweep" && next !== "time_series") return;
                  setMode(next);
                  if ((next === "z_sweep" ? zCount : tCount) > COMPLETE_FRAME_LIMIT) {
                    setProfile("preview");
                  }
                }}
              >
                <ToggleGroupItem value="z_sweep">Z sweep</ToggleGroupItem>
                <ToggleGroupItem value="time_series">Time series</ToggleGroupItem>
              </ToggleGroup>
            ) : null}
            <p className="text-caption text-muted-foreground">
              {mode === "z_sweep"
                ? `Moves through depth at time ${currentT + 1}.`
                : `Plays time at Z slice ${currentZ + 1}.`}
            </p>
          </section>

          <section className="grid gap-2" aria-labelledby={rangeLabelId}>
            <h3 id={rangeLabelId} className="text-action">
              Frame range
            </h3>
            <ToggleGroup
              type="single"
              aria-labelledby={rangeLabelId}
              value={effectiveProfile}
              onValueChange={(next) => {
                if (next === "preview" || next === "complete") setProfile(next);
              }}
            >
              <ToggleGroupItem value="preview">
                Preview
                <span className="text-ink-secondary tabular-nums">
                  {Math.min(sourceFrames, PREVIEW_FRAME_LIMIT)} frames
                </span>
              </ToggleGroupItem>
              <ToggleGroupItem value="complete" disabled={!completeAllowed}>
                Complete
                <span className="text-ink-secondary tabular-nums">{sourceFrames} frames</span>
              </ToggleGroupItem>
            </ToggleGroup>
            <p className="text-caption text-muted-foreground">
              {effectiveProfile === "preview" && outputFrames < sourceFrames
                ? "Uniform sampling includes the first and last source plane."
                : "Every source plane will be included."}
              {completeAllowed ? null : ` Complete exports are limited to ${COMPLETE_FRAME_LIMIT} frames.`}
            </p>
          </section>

          <ViewerPanelFacts
            aria-live="polite"
            rows={[
              { label: "Frames", value: `${outputFrames} of ${sourceFrames}` },
              { label: "Duration", value: durationLabel(outputFrames) },
              { label: "Rate", value: `${VIDEO_FPS} fps` },
            ]}
          />

          {rendering ? (
            status?.status === "progress" ? (
              <Progress
                label="Rendering the video"
                detail={`${status.frames_completed} of ${status.frames_total} frames`}
                max={status.frames_total}
                value={status.frames_completed}
              />
            ) : (
              <Progress label="Waiting for the image renderer" />
            )
          ) : null}
          {status?.status === "ready" ? <p role="status">The MP4 is ready to download.</p> : null}
          {problem ? <Problem title={problem.title} details={problem.details} /> : null}
        </div>

        <p className="text-caption text-muted-foreground">
          H.264 compression changes pixel values. Source data stays unchanged.
        </p>
        <DialogFooter>
          {status?.status === "ready" ? (
            <Button type="button" onClick={downloadExport} disabled={downloading}>
              <Download aria-hidden="true" />
              Download MP4
            </Button>
          ) : (
            <Button type="button" onClick={startExport} disabled={rendering}>
              <Film aria-hidden="true" />
              {problem && !rendering ? "Try again" : "Create MP4"}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
