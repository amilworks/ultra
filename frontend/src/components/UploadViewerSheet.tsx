import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { Download, ExternalLink, StepForward } from "lucide-react";
import { flushSync } from "react-dom";

import { ErrorBoundary } from "@/components/ErrorBoundary";
import { ScreenHeader, ScreenToolbar } from "@/components/layout/ScreenHeader";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { keepFocusNear, passFocusOn } from "@/hooks/use-return-focus";
import { retryDynamicImport } from "@/lib/lazy-retry";
import { promptPart } from "@/lib/promptPart";
import { cn } from "@/lib/utils";
import { isDirectoryBundleName } from "@/lib/specialFormats";
import { isChunkLoadError } from "@/lib/client-diagnostics";
import { classifyTextResource } from "@/lib/textFormat";
import { ApiError, type ApiClient } from "../lib/api";
import { prepareModules } from "../lens/engine/modules";
import { preferences, setPreferences } from "../lens/preferences";
import { presentMemory } from "../lens/session/memory";
import { useStore } from "../lens/store";
import type { Hdf5DatasetSummary, UploadViewerInfo, UploadedFileRecord } from "../types";

import { ViewerFrame, ViewerWait } from "./viewer/ViewerFrame";
import {
  buildInitialViewerIndices,
  clampViewerIndex,
  pollDelayMs,
  type ViewerIndices,
  type ViewerSurface,
} from "./viewer/shared";
import { ViewerBoundary } from "./viewer/ViewerBoundary";
import { describeViewerFile } from "./viewer/viewerContext";

const LensViewer = promptPart(async () => {
  // Its engine does not have to wait until the viewer itself has arrived.
  prepareModules();
  const load = () => import("../lens/LensViewer");
  return (await retryDynamicImport(load, { label: "LensViewer" })).LensViewer;
}, <ViewerWait />);

const LazyImageViewerShell = lazy(() =>
  import("./viewer/ImageViewerShell").then((module) => ({
    default: module.ImageViewerShell,
  }))
);

const LazyHdf5ViewerShell = lazy(() =>
  import("./viewer/hdf5/Hdf5Overview").then((module) => ({
    default: module.Hdf5ViewerShell,
  }))
);

const LazyHdf5Contents = lazy(() =>
  import("./viewer/hdf5/Hdf5Overview").then((module) => ({
    default: module.Hdf5Contents,
  }))
);

const LazyCiftiViewerShell = lazy(() =>
  import("./viewer/cifti/CiftiViewerShell").then((module) => ({
    default: module.CiftiViewerShell,
  }))
);

const LazyScene3dViewerShell = lazy(() =>
  import("./viewer/scene3d/Scene3dViewerShell").then((module) => ({
    default: module.Scene3dViewerShell,
  }))
);

const LazyTextResourceViewer = lazy(() =>
  import("./viewer/TextResourceViewer").then((module) => ({
    default: module.TextResourceViewer,
  }))
);

export type UploadViewerWorkspaceProps = {
  uploadedFiles: UploadedFileRecord[];
  bisqueLinksByFileId: Record<string, BisqueViewerLink>;
  apiClient: ApiClient;
  active?: boolean;
  className?: string;
  /** Off where something around the viewer already carries the file's name. */
  header?: boolean;
  /** A line about the files that could not be opened. */
  notice?: ReactNode;
  onOpenResources?: () => void;
  /** Told the name of the file on screen and the short line beside it, or null when none is open. */
  onFileChange?: (name: string | null, context: string | null) => void;
};

type UploadViewerSheetProps = Pick<
  UploadViewerWorkspaceProps,
  "uploadedFiles" | "bisqueLinksByFileId" | "apiClient"
> & {
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

export type BisqueViewerLink = {
  clientViewUrl: string;
  resourceUri?: string | null;
  imageServiceUrl?: string | null;
};

type ViewerDisplayState = NonNullable<UploadViewerInfo["display_defaults"]>;

type ViewerSurfaceMode = "native" | "bisque";

function useDebouncedNumber(value: number, delayMs = 70): number {
  const [debouncedValue, setDebouncedValue] = useState(value);

  useEffect(() => {
    const timeoutId = window.setTimeout(() => setDebouncedValue(value), delayMs);
    return () => window.clearTimeout(timeoutId);
  }, [delayMs, value]);

  return debouncedValue;
}

/** Why a file did not open. What the server says about a file is for people. What it says about its own
 * trouble may name its directories. */
const reasonOf = (error: unknown): string => {
  if (error instanceof ApiError && error.status < 500) {
    const { error: reason } = (error.detail ?? {}) as { error?: unknown };
    if (typeof reason === "string" && reason) return reason;
  }
  return error instanceof Error ? error.message : String(error);
};

/** Whether the server has said no. Otherwise it is away or busy, which may pass. */
const isRefusal = (error: unknown): boolean =>
  error instanceof ApiError && error.status < 500 && error.status !== 408 && error.status !== 429;

/** Why the server could not say how to show a file. */
interface Failure {
  reason: string;
  /** Whether it was asked for the previous viewer. That says nothing about the new one. */
  isForPrevious: boolean;
  mayPass: boolean;
}

export const normalizeSurface = (viewerInfo: UploadViewerInfo | null, current?: string | null): ViewerSurface => {
  // Volumes (NIfTI/DICOM medical + microscopy z-stacks) open on the 2D tab by default
  // — it's the fastest and most measurement-accurate surface. This only sets the
  // FIRST-LOAD surface (applied when `current` is absent); the user can still switch to
  // Slices/Volume, and that choice is preserved per file via `current`.
  const fallback = ((viewerInfo?.is_volume ? "2d" : viewerInfo?.viewer?.default_surface) ?? "2d") as ViewerSurface;
  const available = new Set((viewerInfo?.viewer?.available_surfaces ?? [fallback]).map((value) => String(value)));
  if (current && available.has(current)) {
    return current as ViewerSurface;
  }
  if (available.has(fallback)) {
    return fallback;
  }
  return "2d";
};

const CT_BRAIN_WINDOW_ENHANCEMENT = "hounsfield:40.000:80.000";

// Hounsfield/CT volumes include air near -1000 HU plus tissue and bone well above
// zero. MRI and most other scalars start near zero, so this gate keeps the brain
// window from being applied where Hounsfield units do not exist.
const looksLikeHounsfieldCt = (viewerInfo: UploadViewerInfo): boolean => {
  if (String(viewerInfo.modality ?? "").trim().toLowerCase() !== "medical") {
    return false;
  }
  const min = Number(viewerInfo.metadata.array_min ?? viewerInfo.metadata.intensity_stats?.min ?? Number.NaN);
  const max = Number(viewerInfo.metadata.array_max ?? viewerInfo.metadata.intensity_stats?.max ?? Number.NaN);
  return Number.isFinite(min) && Number.isFinite(max) && min <= -200 && max >= 200;
};

// A real DICOM acquisition window (carried on the scan) is honoured; a backend
// heuristic default window is not — that is what the brain window replaces.
const hasDicomWindow = (viewerInfo: UploadViewerInfo): boolean => {
  const center = Number(viewerInfo.metadata.dicom?.wnd_center ?? Number.NaN);
  const width = Number(viewerInfo.metadata.dicom?.wnd_width ?? Number.NaN);
  return Number.isFinite(center) && Number.isFinite(width) && width > 0;
};

// Brain CT volumes (DICOM/NIfTI) open on the brain window so soft tissue and the
// ventricles are visible immediately, instead of a generic wide default. A genuine
// DICOM window from the acquisition is respected.
export const resolveDefaultEnhancement = (viewerInfo: UploadViewerInfo): string => {
  if (looksLikeHounsfieldCt(viewerInfo) && !hasDicomWindow(viewerInfo)) {
    return CT_BRAIN_WINDOW_ENHANCEMENT;
  }
  return viewerInfo.display_defaults?.enhancement ?? "d";
};

const buildViewerDisplayState = (
  viewerInfo: UploadViewerInfo,
  override?: Partial<ViewerDisplayState>
): ViewerDisplayState => ({
  enhancement: resolveDefaultEnhancement(viewerInfo),
  negative: Boolean(viewerInfo.display_defaults?.negative ?? false),
  rotate: Number(viewerInfo.display_defaults?.rotate ?? 0),
  fusion_method: viewerInfo.display_defaults?.fusion_method ?? "m",
  channel_mode: viewerInfo.display_defaults?.channel_mode ?? "composite",
  channels: Array.isArray(viewerInfo.display_defaults?.channels)
    ? viewerInfo.display_defaults.channels
    : [0, 1, 2],
  channel_colors: Array.isArray(viewerInfo.display_defaults?.channel_colors)
    ? viewerInfo.display_defaults.channel_colors
    : [],
  time_index: viewerInfo.display_defaults?.time_index ?? 0,
  z_index: viewerInfo.display_defaults?.z_index ?? 0,
  scalar_colormap: viewerInfo.display_defaults?.scalar_colormap ?? "grayscale",
  volume_signal_floor: viewerInfo.display_defaults?.volume_signal_floor ?? undefined,
  volume_density: viewerInfo.display_defaults?.volume_density ?? undefined,
  volume_lighting: viewerInfo.display_defaults?.volume_lighting ?? false,
  volume_lighting_strength: viewerInfo.display_defaults?.volume_lighting_strength ?? 0.65,
  volume_channel: viewerInfo.display_defaults?.volume_channel ?? viewerInfo.selected_indices.C ?? 0,
  volume_view_preset: viewerInfo.display_defaults?.volume_view_preset ?? undefined,
  volume_camera_mode: viewerInfo.display_defaults?.volume_camera_mode ?? undefined,
  scalar_render_mode: viewerInfo.display_defaults?.scalar_render_mode ?? "auto",
  scalar_threshold_method:
    viewerInfo.display_defaults?.scalar_threshold_method ?? "otsu-256-v1",
  scalar_threshold_value:
    viewerInfo.display_defaults?.scalar_threshold_value ??
    viewerInfo.data_semantics?.threshold?.value ??
    null,
  scalar_threshold_foreground: "above",
  volume_clip_min: {
    x: Number(viewerInfo.display_defaults?.volume_clip_min?.x ?? 0),
    y: Number(viewerInfo.display_defaults?.volume_clip_min?.y ?? 0),
    z: Number(viewerInfo.display_defaults?.volume_clip_min?.z ?? 0),
  },
  volume_clip_max: {
    x: Number(viewerInfo.display_defaults?.volume_clip_max?.x ?? 1),
    y: Number(viewerInfo.display_defaults?.volume_clip_max?.y ?? 1),
    z: Number(viewerInfo.display_defaults?.volume_clip_max?.z ?? 1),
  },
  ...override,
});

export const mergeViewerCalibrations = (
  current: UploadViewerInfo["viewer_calibrations"] | undefined,
  incoming: UploadViewerInfo["viewer_calibrations"] | undefined
): UploadViewerInfo["viewer_calibrations"] | undefined => {
  if (!incoming) {
    return current;
  }
  if (!current) {
    return incoming;
  }
  if (current.source_sha256 !== incoming.source_sha256) {
    return current;
  }
  const selections = { ...current.selections };
  Object.entries(incoming.selections).forEach(([key, selection]) => {
    const saved = selections[key];
    if (!saved || selection.revision >= saved.revision) {
      selections[key] = selection;
    }
  });
  return {
    version: 1,
    source_sha256: current.source_sha256,
    selections,
  };
};

const isPdfUpload = (file: UploadedFileRecord | null | undefined): boolean => {
  const contentType = String(file?.content_type ?? "")
    .split(";")[0]
    .trim()
    .toLowerCase();
  const originalName = String(file?.original_name ?? "")
    .trim()
    .toLowerCase();

  return (
    contentType === "application/pdf" ||
    contentType === "application/x-pdf" ||
    contentType.endsWith("+pdf") ||
    originalName.endsWith(".pdf")
  );
};

const isUnsupportedOfficeDocument = (file: UploadedFileRecord | null | undefined): boolean => {
  const contentType = String(file?.content_type ?? "").split(";")[0].trim().toLowerCase();
  const originalName = String(file?.original_name ?? "").trim().toLowerCase();
  if (/\.(doc|docx|ppt|pptx)$/.test(originalName)) {
    return true;
  }
  return new Set([
    "application/msword",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  ]).has(contentType);
};

const isVideoUpload = (file: UploadedFileRecord | null | undefined): boolean => {
  const contentType = String(file?.content_type ?? "").split(";")[0].trim().toLowerCase();
  if (contentType.startsWith("video/")) {
    return true;
  }
  const originalName = String(file?.original_name ?? "").trim().toLowerCase();
  return /\.(mp4|mov|avi|mkv|webm|m4v|mpg|mpeg|wmv|flv|ogv)$/.test(originalName);
};

/** Whether a file may be a picture, as far as its name and its type say so. */
const mayBePicture = (file: UploadedFileRecord): boolean =>
  !isPdfUpload(file) &&
  !isUnsupportedOfficeDocument(file) &&
  classifyTextResource(file) === null;

function OpenInTab({ href }: { href: string }) {
  return (
    <Button asChild variant="ghost">
      <a href={href} target="_blank" rel="noreferrer">
        <ExternalLink aria-hidden="true" />
        Open in tab
      </a>
    </Button>
  );
}

/** `isFolder` says that the server sends a folder, as one ZIP file. */
function DownloadOriginal({ href, isFolder }: { href: string; isFolder: boolean }) {
  return (
    <Button asChild variant="outline">
      <a href={href} download>
        <Download aria-hidden="true" />
        {isFolder ? "Download as zip" : "Download original"}
      </a>
    </Button>
  );
}

function PdfViewerPanel({ file, apiClient }: { file: UploadedFileRecord; apiClient: ApiClient }) {
  const pdfUrl = apiClient.uploadDisplayUrl(file.file_id);
  return (
    <ViewerFrame aria-label="PDF reader" toolbar={<OpenInTab href={pdfUrl} />}>
      <div className="viewer-stage">
        <iframe
          src={pdfUrl}
          title={`PDF viewer for ${file.original_name}`}
          className="viewer-document-frame"
          loading="lazy"
        />
      </div>
    </ViewerFrame>
  );
}

function VideoViewerPanel({
  file,
  apiClient,
  onUseLens,
  lensButton,
}: {
  file: UploadedFileRecord;
  apiClient: ApiClient;
  /** `null` if Lens does not show the video. */
  onUseLens: (() => void) | null;
  lensButton: RefObject<HTMLButtonElement | null>;
}) {
  // Raw file streamed via HTTP range (http.ServeFile) — the player only buffers
  // what is played, so a long video never downloads in full. The poster is the
  // server ffmpeg frame.
  const videoUrl = apiClient.uploadDisplayUrl(file.file_id);
  return (
    <ViewerFrame
      aria-label="Video player"
      toolbar={
        <>
          {onUseLens ? (
            <Button ref={lensButton} type="button" variant="ghost" onClick={onUseLens}>
              <StepForward aria-hidden="true" />
              Step through frames
            </Button>
          ) : null}
          <OpenInTab href={videoUrl} />
        </>
      }
    >
      <div className="viewer-stage viewer-stage-volume">
        <video
          className="viewer-document-frame"
          src={videoUrl}
          poster={apiClient.resourceThumbnailUrl(file.file_id)}
          controls
          playsInline
          preload="metadata"
        />
      </div>
    </ViewerFrame>
  );
}

/** A file that Ultra keeps but cannot draw: one sentence, and the way to get the file itself. */
function DownloadOnlyPanel({
  title,
  message,
  downloadUrl,
  isFolder = false,
  ...props
}: {
  title: string;
  message: string;
  downloadUrl: string;
  isFolder?: boolean;
  "aria-label": string;
}) {
  return (
    <ViewerFrame {...props}>
      <EmptyState
        className="m-auto"
        title={title}
        action={<DownloadOriginal href={downloadUrl} isFolder={isFolder} />}
      >
        {message}
      </EmptyState>
    </ViewerFrame>
  );
}

/** How often to look for a copy before saying that it takes long: for about ten minutes. */
const LOOKS_BEFORE_WORDS = 42;

/** The previous viewer shows some files through a copy, and this one's is still being made. */
function PreparingPanel({
  fileId,
  active,
  apiClient,
  onInfo,
  onError,
}: {
  fileId: string;
  active: boolean;
  apiClient: ApiClient;
  /** Told what the server says once the copy is ready, or cannot be made. Both have to stay the same. */
  onInfo: (fileId: string, info: UploadViewerInfo) => void;
  onError: (fileId: string, error: unknown) => void;
}) {
  const [attempt, setAttempt] = useState(0);
  /** Whether the copy has to be asked for once more. Whoever makes it may have given up without a word. */
  const [startsAgain, setStartsAgain] = useState(false);
  useEffect(() => {
    if (!active) {
      return;
    }
    let cancelled = false;
    const look = async () => {
      let info: UploadViewerInfo | null = null;
      try {
        info = await apiClient.getUploadViewer(fileId, startsAgain ? undefined : { copy: "awaited" });
        if (!cancelled) {
          setStartsAgain(false);
        }
      } catch (error) {
        // The server may be away for a moment. The copy is made elsewhere.
        if (isRefusal(error) && !cancelled) {
          onError(fileId, error);
          return;
        }
      }
      if (cancelled) {
        return;
      }
      if (info && !info.preparing) {
        onInfo(fileId, info);
      } else {
        setAttempt((value) => value + 1);
      }
    };
    const timer = window.setTimeout(() => void look(), pollDelayMs(attempt));
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [active, apiClient, attempt, fileId, onError, onInfo, startsAgain]);
  const takesLong = attempt >= LOOKS_BEFORE_WORDS;
  return (
    <ViewerFrame
      ref={passFocusOn}
      aria-label="File preparation"
      toolbar={<DownloadOriginal href={apiClient.resourceDownloadUrl(fileId)} isFolder={false} />}
    >
      <div className="viewer-stage viewer-stage-message" aria-busy="true">
        <div className="grid w-full max-w-md gap-3">
          <div className="grid gap-3" role="status">
            <Progress label="Preparing this file" />
            <p className="text-caption text-ink-secondary">
              {takesLong
                ? "This is taking longer than usual. You can wait, or start it again."
                : "Large files take a few minutes. This page checks again on its own."}
            </p>
          </div>
          {takesLong ? (
            <Button
              type="button"
              variant="outline"
              className="justify-self-start"
              onClick={(event) => {
                keepFocusNear(event.currentTarget);
                setStartsAgain(true);
                setAttempt(0);
              }}
            >
              Start again
            </Button>
          ) : null}
        </div>
      </div>
    </ViewerFrame>
  );
}

/** In the place of what an HDF5 file holds beside its pictures, if whoever reads that was away when the file was
 * opened. The pictures do not need it. */
function MissingData({
  fileId,
  apiClient,
  onInfo,
}: {
  fileId: string;
  apiClient: ApiClient;
  onInfo: (fileId: string, info: UploadViewerInfo) => void;
}) {
  const [isAsking, setIsAsking] = useState(false);
  const ask = async (): Promise<void> => {
    setIsAsking(true);
    try {
      onInfo(fileId, await apiClient.getUploadViewer(fileId, { copy: "optional" }));
    } catch {
      // It is still away, and the page says so again.
    }
    setIsAsking(false);
  };
  if (isAsking) {
    return <Loading label="Loading the data" />;
  }
  return (
    <Problem
      className="viewer-problem"
      title="The data couldn’t be loaded"
      actions={
        <Button
          type="button"
          variant="outline"
          onClick={(event) => {
            keepFocusNear(event.currentTarget);
            void ask();
          }}
        >
          Try again
        </Button>
      }
    />
  );
}

export function UploadViewerWorkspace({
  uploadedFiles,
  bisqueLinksByFileId,
  apiClient,
  active = true,
  className,
  header = true,
  notice,
  onOpenResources,
  onFileChange,
}: UploadViewerWorkspaceProps) {
  const [requestedSelectedFileId, setRequestedSelectedFileId] = useState<string | null>(null);
  const [viewerInfoById, setViewerInfoById] = useState<Record<string, UploadViewerInfo>>({});
  const [failureById, setFailureById] = useState<Record<string, Failure>>({});
  const [viewerIndicesById, setViewerIndicesById] = useState<Record<string, ViewerIndices>>({});
  const [viewerSurfaceById, setViewerSurfaceById] = useState<Record<string, ViewerSurface>>({});
  const [viewerDisplayById, setViewerDisplayById] = useState<Record<string, ViewerDisplayState>>({});
  const [viewerSurfaceModeById, setViewerSurfaceModeById] = useState<Record<string, ViewerSurfaceMode>>({});
  const [viewerHdf5SelectedDatasetById, setViewerHdf5SelectedDatasetById] = useState<
    Record<string, string | null>
  >({});
  const [viewerHdf5DatasetSummaryByKey, setViewerHdf5DatasetSummaryByKey] = useState<
    Record<string, Hdf5DatasetSummary>
  >({});
  const [loadingFileId, setLoadingFileId] = useState<string | null>(null);
  const loadingFileIdRef = useRef<string | null>(null);
  const selectedFileId = useMemo(() => {
    if (uploadedFiles.length === 0) {
      return null;
    }
    if (
      requestedSelectedFileId &&
      uploadedFiles.some((file) => file.file_id === requestedSelectedFileId)
    ) {
      return requestedSelectedFileId;
    }
    return uploadedFiles[0].file_id;
  }, [requestedSelectedFileId, uploadedFiles]);

  const selectedSurfaceMode: ViewerSurfaceMode = selectedFileId
    ? viewerSurfaceModeById[selectedFileId] ?? "native"
    : "native";
  const selectedBisqueLink = selectedFileId ? bisqueLinksByFileId[selectedFileId] ?? null : null;
  const showBisqueFrame = Boolean(
    selectedFileId && selectedSurfaceMode === "bisque" && selectedBisqueLink?.clientViewUrl
  );
  const selectedFile = selectedFileId
    ? uploadedFiles.find((file) => file.file_id === selectedFileId) ?? null
    : null;
  const selectedFileIsPdf = isPdfUpload(selectedFile);
  const selectedFileIsOfficeDocument = isUnsupportedOfficeDocument(selectedFile);
  const selectedFileIsVideo = isVideoUpload(selectedFile);
  // Text/data files (CSV/JSON/YAML/XML/Markdown/text) route to the dedicated text
  // viewer and must short-circuit the image-engine probe, exactly like PDF.
  const selectedTextKind =
    selectedFileIsPdf || selectedFileIsOfficeDocument || selectedFileIsVideo
      ? null
      : classifyTextResource(selectedFile);
  const selectedFileIsText = selectedTextKind !== null;
  // The new viewer opens what its engine can read, unless somebody prefers the previous one. A file
  // that it cannot show after all opens there as well, and so does every file without a GPU.
  const [refusedByLens, setRefusedByLens] = useState<ReadonlySet<string>>(() => new Set());
  const isRefused = selectedFileId !== null && refusedByLens.has(selectedFileId);
  const [damagedFiles, setDamagedFiles] = useState<ReadonlySet<string>>(() => new Set());
  const [hasGpu, setHasGpu] = useState(true);
  const usesPreviousViewer = useStore(preferences, ({ usesPrevious }) => usesPrevious);
  const wantsPrevious = usesPreviousViewer || !hasGpu || isRefused;
  const storedViewerInfo = selectedFileId ? viewerInfoById[selectedFileId] ?? null : null;
  // If it is enough only for the new viewer, the server has to be asked again for the previous one.
  const selectedViewerInfo = storedViewerInfo?.lens?.only && wantsPrevious ? null : storedViewerInfo;
  const lastFailure = selectedFileId ? failureById[selectedFileId] : undefined;
  const failure = lastFailure?.isForPrevious === wantsPrevious ? lastFailure : null;

  const storeViewerInfo = useCallback((fileId: string, viewerInfo: UploadViewerInfo): void => {
    setViewerInfoById((previous) => ({ ...previous, [fileId]: viewerInfo }));
    if (viewerInfo.lens?.only || viewerInfo.decodable === false) {
      return; // It does not say how the previous viewer has to show the file at first.
    }
    setViewerIndicesById((previous) =>
      previous[fileId] ? previous : { ...previous, [fileId]: buildInitialViewerIndices(viewerInfo) }
    );
    setViewerSurfaceById((previous) =>
      previous[fileId] ? previous : { ...previous, [fileId]: normalizeSurface(viewerInfo) }
    );
    setViewerDisplayById((previous) =>
      previous[fileId] ? previous : { ...previous, [fileId]: buildViewerDisplayState(viewerInfo) }
    );
    if (viewerInfo.kind === "hdf5") {
      setViewerHdf5SelectedDatasetById((previous) =>
        previous[fileId] !== undefined
          ? previous
          : { ...previous, [fileId]: viewerInfo.hdf5?.default_dataset_path ?? null }
      );
    }
  }, []);

  const openPrepared = useCallback(
    (fileId: string, viewerInfo: UploadViewerInfo): void => {
      // The new viewer may show the copy of a file that it could not show itself.
      setRefusedByLens((previous) => {
        const next = new Set(previous);
        next.delete(fileId);
        return next;
      });
      storeViewerInfo(fileId, viewerInfo);
    },
    [storeViewerInfo]
  );

  /** Forgets how a file is shown, but not that the new viewer can show it. */
  const forgetViewerInfo = useCallback((fileId: string): void => {
    setViewerInfoById((previous) => {
      if (previous[fileId]?.lens?.only) {
        return previous;
      }
      const next = { ...previous };
      delete next[fileId];
      return next;
    });
  }, []);
  const forgetFailure = (fileId: string): void =>
    setFailureById((previous) => {
      const next = { ...previous };
      delete next[fileId];
      return next;
    });

  const storeViewerError = useCallback(
    (fileId: string, error: unknown): void => {
      forgetViewerInfo(fileId);
      setFailureById((previous) => ({
        ...previous,
        [fileId]: {
          reason: reasonOf(error),
          isForPrevious: wantsPrevious,
          mayPass: !isRefusal(error),
        },
      }));
    },
    [forgetViewerInfo, wantsPrevious]
  );

  useEffect(() => {
    if (
      !active ||
      !selectedFileId ||
      selectedFileIsPdf ||
      selectedFileIsOfficeDocument ||
      selectedFileIsText ||
      selectedViewerInfo ||
      failure ||
      loadingFileIdRef.current === selectedFileId
    ) {
      return;
    }
    let cancelled = false;
    const activeFileId = selectedFileId;
    loadingFileIdRef.current = activeFileId;
    setLoadingFileId(activeFileId);

    void apiClient
      .getUploadViewer(activeFileId, wantsPrevious ? undefined : { copy: "optional" })
      .then((viewerInfo) => {
        if (!cancelled) {
          storeViewerInfo(activeFileId, viewerInfo);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          storeViewerError(activeFileId, error);
        }
      })
      .finally(() => {
        if (cancelled) {
          return;
        }
        if (loadingFileIdRef.current === activeFileId) {
          loadingFileIdRef.current = null;
        }
        setLoadingFileId((current) => (current === activeFileId ? null : current));
      });

    return () => {
      cancelled = true;
      if (loadingFileIdRef.current === activeFileId) {
        loadingFileIdRef.current = null;
      }
      setLoadingFileId((current) => (current === activeFileId ? null : current));
    };
  }, [
    active,
    apiClient,
    failure,
    selectedFileId,
    selectedFileIsOfficeDocument,
    selectedFileIsPdf,
    selectedFileIsText,
    selectedViewerInfo,
    storeViewerError,
    storeViewerInfo,
    wantsPrevious,
  ]);

  const selectedIndices = selectedFileId ? viewerIndicesById[selectedFileId] ?? null : null;

  const xAxisSize = Math.max(1, Number(selectedViewerInfo?.axis_sizes.X ?? 1));
  const yAxisSize = Math.max(1, Number(selectedViewerInfo?.axis_sizes.Y ?? 1));
  const zAxisSize = Math.max(1, Number(selectedViewerInfo?.axis_sizes.Z ?? 1));
  const tAxisSize = Math.max(1, Number(selectedViewerInfo?.axis_sizes.T ?? 1));
  const clampedIndices = useMemo<ViewerIndices>(() => {
    if (!selectedIndices) {
      return { x: 0, y: 0, z: 0, t: 0 };
    }
    return {
      x: clampViewerIndex(selectedIndices.x, xAxisSize),
      y: clampViewerIndex(selectedIndices.y, yAxisSize),
      z: clampViewerIndex(selectedIndices.z, zAxisSize),
      t: clampViewerIndex(selectedIndices.t, tAxisSize),
    };
  }, [selectedIndices, tAxisSize, xAxisSize, yAxisSize, zAxisSize]);
  const debouncedX = useDebouncedNumber(clampedIndices.x);
  const debouncedY = useDebouncedNumber(clampedIndices.y);
  const debouncedZ = useDebouncedNumber(clampedIndices.z);
  const debouncedT = useDebouncedNumber(clampedIndices.t);

  const selectedSurface = selectedFileId
    ? normalizeSurface(selectedViewerInfo, viewerSurfaceById[selectedFileId] ?? null)
    : "2d";
  const selectedDisplayState = selectedFileId ? viewerDisplayById[selectedFileId] ?? null : null;
  const isHdf5Viewer = selectedViewerInfo?.kind === "hdf5";
  const isCiftiViewer = selectedViewerInfo?.kind === "cifti";
  const isScene3dViewer = selectedViewerInfo?.kind === "scene3d";
  // What Lens has found in a file: its samples along each axis, and which picture of a plate is
  // open.
  const [openedById, setOpenedById] = useState<
    Record<string, { samples: number[]; place: string | null }>
  >({});
  const canUseLens = Boolean(
    selectedFileId &&
      storedViewerInfo?.lens?.supported &&
      hasGpu &&
      !isRefused &&
      !(isCiftiViewer || isScene3dViewer)
  );
  // The image engine recognized the file but cannot decode it (kind:"unsupported" /
  // decodable:false — e.g. a Leica .lif), so the previous viewer has no picture to wait for, unless
  // a copy is being made for it. A video has the player, whatever the server says about it.
  const canUsePrevious =
    selectedFileIsVideo ||
    selectedViewerInfo?.decodable !== false ||
    selectedViewerInfo.preparing === "previous";
  // Lens is silent, so a video with sound begins in the player. Which of the two somebody wants is up
  // to the video, and says nothing about pictures.
  const [playerById, setPlayerById] = useState<Record<string, boolean>>({});
  const usesPlayer = (fileId: string): boolean =>
    playerById[fileId] ?? (viewerInfoById[fileId]?.lens?.has_sound === true || usesPreviousViewer);
  const prefersPrevious =
    selectedFileIsVideo && selectedFileId ? usesPlayer(selectedFileId) : usesPreviousViewer;
  const usesLens = canUseLens && !(prefersPrevious && canUsePrevious);
  // As far as anybody knows. Most files have not been open yet.
  const shownByLens = uploadedFiles.filter(
    (file) =>
      mayBePicture(file) &&
      !refusedByLens.has(file.file_id) &&
      viewerInfoById[file.file_id]?.lens?.supported !== false &&
      !(isVideoUpload(file) && usesPlayer(file.file_id))
  );
  const returnToLensRef = useRef<HTMLButtonElement>(null);
  /** It leaves by itself if the previous viewer turns out not to show the file. */
  const holdReturnToLens = useCallback((button: HTMLButtonElement | null) => {
    const passOn = passFocusOn(button);
    returnToLensRef.current = button;
    return () => {
      returnToLensRef.current = null;
      passOn();
    };
  }, []);
  const leaveLens = (): void => {
    if (selectedFileId) {
      forgetFailure(selectedFileId); // The server is asked again.
    }
    flushSync(() => {
      if (selectedFileIsVideo && selectedFileId) {
        setPlayerById((previous) => ({ ...previous, [selectedFileId]: true }));
      } else {
        setPreferences({ usesPrevious: true });
      }
    });
    // What was pressed is gone, and the way back is here.
    returnToLensRef.current?.focus({ preventScroll: true });
  };
  // While nothing is known about the next picture, Lens stays as it is, so that nothing jumps.
  const isPictureAwaited =
    selectedFile !== null &&
    !selectedFileIsPdf &&
    !selectedFileIsOfficeDocument &&
    !selectedFileIsText &&
    !selectedViewerInfo &&
    !failure;
  const [hadLens, setHadLens] = useState(false);
  const showsLens = usesLens || (hadLens && isPictureAwaited && !wantsPrevious);
  /** A store is a folder, which is downloaded as one ZIP file. */
  const isFolder =
    selectedViewerInfo?.lens?.format === "ome-zarr" ||
    isDirectoryBundleName(selectedFile?.original_name ?? "");
  if (hadLens !== showsLens) {
    setHadLens(showsLens);
  }
  const selectedDatasetPath = selectedFileId ? viewerHdf5SelectedDatasetById[selectedFileId] ?? null : null;
  const selectedDatasetSummaryKey =
    selectedFileId && selectedDatasetPath ? `${selectedFileId}:${selectedDatasetPath}` : null;
  const selectedDatasetSummary = selectedDatasetSummaryKey
    ? viewerHdf5DatasetSummaryByKey[selectedDatasetSummaryKey] ?? null
    : null;
  const selectedFileName = selectedFile?.original_name ?? null;
  const fileContext = selectedFile
    ? describeViewerFile(selectedFile, {
        info: selectedViewerInfo,
        samples: usesLens ? openedById[selectedFile.file_id]?.samples ?? null : undefined,
        place: openedById[selectedFile.file_id]?.place,
        textKind: selectedTextKind,
        document: selectedFileIsPdf
          ? "pdf"
          : selectedFileIsOfficeDocument
            ? "office"
            : selectedFileIsVideo
              ? "video"
              : null,
      })
    : null;
  useEffect(() => {
    onFileChange?.(selectedFileName, fileContext);
    return () => onFileChange?.(null, null);
  }, [fileContext, onFileChange, selectedFileName]);

  const retrySelected = (): void => {
    if (!selectedFileId) {
      return;
    }
    forgetFailure(selectedFileId);
    forgetViewerInfo(selectedFileId);
    setViewerDisplayById((previous) => {
      const next = { ...previous };
      delete next[selectedFileId];
      return next;
    });
  };

  const setSelectedIndex = (axis: keyof ViewerIndices, value: number): void => {
    if (!selectedFileId || !selectedViewerInfo) {
      return;
    }
    setViewerIndicesById((previous) => ({
      ...previous,
      [selectedFileId]: {
        ...(previous[selectedFileId] ?? buildInitialViewerIndices(selectedViewerInfo)),
        [axis]: value,
      },
    }));
  };

  const updateSelectedDisplay = (patch: Partial<ViewerDisplayState>): void => {
    if (!selectedFileId || !selectedViewerInfo) {
      return;
    }
    setViewerDisplayById((previous) => ({
      ...previous,
      [selectedFileId]: buildViewerDisplayState(selectedViewerInfo, {
        ...(previous[selectedFileId] ?? {}),
        ...patch,
      }),
    }));
  };

  // Whichever of the viewers has saved them, the other one begins with them, too.
  const takeViewerCalibrations = (
    fileId: string,
    calibrations: UploadViewerInfo["viewer_calibrations"]
  ): void => {
    setViewerInfoById((previous) => {
      const current = previous[fileId];
      if (!current || !calibrations) {
        return previous;
      }
      const merged = mergeViewerCalibrations(current.viewer_calibrations, calibrations);
      return { ...previous, [fileId]: { ...current, viewer_calibrations: merged } };
    });
  };

  const cacheDatasetSummary = useCallback((summary: Hdf5DatasetSummary): void => {
    const cacheKey = `${summary.file_id}:${summary.dataset_path}`;
    setViewerHdf5DatasetSummaryByKey((previous) => ({ ...previous, [cacheKey]: summary }));
  }, []);

  const setSurfaceMode = (mode: ViewerSurfaceMode): void => {
    if (!selectedFileId) {
      return;
    }
    setViewerSurfaceModeById((previous) => ({ ...previous, [selectedFileId]: mode }));
  };

  const onUsePrevious = canUsePrevious ? leaveLens : null;
  const previousName = selectedFileIsVideo ? "the player" : "the previous viewer";

  /** Which dataset of an HDF5 file is open. The new viewer and the previous one share it. */
  const selectedDataset = {
    selectedDatasetPath,
    onSelectedDatasetPathChange: (path: string) => {
      if (selectedFileId) {
        setViewerHdf5SelectedDatasetById((previous) => ({ ...previous, [selectedFileId]: path }));
      }
    },
    selectedDatasetSummary,
    cacheDatasetSummary,
  };

  /** What an HDF5 file holds beside its pictures. */
  const renderHdf5Data = ({ file_id: fileId, hdf5 }: UploadViewerInfo): ReactNode =>
    hdf5 ? (
      <ErrorBoundary
        key={fileId}
        source="viewer"
        fallback={({ error, reset }) => (
          <Problem
            className="viewer-problem"
            title="The data couldn’t be shown"
            actions={
              <Button
                type="button"
                variant="outline"
                onClick={(event) => {
                  keepFocusNear(event.currentTarget);
                  // A browser does not ask again for code that it could not load.
                  if (isChunkLoadError(error)) window.location.reload();
                  else reset();
                }}
              >
                Try again
              </Button>
            }
          />
        )}
      >
        <Suspense fallback={<Loading label="Loading the data" />}>
          <LazyHdf5Contents
            fileId={fileId}
            hdf5={hdf5}
            apiClient={apiClient}
            showsMaps={false}
            {...selectedDataset}
          />
        </Suspense>
      </ErrorBoundary>
    ) : null;

  const renderViewer = (): ReactNode => {
    if (!selectedFile || !selectedFileId) {
      return (
        <div className="viewer-panes">
          <EmptyState
            className="m-auto"
            title="Open a file from Resources"
            action={
              onOpenResources ? (
                <Button type="button" variant="outline" onClick={onOpenResources}>
                  Open Resources
                </Button>
              ) : null
            }
          />
        </div>
      );
    }
    if (selectedFileIsPdf) {
      return <PdfViewerPanel file={selectedFile} apiClient={apiClient} />;
    }
    if (selectedFileIsOfficeDocument) {
      return (
        <DownloadOnlyPanel
          aria-label="Office document download"
          title="Document preview unavailable"
          message="This Office document is ready to download, but it cannot be previewed here."
          downloadUrl={apiClient.resourceDownloadUrl(selectedFile.file_id)}
        />
      );
    }
    if (selectedFileIsVideo && !showsLens && !isPictureAwaited) {
      return (
        <VideoViewerPanel
          file={selectedFile}
          apiClient={apiClient}
          onUseLens={
            canUseLens
              ? () => setPlayerById((previous) => ({ ...previous, [selectedFileId]: false }))
              : null
          }
          lensButton={returnToLensRef}
        />
      );
    }
    if (selectedTextKind) {
      return (
        <Suspense fallback={<ViewerWait />}>
          {/* key by file id so switching files fully remounts (resets view/state). */}
          <LazyTextResourceViewer
            key={selectedFile.file_id}
            file={selectedFile}
            kind={selectedTextKind}
            apiClient={apiClient}
          />
        </Suspense>
      );
    }
    if (showBisqueFrame && selectedBisqueLink) {
      return (
        <ViewerFrame
          aria-label="BisQue viewer"
          toolbar={
            <Button asChild variant="ghost">
              <a href={selectedBisqueLink.clientViewUrl} target="_blank" rel="noreferrer">
                <ExternalLink aria-hidden="true" />
                Open in BisQue tab
              </a>
            </Button>
          }
        >
          <div className="viewer-stage">
            <iframe
              src={selectedBisqueLink.clientViewUrl}
              title={`BisQue resource ${selectedFile.original_name}`}
              className="viewer-document-frame"
              loading="lazy"
              referrerPolicy="no-referrer"
            />
          </div>
        </ViewerFrame>
      );
    }
    if (showsLens) {
      return (
        <LensViewer
          fileId={usesLens ? selectedFileId : null}
          row={shownByLens.map(({ file_id }) => file_id)}
          name={selectedFile.original_name}
          isFolder={isFolder}
          context={fileContext}
          apiClient={apiClient}
          memory={presentMemory()}
          data={
            isHdf5Viewer ? (
              renderHdf5Data(selectedViewerInfo)
            ) : selectedViewerInfo?.lens?.format === "hdf5" && canUsePrevious ? (
              <MissingData
                key={selectedFileId}
                fileId={selectedFileId}
                apiClient={apiClient}
                onInfo={storeViewerInfo}
              />
            ) : null
          }
          onOpened={(fileId, samples, place) =>
            setOpenedById((previous) => ({ ...previous, [fileId]: { samples, place } }))
          }
          onRefused={(fileId, isDamaged) => {
            setRefusedByLens((previous) => new Set(previous).add(fileId));
            if (isDamaged) {
              setDamagedFiles((previous) => new Set(previous).add(fileId));
            }
          }}
          onNoGpu={() => setHasGpu(false)}
          onUsePrevious={onUsePrevious}
          previousName={previousName}
          onMasksSaved={takeViewerCalibrations}
        />
      );
    }
    // Without a GPU nobody could show a copy that only the new viewer can use.
    if (selectedViewerInfo?.preparing === "previous" || (selectedViewerInfo?.preparing && hasGpu)) {
      return (
        <PreparingPanel
          key={selectedFileId}
          fileId={selectedFileId}
          active={active}
          apiClient={apiClient}
          onInfo={openPrepared}
          onError={storeViewerError}
        />
      );
    }
    if (selectedViewerInfo && !canUsePrevious) {
      return (
        <DownloadOnlyPanel
          aria-label="File download"
          title="Preview unavailable"
          message={selectedViewerInfo.message ?? "This file format can’t be previewed by the image engine yet."}
          downloadUrl={apiClient.resourceDownloadUrl(selectedViewerInfo.file_id)}
          isFolder={isFolder}
        />
      );
    }
    if (loadingFileId === selectedFileId && !selectedViewerInfo) {
      return <ViewerWait />;
    }
    if (failure) {
      return (
        <div ref={passFocusOn} className="viewer-panes">
          <Problem
            className="viewer-problem"
            title="This file couldn’t be opened"
            details={failure.reason}
            actions={
              <>
                <Button type="button" variant="outline" onClick={retrySelected}>
                  Try again
                </Button>
                {selectedBisqueLink?.clientViewUrl ? (
                  <Button type="button" variant="ghost" onClick={() => setSurfaceMode("bisque")}>
                    Open in the BisQue viewer
                  </Button>
                ) : null}
              </>
            }
          />
        </div>
      );
    }
    if (!selectedViewerInfo) {
      return null;
    }
    return (
      <Suspense fallback={<ViewerWait />}>
        {isHdf5Viewer ? (
          <LazyHdf5ViewerShell
            key={selectedViewerInfo.file_id}
            viewerInfo={selectedViewerInfo}
            fileContext={fileContext}
            apiClient={apiClient}
            {...selectedDataset}
          />
        ) : isCiftiViewer ? (
          <LazyCiftiViewerShell
            key={selectedViewerInfo.file_id}
            viewerInfo={selectedViewerInfo}
            apiClient={apiClient}
          />
        ) : isScene3dViewer ? (
          <LazyScene3dViewerShell
            key={selectedViewerInfo.file_id}
            viewerInfo={selectedViewerInfo}
            apiClient={apiClient}
          />
        ) : (
          <LazyImageViewerShell
            viewerInfo={selectedViewerInfo}
            fileContext={fileContext}
            apiClient={apiClient}
            selectedSurface={selectedSurface}
            onSurfaceChange={(surface) =>
              setViewerSurfaceById((previous) => ({
                ...previous,
                [selectedFileId]: normalizeSurface(selectedViewerInfo, surface),
              }))
            }
            selectedDisplayState={selectedDisplayState}
            updateSelectedDisplay={updateSelectedDisplay}
            clampedIndices={clampedIndices}
            debouncedX={debouncedX}
            debouncedY={debouncedY}
            debouncedZ={debouncedZ}
            debouncedT={debouncedT}
            xAxisSize={xAxisSize}
            yAxisSize={yAxisSize}
            zAxisSize={zAxisSize}
            tAxisSize={tAxisSize}
            setSelectedIndex={setSelectedIndex}
            onViewerCalibrationsChange={(calibrations) =>
              takeViewerCalibrations(selectedFileId, calibrations)
            }
            selectedCaption=""
            captionLoading={false}
          />
        )}
      </Suspense>
    );
  };

  const canSwitchViewer = Boolean(
    selectedBisqueLink?.clientViewUrl && (showBisqueFrame || selectedViewerInfo)
  );
  // If nobody could say whether the new viewer opens the file, it is worth a try.
  const mayUseLens = canUseLens || Boolean(failure?.mayPass && hasGpu && !isRefused);
  // The player has a button of its own.
  const isPictureForPrevious = usesPreviousViewer && !showBisqueFrame && !selectedFileIsVideo;
  const canReturnToLens = isPictureForPrevious && mayUseLens && !usesLens;
  const isLeftToLens = isPictureForPrevious && usesLens;
  // The file is not the only thing that changes: with a viewer that breaks, another one is tried.
  const viewer = (
    <ViewerBoundary
      resetKeys={[selectedFileId, showsLens, showBisqueFrame]}
      problem={showsLens ? "unstable" : "broken"}
      onUsePrevious={showsLens ? onUsePrevious : null}
      previousName={previousName}
    >
      {renderViewer()}
    </ViewerBoundary>
  );
  // A viewer shows what it can, and nobody could tell that something is missing.
  const showsDamage =
    selectedFileId !== null && damagedFiles.has(selectedFileId) && !showBisqueFrame;

  return (
    <section
      className={cn(
        "viewer-workspace outline-none",
        !header && "viewer-workspace-headless",
        className
      )}
      aria-label="Scientific viewer workspace"
      // What leaves by itself gives the focus to it.
      tabIndex={-1}
    >
      {header ? (
        <ScreenHeader
          title={selectedFile ? <MiddleTruncate>{selectedFile.original_name}</MiddleTruncate> : "Lens"}
          context={fileContext}
        />
      ) : null}
      {notice || showsDamage || isLeftToLens || canSwitchViewer || canReturnToLens ? (
        <div className="viewer-workspace-note">
          {notice}
          {showsDamage ? <Notice>This file is damaged and may not be shown correctly.</Notice> : null}
          {isLeftToLens ? <Notice>The previous viewer can’t show this file.</Notice> : null}
          {canReturnToLens ? (
            <Button
              ref={holdReturnToLens}
              type="button"
              variant="ghost"
              className="first:-ml-3"
              onClick={(event) => {
                keepFocusNear(event.currentTarget);
                setPreferences({ usesPrevious: false });
              }}
            >
              Use the new viewer
            </Button>
          ) : null}
          {canSwitchViewer ? (
            <ScreenToolbar>
              <ToggleGroup
                type="single"
                aria-label="Viewer"
                value={selectedSurfaceMode}
                onValueChange={(mode) => mode && setSurfaceMode(mode as ViewerSurfaceMode)}
              >
                <ToggleGroupItem value="native">Ultra</ToggleGroupItem>
                <ToggleGroupItem value="bisque">BisQue</ToggleGroupItem>
              </ToggleGroup>
            </ScreenToolbar>
          ) : null}
        </div>
      ) : null}
      {uploadedFiles.length > 1 && selectedFileId ? (
        <Tabs
          value={selectedFileId}
          onValueChange={setRequestedSelectedFileId}
          activationMode="manual"
          className="viewer-files"
        >
          <TabsList aria-label="Open files" className="viewer-file-list">
            {uploadedFiles.map((file) => (
              <TabsTrigger key={file.file_id} value={file.file_id} className="viewer-file-tab">
                <MiddleTruncate>{file.original_name}</MiddleTruncate>
              </TabsTrigger>
            ))}
          </TabsList>
          <TabsContent value={selectedFileId} className="viewer-file-panel">
            {viewer}
          </TabsContent>
        </Tabs>
      ) : (
        viewer
      )}
    </section>
  );
}

export function UploadViewerSheet({
  open,
  onOpenChange,
  uploadedFiles,
  bisqueLinksByFileId,
  apiClient,
}: UploadViewerSheetProps) {
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileContext, setFileContext] = useState<string | null>(null);
  const showFile = useCallback((name: string | null, context: string | null) => {
    setFileName(name);
    setFileContext(context);
  }, []);
  /** Where the focus is going, if it stays in the sheet. */
  const nextFocus = useRef<HTMLElement | null>(null);
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="right"
        className="max-w-none gap-0"
        aria-describedby={undefined}
        onOpenAutoFocus={(event) => {
          // “Close” would have it otherwise. From here a viewer takes it, whose keys act on the
          // file.
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
        onBlur={({ relatedTarget: next, currentTarget }) => {
          const staysHere = next instanceof HTMLElement && currentTarget.contains(next);
          nextFocus.current = staysHere ? next : null;
        }}
        onFocus={({ target, currentTarget }) => {
          const next = nextFocus.current;
          nextFocus.current = null;
          // A picture takes its cross away when the focus leaves it. If something disappears while
          // the focus is on its way, Radix takes it for lost and gives it to the sheet, once for
          // each thing that has gone. After that it goes on.
          if (target !== currentTarget || !next) return;
          queueMicrotask(() => next.focus({ preventScroll: true }));
        }}
      >
        {/* The size goes under a name that takes the whole line. */}
        <SheetHeader className="flex-row flex-wrap content-center items-baseline justify-start gap-x-3">
          <SheetTitle className="min-w-0">
            <MiddleTruncate>{fileName ?? "Lens"}</MiddleTruncate>
          </SheetTitle>
          {fileContext ? <p className="text-body text-muted-foreground tabular-nums">{fileContext}</p> : null}
        </SheetHeader>
        <UploadViewerWorkspace
          active={open}
          uploadedFiles={uploadedFiles}
          bisqueLinksByFileId={bisqueLinksByFileId}
          apiClient={apiClient}
          header={false}
          onFileChange={showFile}
        />
      </SheetContent>
    </Sheet>
  );
}
