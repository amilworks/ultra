import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Info, Maximize2, Minimize2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Notice } from "@/components/ui/notice";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Problem } from "@/components/ui/problem";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tip } from "@/components/ui/tooltip";
import type { ApiClient } from "@/lib/api";
import type { Hdf5DatasetSummary, Hdf5MaterialsDashboardResponse, UploadViewerInfo } from "@/types";

import { isInLayerOverViewer } from "../fullscreenState";
import { ViewerFullscreenName } from "../ViewerFrame";
import { ViewerPanelFacts } from "../ViewerPanel";
import { Hdf5Inspector } from "./Hdf5Inspector";
import { Hdf5OverlayContainerProvider } from "./Hdf5OverlayContainer";
import { MaterialsHdf5Dashboard } from "./MaterialsHdf5Dashboard";
import { Hdf5Navigator } from "./Hdf5Navigator";
import { PhaseMetadataSummary } from "./PhaseMetadataSummary";
import { formatCount, formatSummaryToken } from "./formatters";

import "./hdf5-viewer.css";

type Hdf5File = NonNullable<UploadViewerInfo["hdf5"]>;

export type Hdf5ContentsProps = {
  fileId: string;
  hdf5: Hdf5File;
  apiClient: ApiClient;
  selectedDatasetPath: string | null;
  onSelectedDatasetPathChange: (path: string) => void;
  selectedDatasetSummary: Hdf5DatasetSummary | null;
  cacheDatasetSummary: (summary: Hdf5DatasetSummary) => void;
  onUseDatasetInChat?: (fileId: string, datasetPaths: string[]) => void;
  /** Whether the maps have a section of their own. The new viewer shows them as its pictures. */
  showsMaps: boolean;
};

type Hdf5ViewerShellProps = Omit<Hdf5ContentsProps, "fileId" | "hdf5" | "showsMaps"> & {
  viewerInfo: UploadViewerInfo;
  /** The short line that stands beside the file's name. */
  fileContext?: string | null;
};

type MaterialsSection = "maps" | "grains" | "orientation" | "synthetic" | "explorer";

/** `needs` is what the server says a file has to have. It may have that without a chart of it, which is known
 * once the `charts` have come. */
const CHART_SECTIONS = [
  { value: "grains", label: "Grains", needs: "grain_metrics", charts: "grain_charts" },
  { value: "orientation", label: "Orientation", needs: "orientation", charts: "orientation_charts" },
  { value: "synthetic", label: "Synthetic stats", needs: "synthetic_stats", charts: "synthetic_stats" },
] as const;

type DatasetLoadState = {
  key: string;
  error: string | null;
};

type MaterialsDashboardState = {
  key: string;
  status: "idle" | "loading" | "success" | "error";
  dashboard: Hdf5MaterialsDashboardResponse | null;
  error: string | null;
};

const currentFullscreenElement = (): Element | null =>
  document.fullscreenElement ??
  (document as unknown as { webkitFullscreenElement?: Element | null }).webkitFullscreenElement ??
  null;

const findFirstDatasetPath = (nodes: Hdf5File["tree"]): string | null => {
  for (const node of nodes) {
    if (node.node_type === "dataset") {
      return node.path;
    }
    const nestedPath = findFirstDatasetPath(node.children ?? []);
    if (nestedPath) {
      return nestedPath;
    }
  }
  return null;
};

function Hdf5ExplorerPanel({
  apiClient,
  hdf5,
  activeDatasetPath,
  onSelectedDatasetPathChange,
  selectedDatasetSummary,
  loadingPath,
  loadError,
  onRetry,
}: {
  apiClient: ApiClient;
  hdf5: Hdf5File;
  activeDatasetPath: string | null;
  onSelectedDatasetPathChange: (path: string) => void;
  selectedDatasetSummary: Hdf5DatasetSummary | null;
  loadingPath: string | null;
  loadError: string | null;
  onRetry: () => void;
}) {
  return (
    <div className="viewer-hdf-split" data-hdf5-workspace="true">
      <Hdf5Inspector
        apiClient={apiClient}
        summary={selectedDatasetSummary}
        activeDatasetPath={activeDatasetPath}
        hdf5={hdf5}
        loading={loadingPath === activeDatasetPath}
        error={loadError}
        onRetry={onRetry}
      />

      <Hdf5Navigator
        tree={hdf5.tree}
        selectedPath={activeDatasetPath}
        onSelect={onSelectedDatasetPathChange}
        truncated={hdf5.summary.truncated}
      />
    </div>
  );
}

/** What is in the file: its datasets, and maps and charts of them if it comes from materials
 * science. */
export function Hdf5Contents({
  fileId,
  hdf5,
  apiClient,
  selectedDatasetPath,
  onSelectedDatasetPathChange,
  selectedDatasetSummary,
  cacheDatasetSummary,
  onUseDatasetInChat,
  showsMaps,
}: Hdf5ContentsProps) {
  const preferredDatasetPath = useMemo(
    () => hdf5.default_dataset_path ?? findFirstDatasetPath(hdf5.tree),
    [hdf5]
  );
  const activeDatasetPath = selectedDatasetPath ?? preferredDatasetPath;
  const [datasetLoadState, setDatasetLoadState] = useState<DatasetLoadState>({
    key: "",
    error: null,
  });
  const [materialsDashboardState, setMaterialsDashboardState] = useState<MaterialsDashboardState>({
    key: "",
    status: "idle",
    dashboard: null,
    error: null,
  });
  const materialsRequestRef = useRef<{
    key: string;
    request: Promise<Hdf5MaterialsDashboardResponse>;
  } | null>(null);
  const mountedRef = useRef(true);

  const materials = hdf5.materials;
  const hasMaps = Boolean(materials?.detected && showsMaps);
  const announcedSections = materials?.detected
    ? CHART_SECTIONS.filter(({ needs }) => materials.capabilities.includes(needs))
    : [];
  const hasMaterialsDashboard = hasMaps || announcedSections.length > 0;
  const [chosenSection, setChosenSection] = useState<MaterialsSection | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedDatasetPath && preferredDatasetPath) {
      onSelectedDatasetPathChange(preferredDatasetPath);
    }
  }, [onSelectedDatasetPathChange, preferredDatasetPath, selectedDatasetPath]);

  const datasetLoadKey =
    hdf5.enabled && hdf5.supported && activeDatasetPath && !selectedDatasetSummary
      ? [fileId, activeDatasetPath].join("\u0000")
      : "";
  const loadingPath =
    datasetLoadKey && datasetLoadState.key !== datasetLoadKey ? activeDatasetPath : null;
  const loadError = datasetLoadState.key === datasetLoadKey ? datasetLoadState.error : null;
  const retryDataset = () => setDatasetLoadState({ key: "", error: null });

  const materialsDashboardKey = hasMaterialsDashboard ? fileId : "";
  const currentMaterialsDashboardState =
    materialsDashboardState.key === materialsDashboardKey
      ? materialsDashboardState
      : {
          key: materialsDashboardKey,
          status: "idle" as const,
          dashboard: null,
          error: null,
        };
  const materialsDashboard = currentMaterialsDashboardState.dashboard;
  const materialsDashboardError = currentMaterialsDashboardState.error;
  const dashboardSections = [
    ...(hasMaps ? [{ value: "maps", label: "Maps" } as const] : []),
    ...announcedSections.filter(
      ({ charts }) => !materialsDashboard || materialsDashboard[charts].length > 0
    ),
  ];
  const isThere = (section: MaterialsSection) =>
    section === "explorer" || dashboardSections.some(({ value }) => value === section);
  const firstSection =
    materials?.recommended_view === "materials" ? dashboardSections[0]?.value : undefined;
  const activeSection =
    chosenSection && isThere(chosenSection) ? chosenSection : (firstSection ?? "explorer");
  const materialsDashboardLoading =
    currentMaterialsDashboardState.status === "loading" ||
    (currentMaterialsDashboardState.status === "idle" &&
      Boolean(materialsDashboardKey) &&
      activeSection !== "explorer");

  useEffect(() => {
    if (!datasetLoadKey || datasetLoadState.key === datasetLoadKey) {
      return;
    }
    let cancelled = false;
    const [, requestedDatasetPath] = datasetLoadKey.split("\u0000");
    apiClient
      .getHdf5DatasetSummary(fileId, requestedDatasetPath ?? "")
      .then((summary) => {
        if (cancelled) {
          return;
        }
        cacheDatasetSummary(summary);
        setDatasetLoadState({ key: datasetLoadKey, error: null });
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return;
        }
        setDatasetLoadState({
          key: datasetLoadKey,
          error: error instanceof Error ? error.message : "The dataset summary could not be read.",
        });
      });
    return () => {
      cancelled = true;
    };
  }, [
    apiClient,
    cacheDatasetSummary,
    datasetLoadKey,
    datasetLoadState.key,
    fileId,
  ]);

  useEffect(() => {
    if (
      activeSection === "explorer" ||
      !materialsDashboardKey ||
      (materialsDashboardState.key === materialsDashboardKey &&
        materialsDashboardState.status !== "idle") ||
      materialsRequestRef.current?.key === materialsDashboardKey
    ) {
      return;
    }
    setMaterialsDashboardState({
      key: materialsDashboardKey,
      status: "loading",
      dashboard: null,
      error: null,
    });
    const request = apiClient.getHdf5MaterialsDashboard(fileId);
    materialsRequestRef.current = { key: materialsDashboardKey, request };
    void request
      .then((payload) => {
        if (!mountedRef.current) {
          return;
        }
        setMaterialsDashboardState({
          key: materialsDashboardKey,
          status: "success",
          dashboard: payload,
          error: null,
        });
      })
      .catch((error: unknown) => {
        if (!mountedRef.current) {
          return;
        }
        setMaterialsDashboardState({
          key: materialsDashboardKey,
          status: "error",
          dashboard: null,
          error: error instanceof Error ? error.message : "The materials dashboard could not be read.",
        });
      })
      .finally(() => {
        if (materialsRequestRef.current?.key === materialsDashboardKey) {
          materialsRequestRef.current = null;
        }
      });
  }, [
    activeSection,
    apiClient,
    materialsDashboardKey,
    materialsDashboardState.key,
    materialsDashboardState.status,
    fileId,
  ]);

  const openDatasetInExplorer = (path: string) => {
    onSelectedDatasetPathChange(path);
    setChosenSection("explorer");
  };
  const retryMaterialsDashboard = () => {
    setMaterialsDashboardState({
      key: "",
      status: "idle",
      dashboard: null,
      error: null,
    });
  };
  const renderMaterialsSection = (section: Exclude<MaterialsSection, "explorer">) => {
    if (materialsDashboardLoading) {
      return <Loading label="Loading the materials dashboard" />;
    }
    if (materialsDashboardError) {
      return (
        <Problem
          className="viewer-problem"
          title="The materials dashboard couldn’t be loaded"
          details={materialsDashboardError}
          actions={
            <Button type="button" variant="outline" onClick={retryMaterialsDashboard}>
              Try again
            </Button>
          }
        >
          The datasets are still there under Explorer.
        </Problem>
      );
    }
    if (!materialsDashboard) {
      return <EmptyState title="Materials dashboard unavailable" />;
    }
    return (
      <MaterialsHdf5Dashboard
        apiClient={apiClient}
        dashboard={materialsDashboard}
        section={section}
        selectedDatasetPath={activeDatasetPath}
        onSelectedDatasetPathChange={onSelectedDatasetPathChange}
        onOpenDatasetInExplorer={openDatasetInExplorer}
        selectedDatasetSummary={selectedDatasetSummary}
        selectedDatasetError={loadError}
        onRetrySelectedDataset={retryDataset}
        onUseDatasetInChat={onUseDatasetInChat}
      />
    );
  };

  const explorer = (
    <Hdf5ExplorerPanel
      apiClient={apiClient}
      hdf5={hdf5}
      activeDatasetPath={activeDatasetPath}
      onSelectedDatasetPathChange={onSelectedDatasetPathChange}
      selectedDatasetSummary={selectedDatasetSummary}
      loadingPath={loadingPath}
      loadError={loadError}
      onRetry={retryDataset}
    />
  );

  return (
    <div className="viewer-hdf-shell">
      {hdf5.error ? <Notice title="Viewer status:">{hdf5.error}</Notice> : null}
      {dashboardSections.length > 0 ? (
        <Tabs
          value={activeSection}
          onValueChange={(value) => setChosenSection(value as MaterialsSection)}
          className="viewer-hdf-sections"
        >
          <TabsList aria-label="Sections">
            {dashboardSections.map(({ value, label }) => (
              <TabsTrigger key={value} value={value}>
                {label}
              </TabsTrigger>
            ))}
            <TabsTrigger value="explorer">Explorer</TabsTrigger>
          </TabsList>
          {dashboardSections.map(({ value }) => (
            <TabsContent key={value} value={value} className="viewer-hdf-page" tabIndex={-1}>
              {renderMaterialsSection(value)}
            </TabsContent>
          ))}
          <TabsContent value="explorer" className="viewer-hdf-page" tabIndex={-1}>
            {explorer}
          </TabsContent>
        </Tabs>
      ) : (
        <div className="viewer-hdf-page">{explorer}</div>
      )}
    </div>
  );
}

export function Hdf5ViewerShell({ viewerInfo, fileContext, ...contents }: Hdf5ViewerShellProps) {
  const hdf5 = viewerInfo.hdf5;
  const shellRef = useRef<HTMLElement | null>(null);
  const [overlayContainer, setOverlayContainer] = useState<HTMLElement | null>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const nativeFullscreenOwnedRef = useRef(false);
  const cssFullscreenRef = useRef(false);
  const [nativeFullscreen, setNativeFullscreen] = useState(false);
  const [cssFullscreen, setCssFullscreen] = useState(false);
  const isFullscreen = nativeFullscreen || cssFullscreen;

  useEffect(() => {
    setOverlayContainer(shellRef.current);
  }, []);

  useEffect(() => {
    cssFullscreenRef.current = cssFullscreen;
  }, [cssFullscreen]);

  const restoreFullscreenFocus = useCallback(() => {
    restoreFocusRef.current?.focus();
    restoreFocusRef.current = null;
  }, []);

  const exitFullscreen = useCallback(() => {
    if (cssFullscreenRef.current) {
      setCssFullscreen(false);
      return;
    }
    const exit =
      document.exitFullscreen ??
      (document as unknown as { webkitExitFullscreen?: () => void }).webkitExitFullscreen;
    if (currentFullscreenElement() === shellRef.current) {
      exit?.call(document);
    }
  }, []);

  const toggleFullscreen = useCallback(() => {
    const shell = shellRef.current as
      | (HTMLElement & { webkitRequestFullscreen?: () => void })
      | null;
    if (!shell) {
      return;
    }
    if (cssFullscreenRef.current || currentFullscreenElement() === shell) {
      exitFullscreen();
      return;
    }
    restoreFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const request = shell.requestFullscreen ?? shell.webkitRequestFullscreen;
    if (typeof request !== "function") {
      setCssFullscreen(true);
      return;
    }
    try {
      const result = request.call(shell) as Promise<void> | undefined;
      result?.catch(() => setCssFullscreen(true));
    } catch {
      setCssFullscreen(true);
    }
  }, [exitFullscreen]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      const active = currentFullscreenElement() === shellRef.current;
      if (active) {
        nativeFullscreenOwnedRef.current = true;
        setNativeFullscreen(true);
        setCssFullscreen(false);
        shellRef.current?.focus();
      } else if (nativeFullscreenOwnedRef.current) {
        nativeFullscreenOwnedRef.current = false;
        setNativeFullscreen(false);
        restoreFullscreenFocus();
      }
    };
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    document.addEventListener("webkitfullscreenchange", handleFullscreenChange as EventListener);
    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
      document.removeEventListener("webkitfullscreenchange", handleFullscreenChange as EventListener);
    };
  }, [restoreFullscreenFocus]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" && event.key !== "Esc") {
        return;
      }
      if (isInLayerOverViewer(event.target, shellRef.current)) {
        return;
      }
      const ownsNativeFullscreen =
        nativeFullscreenOwnedRef.current || currentFullscreenElement() === shellRef.current;
      if (!cssFullscreenRef.current && !ownsNativeFullscreen) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      exitFullscreen();
    };
    window.addEventListener("keydown", handleKeyDown, true);
    return () => window.removeEventListener("keydown", handleKeyDown, true);
  }, [exitFullscreen]);

  useEffect(() => {
    if (!cssFullscreen) {
      return;
    }
    const root = document.documentElement;
    const body = document.body;
    const previousRootOverflow = root.style.overflow;
    const previousBodyOverflow = body.style.overflow;
    root.style.overflow = "hidden";
    body.style.overflow = "hidden";
    shellRef.current?.focus();
    return () => {
      root.style.overflow = previousRootOverflow;
      body.style.overflow = previousBodyOverflow;
      restoreFullscreenFocus();
    };
  }, [cssFullscreen, restoreFullscreenFocus]);

  if (!hdf5) {
    return (
      <div className="viewer-panes">
        <EmptyState title="HDF5 metadata unavailable" />
      </div>
    );
  }

  const materials = hdf5.materials;
  const geometry = hdf5.summary.geometry;
  const geometrySummary = geometry?.dimensions?.length
    ? geometry.dimensions.join(" × ")
    : geometry?.path ?? "No geometry metadata";
  const datasetKinds = Object.entries(hdf5.summary.dataset_kinds ?? {})
    .filter(([, count]) => Number(count) > 0)
    .map(([label, count]) => `${formatSummaryToken(label)} (${count})`);
  const fileFacts = [
    { label: "Viewer", value: hdf5.supported ? "Native preview" : "Metadata only" },
    hdf5.summary.truncated ? { label: "Structure", value: "Fast-open summary" } : null,
    materials?.schema ? { label: "Schema", value: materials.schema } : null,
    { label: "Groups", value: formatCount(hdf5.summary.group_count) },
    { label: "Datasets", value: formatCount(hdf5.summary.dataset_count) },
    { label: "Geometry", value: geometrySummary },
    datasetKinds.length > 0 ? { label: "Dataset families", value: datasetKinds.join(" · ") } : null,
    materials?.capabilities?.length
      ? {
          label: "Capabilities",
          value: materials.capabilities.map((capability) => formatSummaryToken(capability)).join(" · "),
        }
      : null,
  ].filter((fact) => fact !== null);
  const fullscreenLabel = isFullscreen ? "Exit full screen" : "Full screen";
  const FullscreenIcon = isFullscreen ? Minimize2 : Maximize2;

  return (
    <section
      ref={shellRef}
      className={cssFullscreen ? "viewer-shell viewer-shell-css-fullscreen" : "viewer-shell"}
      aria-label="HDF5 viewer"
      data-hdf5-workspace-root="true"
      data-hdf5-fullscreen={isFullscreen ? "true" : "false"}
      data-viewer-fullscreen={isFullscreen ? "true" : "false"}
      tabIndex={-1}
    >
      <Hdf5OverlayContainerProvider container={overlayContainer}>
        <div className="viewer-surface-toolbar">
          {isFullscreen ? (
            <ViewerFullscreenName name={viewerInfo.original_name} context={fileContext} />
          ) : null}
          <Popover>
            <PopoverTrigger asChild>
              <Button type="button" variant="outline">
                <Info aria-hidden="true" />
                About this file
              </Button>
            </PopoverTrigger>
            <PopoverContent
              container={overlayContainer}
              align="end"
              collisionPadding={12}
              className="viewer-hdf-facts"
              aria-label="About this file"
              data-hdf5-overlay="context"
            >
              <ViewerPanelFacts rows={fileFacts} />
              <PhaseMetadataSummary
                phaseNames={materials?.phase_names ?? []}
                source={materials?.phase_names_source}
                provenance={materials?.phase_names_provenance}
              />
            </PopoverContent>
          </Popover>
          <Tip label={fullscreenLabel} side="bottom" align="end">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="viewer-fullscreen-toggle"
              aria-label={fullscreenLabel}
              onClick={toggleFullscreen}
            >
              <FullscreenIcon aria-hidden="true" />
            </Button>
          </Tip>
        </div>

        <div className="viewer-panes">
          <Hdf5Contents fileId={viewerInfo.file_id} hdf5={hdf5} showsMaps {...contents} />
        </div>
      </Hdf5OverlayContainerProvider>
    </section>
  );
}
