import { useEffect, useId, useMemo, useRef, useState } from "react";
import { ChevronDown, X } from "lucide-react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";

import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/utils";
import type {
  Hdf5DatasetHistogramResponse,
  Hdf5DatasetSummary,
  Hdf5DatasetTablePreviewResponse,
} from "@/types";
import { canonicalizeHdf5FeatureIds, type ApiClient } from "@/lib/api";

import { SlicePlaneCanvas } from "../SlicePlaneCanvas";
import { SliceStackVolumeCanvas } from "../SliceStackVolumeCanvas";
import { ViewerPanelSelect, ViewerSlider } from "../ViewerPanel";
import { useHdf5OverlayContainer } from "./Hdf5OverlayContainer";
import { Hdf5ScatterChart } from "./Hdf5ScatterChart";

type Hdf5DatasetPreviewProps = {
  apiClient: ApiClient;
  summary: Hdf5DatasetSummary;
  featureSelection?: Hdf5FeatureSelectionState | null;
  onFeatureSelectionChange?: (selection: Hdf5FeatureSelectionState) => void;
};

export type Hdf5FeatureSelectionState = {
  fileId: string;
  registrationKey: string;
  appliedFeatureIds: string[];
  draftFeatureIds: string;
  error: string | null;
};

type Hdf5FeatureSelectionProps = {
  selectedFeatureIds: string[];
  manualFeatureId: string;
  featureSelectionError: string | null;
  onManualFeatureIdChange: (value: string) => void;
  onApplyFeatureIds: (values: readonly string[]) => void;
  onRemoveFeatureId: (value: string) => void;
  onClearFeatureIds: () => void;
};

type Hdf5VolumeSource = NonNullable<Parameters<typeof SliceStackVolumeCanvas>[0]["volumeSource"]>;

type HistogramPreviewState = {
  key: string;
  status: "idle" | "loading" | "success" | "error";
  histogram: Hdf5DatasetHistogramResponse | null;
  error: string | null;
};

type TablePreviewState = {
  key: string;
  preview: Hdf5DatasetTablePreviewResponse | null;
  error: string | null;
};

const HISTOGRAM_CHART_CONFIG = {
  count: { label: "Count", color: "var(--chart-1)" },
};

const VOLUME_PREVIEW_KINDS = new Set(["scalar_volume", "label_volume", "rgb_volume", "vector_volume"]);
const NO_FEATURE_IDS: string[] = [];

const formatRangeValue = (value: number | null | undefined): string => {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Not available";
  }
  if (Math.abs(value) >= 1000 || Math.abs(value) < 0.01) {
    return value.toExponential(2);
  }
  return value.toFixed(3).replace(/\.?0+$/, "");
};

const formatCount = (value: number): string => Math.max(0, Math.round(value)).toLocaleString();

const buildSampleSummary = (sampleCount: number | null | undefined, total: number): string => {
  if (typeof sampleCount !== "number" || !Number.isFinite(sampleCount)) {
    return "Bounded preview sample";
  }
  const ratio = total > 0 ? (sampleCount / total) * 100 : null;
  const ratioText = ratio != null && Number.isFinite(ratio) ? ` (${ratio.toFixed(ratio >= 10 ? 1 : 2)}%)` : "";
  return `${formatCount(sampleCount)} sampled values of ${formatCount(total)}${ratioText}`;
};

const axisLabel = (axis: "z" | "y" | "x"): string => {
  if (axis === "z") {
    return "XY";
  }
  if (axis === "y") {
    return "XZ";
  }
  return "YZ";
};

const axisSize = (summary: Hdf5DatasetSummary, axis: "z" | "y" | "x"): number => {
  const size = Number(summary.dimension_summary?.[axis] ?? 1);
  return Math.max(1, Number.isFinite(size) ? size : 1);
};

const canRenderNativeVolume = (summary: Hdf5DatasetSummary): boolean =>
  Boolean(
    summary.volume_eligible &&
      summary.capabilities.includes("volume") &&
      summary.axis_sizes &&
      summary.preview_planes.z &&
      (summary.render_policy === "scalar" || summary.atlas_scheme)
  );

/** A chart's title and what was counted for it. */
function ChartHeading({ title, children }: { title: string; children: string }) {
  return (
    <header className="grid gap-1">
      <h4 className="text-action">{title}</h4>
      <p className="text-caption text-muted-foreground tabular-nums">{children}</p>
    </header>
  );
}

function Hdf5VolumePreview({
  apiClient,
  summary,
  selectedFeatureIds,
  manualFeatureId,
  featureSelectionError,
  onManualFeatureIdChange,
  onApplyFeatureIds,
  onRemoveFeatureId,
  onClearFeatureIds,
}: Hdf5DatasetPreviewProps & Hdf5FeatureSelectionProps) {
  const overlayContainer = useHdf5OverlayContainer();
  const availableAxes = useMemo(
    () => (summary.slice_axes.length > 0 ? summary.slice_axes : (["z"] as Array<"z" | "y" | "x">)),
    [summary.slice_axes]
  );
  const [selectedAxis, setSelectedAxis] = useState<"z" | "y" | "x">(availableAxes[0] ?? "z");
  const [selectedComponent, setSelectedComponent] = useState(0);
  const canRenderVolume = canRenderNativeVolume(summary);
  const isCategoricalVolume = summary.preview_kind === "label_volume";
  const categoricalDepth = axisSize(summary, "z");
  const [categoricalMode, setCategoricalMode] = useState<"surface" | "xray">("surface");
  const [categoricalCutaway, setCategoricalCutaway] = useState(false);
  const [categoricalDepthIndex, setCategoricalDepthIndex] = useState(
    Math.floor((categoricalDepth - 1) / 2)
  );
  const [featureFilterOpen, setFeatureFilterOpen] = useState(Boolean(featureSelectionError));
  const filterOpen = featureFilterOpen || Boolean(featureSelectionError);
  const featureFilterDescriptionId = useId();
  const featureFilterErrorId = useId();
  const [selectedTab, setSelectedTab] = useState<"volume" | "visual" | "distribution">("visual");
  const [histogramState, setHistogramState] = useState<HistogramPreviewState>({
    key: "",
    status: "idle",
    histogram: null,
    error: null,
  });
  const [histogramCache, setHistogramCache] = useState(
    new Map<string, { histogram: Hdf5DatasetHistogramResponse | null; error: string | null }>()
  );
  const histogramRequestsRef = useRef(new Map<string, Promise<Hdf5DatasetHistogramResponse>>());
  const histogramKeyRef = useRef("");
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const maxIndex = axisSize(summary, selectedAxis);
  const [selectedIndex, setSelectedIndex] = useState(Math.max(0, Math.floor(maxIndex / 2)));
  const handleSelectedAxisChange = (axis: "z" | "y" | "x") => {
    setSelectedAxis(axis);
    setSelectedIndex(Math.max(0, Math.floor(axisSize(summary, axis) / 2)));
  };

  const componentCount = Math.max(1, Number(summary.component_count || 1));
  const componentLabels =
    summary.component_labels.length > 0
      ? summary.component_labels
      : Array.from({ length: componentCount }, (_, index) => `component_${index + 1}`);
  const activeComponent = Math.max(0, Math.min(selectedComponent, componentCount - 1));
  const histogramRequestKey = summary.capabilities.includes("histogram")
    ? [
        summary.file_id,
        summary.dataset_path,
        summary.preview_kind === "vector_volume" ? activeComponent : "scalar",
      ].join("\u0000")
    : "";
  const cachedHistogramState = histogramCache.get(histogramRequestKey);
  const currentHistogramState =
    histogramState.key === histogramRequestKey
      ? histogramState
      : cachedHistogramState
        ? {
            key: histogramRequestKey,
            status: cachedHistogramState.error ? ("error" as const) : ("success" as const),
            ...cachedHistogramState,
          }
        : {
            key: histogramRequestKey,
            status: "idle" as const,
            histogram: null,
            error: null,
          };
  const histogram = currentHistogramState.histogram;
  const histogramError = currentHistogramState.error;
  const histogramLoading = Boolean(
    selectedTab === "distribution" &&
      histogramRequestKey &&
      (currentHistogramState.status === "idle" || currentHistogramState.status === "loading")
  );
  const retryHistogram = () => {
    setHistogramState({ key: "", status: "idle", histogram: null, error: null });
    setHistogramCache((current) => {
      const next = new Map(current);
      next.delete(histogramRequestKey);
      return next;
    });
  };
  const activePlane = summary.preview_planes[selectedAxis];
  const previewUrl = useMemo(
    () =>
      apiClient.hdf5SlicePreviewUrl(summary.file_id, {
        datasetPath: summary.dataset_path,
        axis: selectedAxis,
        index: selectedIndex,
        component: summary.preview_kind === "vector_volume" ? activeComponent : undefined,
        featureIds: selectedFeatureIds,
      }),
    [apiClient, activeComponent, selectedAxis, selectedFeatureIds, selectedIndex, summary]
  );
  const volumeFallbackUrl = useMemo(
    () =>
      apiClient.hdf5SlicePreviewUrl(summary.file_id, {
        datasetPath: summary.dataset_path,
        axis: "z",
        index: Math.max(0, Math.floor(axisSize(summary, "z") / 2)),
        featureIds: selectedFeatureIds,
      }),
    [apiClient, selectedFeatureIds, summary]
  );
  const hdf5VolumeSource = useMemo<Hdf5VolumeSource | null>(() => {
    if (!canRenderVolume || !summary.axis_sizes || !summary.preview_planes.z) {
      return null;
    }
    if (summary.render_policy === "scalar") {
      return {
        kind: "scalar",
        loadScalarVolume: (signal?: AbortSignal) =>
          apiClient.getHdf5ScalarVolume(summary.file_id, {
            datasetPath: summary.dataset_path,
            signal,
          }),
        fallbackImageUrl: volumeFallbackUrl,
        axisSizes: summary.axis_sizes,
        plane: summary.preview_planes.z,
        physicalSpacing: summary.physical_spacing ?? null,
        renderPolicy: summary.render_policy,
        texturePolicy: summary.texture_policy,
      };
    }
    if (!summary.atlas_scheme) {
      return null;
    }
    return {
      kind: "atlas",
      atlasUrl: apiClient.hdf5AtlasPreviewUrl(summary.file_id, {
        datasetPath: summary.dataset_path,
        component: summary.preview_kind === "vector_volume" ? activeComponent : undefined,
        featureIds: selectedFeatureIds,
      }),
      fallbackImageUrl: volumeFallbackUrl,
      atlasScheme: summary.atlas_scheme,
      axisSizes: summary.axis_sizes,
      plane: summary.preview_planes.z,
      physicalSpacing: summary.physical_spacing ?? null,
      renderPolicy: summary.render_policy,
      texturePolicy: selectedFeatureIds.length > 0 ? "nearest" : summary.texture_policy,
    };
  }, [
    apiClient,
    activeComponent,
    canRenderVolume,
    summary.atlas_scheme,
    summary.axis_sizes,
    summary.dataset_path,
    summary.file_id,
    summary.physical_spacing,
    summary.preview_planes.z,
    summary.preview_kind,
    summary.render_policy,
    summary.texture_policy,
    selectedFeatureIds,
    volumeFallbackUrl,
  ]);
  const previewTabCount = (canRenderVolume ? 1 : 0) + 1 + (summary.capabilities.includes("histogram") ? 1 : 0);

  useEffect(() => {
    histogramKeyRef.current = histogramRequestKey;
  }, [histogramRequestKey]);

  useEffect(() => {
    if (selectedTab !== "distribution" || !histogramRequestKey) {
      return;
    }
    const cached = histogramCache.get(histogramRequestKey);
    if (cached) {
      return;
    }
    if (histogramRequestsRef.current.has(histogramRequestKey)) {
      return;
    }
    const request = apiClient.getHdf5DatasetHistogram(summary.file_id, summary.dataset_path, {
      component: summary.preview_kind === "vector_volume" ? activeComponent : undefined,
      bins: 24,
    });
    histogramRequestsRef.current.set(histogramRequestKey, request);
    void request
      .then((response) => {
        const cachedResponse = { histogram: response, error: null };
        setHistogramCache((current) => new Map(current).set(histogramRequestKey, cachedResponse));
        if (mountedRef.current && histogramKeyRef.current === histogramRequestKey) {
          setHistogramState({
            key: histogramRequestKey,
            status: "success",
            ...cachedResponse,
          });
        }
      })
      .catch((error: unknown) => {
        const cachedError = {
          histogram: null,
          error: error instanceof Error ? error.message : "The histogram could not be read.",
        };
        setHistogramCache((current) => new Map(current).set(histogramRequestKey, cachedError));
        if (mountedRef.current && histogramKeyRef.current === histogramRequestKey) {
          setHistogramState({
            key: histogramRequestKey,
            status: "error",
            ...cachedError,
          });
        }
      })
      .finally(() => {
        histogramRequestsRef.current.delete(histogramRequestKey);
      });
  }, [
    activeComponent,
    apiClient,
    histogramCache,
    histogramRequestKey,
    selectedTab,
    summary.dataset_path,
    summary.file_id,
    summary.preview_kind,
  ]);

  const filterTrigger = summary.feature_filter ? (
    <>
      <CollapsibleTrigger asChild>
        <Button
          type="button"
          variant="outline"
          aria-label={
            selectedFeatureIds.length > 0
              ? `Filter grains, ${selectedFeatureIds.length.toLocaleString()} selected`
              : "Filter grains"
          }
        >
          Filter grains
          <ChevronDown
            aria-hidden="true"
            className={cn("transition-transform duration-(--motion-geometry)", filterOpen && "rotate-180")}
          />
        </Button>
      </CollapsibleTrigger>
      {selectedFeatureIds.length > 0 ? (
        <div className="flex items-center gap-1">
          <span className="text-small text-ink-secondary tabular-nums" aria-live="polite">
            {selectedFeatureIds.length.toLocaleString()} selected
          </span>
          <Button type="button" variant="ghost" aria-label="Clear grain filter" onClick={onClearFeatureIds}>
            Clear
          </Button>
        </div>
      ) : null}
    </>
  ) : null;

  const filterForm = summary.feature_filter ? (
    <CollapsibleContent className="grid gap-2 pb-4">
      <p id={featureFilterDescriptionId} className="text-caption text-muted-foreground">
        Raw Feature IDs; background 0 excluded.
      </p>
      <form
        className="flex max-w-(--frame-list) gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          onApplyFeatureIds(manualFeatureId.split(","));
        }}
      >
        <Input
          type="text"
          inputMode="text"
          value={manualFeatureId}
          aria-label="Feature IDs"
          aria-invalid={featureSelectionError ? "true" : undefined}
          aria-describedby={
            featureSelectionError
              ? `${featureFilterDescriptionId} ${featureFilterErrorId}`
              : featureFilterDescriptionId
          }
          placeholder="e.g. 7, 25"
          onChange={(event) => {
            setFeatureFilterOpen(true);
            onManualFeatureIdChange(event.currentTarget.value);
          }}
        />
        <Button type="submit" variant="outline" disabled={!manualFeatureId.trim()}>
          Apply
        </Button>
      </form>
      {featureSelectionError ? (
        <p id={featureFilterErrorId} className="text-caption text-destructive" role="alert">
          {featureSelectionError}
        </p>
      ) : null}
      {selectedFeatureIds.length > 0 ? (
        <div
          className="flex max-h-28 flex-wrap gap-2 overflow-y-auto p-0.5"
          role="group"
          aria-label="Selected Feature IDs"
        >
          {selectedFeatureIds.map((featureId) => (
            <Button
              key={featureId}
              type="button"
              variant="outline"
              size="sm"
              aria-label={`Remove Feature ID ${featureId}`}
              onClick={() => onRemoveFeatureId(featureId)}
            >
              ID {featureId}
              <X aria-hidden="true" />
            </Button>
          ))}
        </div>
      ) : null}
    </CollapsibleContent>
  ) : null;

  const orientationControl = (
    <ToggleGroup
      type="single"
      aria-label="Slice orientation"
      value={selectedAxis}
      onValueChange={(axis) => {
        if (axis) handleSelectedAxisChange(axis as "z" | "y" | "x");
      }}
    >
      {availableAxes.map((axis) => (
        <ToggleGroupItem key={axis} value={axis} className="min-w-(--control)">
          {axisLabel(axis)}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );

  const categoricalControls = (
    <div className="flex gap-2" role="group" aria-label="Categorical volume rendering">
      <ToggleGroup
        type="single"
        aria-label="Rendering"
        value={categoricalMode}
        onValueChange={(mode) => {
          if (mode === "surface" || mode === "xray") setCategoricalMode(mode);
        }}
      >
        <ToggleGroupItem value="surface">Surface</ToggleGroupItem>
        <ToggleGroupItem value="xray">X-ray</ToggleGroupItem>
      </ToggleGroup>
      <Button
        type="button"
        variant="outline"
        aria-pressed={categoricalCutaway}
        onClick={() => setCategoricalCutaway((active) => !active)}
      >
        Cutaway
      </Button>
    </div>
  );

  const showsVolume = selectedTab === "volume" && canRenderVolume;
  const planeLabel = activePlane?.label ?? `${axisLabel(selectedAxis)} plane`;

  return (
    <Tabs
      value={selectedTab}
      onValueChange={(value) => setSelectedTab(value as "volume" | "visual" | "distribution")}
      className="viewer-hdf-fill"
      data-hdf5-preview-kind={summary.preview_kind ?? "unknown"}
    >
      <Collapsible
        data-hdf5-feature-filter={summary.feature_filter ? "true" : undefined}
        open={filterOpen}
        onOpenChange={(open) => {
          if (!open && featureSelectionError) {
            return;
          }
          setFeatureFilterOpen(open);
        }}
      >
        <div className="viewer-hdf-bar">
          {previewTabCount > 1 ? (
            <TabsList variant="segment" aria-label="Preview" className="viewer-hdf-segments">
              {canRenderVolume ? <TabsTrigger value="volume">Volume</TabsTrigger> : null}
              <TabsTrigger value="visual">Slice</TabsTrigger>
              {summary.capabilities.includes("histogram") ? (
                <TabsTrigger value="distribution">Distribution</TabsTrigger>
              ) : null}
            </TabsList>
          ) : null}
          <div className="flex flex-wrap items-center gap-2">
            {selectedTab === "visual" ? orientationControl : null}
            {showsVolume && isCategoricalVolume ? categoricalControls : null}
            {summary.preview_kind === "vector_volume" ? (
              <ViewerPanelSelect
                label="Component"
                value={String(activeComponent)}
                options={componentLabels.map((label, index) => ({ value: String(index), label }))}
                onValueChange={(value) => setSelectedComponent(Number(value) || 0)}
                container={overlayContainer}
              />
            ) : null}
            {filterTrigger}
          </div>
        </div>
        {filterForm}
      </Collapsible>

      {canRenderVolume && hdf5VolumeSource ? (
        <TabsContent value="volume" className="viewer-hdf-fill" tabIndex={-1}>
          {isCategoricalVolume && categoricalMode === "xray" ? (
            <p className="viewer-hdf-caption" role="note">
              X-ray blends labels for depth context; blended colors do not represent feature IDs.
            </p>
          ) : null}
          <div className="viewer-stage viewer-stage-volume viewer-hdf-stage" data-hdf5-volume-preview="true">
            <SliceStackVolumeCanvas
              volumeSource={hdf5VolumeSource}
              categoricalMode={isCategoricalVolume ? categoricalMode : undefined}
              volumeCutaway={isCategoricalVolume ? categoricalCutaway : undefined}
              zIndex={isCategoricalVolume ? categoricalDepthIndex : undefined}
              featureMask={selectedFeatureIds.length > 0}
              cameraPersistenceKey={`${summary.file_id}:${summary.dataset_path}`}
              className="viewer-canvas-root"
            />
          </div>
          {isCategoricalVolume && categoricalCutaway ? (
            <div className="viewer-hdf-scrub">
              <ViewerSlider
                label="Z depth"
                name="Cutaway Z depth"
                value={categoricalDepthIndex}
                display={`Preview-grid Z ${categoricalDepthIndex + 1} of ${categoricalDepth}`}
                min={0}
                max={Math.max(0, categoricalDepth - 1)}
                onValueChange={setCategoricalDepthIndex}
              />
              <p className="text-caption text-muted-foreground">
                Depth follows the bounded preview grid, not native source topology.
              </p>
            </div>
          ) : null}
        </TabsContent>
      ) : null}

      <TabsContent value="visual" className="viewer-hdf-fill" tabIndex={-1}>
        {!canRenderVolume && summary.volume_reason ? (
          <p className="viewer-hdf-caption" data-hdf5-slice-only="true">
            {summary.volume_reason}
          </p>
        ) : null}
        {activePlane ? (
          <div className="viewer-stage viewer-hdf-stage" data-hdf5-slice-preview="true">
            <SlicePlaneCanvas
              imageUrl={previewUrl}
              descriptor={activePlane}
              title={`${summary.dataset_name}-${selectedAxis}`}
              className="viewer-canvas-root"
            />
          </div>
        ) : (
          <EmptyState title="This dataset has no slice to show" />
        )}
        {maxIndex > 1 ? (
          <div className="viewer-hdf-scrub">
            <ViewerSlider
              label={planeLabel}
              name={`${planeLabel} slice`}
              value={selectedIndex}
              display={`Slice ${selectedIndex + 1} of ${maxIndex}`}
              min={0}
              max={maxIndex - 1}
              onValueChange={setSelectedIndex}
            />
          </div>
        ) : null}
      </TabsContent>

      {summary.capabilities.includes("histogram") ? (
        <TabsContent value="distribution" className="viewer-hdf-scroll">
          <section className="grid content-start gap-4" data-hdf5-histogram="true">
            <ChartHeading title="Sampled distribution">
              {`${histogram?.component_label ? `${histogram.component_label} · ` : ""}${buildSampleSummary(
                histogram?.sample_count,
                summary.element_count
              )}`}
            </ChartHeading>
            {selectedFeatureIds.length > 0 ? (
              <p className="text-caption text-muted-foreground" role="note">
                Histogram values remain an unfiltered bounded sample of the full dataset.
              </p>
            ) : null}
            {histogramLoading ? (
              <Loading label="Loading the histogram">
                <Skeleton className="h-64" />
              </Loading>
            ) : histogramError ? (
              <Problem
                title="The histogram couldn't be loaded"
                details={histogramError}
                actions={
                  <Button type="button" variant="outline" onClick={retryHistogram}>
                    Try again
                  </Button>
                }
              />
            ) : histogram && histogram.bins.length > 0 ? (
              <>
                <ChartContainer config={HISTOGRAM_CHART_CONFIG} className="aspect-auto h-64 w-full">
                  <BarChart data={histogram.bins}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={18} />
                    <YAxis allowDecimals={false} tickLine={false} axisLine={false} />
                    <ChartTooltip content={<ChartTooltipContent labelKey="label" />} />
                    <Bar dataKey="count" fill="var(--color-count)" radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ChartContainer>
                <p className="flex justify-between text-caption text-muted-foreground tabular-nums">
                  <span>Min {formatRangeValue(histogram.min)}</span>
                  <span>Max {formatRangeValue(histogram.max)}</span>
                </p>
              </>
            ) : (
              <p className="text-body text-muted-foreground">No histogram data available for this dataset.</p>
            )}
          </section>
        </TabsContent>
      ) : null}
    </Tabs>
  );
}

function Hdf5TablePreview({ apiClient, summary }: Hdf5DatasetPreviewProps) {
  const [offset, setOffset] = useState(0);
  const [attempt, setAttempt] = useState(0);
  const [tableState, setTableState] = useState<TablePreviewState>({
    key: "",
    preview: null,
    error: null,
  });
  const tableRequestKey = [summary.file_id, summary.dataset_path, offset, attempt].join("\u0000");
  // The page on screen stays until the next one has arrived, so the open tab and the place in it do too.
  const tablePreview = tableState.preview;
  const tableLoading = tableState.key !== tableRequestKey;
  const tableError = tableLoading ? null : tableState.error;

  useEffect(() => {
    let cancelled = false;
    apiClient
      .getHdf5DatasetTablePreview(summary.file_id, summary.dataset_path, { offset, limit: 12 })
      .then((response) => {
        if (cancelled) {
          return;
        }
        setTableState({ key: tableRequestKey, preview: response, error: null });
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return;
        }
        setTableState({
          key: tableRequestKey,
          preview: null,
          error: error instanceof Error ? error.message : "The table could not be read.",
        });
      });
    return () => {
      cancelled = true;
    };
  }, [apiClient, offset, summary.dataset_path, summary.file_id, tableRequestKey]);

  if (tableError) {
    return (
      <Problem
        title="The table couldn't be loaded"
        details={tableError}
        actions={
          <Button type="button" variant="outline" onClick={() => setAttempt((count) => count + 1)}>
            Try again
          </Button>
        }
      />
    );
  }
  if (!tablePreview) {
    return <Loading label="Loading the table" />;
  }

  const canGoForward = offset + tablePreview.limit < tablePreview.total_rows;
  const isNumeric = (key: string) => tablePreview.rows.some((row) => typeof row[key] === "number");

  return (
    <Tabs
      defaultValue={tablePreview.charts.length > 0 ? "charts" : "rows"}
      className="viewer-hdf-fill"
      data-hdf5-preview-kind={summary.preview_kind ?? "table"}
    >
      {tablePreview.charts.length > 0 ? (
        <div className="viewer-hdf-bar">
          <TabsList variant="segment" aria-label="Preview" className="viewer-hdf-segments">
            <TabsTrigger value="charts">Charts</TabsTrigger>
            <TabsTrigger value="rows">Rows</TabsTrigger>
          </TabsList>
        </div>
      ) : null}

      {tablePreview.charts.length > 0 ? (
        <TabsContent value="charts" className="viewer-hdf-scroll">
          <div className="viewer-hdf-charts">
            {tablePreview.charts.map((chart) => (
              <section
                key={`${chart.kind}:${chart.title}`}
                className="grid min-w-0 content-start gap-4"
                data-hdf5-chart-kind={chart.kind}
              >
                <ChartHeading title={chart.title}>
                  {`${chart.description ? `${chart.description} ` : ""}${formatCount(chart.data.length)} sampled row${
                    chart.data.length === 1 ? "" : "s"
                  }`}
                </ChartHeading>
                {chart.kind === "histogram" ? (
                  <ChartContainer config={HISTOGRAM_CHART_CONFIG} className="aspect-auto h-64 w-full">
                    <BarChart data={chart.data}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey={chart.x_key} tickLine={false} axisLine={false} minTickGap={18} />
                      <YAxis allowDecimals={false} tickLine={false} axisLine={false} />
                      <ChartTooltip content={<ChartTooltipContent labelKey={chart.x_key} />} />
                      <Bar dataKey={chart.y_key} fill="var(--color-count)" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ChartContainer>
                ) : (
                  <Hdf5ScatterChart chart={chart} />
                )}
              </section>
            ))}
          </div>
        </TabsContent>
      ) : null}

      <TabsContent value="rows" className="viewer-hdf-fill" tabIndex={-1}>
        <Table
          containerClassName="viewer-hdf-scroll"
          data-hdf5-table-preview="true"
          aria-busy={tableLoading || undefined}
        >
          <TableHeader>
            <TableRow>
              <TableHead numeric>Row</TableHead>
              {tablePreview.columns.map((column) => (
                <TableHead key={column.key} numeric={isNumeric(column.key)}>
                  {column.label}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {tablePreview.rows.map((row, index) => (
              <TableRow key={`${tablePreview.offset}:${index}`}>
                <TableCell numeric className="text-muted-foreground">
                  {formatCount(Number(row.row_index ?? tablePreview.offset + index))}
                </TableCell>
                {tablePreview.columns.map((column) => (
                  <TableCell key={column.key} numeric={isNumeric(column.key)}>
                    {String(row[column.key] ?? "—")}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <div className="flex flex-wrap items-center justify-between gap-2 pt-3">
          <p className="text-small text-muted-foreground tabular-nums" role="status">
            Rows {formatCount(tablePreview.offset + 1)}-
            {formatCount(tablePreview.offset + tablePreview.rows.length)} of {formatCount(tablePreview.total_rows)}
          </p>
          <div className="flex gap-2">
            <Button
              type="button"
              variant="outline"
              disabled={offset === 0}
              onClick={() => setOffset((current) => Math.max(0, current - tablePreview.limit))}
            >
              Previous
            </Button>
            <Button
              type="button"
              variant="outline"
              disabled={!canGoForward}
              onClick={() => setOffset((current) => current + tablePreview.limit)}
            >
              Next
            </Button>
          </div>
        </div>
      </TabsContent>
    </Tabs>
  );
}

export function Hdf5DatasetPreview({
  apiClient,
  summary,
  featureSelection,
  onFeatureSelectionChange,
}: Hdf5DatasetPreviewProps) {
  const [localFeatureSelection, setLocalFeatureSelection] = useState<Hdf5FeatureSelectionState | null>(null);
  const storedSelection = featureSelection === undefined ? localFeatureSelection : featureSelection;
  const registrationKey = summary.feature_filter?.registration_key ?? "";
  const selectionMatches = Boolean(
    storedSelection &&
      storedSelection.fileId === summary.file_id &&
      storedSelection.registrationKey === registrationKey &&
      registrationKey
  );
  const activeSelection: Hdf5FeatureSelectionState = selectionMatches && storedSelection
    ? storedSelection
    : {
        fileId: summary.file_id,
        registrationKey,
        appliedFeatureIds: NO_FEATURE_IDS,
        draftFeatureIds: "",
        error: null,
      };
  const commitSelection = (next: Hdf5FeatureSelectionState): void => {
    if (onFeatureSelectionChange) {
      onFeatureSelectionChange(next);
    } else {
      setLocalFeatureSelection(next);
    }
  };
  const applyFeatureIds = (values: readonly string[]) => {
    try {
      const tokens = values.map((value) => value.trim());
      if (tokens.length === 0 || tokens.some((value) => !value)) {
        throw new RangeError("Enter one or more comma-separated Feature IDs.");
      }
      const nextIds = canonicalizeHdf5FeatureIds(
        [...activeSelection.appliedFeatureIds, ...tokens],
        summary.feature_filter?.max_ids ?? 64
      );
      const currentIds = activeSelection.appliedFeatureIds;
      const unchanged =
        currentIds.length === nextIds.length && currentIds.every((value, index) => value === nextIds[index]);
      if (unchanged && !activeSelection.error) {
        if (activeSelection.draftFeatureIds) {
          commitSelection({ ...activeSelection, appliedFeatureIds: currentIds, draftFeatureIds: "" });
        }
        return;
      }
      commitSelection({
        ...activeSelection,
        appliedFeatureIds: unchanged ? currentIds : nextIds,
        draftFeatureIds: "",
        error: null,
      });
    } catch (error) {
      commitSelection({
        ...activeSelection,
        error: error instanceof Error ? error.message : "Invalid Feature ID.",
      });
    }
  };
  const featureSelectionProps: Hdf5FeatureSelectionProps = {
    selectedFeatureIds: activeSelection.appliedFeatureIds,
    manualFeatureId: activeSelection.draftFeatureIds,
    featureSelectionError: activeSelection.error,
    onManualFeatureIdChange: (value) => {
      commitSelection({ ...activeSelection, draftFeatureIds: value, error: null });
    },
    onApplyFeatureIds: applyFeatureIds,
    onRemoveFeatureId: (value) => {
      commitSelection({
        ...activeSelection,
        appliedFeatureIds: activeSelection.appliedFeatureIds.filter((featureId) => featureId !== value),
        error: null,
      });
    },
    onClearFeatureIds: () => {
      if (activeSelection.appliedFeatureIds.length === 0 && !activeSelection.error) {
        return;
      }
      commitSelection({ ...activeSelection, appliedFeatureIds: NO_FEATURE_IDS, error: null });
    },
  };
  const previewKind = summary.preview_kind ?? "unknown";
  const previewKey = [
    summary.file_id,
    summary.dataset_path,
    registrationKey || "unregistered",
    previewKind,
    summary.slice_axes.join(","),
    canRenderNativeVolume(summary) ? "volume" : "slice",
  ].join(":");

  if (VOLUME_PREVIEW_KINDS.has(previewKind)) {
    return (
      <Hdf5VolumePreview
        key={previewKey}
        apiClient={apiClient}
        summary={summary}
        {...featureSelectionProps}
      />
    );
  }

  if (previewKind === "table" || previewKind === "series") {
    return <Hdf5TablePreview key={previewKey} apiClient={apiClient} summary={summary} />;
  }

  return (
    <EmptyState className="m-auto" title="This dataset has no preview">
      Its shape, its sample and its metadata are in the other tabs.
    </EmptyState>
  );
}
