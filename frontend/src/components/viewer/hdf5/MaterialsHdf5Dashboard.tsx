import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";

import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { EmptyState } from "@/components/ui/empty-state";
import { ListRow } from "@/components/ui/list-row";
import { LoadingWords } from "@/components/ui/loading";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Problem } from "@/components/ui/problem";
import type { ApiClient } from "@/lib/api";
import type {
  Hdf5DatasetSummary,
  Hdf5MaterialsChartResponse,
  Hdf5MaterialsDashboardResponse,
} from "@/types";

import { Hdf5DatasetPreview, type Hdf5FeatureSelectionState } from "./Hdf5DatasetPreview";
import { useHdf5OverlayContainer } from "./Hdf5OverlayContainer";
import { Hdf5ScatterChart } from "./Hdf5ScatterChart";
import { formatSummaryToken } from "./formatters";

type MaterialsSection = "maps" | "grains" | "orientation" | "synthetic";

type MaterialsHdf5DashboardProps = {
  apiClient: ApiClient;
  dashboard: Hdf5MaterialsDashboardResponse;
  section: MaterialsSection;
  selectedDatasetPath: string | null;
  onSelectedDatasetPathChange: (path: string) => void;
  onOpenDatasetInExplorer: (path: string) => void;
  selectedDatasetSummary: Hdf5DatasetSummary | null;
  /** Why the selected dataset could not be read. */
  selectedDatasetError?: string | null;
  onRetrySelectedDataset?: () => void;
  onUseDatasetInChat?: (fileId: string, datasetPaths: string[]) => void;
};

const CHART_CONFIG = {
  value: { label: "Value", color: "var(--chart-1)" },
  count: { label: "Count", color: "var(--chart-1)" },
  percent: { label: "Percent", color: "var(--chart-1)" },
  average: { label: "Average", color: "var(--chart-1)" },
};

const SECTION_TITLE: Record<Exclude<MaterialsSection, "maps">, string> = {
  grains: "Grain-scale distributions",
  orientation: "Orientation quality and distributions",
  synthetic: "Targeted synthetic-statistics panels",
};

const SECTION_EMPTY: Record<Exclude<MaterialsSection, "maps">, string> = {
  grains: "This file has no grain previews",
  orientation: "This file has no orientation previews",
  synthetic: "This file has no synthetic statistics",
};

const CHART_MARGIN = { top: 8, right: 8, bottom: 0, left: 0 };
const Y_AXIS_WIDTH = 42;

const formatAxisTick = (value: string | number): string => {
  const text = String(value);
  if (text.length <= 14) {
    return text;
  }
  return `${text.slice(0, 12)}…`;
};

function ChartSource({ paths, provenance }: { paths: string[]; provenance?: string | null }) {
  const overlayContainer = useHdf5OverlayContainer();
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button type="button" variant="ghost">
          Source
        </Button>
      </PopoverTrigger>
      <PopoverContent
        container={overlayContainer}
        align="start"
        aria-label="Source"
        collisionPadding={12}
        className="viewer-hdf-facts"
        data-hdf5-overlay="material-source"
      >
        <div className="grid gap-1">
          <h5 className="text-action">Source datasets</h5>
          {paths.map((sourcePath) => (
            <code key={sourcePath} className="text-code wrap-anywhere text-ink-secondary">
              {sourcePath}
            </code>
          ))}
        </div>
        {provenance ? (
          <div className="grid gap-1">
            <h5 className="text-action">Sampling</h5>
            <p className="text-ink-secondary">{provenance}</p>
          </div>
        ) : null}
      </PopoverContent>
    </Popover>
  );
}

function MaterialsChart({
  chart,
  fileId,
  onOpenExplorer,
  onUseDatasetInChat,
}: {
  chart: Hdf5MaterialsChartResponse;
  fileId: string;
  onOpenExplorer: (datasetPath: string) => void;
  onUseDatasetInChat?: (fileId: string, datasetPaths: string[]) => void;
}) {
  const primaryPath = chart.source_paths[0] ?? null;
  const yKey = chart.y_key;
  const xKey = chart.x_key;

  return (
    <section className="grid min-w-0 content-start gap-4" data-hdf5-material-chart-kind={chart.kind}>
      <header className="grid gap-1">
        <div className="flex items-baseline justify-between gap-3">
          <h4 className="text-action">{chart.title}</h4>
          {chart.units_hint ? (
            <span className="shrink-0 text-caption text-ink-secondary">{chart.units_hint}</span>
          ) : null}
        </div>
        {chart.description ? <p className="text-caption text-muted-foreground">{chart.description}</p> : null}
      </header>
      {chart.kind === "scatter" ? (
        <Hdf5ScatterChart chart={chart} />
      ) : (
        <ChartContainer config={CHART_CONFIG} className="aspect-auto h-64 w-full">
          <BarChart data={chart.data} margin={CHART_MARGIN}>
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey={xKey}
              tickLine={false}
              axisLine={false}
              minTickGap={18}
              tickFormatter={formatAxisTick}
            />
            <YAxis tickLine={false} axisLine={false} width={Y_AXIS_WIDTH} />
            <ChartTooltip content={<ChartTooltipContent labelKey={xKey} />} />
            <Bar dataKey={yKey} fill="var(--color-value)" radius={[2, 2, 0, 0]} />
          </BarChart>
        </ChartContainer>
      )}
      {chart.source_paths.length > 0 ? (
        <footer className="flex flex-wrap items-center gap-2">
          {primaryPath ? (
            <Button type="button" variant="outline" onClick={() => onOpenExplorer(primaryPath)}>
              Open in Explorer
            </Button>
          ) : null}
          {onUseDatasetInChat ? (
            <Button
              type="button"
              variant="outline"
              onClick={() => onUseDatasetInChat(fileId, chart.source_paths)}
            >
              Use in chat
            </Button>
          ) : null}
          <ChartSource paths={chart.source_paths} provenance={chart.provenance} />
        </footer>
      ) : null}
    </section>
  );
}

function MaterialsMapsPanel({
  apiClient,
  dashboard,
  selectedDatasetPath,
  onSelectedDatasetPathChange,
  onOpenDatasetInExplorer,
  selectedDatasetSummary,
  selectedDatasetError,
  onRetrySelectedDataset,
  onUseDatasetInChat,
  featureSelection,
  onFeatureSelectionChange,
}: {
  apiClient: ApiClient;
  dashboard: Hdf5MaterialsDashboardResponse;
  selectedDatasetPath: string | null;
  onSelectedDatasetPathChange: (path: string) => void;
  onOpenDatasetInExplorer: (path: string) => void;
  selectedDatasetSummary: Hdf5DatasetSummary | null;
  selectedDatasetError?: string | null;
  onRetrySelectedDataset?: () => void;
  onUseDatasetInChat?: (fileId: string, datasetPaths: string[]) => void;
  featureSelection: Hdf5FeatureSelectionState | null;
  onFeatureSelectionChange: (selection: Hdf5FeatureSelectionState) => void;
}) {
  const recommendedPath =
    dashboard.overview.recommended_map_dataset_path ?? dashboard.maps[0]?.dataset_path ?? null;
  const selectionFacts = selectedDatasetSummary
    ? [
        selectedDatasetSummary.preview_kind ? formatSummaryToken(selectedDatasetSummary.preview_kind) : null,
        selectedDatasetSummary.units_hint ?? null,
      ].filter(Boolean)
    : [];

  useEffect(() => {
    if (!selectedDatasetPath && recommendedPath) {
      onSelectedDatasetPathChange(recommendedPath);
    }
  }, [onSelectedDatasetPathChange, recommendedPath, selectedDatasetPath]);

  return (
    <div className="viewer-hdf-split">
      {selectedDatasetSummary ? (
        <section className="viewer-hdf-main" aria-label="Selected materials map">
          <div className="viewer-hdf-bar">
            <div className="grid min-w-0">
              <h3 className="truncate text-heading">{selectedDatasetSummary.dataset_name}</h3>
              {selectionFacts.length > 0 ? (
                <p className="text-small text-muted-foreground">{selectionFacts.join(" · ")}</p>
              ) : null}
            </div>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                variant="outline"
                onClick={() => onOpenDatasetInExplorer(selectedDatasetSummary.dataset_path)}
              >
                Open in Explorer
              </Button>
              {onUseDatasetInChat ? (
                <Button
                  type="button"
                  variant="outline"
                  onClick={() =>
                    onUseDatasetInChat(selectedDatasetSummary.file_id, [selectedDatasetSummary.dataset_path])
                  }
                >
                  Use in chat
                </Button>
              ) : null}
            </div>
          </div>
          <Hdf5DatasetPreview
            apiClient={apiClient}
            summary={selectedDatasetSummary}
            featureSelection={featureSelection}
            onFeatureSelectionChange={onFeatureSelectionChange}
          />
        </section>
      ) : selectedDatasetError ? (
        <div className="viewer-hdf-main">
          <Problem
            title="This map couldn't be loaded"
            details={selectedDatasetError}
            actions={
              <Button type="button" variant="outline" onClick={onRetrySelectedDataset}>
                Try again
              </Button>
            }
          />
        </div>
      ) : (
        <div className="viewer-hdf-main">
          <div className="viewer-stage viewer-stage-message viewer-hdf-stage">
            <LoadingWords>Loading the selected materials map…</LoadingWords>
          </div>
        </div>
      )}

      <aside className="viewer-hdf-side viewer-hdf-map-list" aria-label="Available materials maps">
        <header className="flex min-h-(--control) items-center gap-2 px-3">
          <h3 className="text-action">Available maps</h3>
          <span className="text-small text-muted-foreground tabular-nums">
            {dashboard.maps.length.toLocaleString()}
          </span>
        </header>
        {dashboard.maps.map((mapEntry) => (
          <ListRow
            key={mapEntry.dataset_path}
            title={mapEntry.title}
            current={selectedDatasetPath === mapEntry.dataset_path}
            onClick={() => onSelectedDatasetPathChange(mapEntry.dataset_path)}
            data-hdf5-material-map={mapEntry.semantic_role}
          >
            {mapEntry.description ?? formatSummaryToken(mapEntry.semantic_role)}
          </ListRow>
        ))}
      </aside>
    </div>
  );
}

function MaterialsChartsSection({
  dashboard,
  section,
  onOpenDatasetInExplorer,
  onUseDatasetInChat,
}: {
  dashboard: Hdf5MaterialsDashboardResponse;
  section: Exclude<MaterialsSection, "maps">;
  onOpenDatasetInExplorer: (path: string) => void;
  onUseDatasetInChat?: (fileId: string, datasetPaths: string[]) => void;
}) {
  const charts =
    section === "grains"
      ? dashboard.grain_charts
      : section === "orientation"
        ? dashboard.orientation_charts
        : dashboard.synthetic_stats;

  if (charts.length === 0) {
    return <EmptyState className="m-auto" title={SECTION_EMPTY[section]} />;
  }

  return (
    <section className="viewer-hdf-scroll" aria-label={SECTION_TITLE[section]}>
      <h3 className="pb-4 text-heading">{SECTION_TITLE[section]}</h3>
      <div className="viewer-hdf-charts">
        {charts.map((chart) => (
          <MaterialsChart
            key={`${section}:${chart.title}:${chart.source_paths.join("|")}`}
            chart={chart}
            fileId={dashboard.file_id}
            onOpenExplorer={onOpenDatasetInExplorer}
            onUseDatasetInChat={onUseDatasetInChat}
          />
        ))}
      </div>
    </section>
  );
}

export function MaterialsHdf5Dashboard({
  apiClient,
  dashboard,
  section,
  selectedDatasetPath,
  onSelectedDatasetPathChange,
  onOpenDatasetInExplorer,
  selectedDatasetSummary,
  selectedDatasetError,
  onRetrySelectedDataset,
  onUseDatasetInChat,
}: MaterialsHdf5DashboardProps) {
  const [featureSelection, setFeatureSelection] = useState<Hdf5FeatureSelectionState | null>(null);

  return (
    <div
      className="viewer-hdf-fill"
      data-hdf5-materials-dashboard="true"
      data-hdf5-material-section={section}
    >
      {section === "maps" ? (
        <MaterialsMapsPanel
          apiClient={apiClient}
          dashboard={dashboard}
          selectedDatasetPath={selectedDatasetPath}
          onSelectedDatasetPathChange={onSelectedDatasetPathChange}
          onOpenDatasetInExplorer={onOpenDatasetInExplorer}
          selectedDatasetSummary={selectedDatasetSummary}
          selectedDatasetError={selectedDatasetError}
          onRetrySelectedDataset={onRetrySelectedDataset}
          onUseDatasetInChat={onUseDatasetInChat}
          featureSelection={featureSelection}
          onFeatureSelectionChange={setFeatureSelection}
        />
      ) : (
        <MaterialsChartsSection
          dashboard={dashboard}
          section={section}
          onOpenDatasetInExplorer={onOpenDatasetInExplorer}
          onUseDatasetInChat={onUseDatasetInChat}
        />
      )}
    </div>
  );
}
