import { useEffect, useState } from "react";
import { Check, Copy } from "lucide-react";

import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tip } from "@/components/ui/tooltip";
import type { ApiClient } from "@/lib/api";
import { writeClipboardText } from "@/lib/clipboard";
import type { Hdf5DatasetSummary, UploadViewerInfo } from "@/types";

import { ViewerMetadata, ViewerMetadataFacts, ViewerMetadataGroup } from "../ViewerMetadata";
import {
  buildSampleCoverage,
  describeGeometryProvenance,
  describePhaseMetadata,
  formatByteEstimate,
  formatCount,
  formatPathValue,
  formatSampleValue,
  formatSummaryToken,
} from "./formatters";
import { Hdf5DatasetPreview } from "./Hdf5DatasetPreview";

type Hdf5InspectorProps = {
  apiClient: ApiClient;
  summary: Hdf5DatasetSummary | null;
  activeDatasetPath: string | null;
  hdf5: NonNullable<UploadViewerInfo["hdf5"]>;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
};

const COPIED_FOR_MS = 1_600;

function CopyPathButton({ path }: { path: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) {
      return;
    }
    const timeout = window.setTimeout(() => setCopied(false), COPIED_FOR_MS);
    return () => window.clearTimeout(timeout);
  }, [copied]);
  const label = copied ? "Dataset path copied" : "Copy dataset path";
  return (
    <Tip label={label}>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label={label}
        onClick={() => {
          void writeClipboardText(path).then(() => setCopied(true));
        }}
      >
        {copied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
      </Button>
    </Tip>
  );
}

function OverviewFacts({ summary }: { summary: Hdf5DatasetSummary }) {
  return (
    <ViewerMetadata>
      <ViewerMetadataGroup headingLevel="h4" title="Dataset overview" data-hdf5-detail-section="overview">
        <ViewerMetadataFacts
          rows={[
            { label: "Dataset path", value: summary.dataset_path },
            { label: "Shape", value: summary.shape.length > 0 ? summary.shape.join(" × ") : "Scalar" },
            { label: "Total values", value: formatCount(summary.element_count) },
            { label: "Estimated size", value: formatByteEstimate(summary.estimated_bytes) },
            summary.capabilities.length > 0 && {
              label: "Preview capabilities",
              value: summary.capabilities.map((capability) => formatSummaryToken(capability)).join(" · "),
            },
            {
              label: "Native 3D",
              value: summary.volume_eligible ? "Ready" : (summary.volume_reason ?? "Slice-only"),
            },
            Object.keys(summary.dimension_summary ?? {}).length > 0 && {
              label: "Dimension summary",
              value: Object.entries(summary.dimension_summary ?? {})
                .map(([key, value]) => `${key}=${formatCount(value)}`)
                .join(" · "),
            },
          ]}
        />
      </ViewerMetadataGroup>
      {summary.structured_fields.length > 0 ? (
        <ViewerMetadataGroup
          headingLevel="h4"
          title="Structured fields"
          data-hdf5-detail-section="structured-fields"
        >
          <ViewerMetadataFacts
            rows={summary.structured_fields.map((field) => ({ label: field.name, value: field.dtype }))}
          />
        </ViewerMetadataGroup>
      ) : null}
    </ViewerMetadata>
  );
}

function SamplingFacts({ summary }: { summary: Hdf5DatasetSummary }) {
  const statistics = summary.sample_statistics;
  return (
    <ViewerMetadata>
      <ViewerMetadataGroup headingLevel="h4" title="Sampling summary" data-hdf5-detail-section="sampling">
        <p className="viewer-hdf-caption" data-hdf5-sample-provenance="true">
          Preview-sized sample. Browse quickly here, run a full analysis for exact numbers.
        </p>
        {statistics ? (
          <ViewerMetadataFacts
            rows={[
              {
                label: "Sample coverage",
                value: buildSampleCoverage(summary) ?? formatCount(statistics.sample_count),
              },
              { label: "Minimum", value: formatPathValue(statistics.min) },
              { label: "Maximum", value: formatPathValue(statistics.max) },
              { label: "Mean", value: formatPathValue(statistics.mean) },
              statistics.unique_values != null && {
                label: "Unique values in sample",
                value: formatCount(statistics.unique_values),
              },
            ]}
          />
        ) : (
          <p className="text-body text-muted-foreground">This dataset has no numeric sample statistics.</p>
        )}
      </ViewerMetadataGroup>
      <ViewerMetadataGroup headingLevel="h4" title="Sample values" data-hdf5-detail-section="sample-values">
        <p className="viewer-hdf-caption">
          {summary.sample_shape.length > 0 ? `sample shape ${summary.sample_shape.join(" × ")}` : "scalar sample"}
        </p>
        <pre className="viewer-hdf-sample">{formatSampleValue(summary.sample_values)}</pre>
      </ViewerMetadataGroup>
    </ViewerMetadata>
  );
}

function DatasetMetadata({ summary }: { summary: Hdf5DatasetSummary }) {
  const provenance = describeGeometryProvenance(summary);
  const attributes = Object.entries(summary.attributes ?? {});
  return (
    <ViewerMetadata>
      {summary.geometry ? (
        <ViewerMetadataGroup headingLevel="h4" title="Geometry" data-hdf5-detail-section="geometry">
          {provenance ? (
            <p className="viewer-hdf-caption" data-hdf5-provenance-panel="true">
              {provenance.label}. {provenance.detail}
            </p>
          ) : null}
          <ViewerMetadataFacts
            rows={[
              Boolean(summary.geometry.path) && { label: "Geometry path", value: summary.geometry.path },
              Boolean(summary.geometry.dimensions?.length) && {
                label: "Dimensions",
                value: summary.geometry.dimensions?.join(" × "),
              },
              Boolean(summary.geometry.spacing?.length) && {
                label: "Spacing",
                value: summary.geometry.spacing?.join(" × "),
              },
              Boolean(summary.geometry.origin?.length) && {
                label: "Origin",
                value: summary.geometry.origin?.join(", "),
              },
            ]}
          />
        </ViewerMetadataGroup>
      ) : null}
      <ViewerMetadataGroup headingLevel="h4" title="Attributes" data-hdf5-detail-section="attributes">
        {attributes.length > 0 ? (
          <ViewerMetadataFacts
            rows={attributes.map(([key, value]) => ({ label: key, value: formatPathValue(value) }))}
          />
        ) : (
          <p className="text-body text-muted-foreground">This dataset has no attributes.</p>
        )}
      </ViewerMetadataGroup>
    </ViewerMetadata>
  );
}

function FileFacts({ hdf5 }: { hdf5: NonNullable<UploadViewerInfo["hdf5"]> }) {
  const kinds = Object.entries(hdf5.summary.dataset_kinds ?? {}).filter(([, count]) => Number(count) > 0);
  const rootAttributes = Object.entries(hdf5.root_attributes ?? {});
  const materials = hdf5.materials;
  const phaseNames = materials?.phase_names ?? [];
  return (
    <ViewerMetadata>
      <ViewerMetadataGroup headingLevel="h4" title="File context" data-hdf5-detail-section="file-context">
        <ViewerMetadataFacts
          rows={[
            Boolean(hdf5.default_dataset_path) && {
              label: "Suggested dataset",
              value: hdf5.default_dataset_path,
            },
            { label: "Groups", value: formatCount(hdf5.summary.group_count) },
            { label: "Datasets", value: formatCount(hdf5.summary.dataset_count) },
            kinds.length > 0 && {
              label: "Detected dataset kinds",
              value: kinds.map(([label, count]) => `${label} (${count})`).join(" · "),
            },
            rootAttributes.length > 0 && {
              label: "Root attributes",
              value: rootAttributes
                .slice(0, 8)
                .map(([key, value]) => `${key}=${formatPathValue(value)}`)
                .join(" · "),
            },
            phaseNames.length > 0 && {
              label: describePhaseMetadata(
                materials?.phase_names_source,
                materials?.phase_names_provenance
              ).label,
              value: phaseNames.join(" · "),
            },
            hdf5.limitations.length > 0 && {
              label: "Current limitations",
              value: hdf5.limitations.join(" "),
            },
          ]}
        />
      </ViewerMetadataGroup>
    </ViewerMetadata>
  );
}

export function Hdf5Inspector({
  apiClient,
  summary,
  activeDatasetPath,
  hdf5,
  loading,
  error,
  onRetry,
}: Hdf5InspectorProps) {
  const pathSegments = activeDatasetPath?.split("/") ?? [];
  const datasetName = summary?.dataset_name ?? pathSegments[pathSegments.length - 1];

  if (!activeDatasetPath || (!summary && !loading && !error)) {
    return (
      <section className="viewer-hdf-main" data-hdf5-inspector="true">
        <EmptyState className="m-auto" title="Choose a dataset">
          Its shape, a sample of its values and its metadata are shown here.
        </EmptyState>
      </section>
    );
  }

  const heading = (
    <div className="flex min-w-0 items-center" data-hdf5-active-dataset="true">
      <h3 className="min-w-0 truncate text-heading">{datasetName}</h3>
      <CopyPathButton path={activeDatasetPath} />
    </div>
  );

  if (!summary) {
    return (
      <section className="viewer-hdf-main" data-hdf5-inspector="true">
        <div className="viewer-hdf-bar">{heading}</div>
        {error ? (
          <Problem
            title="This dataset couldn’t be read"
            details={error}
            actions={
              <Button type="button" variant="outline" onClick={onRetry}>
                Try again
              </Button>
            }
          >
            Try again, or choose another dataset from the list.
          </Problem>
        ) : (
          <Loading label="Loading the dataset" />
        )}
      </section>
    );
  }

  return (
    <section className="viewer-hdf-main" data-hdf5-inspector="true">
      <Tabs key={summary.dataset_path} defaultValue="preview" className="viewer-hdf-fill">
        <div className="viewer-hdf-bar">
          {heading}
          <TabsList variant="segment" aria-label="Dataset" className="viewer-hdf-segments">
            <TabsTrigger value="preview">Preview</TabsTrigger>
            <TabsTrigger value="overview">Overview</TabsTrigger>
            <TabsTrigger value="sampling">Sampling</TabsTrigger>
            <TabsTrigger value="metadata">Metadata</TabsTrigger>
            <TabsTrigger value="file" className="min-w-(--control)">
              File
            </TabsTrigger>
          </TabsList>
        </div>
        <TabsContent
          value="preview"
          className="viewer-hdf-fill"
          tabIndex={-1}
          data-hdf5-preview-workspace="true"
        >
          <Hdf5DatasetPreview apiClient={apiClient} summary={summary} />
        </TabsContent>
        <TabsContent value="overview" className="viewer-hdf-fill">
          <OverviewFacts summary={summary} />
        </TabsContent>
        <TabsContent value="sampling" className="viewer-hdf-fill">
          <SamplingFacts summary={summary} />
        </TabsContent>
        <TabsContent value="metadata" className="viewer-hdf-fill">
          <DatasetMetadata summary={summary} />
        </TabsContent>
        <TabsContent value="file" className="viewer-hdf-fill">
          <FileFacts hdf5={hdf5} />
        </TabsContent>
      </Tabs>
    </section>
  );
}
