import { Suspense, lazy, type ComponentType } from "react";
import { ImageIcon } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Stat, Stats } from "@/components/ui/stats";
import { Status } from "@/components/ui/status";
import { openFigureLightbox, type LightboxFigure } from "@/lib/figureLightbox";

type LazyModule = Record<string, unknown>;

const lazyNamed = <TModule extends LazyModule>(
  loader: () => Promise<TModule>,
  exportName: keyof TModule
) =>
  lazy(async () => {
    const module = await loader();
    return {
      default: module[exportName] as ComponentType<any>,
    };
  });

const LazyToolResultQuickPreview = lazyNamed(
  () => import("./ToolResultQuickPreview"),
  "ToolResultQuickPreview"
);
const LazyToolImageCarousel = lazyNamed(
  () => import("./ToolImageCarousel"),
  "ToolImageCarousel"
);

export type ToolCardMetric = {
  label: string;
  value: string;
};

export type PrairieImageAnalysis = {
  rawFile: string;
  fileLabel?: string;
  prairieDogCount?: number | null;
  burrowCount?: number | null;
  boxCount?: number | null;
  nearestBurrowDistancePxMean?: number | null;
  nearestBurrowDistancePxMin?: number | null;
  nearestBurrowDistancePxMedian?: number | null;
  nearestBurrowDistancePxMax?: number | null;
  overlappingBurrowCount?: number | null;
  capturedAt?: string | null;
  latitude?: number | null;
  longitude?: number | null;
};

export type PrairieDetectionInsights = {
  summary?: string;
  inferenceBackend?: string | null;
  tileSize?: number | null;
  tileOverlap?: number | null;
  tileCount?: number | null;
  conf?: number | null;
  iou?: number | null;
  mergeIou?: number | null;
  prairieDogCount: number;
  burrowCount: number;
  avgConfidence?: number | null;
  nearestBurrowDistancePxMean?: number | null;
  nearestBurrowDistancePxMin?: number | null;
  overlapCount?: number | null;
  metadataSummary?: {
    capturedAt?: string | null;
    latitude?: number | null;
    longitude?: number | null;
  };
  perImage: PrairieImageAnalysis[];
};

export type ToolDetectionBox = {
  className: string;
  confidence?: number | null;
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
};

export type ToolImageHoverDetails = {
  fileLabel?: string;
  masksGenerated?: number | null;
  avgPointsPerWindow?: number | null;
  minPoints?: number | null;
  maxPoints?: number | null;
  detectionBoxes?: ToolDetectionBox[];
  prairieImageAnalysis?: PrairieImageAnalysis;
};

export type ToolCardImage = {
  path: string;
  url: string;
  title: string;
  sourceName: string;
  sourcePath?: string;
  previewable: boolean;
  downloadUrl?: string;
  linkedFileId?: string | null;
  resultGroupId?: string | null;
  hoverDetails?: ToolImageHoverDetails;
};

export type YoloFigureClassCount = {
  name: string;
  count: number;
};

export type YoloFigureCard = {
  key: string;
  title: string;
  subtitle?: string;
  previewUrl: string;
  downloadUrl?: string;
  originalUrl?: string;
  previewKind?: string;
  sourceName?: string;
  rawSourceName?: string;
  sourcePath?: string;
  rawSourcePath?: string;
  imageWidth?: number | null;
  imageHeight?: number | null;
  boxCount?: number | null;
  classCounts: YoloFigureClassCount[];
  previewable: boolean;
};

export type YoloFigureAvailability = {
  missingAnnotatedFigure: boolean;
};

export type ToolResourceRow = {
  name: string;
  owner?: string;
  created?: string;
  resourceType?: string;
  uri?: string;
  resourceUri?: string;
  clientViewUrl?: string;
  imageServiceUrl?: string;
};

export type ToolDownloadRow = {
  status: string;
  outputPath?: string;
  resourceUri?: string;
  clientViewUrl?: string;
  imageServiceUrl?: string;
  error?: string;
};

export type ToolResultCard = {
  id: string;
  tool:
    | "yolo_detect"
    | "estimate_depth_pro"
    | "upload_to_bisque"
    | "load_bisque_resource"
    | "bisque_download_resource"
    | "bisque_download_dataset"
    | "bisque_create_dataset"
    | "bisque_add_to_dataset"
    | "bisque_add_gobjects"
    | "add_tags_to_resource"
    | "bisque_fetch_xml"
    | "delete_bisque_resource"
    | "run_bisque_module"
    | "search_bisque_resources";
  title: string;
  subtitle?: string;
  metrics: ToolCardMetric[];
  classes: Array<{ name: string; count: number }>;
  images: ToolCardImage[];
  resourceRows: ToolResourceRow[];
  downloadRows: ToolDownloadRow[];
  variant?: "prairie_detection";
  narrative?: string;
  prairieInsights?: PrairieDetectionInsights | null;
  yoloFigures?: YoloFigureCard[];
  yoloFigureAvailability?: YoloFigureAvailability | null;
  placement?: "before_text" | "after_text";
};

type ToolResultCardSectionProps = {
  cards: ToolResultCard[];
  messageId: string;
  onImportBisqueResourcesIntoConversation: (
    resourcesToImport: string[],
    options?: {
      materialize?: boolean;
      persistSelectionContext?: boolean;
      source?: string;
      originatingMessageId?: string | null;
    }
  ) => Promise<unknown>;
  onCopyBisqueResourceUri: (resourceUri: string) => Promise<void>;
};

const resourceBackedBisqueCardTools = new Set<ToolResultCard["tool"]>([
  "upload_to_bisque",
  "load_bisque_resource",
  "search_bisque_resources",
  "bisque_create_dataset",
  "bisque_add_to_dataset",
  "bisque_add_gobjects",
  "add_tags_to_resource",
  "bisque_fetch_xml",
  "run_bisque_module",
]);

const pluralizeCount = (count: number, singular: string, plural?: string): string =>
  `${count} ${count === 1 ? singular : plural ?? `${singular}s`}`;

const parseLeadingMetricCount = (
  metrics: Array<{ label: string; value: string }>,
  label: string
): number | null => {
  const raw = metrics.find((metric) => metric.label === label)?.value ?? "";
  const match = raw.match(/^\s*(\d+)/);
  if (!match) {
    return null;
  }
  const value = Number.parseInt(match[1], 10);
  return Number.isFinite(value) ? value : null;
};

const parseFractionMetric = (
  metrics: Array<{ label: string; value: string }>,
  label: string
): { numerator: number; denominator: number } | null => {
  const raw = metrics.find((metric) => metric.label === label)?.value ?? "";
  const match = raw.match(/^\s*(\d+)\s*\/\s*(\d+)/);
  if (!match) {
    return null;
  }
  const numerator = Number.parseInt(match[1], 10);
  const denominator = Number.parseInt(match[2], 10);
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator)) {
    return null;
  }
  return { numerator, denominator };
};

/* Some tools fill a figure they have no number for. Nothing is said about those. */
const hasValue = (metric: { value: string }): boolean =>
  !["n/a", "none", "optional"].includes(metric.value);

/* One quiet line under a result's name: how much came back and what it is about. Counts that say nothing
   ("Dataset: none", "Added: 0") are left out. */
const resultCaption = (card: ToolResultCard): string => {
  const parts: string[] = [];
  if (card.tool === "search_bisque_resources") {
    const matches = parseLeadingMetricCount(card.metrics, "Matches") ?? card.resourceRows.length;
    parts.push(pluralizeCount(matches, "result"));
    const withMetadata = parseLeadingMetricCount(card.metrics, "Metadata");
    if (withMetadata) {
      parts.push(`${withMetadata} with metadata`);
    }
    const downloads = parseFractionMetric(card.metrics, "Downloads");
    if (downloads && downloads.denominator > 0) {
      parts.push(`${downloads.numerator} of ${downloads.denominator} downloads ready`);
    }
  } else if (card.tool === "upload_to_bisque") {
    const uploaded = parseFractionMetric(card.metrics, "Uploaded");
    if (uploaded) {
      parts.push(`${uploaded.numerator} of ${uploaded.denominator} uploaded`);
    }
    const datasetAction = card.metrics.find((metric) => metric.label === "Dataset")?.value;
    if (datasetAction && datasetAction !== "none") {
      parts.push(`dataset ${datasetAction}`);
    }
    const added = parseLeadingMetricCount(card.metrics, "Added");
    if (added) {
      parts.push(`${added} added to the dataset`);
    }
  } else if (card.tool === "bisque_download_resource") {
    const succeeded = parseFractionMetric(card.metrics, "Succeeded");
    if (succeeded) {
      parts.push(`${succeeded.numerator} of ${succeeded.denominator} downloaded`);
    }
  } else {
    card.metrics.filter(hasValue).forEach((metric) => {
      parts.push(`${metric.label} ${metric.value}`);
    });
    return [card.subtitle, ...parts].filter(Boolean).join(" · ");
  }
  return [parts[0], card.subtitle, ...parts.slice(1)].filter(Boolean).join(" · ");
};

// Open the lightbox over a YOLO/prairie figure stack, focused on one figure.
const openYoloFigureLightbox = (figures: YoloFigureCard[], focusUrl: string): void => {
  const lightboxFigures: LightboxFigure[] = figures
    .filter((figure) => figure.previewable && figure.previewUrl)
    .map((figure) => ({ url: figure.previewUrl, downloadUrl: figure.downloadUrl, title: figure.title }));
  openFigureLightbox(
    lightboxFigures,
    lightboxFigures.findIndex((figure) => figure.url === focusUrl)
  );
};

function YoloFigureStack({
  figures,
  variant = "default",
}: {
  figures: YoloFigureCard[];
  variant?: "default" | "prairie";
}) {
  return (
    <div
      className="flex flex-col gap-6"
      data-testid={variant === "prairie" ? "prairie-figure-stack" : "yolo-figure-stack"}
    >
      {figures.map((figure, index) => {
        const boxCount =
          figure.boxCount !== null && figure.boxCount !== undefined
            ? pluralizeCount(Math.round(figure.boxCount), "box", "boxes")
            : null;
        const details = [
          figure.subtitle || null,
          boxCount,
          ...figure.classCounts.map((item) => `${item.name} ${item.count}`),
        ].filter((value): value is string => value !== null);
        return (
          <figure
            key={figure.key}
            className="flex min-w-0 flex-col gap-2"
            data-testid={variant === "prairie" ? "prairie-figure-card" : "yolo-figure-card"}
          >
            {figure.previewable ? (
              <button
                type="button"
                className="chat-figure-button"
                aria-label={`View ${figure.title}`}
                onClick={() => openYoloFigureLightbox(figures, figure.previewUrl)}
              >
                <img
                  src={figure.previewUrl}
                  alt={figure.title}
                  loading={index === 0 ? "eager" : "lazy"}
                  className="max-h-[70vh] w-full object-contain"
                  data-testid={variant === "prairie" ? "prairie-figure-image" : "yolo-figure-image"}
                />
              </button>
            ) : (
              <NoPreview />
            )}
            <figcaption className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
              <div className="min-w-0 flex-1 basis-60">
                <p className="text-action">
                  <MiddleTruncate>{figure.title}</MiddleTruncate>
                </p>
                {details.length > 0 ? (
                  <p className="text-caption text-muted-foreground">{details.join(" · ")}</p>
                ) : null}
              </div>
              <div className="-mx-2.5 flex flex-wrap items-center gap-1">
                {figure.originalUrl ? (
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() =>
                      openFigureLightbox(
                        [
                          {
                            url: figure.originalUrl as string,
                            downloadUrl: figure.originalUrl,
                            title: `${figure.title} (original)`,
                          },
                        ],
                        0
                      )
                    }
                  >
                    View original
                  </Button>
                ) : null}
                <Button asChild variant="ghost" size="sm">
                  <a href={figure.downloadUrl ?? figure.previewUrl} download target="_blank" rel="noreferrer">
                    Download
                  </a>
                </Button>
              </div>
            </figcaption>
          </figure>
        );
      })}
    </div>
  );
}

function NoPreview() {
  return (
    <div className="flex h-40 flex-col items-center justify-center gap-2 rounded-card bg-sunk text-caption text-muted-foreground">
      <ImageIcon className="size-5" aria-hidden="true" />
      No preview
    </div>
  );
}

function ResourceRows({
  card,
  onUseInChat,
  onCopyLink,
}: {
  card: ToolResultCard;
  onUseInChat: (resourceUri: string) => void;
  onCopyLink: (resourceUri: string) => void;
}) {
  return (
    <ul className="flex flex-col">
      {card.resourceRows.map((row, rowIndex) => {
        const openUrl = row.clientViewUrl || row.uri;
        const resourceUri = row.resourceUri;
        const caption = [row.resourceType, row.created].filter(Boolean).join(" · ");
        return (
          <li
            key={`${card.id}-resource-${rowIndex}`}
            className="flex min-h-(--control-lg) flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t border-line py-2 first:border-t-0"
          >
            <div className="min-w-0 flex-1 basis-60">
              <p className="text-body">
                <MiddleTruncate>{row.name}</MiddleTruncate>
              </p>
              {caption ? <p className="text-caption text-muted-foreground">{caption}</p> : null}
            </div>
            <div className="-mx-2 flex flex-wrap items-center">
              {resourceUri ? (
                <Button type="button" variant="ghost" size="sm" onClick={() => onUseInChat(resourceUri)}>
                  Use in chat
                </Button>
              ) : null}
              {openUrl ? (
                <Button asChild variant="ghost" size="sm">
                  <a href={openUrl} target="_blank" rel="noreferrer">
                    Open in BisQue
                  </a>
                </Button>
              ) : null}
              {resourceUri ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => onCopyLink(row.clientViewUrl || resourceUri)}
                >
                  Copy link
                </Button>
              ) : null}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function DownloadRows({ card }: { card: ToolResultCard }) {
  return (
    <ul className="flex flex-col">
      {card.downloadRows.map((row, rowIndex) => {
        const failed = row.status !== "ok";
        const resource = row.clientViewUrl ?? row.resourceUri;
        return (
          <li
            key={`${card.id}-download-${rowIndex}`}
            className="flex min-h-(--control-lg) flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t border-line py-2 first:border-t-0"
          >
            <div className="min-w-0 flex-1 basis-60">
              <p className="text-body">
                <MiddleTruncate>{row.outputPath ?? resource ?? "File"}</MiddleTruncate>
              </p>
              {failed && row.error ? (
                <p className="text-caption text-muted-foreground">{row.error}</p>
              ) : null}
            </div>
            <div className="flex items-center gap-2">
              <Status tone={failed ? "bad" : "quiet"}>{failed ? "Not downloaded" : "Downloaded"}</Status>
              {row.clientViewUrl ? (
                <Button asChild variant="ghost" size="sm">
                  <a href={row.clientViewUrl} target="_blank" rel="noreferrer">
                    Open in BisQue
                  </a>
                </Button>
              ) : null}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function DetectionFigures({ card }: { card: ToolResultCard }) {
  const variant = card.variant === "prairie_detection" ? "prairie" : "default";
  if (card.yoloFigures?.length) {
    return <YoloFigureStack figures={card.yoloFigures} variant={variant} />;
  }
  if (!card.yoloFigureAvailability?.missingAnnotatedFigure) {
    return null;
  }
  return (
    <p className="text-small text-muted-foreground">
      The marked-up picture isn’t here. If you reopened this chat, your session may not reach the stored files yet.
    </p>
  );
}

export function ToolResultCardSection({
  cards,
  messageId,
  onImportBisqueResourcesIntoConversation,
  onCopyBisqueResourceUri,
}: ToolResultCardSectionProps) {
  return (
    <div className="chat-answer-extra gap-8">
      {cards.map((card) => {
        const usesResourceQuickPreview =
          card.images.length > 0 && resourceBackedBisqueCardTools.has(card.tool);
        const showResourceRows =
          card.resourceRows.length > 0 &&
          !(usesResourceQuickPreview && card.resourceRows.length === 1);
        const isPrairieCard =
          card.variant === "prairie_detection" && Boolean(card.prairieInsights);
        const caption = isPrairieCard ? card.subtitle : resultCaption(card);
        const useInChat = (resourceUri: string) => {
          void onImportBisqueResourcesIntoConversation([resourceUri], {
            materialize: false,
            persistSelectionContext: true,
            source: "tool_result_use_in_chat",
            originatingMessageId: messageId,
          });
        };

        return (
          <section
            key={card.id}
            aria-label={card.title}
            className="flex min-w-0 flex-col gap-3"
            data-testid={isPrairieCard ? "prairie-detection-card" : undefined}
          >
            <div>
              <h3 className="text-heading">{card.title}</h3>
              {caption ? <p className="text-small text-muted-foreground">{caption}</p> : null}
            </div>
            {isPrairieCard ? (
              <Stats>
                {card.metrics.filter(hasValue).map((metric) => (
                  <Stat key={metric.label} label={metric.label} value={metric.value} />
                ))}
              </Stats>
            ) : null}
            {!isPrairieCard && card.classes.length > 0 ? (
              <div className="flex flex-wrap gap-1">
                {card.classes.map((cls) => (
                  <Badge key={cls.name}>
                    {cls.name} {cls.count}
                  </Badge>
                ))}
              </div>
            ) : null}
            {!isPrairieCard && showResourceRows ? (
              <ResourceRows
                card={card}
                onUseInChat={useInChat}
                onCopyLink={(resourceUri) => void onCopyBisqueResourceUri(resourceUri)}
              />
            ) : null}
            {!isPrairieCard && card.downloadRows.length > 0 ? <DownloadRows card={card} /> : null}
            {card.tool === "yolo_detect" ? (
              <DetectionFigures card={card} />
            ) : card.images.length > 0 ? (
              <Suspense fallback={null}>
                {usesResourceQuickPreview ? (
                  <LazyToolResultQuickPreview
                    images={card.images}
                    resourceRows={card.resourceRows}
                    onUseInChat={useInChat}
                  />
                ) : (
                  <LazyToolImageCarousel
                    key={card.images.map((image) => image.path).join("|")}
                    images={card.images}
                  />
                )}
              </Suspense>
            ) : null}
          </section>
        );
      })}
    </div>
  );
}
