import { useMemo } from "react";

import { Button } from "@/components/ui/button";
import { buildBisqueThumbnailUrl } from "@/lib/bisquePreview";

import { PreviewFigure, previewGridClass } from "./PreviewFigure";

type ToolPreviewImage = {
  path: string;
  url: string;
  title: string;
  sourceName: string;
  previewable: boolean;
  downloadUrl?: string;
};

type ToolPreviewResourceRow = {
  name: string;
  created?: string;
  resourceType?: string;
  uri?: string;
  resourceUri?: string;
  clientViewUrl?: string;
  imageServiceUrl?: string;
};

type ToolResultQuickPreviewProps = {
  images: ToolPreviewImage[];
  resourceRows: ToolPreviewResourceRow[];
  onUseInChat?: (resourceUri: string) => void;
};

const normalizePreviewValue = (value: string | null | undefined): string =>
  String(value ?? "").trim().toLowerCase();

const formatCreatedLabel = (value: string | null | undefined): string | null => {
  const raw = String(value ?? "").trim();
  if (!raw) {
    return null;
  }
  const parsed = new Date(raw.replace(" ", "T"));
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(parsed);
};

const downloadLabelForTitle = (title: string): string => {
  const lowered = String(title).trim().toLowerCase();
  if (lowered.endsWith(".ome.tiff") || lowered.endsWith(".ome.tif")) {
    return "Download OME-TIFF";
  }
  if (lowered.endsWith(".tiff") || lowered.endsWith(".tif")) {
    return "Download TIFF";
  }
  if (lowered.endsWith(".png")) {
    return "Download PNG";
  }
  if (lowered.endsWith(".jpg") || lowered.endsWith(".jpeg")) {
    return "Download JPEG";
  }
  return "Download";
};

const resourceRowMatchesImage = (
  row: ToolPreviewResourceRow,
  image: ToolPreviewImage
): boolean => {
  const rowValues = new Set(
    [
      row.name,
      row.resourceUri,
      row.clientViewUrl,
      row.uri,
      row.imageServiceUrl,
      buildBisqueThumbnailUrl(row.imageServiceUrl),
    ]
      .map((value) => normalizePreviewValue(value))
      .filter(Boolean)
  );
  const imageValues = [
    image.title,
    image.sourceName,
    image.url,
    image.downloadUrl,
    image.path.replace(/#.*$/, ""),
  ]
    .map((value) => normalizePreviewValue(value))
    .filter(Boolean);
  return imageValues.some((value) => rowValues.has(value));
};

function ToolResultPreviewTile({
  image,
  row,
  onUseInChat,
}: {
  image: ToolPreviewImage;
  row?: ToolPreviewResourceRow;
  onUseInChat?: (resourceUri: string) => void;
}) {
  const openUrl = row?.clientViewUrl || row?.uri;
  const downloadUrl = image.downloadUrl ?? row?.imageServiceUrl ?? openUrl ?? image.url;
  const title = row?.name || image.title || image.sourceName;
  const resourceUri = row?.resourceUri;

  return (
    <PreviewFigure
      name={title}
      caption={[row?.resourceType, formatCreatedLabel(row?.created)].filter(Boolean).join(" · ")}
      sources={[image.url, buildBisqueThumbnailUrl(row?.imageServiceUrl), row?.imageServiceUrl]}
      actions={
        <>
          {resourceUri && onUseInChat ? (
            <Button type="button" size="sm" variant="ghost" onClick={() => onUseInChat(resourceUri)}>
              Use in chat
            </Button>
          ) : null}
          {openUrl ? (
            <Button type="button" size="sm" variant="ghost" asChild>
              <a href={openUrl} target="_blank" rel="noreferrer">
                Open in BisQue
              </a>
            </Button>
          ) : null}
          {downloadUrl ? (
            <Button type="button" size="sm" variant="ghost" asChild>
              <a href={downloadUrl} download target="_blank" rel="noreferrer">
                {downloadLabelForTitle(title)}
              </a>
            </Button>
          ) : null}
        </>
      }
    />
  );
}

export function ToolResultQuickPreview({
  images,
  resourceRows,
  onUseInChat,
}: ToolResultQuickPreviewProps) {
  const items = useMemo(
    () =>
      images.map((image) => ({
        image,
        row:
          resourceRows.find((candidate) => resourceRowMatchesImage(candidate, image)) ??
          undefined,
      })),
    [images, resourceRows]
  );

  if (items.length === 0) {
    return null;
  }

  return (
    <div className={previewGridClass(items.length)}>
      {items.map(({ image, row }) => (
        <ToolResultPreviewTile
          key={image.path}
          image={image}
          row={row}
          onUseInChat={onUseInChat}
        />
      ))}
    </div>
  );
}
