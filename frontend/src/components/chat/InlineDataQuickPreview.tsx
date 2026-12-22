import { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Problem } from "@/components/ui/problem";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { buildBisqueThumbnailUrl } from "@/lib/bisquePreview";
import { cn } from "@/lib/utils";
import type {
  Hdf5DatasetSummary,
  Hdf5DatasetTablePreviewResponse,
  UploadViewerInfo,
  UploadedFileRecord,
} from "@/types";

import type { ApiClient } from "../../lib/api";
import { FoldButton } from "./Fold";
import { PreviewFigure, previewGridClass } from "./PreviewFigure";

type PreviewBisqueLink = {
  clientViewUrl: string;
  resourceUri?: string | null;
  imageServiceUrl?: string | null;
};

type InlineDataQuickPreviewProps = {
  fileIds: string[];
  uploadedFiles: UploadedFileRecord[];
  bisqueLinksByFileId: Record<string, PreviewBisqueLink>;
  apiClient: ApiClient;
  onOpenInViewer: (fileIds: string[]) => void;
};

type PreviewItem = {
  file: UploadedFileRecord;
  bisqueLink?: PreviewBisqueLink;
};

type Hdf5PreviewTileState = {
  fileId: string;
  viewerInfo: UploadViewerInfo | null;
  datasetSummary: Hdf5DatasetSummary | null;
  tablePreview: Hdf5DatasetTablePreviewResponse | null;
  error: string | null;
};

const HDF5_EXTENSIONS = [".h5", ".hdf5", ".hdf"];
const IMAGE_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".bmp",
  ".gif",
  ".webp",
  ".tif",
  ".tiff",
  ".ome.tif",
  ".ome.tiff",
  ".nii",
  ".nii.gz",
  ".nrrd",
  ".mha",
  ".mhd",
];

const looksLikeHdf5 = (file: UploadedFileRecord): boolean => {
  const loweredName = String(file.original_name ?? "").trim().toLowerCase();
  if (HDF5_EXTENSIONS.some((suffix) => loweredName.endsWith(suffix))) {
    return true;
  }
  return String(file.content_type ?? "").trim().toLowerCase().includes("hdf5");
};

const looksLikeImage = (file: UploadedFileRecord): boolean => {
  const contentType = String(file.content_type ?? "").trim().toLowerCase();
  if (contentType.startsWith("image/")) {
    return true;
  }
  const loweredName = String(file.original_name ?? "").trim().toLowerCase();
  return IMAGE_EXTENSIONS.some((suffix) => loweredName.endsWith(suffix));
};

const formatShape = (shape: number[] | null | undefined): string => {
  if (!Array.isArray(shape) || shape.length === 0) {
    return "unknown shape";
  }
  return shape.map((value) => `${Math.max(0, Number(value) || 0)}`).join(" × ");
};

const createHdf5PreviewTileState = (fileId: string): Hdf5PreviewTileState => ({
  fileId,
  viewerInfo: null,
  datasetSummary: null,
  tablePreview: null,
  error: null,
});

function PreviewActions({
  fileId,
  bisqueLink,
  onOpenInViewer,
}: {
  fileId: string;
  bisqueLink?: PreviewBisqueLink;
  onOpenInViewer: (fileIds: string[]) => void;
}) {
  return (
    <>
      <Button type="button" size="sm" variant="ghost" onClick={() => onOpenInViewer([fileId])}>
        Open in Lens
      </Button>
      {bisqueLink?.clientViewUrl ? (
        <Button type="button" size="sm" variant="ghost" asChild>
          <a href={bisqueLink.clientViewUrl} target="_blank" rel="noreferrer">
            Open in BisQue
          </a>
        </Button>
      ) : null}
    </>
  );
}

const isNumber = (value: unknown): boolean => typeof value === "number";

function Hdf5PreviewTile({
  file,
  bisqueLink,
  apiClient,
  onOpenInViewer,
}: {
  file: UploadedFileRecord;
  bisqueLink?: PreviewBisqueLink;
  apiClient: ApiClient;
  onOpenInViewer: (fileIds: string[]) => void;
}) {
  const [previewState, setPreviewState] = useState(() =>
    createHdf5PreviewTileState(file.file_id)
  );
  const currentPreviewState =
    previewState.fileId === file.file_id
      ? previewState
      : createHdf5PreviewTileState(file.file_id);
  const { viewerInfo, datasetSummary, tablePreview, error } = currentPreviewState;
  const [attempt, setAttempt] = useState(0);
  const tileRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;

    void apiClient
      .getUploadViewer(file.file_id)
      .then((response) => {
        if (cancelled) {
          return;
        }
        setPreviewState((current) => ({
          fileId: file.file_id,
          viewerInfo: response,
          datasetSummary: current.fileId === file.file_id ? current.datasetSummary : null,
          tablePreview: current.fileId === file.file_id ? current.tablePreview : null,
          error: null,
        }));
        const defaultDatasetPath =
          response.kind === "hdf5" ? response.hdf5?.default_dataset_path ?? null : null;
        if (!defaultDatasetPath) {
          return;
        }
        void apiClient
          .getHdf5DatasetSummary(file.file_id, defaultDatasetPath)
          .then((summary) => {
            if (cancelled) {
              return;
            }
            setPreviewState((current) => ({
              fileId: file.file_id,
              viewerInfo: current.fileId === file.file_id ? current.viewerInfo : response,
              datasetSummary: summary,
              tablePreview: current.fileId === file.file_id ? current.tablePreview : null,
              error: null,
            }));
            if (summary.preview_kind === "table" || summary.preview_kind === "series") {
              void apiClient
                .getHdf5DatasetTablePreview(file.file_id, defaultDatasetPath, {
                  offset: 0,
                  limit: 5,
                })
                .then((preview) => {
                  if (cancelled) {
                    return;
                  }
                  setPreviewState((current) => ({
                    fileId: file.file_id,
                    viewerInfo: current.fileId === file.file_id ? current.viewerInfo : response,
                    datasetSummary: current.fileId === file.file_id ? current.datasetSummary : summary,
                    tablePreview: preview,
                    error: null,
                  }));
                })
                .catch((previewError) => {
                  if (cancelled) {
                    return;
                  }
                  const message =
                    previewError instanceof Error ? previewError.message : String(previewError);
                  setPreviewState((current) => ({
                    fileId: file.file_id,
                    viewerInfo: current.fileId === file.file_id ? current.viewerInfo : response,
                    datasetSummary: current.fileId === file.file_id ? current.datasetSummary : summary,
                    tablePreview: current.fileId === file.file_id ? current.tablePreview : null,
                    error: message,
                  }));
                });
            }
          })
          .catch((summaryError) => {
            if (cancelled) {
              return;
            }
            const message =
              summaryError instanceof Error ? summaryError.message : String(summaryError);
            setPreviewState((current) => ({
              fileId: file.file_id,
              viewerInfo: current.fileId === file.file_id ? current.viewerInfo : response,
              datasetSummary: current.fileId === file.file_id ? current.datasetSummary : null,
              tablePreview: current.fileId === file.file_id ? current.tablePreview : null,
              error: message,
            }));
          });
      })
      .catch((viewerError) => {
        if (cancelled) {
          return;
        }
        const message = viewerError instanceof Error ? viewerError.message : String(viewerError);
        setPreviewState({
          fileId: file.file_id,
          viewerInfo: null,
          datasetSummary: null,
          tablePreview: null,
          error: message,
        });
      });

    return () => {
      cancelled = true;
    };
  }, [apiClient, attempt, file.file_id]);

  const rootKeys = viewerInfo?.kind === "hdf5" ? viewerInfo.hdf5?.root_keys ?? [] : [];
  const caption = [
    "HDF5",
    datasetSummary?.preview_kind,
    datasetSummary ? formatShape(datasetSummary.shape) : null,
    datasetSummary?.dtype,
  ]
    .filter(Boolean)
    .join(" · ");
  const holds = rootKeys.join(", ");
  const opensOn = datasetSummary?.dataset_path;
  // What it holds is known before a dataset is, and a file can have none to open on.
  const contents = opensOn
    ? `Opens on ${opensOn}${holds ? `; the file holds ${holds}` : ""}`
    : holds && `Holds ${holds}`;
  const rows = tablePreview?.rows ?? [];

  return (
    <div
      ref={tileRef}
      // Focus comes here when Try again goes away. Not a stop on the way round.
      tabIndex={-1}
      className="col-span-full flex min-w-0 flex-col gap-3 outline-none"
    >
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
        <div className="min-w-0 flex-1 basis-60">
          <p className="text-action [overflow-wrap:anywhere]">{file.original_name}</p>
          <p className="text-caption text-muted-foreground">{caption}</p>
          {contents ? (
            <p className="text-caption text-muted-foreground [overflow-wrap:anywhere]">{contents}</p>
          ) : null}
        </div>
        <div className="-mx-2 flex flex-wrap items-center">
          <PreviewActions fileId={file.file_id} bisqueLink={bisqueLink} onOpenInViewer={onOpenInViewer} />
        </div>
      </div>
      {tablePreview && rows.length > 0 ? (
        <Table className="text-small">
          <TableHeader>
            <TableRow>
              {tablePreview.columns.map((column) => (
                <TableHead key={column.key} numeric={isNumber(rows[0][column.key])}>
                  {column.label}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row, rowIndex) => (
              <TableRow key={`${file.file_id}-row-${rowIndex}`}>
                {tablePreview.columns.map((column) => (
                  <TableCell key={column.key} numeric={isNumber(row[column.key])}>
                    {String(row[column.key] ?? "—")}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      ) : null}
      {error ? (
        <Problem
          role="status"
          title="Ultra couldn’t read this file here"
          details={error}
          actions={
            <Button
              type="button"
              variant="outline"
              onClick={() => {
                tileRef.current?.focus({ preventScroll: true });
                setAttempt((value) => value + 1);
              }}
            >
              Try again
            </Button>
          }
        >
          Open it in Lens to look inside.
        </Problem>
      ) : null}
    </div>
  );
}

function PreviewTile({
  item,
  apiClient,
  onOpenInViewer,
}: {
  item: PreviewItem;
  apiClient: ApiClient;
  onOpenInViewer: (fileIds: string[]) => void;
}) {
  const { file, bisqueLink } = item;
  const isHdf5 = looksLikeHdf5(file);
  const localPreviewUrl = looksLikeImage(file) ? apiClient.uploadPreviewUrl(file.file_id) : null;
  const bisquePreviewUrl = buildBisqueThumbnailUrl(bisqueLink?.imageServiceUrl);
  if (isHdf5) {
    return (
      <Hdf5PreviewTile
        file={file}
        bisqueLink={bisqueLink}
        apiClient={apiClient}
        onOpenInViewer={onOpenInViewer}
      />
    );
  }

  return (
    <PreviewFigure
      name={file.original_name}
      caption={bisqueLink?.resourceUri ? "In BisQue" : null}
      sources={[localPreviewUrl, bisquePreviewUrl, bisqueLink?.imageServiceUrl]}
      actions={
        <PreviewActions fileId={file.file_id} bisqueLink={bisqueLink} onOpenInViewer={onOpenInViewer} />
      }
    />
  );
}

export function InlineDataQuickPreview({
  fileIds,
  uploadedFiles,
  bisqueLinksByFileId,
  apiClient,
  onOpenInViewer,
}: InlineDataQuickPreviewProps) {
  const items = useMemo<PreviewItem[]>(() => {
    const byId = new Map(uploadedFiles.map((file) => [file.file_id, file] as const));
    return fileIds
      .flatMap((fileId) => {
        const file = byId.get(fileId);
        if (!file) {
          return [];
        }
        return [
          {
            file,
            bisqueLink: bisqueLinksByFileId[fileId],
          } satisfies PreviewItem,
        ];
      });
  }, [bisqueLinksByFileId, fileIds, uploadedFiles]);

  const fileIdsSignature = fileIds.join("|");
  const [openState, setOpenState] = useState(() => ({
    signature: fileIdsSignature,
    open: true,
  }));
  const open = openState.signature === fileIdsSignature ? openState.open : true;
  const setOpen = (nextOpen: boolean) => {
    setOpenState({ signature: fileIdsSignature, open: nextOpen });
  };

  if (items.length === 0) {
    return null;
  }

  return (
    <section aria-label="Files used" className="chat-answer-extra" data-testid="chat-inline-quick-preview">
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger asChild>
          <FoldButton open={open}>
            {items.length} {items.length === 1 ? "file" : "files"} from BisQue
          </FoldButton>
        </CollapsibleTrigger>
        <CollapsibleContent className={cn("pt-3", previewGridClass(items.length))}>
          {items.map((item) => (
            <PreviewTile
              key={item.file.file_id}
              item={item}
              apiClient={apiClient}
              onOpenInViewer={onOpenInViewer}
            />
          ))}
        </CollapsibleContent>
      </Collapsible>
    </section>
  );
}
