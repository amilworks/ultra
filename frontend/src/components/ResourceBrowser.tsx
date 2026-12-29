import {
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import {
  collectDroppedFiles,
  isOsFileDrag,
  normalizePickedFiles,
  snapshotDropPayload,
  summarizeDropIssues,
} from "@/lib/dropTraversal";
import { bundleRootForRelativePath } from "@/lib/pendingBundles";
import { ScreenHeader, ScreenToolbar, usePhoneForm } from "@/components/layout/ScreenHeader";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { EmptyState } from "@/components/ui/empty-state";
import { Field, SearchField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { LoadingWords } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tip } from "@/components/ui/tooltip";
import { useBreakpoint } from "@/hooks/use-breakpoint";
import { preferences, withSide } from "@/lens/preferences";
import { useWhole } from "@/lens/store";
import { ApiError } from "@/lib/api";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import { cn } from "@/lib/utils";
import { formatBytes } from "@/lib/format";
import { plural } from "@/lib/words";
import { VideoThumbnail } from "./viewer/VideoThumbnail";
import { ZScrubThumbnail } from "./viewer/ZScrubThumbnail";
import { ResourceQuickPeek } from "./ResourceQuickPeek";
import {
  CollectionAccessList,
  hasGrantee,
  NO_GRANTEE,
  RESOURCE_SHEET_BODY,
  RESOURCE_SHEET_FRAME,
  ResourceAccessList,
  ResourceShareSheet,
  type ResourceGrantee,
} from "./ResourceShareSheet";
import { ResourceThumbnailPreview } from "./ResourceThumbnailPreview";
import { isDirectoryBundleName } from "@/lib/specialFormats";
import { classifyTextResource, fileTypeLabel, isSourceCodeName } from "@/lib/textFormat";
import { MeridianFileIcon, MeridianSourceFileIcon } from "@/components/icons/MeridianFileIcons";
import {
  derivePastedTitle,
  findQueryMatches,
  formatResourceDay,
  groupResourcesByDateSection,
  isPastedTextName,
  readResourceError,
  resourceDisplayName,
  resourceNameTail,
} from "@/features/resources/presentation";
import { getCachedResourcePreview, getResourcePreview } from "@/lib/resourcePreviewCache";
import {
  ChevronDown,
  ChevronRight,
  CloudUpload,
  Download,
  Eye,
  FileText,
  Film,
  Folder,
  FolderInput,
  FolderMinus,
  FolderPlus,
  FolderUp,
  ImageIcon,
  LayoutGrid,
  MessageSquarePlus,
  Pencil,
  Plus,
  RefreshCw,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  Table2,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type {
  ResourceCollectionRecord,
  ResourceRecord,
  ResourceShareGrantRecord,
  ResourceCollectionShareGrantRecord,
  ShareTargetRecord,
  ResourceTextHead,
} from "../types";

export type ResourceKindFilter = "all" | "image" | "video" | "table" | "file";
export type ResourceSourceFilter = "all" | "upload" | "bisque_import";
export type ResourceSharingFilter = "all" | "private" | "shared_by_me" | "shared_with_me" | "public";
export type ResourceStatusFilter = "active" | "deleted";
type ResourceViewMode = "cards" | "table";

export type ResourceUploadProgress = {
  id: string;
  fingerprint?: string | null;
  sessionId?: string | null;
  fileToken?: string | null;
  fileName: string;
  relativePath?: string | null;
  status: "queued" | "creating" | "uploading" | "verifying" | "completed" | "failed" | string;
  totalBytes: number;
  bytesVerified: number;
  error?: string | null;
};

export type ResourceUploadReselectionContext = {
  resumeFrom?: ResourceUploadProgress;
  uploadTargetCollection?: ResourceCollectionRecord;
};

export type ResourceCollectionSelectionRequest = {
  collectionType: "folder";
  name: string;
  resourceIds: string[];
};

export type ResourceCollectionAddSelectionRequest = {
  collectionId: string;
  resourceIds: string[];
};

export type ResourceShareGrantRequest = {
  granteeUserId?: string;
  granteeOrgId?: string;
  role: "read" | string;
};

type ResourceBrowserProps = {
  resources: ResourceRecord[];
  resourceCollections?: ResourceCollectionRecord[];
  resourceCollectionsLoading?: boolean;
  totalCount: number;
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  error: string | null;
  /** The list itself did not load, as opposed to something done to a file in it. */
  loadFailed?: boolean;
  /** The next part of the list did not load. Nothing asks for it again until the person does. */
  loadMoreFailed?: boolean;
  onDismissError?: () => void;
  query: string;
  kindFilter: ResourceKindFilter;
  sourceFilter: ResourceSourceFilter;
  sharingFilter?: ResourceSharingFilter;
  statusFilter?: ResourceStatusFilter;
  tagFilter?: string;
  deletingFileIds: Record<string, boolean>;
  restoringFileIds?: Record<string, boolean>;
  onQueryChange: (value: string) => void;
  onKindFilterChange: (value: ResourceKindFilter) => void;
  onSourceFilterChange: (value: ResourceSourceFilter) => void;
  onSharingFilterChange?: (value: ResourceSharingFilter) => void;
  onStatusFilterChange?: (value: ResourceStatusFilter) => void;
  onTagFilterChange?: (value: string) => void;
  onRefresh: () => void;
  onLoadMore: () => void;
  onUploadFiles?: (files: File[], context?: ResourceUploadReselectionContext) => void;
  uploading?: boolean;
  uploadProgress?: ResourceUploadProgress[];
  onDismissUploadProgress?: (item: ResourceUploadProgress) => void;
  onPauseUploadProgress?: (item: ResourceUploadProgress) => void;
  onCancelUploadProgress?: (item: ResourceUploadProgress) => void;
  onOpenResource: (resource: ResourceRecord) => void;
  onUseInChat: (resource: ResourceRecord) => void;
  onDeleteResource: (resource: ResourceRecord) => void;
  onRenameResource?: (resource: ResourceRecord, name: string) => Promise<void> | void;
  onRestoreResource?: (resource: ResourceRecord) => void;
  onRemoveResourceFromCollection?: (resource: ResourceRecord) => Promise<void> | void;
  onLoadResourceShareGrants?: (
    resource: ResourceRecord
  ) => Promise<ResourceShareGrantRecord[]> | ResourceShareGrantRecord[];
  onCreateResourceShareGrant?: (
    resource: ResourceRecord,
    request: ResourceShareGrantRequest
  ) => Promise<ResourceShareGrantRecord> | ResourceShareGrantRecord;
  onCreateBulkResourceShareGrants?: (
    resources: ResourceRecord[],
    request: ResourceShareGrantRequest
  ) => Promise<ResourceShareGrantRecord[]> | ResourceShareGrantRecord[];
  onCreateResourceCollectionShareGrants?: (
    collection: ResourceCollectionRecord,
    request: ResourceShareGrantRequest
  ) => Promise<ResourceShareGrantRecord[]> | ResourceShareGrantRecord[];
  /** Asks first. Resolves to whether they were moved, so what was picked stays picked when they were not. */
  onDeleteSelectedResources?: (resources: ResourceRecord[]) => Promise<boolean>;
  /** Resolves to whether they were restored. */
  onRestoreSelectedResources?: (resources: ResourceRecord[]) => Promise<boolean>;
  onRevokeResourceShareGrant?: (
    resource: ResourceRecord,
    grant: ResourceShareGrantRecord
  ) => Promise<ResourceShareGrantRecord> | ResourceShareGrantRecord;
  onCreateCollectionFromSelection?: (
    request: ResourceCollectionSelectionRequest
  ) => Promise<void> | void;
  onAddSelectionToCollection?: (
    request: ResourceCollectionAddSelectionRequest
  ) => Promise<void> | void;
  activeResourceCollection?: ResourceCollectionRecord | null;
  onOpenCollection?: (collection: ResourceCollectionRecord) => void;
  onRenameCollection?: (collection: ResourceCollectionRecord, name: string) => Promise<void> | void;
  onDeleteCollection?: (collection: ResourceCollectionRecord) => Promise<void> | void;
  onRestoreCollection?: (collection: ResourceCollectionRecord) => Promise<void> | void;
  restoringCollectionIds?: Record<string, boolean>;
  onClearActiveCollection?: () => void;
  thumbnailUrlFor: (resource: ResourceRecord) => string;
  downloadUrlFor?: (resource: ResourceRecord) => string;
  onSearchShareTargets?: (query: string) => Promise<ShareTargetRecord[]>;
  onLoadCollectionShareGrants?: (
    collection: ResourceCollectionRecord
  ) => Promise<ResourceCollectionShareGrantRecord[]>;
  onRevokeCollectionShareGrant?: (
    collection: ResourceCollectionRecord,
    grant: ResourceCollectionShareGrantRecord
  ) => Promise<ResourceCollectionShareGrantRecord>;
  collectionDownloadUrlFor?: (collection: ResourceCollectionRecord) => string;
  quickPeekFetch?: (fileId: string, maxBytes: number) => Promise<ResourceTextHead>;
  onPushResourceToBisque?: (resource: ResourceRecord) => Promise<void> | void;
  onPushCollectionToBisque?: (collection: ResourceCollectionRecord) => Promise<void> | void;
  zScrubThumbnail?: {
    sliceUrlFor: (fileId: string, z: number) => string;
    loadZCount: (fileId: string) => Promise<number>;
  };
  /** The frames that belong to the address of a thumbnail. */
  thumbnailFrames?: {
    urlFor: (thumbnailUrl: string, frame: number) => string;
    count: (thumbnailUrl: string) => Promise<number>;
  };
};

const kindFilters: Array<{ value: ResourceKindFilter; label: string }> = [
  { value: "all", label: "All" },
  { value: "image", label: "Images" },
  { value: "video", label: "Videos" },
  { value: "table", label: "Tables" },
  { value: "file", label: "Files" },
];

const sourceFilters: Array<{ value: ResourceSourceFilter; label: string }> = [
  { value: "all", label: "All sources" },
  { value: "upload", label: "Uploads" },
  { value: "bisque_import", label: "BisQue" },
];

const sharingFilters: Array<{ value: ResourceSharingFilter; label: string }> = [
  { value: "all", label: "All sharing" },
  { value: "private", label: "Private" },
  { value: "shared_by_me", label: "Shared by me" },
  { value: "shared_with_me", label: "Shared with me" },
  { value: "public", label: "Public" },
];

const statusFilters: Array<{ value: ResourceStatusFilter; label: string }> = [
  { value: "active", label: "Active" },
  { value: "deleted", label: "Deleted" },
];

const RESOURCE_SKELETON_COUNT = 8;
/** On a tile of a narrow phone two tags leave the first no room for a letter. */
const RESOURCE_TAGS_SHOWN = { desktop: 2, phone: 1 };

/** Tiles and folders share one grid, so they line up. Never fewer than two across: one tile the width of
 * the screen is a poster, not a list. */
const TILE_GRID =
  "grid grid-cols-[repeat(auto-fill,minmax(min(196px,calc(50%-(--spacing(2)))),1fr))] gap-4 max-md:gap-3";
const FOLDER_ROW =
  "h-auto min-h-14 w-full min-w-0 justify-start gap-3 rounded-card px-3 py-2 text-left font-normal";

/** The table drops its least useful columns as its own width runs out, not the window's, so a name keeps at
 * least 240 of it. */
const TABLE_COLUMN = {
  type: "w-28 @max-2xl:hidden",
  source: "w-24 @max-5xl:hidden",
  sharing: "w-32 @max-4xl:hidden",
  size: "w-24",
  added: "w-44 @max-lg:hidden",
} as const;
const RESOURCE_TABLE_VIRTUALIZATION_THRESHOLD = 80;
/** `--control-lg`, which counts the line under the row. */
const RESOURCE_TABLE_ROW_HEIGHT = 44;
const RESOURCE_TABLE_OVERSCAN_ROWS = 8;
const RESOURCE_TABLE_FALLBACK_VIEWPORT_ROWS = 12;
const RESOURCE_VIEW_MODE_STORAGE_KEY = "bisque.resources.view_mode";
const RESOURCE_DRAG_ID_MIME = "application/x-bisque-resource-id";
const RESOURCE_DRAG_IDS_MIME = "application/x-bisque-resource-ids";

const isResourceViewMode = (value: string | null): value is ResourceViewMode =>
  value === "cards" || value === "table";

const readStoredResourceViewMode = (): ResourceViewMode => {
  try {
    const value = globalThis.localStorage?.getItem(RESOURCE_VIEW_MODE_STORAGE_KEY) ?? null;
    return isResourceViewMode(value) ? value : "cards";
  } catch {
    return "cards";
  }
};

const persistResourceViewMode = (value: ResourceViewMode): void => {
  try {
    globalThis.localStorage?.setItem(RESOURCE_VIEW_MODE_STORAGE_KEY, value);
  } catch {
    // Storage access can fail in private browsing or restricted test environments.
  }
};

const parseDraggedResourceIds = (value: string): string[] => {
  if (!value) {
    return [];
  }
  try {
    const parsed = JSON.parse(value);
    if (!Array.isArray(parsed)) {
      return [];
    }
    const seen = new Set<string>();
    const ids: string[] = [];
    parsed.forEach((item) => {
      const id = String(item ?? "").trim();
      if (id && !seen.has(id)) {
        seen.add(id);
        ids.push(id);
      }
    });
    return ids;
  } catch {
    return [];
  }
};

// What a search found is said in weight, not in colour: the brass wash is kept for marks people make in
// their own text.
const markMatches = (
  text: string,
  ranges: ReadonlyArray<{ start: number; end: number }>,
  from = 0
): ReactNode => {
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const range of ranges) {
    const start = Math.max(cursor, range.start - from);
    const end = Math.min(text.length, range.end - from);
    if (end <= start) {
      continue;
    }
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    parts.push(
      <mark key={start} data-slot="name-match" className="bg-transparent font-semibold text-inherit">
        {text.slice(start, end)}
      </mark>
    );
    cursor = end;
  }
  if (parts.length === 0) {
    return text;
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
};

// The visible name of a file, on one line. A file name is cut in the middle, because files differ at the
// end. Text pasted into a chat has a machine-stamped name that says nothing, so it shows its own first words
// instead, read through the same bounded, deduplicated preview cache as the tiles; until they arrive, or
// when none can be used, the file name stands. The real name stays in the `title` and in Rename. The
// server searches the real name, not the derived one.
function ResourceName({
  resource,
  query,
  fetchHead,
  className,
}: {
  resource: ResourceRecord;
  query: string;
  fetchHead?: (fileId: string, maxBytes: number) => Promise<ResourceTextHead>;
  className?: string;
}) {
  const realName = resourceDisplayName(resource);
  const isPasted = isPastedTextName(realName);
  const [derivedTitle, setDerivedTitle] = useState<string | null>(() => {
    if (!isPasted) {
      return null;
    }
    const cached = getCachedResourcePreview(resource.file_id);
    return cached ? derivePastedTitle(cached.text) : null;
  });
  useEffect(() => {
    if (!isPasted || derivedTitle !== null || !fetchHead) {
      return;
    }
    let cancelled = false;
    getResourcePreview(resource.file_id, fetchHead)
      .then((head) => {
        if (!cancelled) {
          setDerivedTitle(derivePastedTitle(head.text));
        }
      })
      .catch(() => {
        // Head unavailable: the filename fallback is already on screen.
      });
    return () => {
      cancelled = true;
    };
  }, [isPasted, derivedTitle, fetchHead, resource.file_id]);
  const name = derivedTitle ?? realName;
  const matches = findQueryMatches(name, query);
  return (
    <span data-slot="resource-name" title={realName} className={cn("block min-w-0 overflow-hidden", className)}>
      {derivedTitle ? (
        <span dir="auto" className="block truncate text-left">
          {markMatches(name, matches)}
        </span>
      ) : (
        <MiddleTruncate
          tail={resourceNameTail(name)}
          renderPart={(text, from) => markMatches(text, matches, from)}
        >
          {name}
        </MiddleTruncate>
      )}
    </span>
  );
}

const resourceKindLabel = (kind: string): string => {
  const normalized = String(kind || "").toLowerCase();
  if (!normalized) {
    return "File";
  }
  return normalized[0].toUpperCase() + normalized.slice(1);
};

const resourceTypeLabel = (resource: ResourceRecord): string => {
  const kind = String(resource.resource_kind || "").toLowerCase();
  if (kind === "image" || kind === "video" || kind === "table") {
    return resourceKindLabel(kind);
  }
  return fileTypeLabel(resource.original_name) ?? resourceKindLabel(resource.resource_kind);
};

const sourceLabel = (value: string): string => {
  if (value === "bisque_import") {
    return "BisQue";
  }
  if (value === "upload") {
    return "Upload";
  }
  return value || "Source";
};

const uploadProgressStatusLabel = (value: string): string => {
  switch (String(value || "").toLowerCase()) {
    case "queued":
      return "Queued";
    case "creating":
      return "Preparing";
    case "verifying":
      return "Verifying";
    case "paused":
      return "Paused";
    case "completed":
      return "Completed";
    case "needs_file":
      return "Ready to resume";
    case "failed":
      return "Failed";
    case "canceled":
      return "Canceled";
    case "uploading":
    default:
      return "Uploading";
  }
};

const uploadProgressRecoveryLabel = (value: string): string | null => {
  const normalized = String(value || "").toLowerCase();
  if (normalized === "needs_file" || normalized === "paused") {
    return "Resume";
  }
  if (normalized === "failed") {
    return "Try again";
  }
  return null;
};

const uploadProgressErrorLabel = (value: string | null | undefined): string | null => {
  const text = String(value ?? "").trim();
  if (!text) {
    return null;
  }
  if (/request failed with status (404|410)/i.test(text)) {
    return "This upload expired. Start it again.";
  }
  return readResourceError(text).message ?? "It stopped before it finished.";
};

const isExpiredUploadProgress = (item: ResourceUploadProgress): boolean =>
  String(item.status || "").toLowerCase() === "failed" &&
  uploadProgressErrorLabel(item.error) === "This upload expired. Start it again.";

const canDismissUploadProgress = (value: string): boolean => {
  const normalized = String(value || "").toLowerCase();
  return normalized === "failed" || normalized === "needs_file" || normalized === "canceled";
};

const canCancelUploadProgress = (item: ResourceUploadProgress): boolean => {
  const status = String(item.status || "").toLowerCase();
  // One that waits for others has no session yet, and never gets one after Cancel.
  return (
    status === "queued" ||
    (Boolean(item.sessionId) && status !== "completed" && status !== "canceled")
  );
};

/** Once everything has been sent, there is nothing left to pause. */
const canPauseUploadProgress = (item: ResourceUploadProgress): boolean => {
  const status = String(item.status || "").toLowerCase();
  return Boolean(item.sessionId) && ["queued", "creating", "uploading"].includes(status);
};

const normalizeUploadRelativePath = (value: unknown): string | null => {
  const path = String(value ?? "")
    .replace(/\\/g, "/")
    .split("/")
    .map((segment) => segment.trim())
    .filter((segment) => segment.length > 0 && segment !== "." && segment !== "..")
    .join("/");
  return path.length > 0 ? path : null;
};

type ParsedUploadFingerprint = {
  identityName: string;
  sizeBytes: number;
  lastModified: number;
  contentType: string;
};

const parseUploadFingerprint = (value: unknown): ParsedUploadFingerprint | null => {
  const text = String(value ?? "").trim();
  if (!text) {
    return null;
  }
  const segments = text.split(":");
  if (/^[a-f0-9]{64}$/i.test(segments[segments.length - 1] ?? "")) {
    segments.pop();
  }
  if (segments.length < 4) {
    return null;
  }
  const contentType = String(segments.pop() ?? "").trim();
  const lastModified = Number(segments.pop());
  const sizeBytes = Number(segments.pop());
  const identityName = segments.join(":").trim();
  if (!identityName || !contentType || !Number.isFinite(sizeBytes) || !Number.isFinite(lastModified)) {
    return null;
  }
  return {
    identityName,
    sizeBytes: Math.max(0, Math.floor(sizeBytes)),
    lastModified: Math.max(0, Math.floor(lastModified)),
    contentType,
  };
};

/** Whether the upload is a whole store, which has the name of its folder. */
const isBundleUpload = (item: ResourceUploadProgress): boolean =>
  Boolean(item.relativePath) && bundleRootForRelativePath(item.relativePath ?? "") === item.relativePath;

const fileMatchesUploadProgress = (file: File, item: ResourceUploadProgress): boolean => {
  if (isBundleUpload(item)) {
    return bundleRootForRelativePath(file.webkitRelativePath) === item.relativePath;
  }
  const parsedFingerprint = parseUploadFingerprint(item.fingerprint);
  if (parsedFingerprint) {
    const selectedIdentity =
      normalizeUploadRelativePath((file as File & { webkitRelativePath?: string }).webkitRelativePath) ??
      (file.name || "upload.bin");
    if (selectedIdentity !== parsedFingerprint.identityName) {
      return false;
    }
    if (file.size !== parsedFingerprint.sizeBytes) {
      return false;
    }
    if (Math.max(0, Math.floor(Number(file.lastModified) || 0)) !== parsedFingerprint.lastModified) {
      return false;
    }
    if ((file.type || "application/octet-stream") !== parsedFingerprint.contentType) {
      return false;
    }
  }
  const expectedName = item.fileName.trim();
  if (expectedName && (file.name || "upload.bin") !== expectedName) {
    return false;
  }
  const expectedBytes = Math.max(0, Math.floor(Number(item.totalBytes) || 0));
  if (expectedBytes > 0 && file.size !== expectedBytes) {
    return false;
  }
  const expectedPath = normalizeUploadRelativePath(item.relativePath);
  if (!expectedPath) {
    return true;
  }
  const selectedPath = normalizeUploadRelativePath(
    (file as File & { webkitRelativePath?: string }).webkitRelativePath
  );
  return selectedPath === expectedPath;
};

/** Who else can read a file, in a few words. Null while it is private. */
const resourceSharingLabel = (resource: ResourceRecord): string | null => {
  const summary = resource.share_summary;
  if (!summary) {
    return null;
  }
  const status = String(summary.share_status || "").toLowerCase();
  const grantCount = Math.max(0, Math.floor(Number(summary.active_grant_count) || 0));
  if (status === "shared_by_me") {
    return grantCount > 0 ? `Shared with ${grantCount.toLocaleString()}` : "Shared by me";
  }
  if (status === "shared_with_me") {
    return "Shared with me";
  }
  if (status === "public") {
    return "Public";
  }
  return null;
};

const resourceLifecycleStatus = (resource: ResourceRecord): ResourceStatusFilter =>
  String(resource.status || "").toLowerCase() === "deleted" ? "deleted" : "active";

const isDeletedResource = (resource: ResourceRecord): boolean =>
  resourceLifecycleStatus(resource) === "deleted";

const normalizeResourceTags = (tags: readonly unknown[] | undefined): string[] => {
  const seen = new Set<string>();
  const result: string[] = [];
  tags?.forEach((tag) => {
    const trimmed = String(tag ?? "").trim();
    if (!trimmed || seen.has(trimmed)) {
      return;
    }
    seen.add(trimmed);
    result.push(trimmed);
  });
  return result;
};

const iconForResource = (resource: ResourceRecord) => {
  switch (String(resource.resource_kind || "").toLowerCase()) {
    case "image":
      return ImageIcon;
    case "video":
      return Film;
    case "table":
      return Table2;
  }
  if (isSourceCodeName(resource.original_name)) {
    return MeridianSourceFileIcon;
  }
  if (String(resource.resource_kind || "").toLowerCase() === "document") {
    return FileText;
  }
  return MeridianFileIcon;
};

const isVideoResource = (resource: ResourceRecord): boolean =>
  String(resource.resource_kind || "").toLowerCase() === "video" ||
  String(resource.content_type || "").toLowerCase().startsWith("video/");

const THUMBNAIL_FAILURE_RETRY_DELAY_MS = 1_000;
const THUMBNAIL_FAILURE_RETRY_LIMIT = 2;

const thumbnailFailureKey = (resource: ResourceRecord, resolvedThumbnailUrl: string): string =>
  `${String(resource.sha256 || "").trim()}\u0000${resolvedThumbnailUrl}`;

const shouldRequestThumbnail = (
  resource: ResourceRecord,
  resolvedThumbnailUrl: string,
  failedThumbnailKeys: Record<string, true>
): boolean => {
  if (failedThumbnailKeys[thumbnailFailureKey(resource, resolvedThumbnailUrl)]) {
    return false;
  }
  return resource.has_thumbnail === true && resolvedThumbnailUrl !== "";
};

export function ResourceBrowser({
  resources,
  resourceCollections = [],
  resourceCollectionsLoading = false,
  totalCount,
  loading,
  loadingMore,
  hasMore,
  error,
  loadFailed = false,
  loadMoreFailed = false,
  onDismissError,
  query,
  kindFilter,
  sourceFilter,
  sharingFilter = "all",
  statusFilter = "active",
  tagFilter = "",
  deletingFileIds,
  restoringFileIds = {},
  onQueryChange,
  onKindFilterChange,
  onSourceFilterChange,
  onSharingFilterChange,
  onStatusFilterChange,
  onTagFilterChange,
  onRefresh,
  onLoadMore,
  onUploadFiles,
  uploading = false,
  uploadProgress = [],
  onDismissUploadProgress,
  onPauseUploadProgress,
  onCancelUploadProgress,
  onOpenResource,
  onUseInChat,
  onDeleteResource,
  onRenameResource,
  onRestoreResource,
  onRemoveResourceFromCollection,
  onLoadResourceShareGrants,
  onCreateResourceShareGrant,
  onCreateBulkResourceShareGrants,
  onCreateResourceCollectionShareGrants,
  onDeleteSelectedResources,
  onRestoreSelectedResources,
  onRevokeResourceShareGrant,
  onSearchShareTargets,
  onLoadCollectionShareGrants,
  onRevokeCollectionShareGrant,
  onCreateCollectionFromSelection,
  onAddSelectionToCollection,
  activeResourceCollection = null,
  onOpenCollection,
  onRenameCollection,
  onDeleteCollection,
  onRestoreCollection,
  restoringCollectionIds = {},
  onClearActiveCollection,
  thumbnailUrlFor,
  zScrubThumbnail,
  thumbnailFrames,
  downloadUrlFor,
  collectionDownloadUrlFor,
  quickPeekFetch,
  onPushResourceToBisque,
  onPushCollectionToBisque,
}: ResourceBrowserProps) {
  const isPhone = usePhoneForm();
  const lensPreferences = useWhole(preferences);
  // Below 1080 the sidebar can leave under 400 for the bar, too little for four actions in words.
  const compactActions = useBreakpoint(1080);
  const screenRef = useRef<HTMLElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const filtersTriggerRef = useRef<HTMLButtonElement | null>(null);
  const newMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const activeFolderButtonRef = useRef<HTMLButtonElement | null>(null);
  const folderButtonRefs = useRef(new Map<string, HTMLButtonElement>());
  const pendingFolderFocusRef = useRef<{
    destinationId: string;
    departedId?: string;
    source: HTMLButtonElement;
  } | null>(null);
  const activeFolderId = activeResourceCollection?.collection_id ?? "";
  useLayoutEffect(() => {
    const pending = pendingFolderFocusRef.current;
    pendingFolderFocusRef.current = null;
    if (!pending || pending.destinationId !== activeFolderId) {
      return;
    }
    // Only for focus that this step lost. A folder that opens by itself, or a list that comes in later,
    // leaves the keyboard where it is.
    const focused = document.activeElement;
    if (focused !== pending.source && focused !== document.body) {
      return;
    }
    const departed = pending.departedId ? folderButtonRefs.current.get(pending.departedId) : null;
    (departed ?? activeFolderButtonRef.current ?? searchInputRef.current)?.focus();
  }, [activeFolderId]);
  // Much of what you press here goes away for it: a tag, Try again, a file in a list that comes in anew. This
  // is what has the keyboard, and the file it belongs to.
  const heldRef = useRef<{ element: Element; fileId: string } | null>(null);
  const awaitedFileIdRef = useRef("");
  /** The file a menu, a dialog or a sheet was opened on. By the time it closes the file can be another element. */
  const openedOnFileIdRef = useRef("");
  const focusFile = useCallback((fileId: string): void => {
    const file = Array.from(
      screenRef.current?.querySelectorAll<HTMLElement>("[data-file-id][tabindex]") ?? []
    ).find((element) => element.dataset.fileId === fileId);
    awaitedFileIdRef.current = file ? "" : fileId;
    // After a click the list stays where it is. The keyboard has to see where it went.
    (file ?? screenRef.current)?.focus({ preventScroll: !focusCameFromKeyboard() });
  }, []);
  const returnToFile = (event: Event): void => {
    const fileId = openedOnFileIdRef.current;
    openedOnFileIdRef.current = "";
    if (fileId) {
      event.preventDefault();
      focusFile(fileId);
    }
  };
  useLayoutEffect(() => {
    const held = heldRef.current;
    const focused = document.activeElement;
    if (held && !held.element.isConnected) {
      heldRef.current = null;
      if (focused === document.body) {
        focusFile(held.fileId);
        // Only a list that comes in anew brings it back. A long table lets go of a row that you scrolled
        // away from, and must not scroll back to it.
        if (!loading) {
          awaitedFileIdRef.current = "";
        }
      }
    } else if (awaitedFileIdRef.current && !loading) {
      // The list is in. It goes to the file only if nothing else was given the keyboard meanwhile.
      if (focused === document.body || focused === screenRef.current) {
        focusFile(awaitedFileIdRef.current);
      }
      awaitedFileIdRef.current = "";
    }
  });
  const [resourceFiltersOpen, setResourceFiltersOpen] = useState(false);
  const [expiredUploadDetailsOpen, setExpiredUploadDetailsOpen] = useState(false);
  const [resourceViewMode, setResourceViewMode] = useState<ResourceViewMode>(
    readStoredResourceViewMode
  );
  const [failedThumbnailKeys, setFailedThumbnailKeys] = useState<Record<string, true>>({});
  const thumbnailRetryAttemptsRef = useRef<Map<string, number>>(new Map());
  /** How to stop each retry that is on its way. */
  const thumbnailRetriesRef = useRef<Map<string, () => void>>(new Map());
  const markThumbnailFailed = useCallback(function fail(failureKey: string, thumbnailUrl: string) {
    setFailedThumbnailKeys((previous) => ({ ...previous, [failureKey]: true }));
    const retries = thumbnailRetriesRef.current;
    const attempts = thumbnailRetryAttemptsRef.current.get(failureKey) ?? 0;
    if (attempts >= THUMBNAIL_FAILURE_RETRY_LIMIT || retries.has(failureKey)) {
      return;
    }
    thumbnailRetryAttemptsRef.current.set(failureKey, attempts + 1);
    const timer = setTimeout(() => {
      // Out of sight. What stands in its place stays until the picture has come.
      const picture = new Image();
      picture.onload = () => {
        retries.delete(failureKey);
        setFailedThumbnailKeys((previous) => {
          const next = { ...previous };
          delete next[failureKey];
          return next;
        });
      };
      picture.onerror = () => {
        retries.delete(failureKey);
        fail(failureKey, thumbnailUrl);
      };
      retries.set(failureKey, () => {
        picture.onload = null;
        picture.onerror = null;
      });
      picture.src = thumbnailUrl;
    }, THUMBNAIL_FAILURE_RETRY_DELAY_MS);
    retries.set(failureKey, () => clearTimeout(timer));
  }, []);
  useEffect(() => {
    const retries = thumbnailRetriesRef.current;
    return () => {
      for (const stop of retries.values()) {
        stop();
      }
      retries.clear();
    };
  }, []);
  const [selectedResourceIds, setSelectedResourceIds] = useState<Record<string, true>>({});
  const [selectionAnchorResourceId, setSelectionAnchorResourceId] = useState("");
  const [newFolderDialogOpen, setNewFolderDialogOpen] = useState(false);
  const [newFolderName, setNewFolderName] = useState("");
  const [newFolderSaving, setNewFolderSaving] = useState(false);
  const [newFolderError, setNewFolderError] = useState<string | null>(null);
  const [organizingSelection, setOrganizingSelection] = useState(false);
  // The file itself, not its id: the list comes in anew after every change to who can read it.
  const [shareSheetResource, setShareSheetResource] = useState<ResourceRecord | null>(null);
  const [shareGrantsByResourceId, setShareGrantsByResourceId] = useState<
    Record<string, ResourceShareGrantRecord[]>
  >({});
  const [shareGrantsLoading, setShareGrantsLoading] = useState(false);
  const [shareGrantsError, setShareGrantsError] = useState<string | null>(null);
  const [shareGrantsUnknown, setShareGrantsUnknown] = useState(false);
  // Someone else’s file. Only its owner is told who can read it.
  const [shareGrantsWithheld, setShareGrantsWithheld] = useState(false);
  const shareGrantsRequestRef = useRef(0);
  const [shareGrantee, setShareGrantee] = useState<ResourceGrantee>(NO_GRANTEE);
  const [shareSaving, setShareSaving] = useState(false);
  const [shareRevokingById, setShareRevokingById] = useState<Record<string, true>>({});
  const [bulkShareOpen, setBulkShareOpen] = useState(false);
  const [bulkShareGrantee, setBulkShareGrantee] = useState<ResourceGrantee>(NO_GRANTEE);
  const [bulkShareSaving, setBulkShareSaving] = useState(false);
  const [bulkShareError, setBulkShareError] = useState<string | null>(null);
  const [collectionShareTarget, setCollectionShareTarget] =
    useState<ResourceCollectionRecord | null>(null);
  const [collectionShareGrantee, setCollectionShareGrantee] =
    useState<ResourceGrantee>(NO_GRANTEE);
  const [collectionShareSaving, setCollectionShareSaving] = useState(false);
  const [collectionShareError, setCollectionShareError] = useState<string | null>(null);
  const [renameTarget, setRenameTarget] = useState<
    | { kind: "resource"; resource: ResourceRecord }
    | { kind: "collection"; collection: ResourceCollectionRecord }
    | null
  >(null);
  const [renameInput, setRenameInput] = useState("");
  const [renameSaving, setRenameSaving] = useState(false);
  const [renameError, setRenameError] = useState<string | null>(null);
  const [removingFromCollectionIds, setRemovingFromCollectionIds] = useState<Record<string, true>>(
    {}
  );
  const [deletingCollectionIds, setDeletingCollectionIds] = useState<Record<string, true>>({});
  const [restoringSelection, setRestoringSelection] = useState(false);
  const [draggedResourceId, setDraggedResourceId] = useState("");
  const [fileDropTargetId, setFileDropTargetId] = useState("");
  // The first row in view and how many fit, in whole rows, so scrolling renders once a row and not once
  // a pixel.
  const [tableWindow, setTableWindow] = useState({ firstRow: 0, rows: 0 });
  const selectionBarRef = useRef<HTMLDivElement | null>(null);
  const loadMoreRef = useRef<HTMLDivElement | null>(null);
  const tableRef = useRef<HTMLDivElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const folderUploadInputRef = useRef<HTMLInputElement | null>(null);
  const pendingUploadReselectionRef = useRef<ResourceUploadProgress | null>(null);
  const [uploadReselectionError, setUploadReselectionError] = useState<string | null>(null);
  const cardResources = useMemo(() => resources, [resources]);
  // Date section eyebrows for the card grid: browsing is date-ordered, so the
  // grid gets the sidebar history's calendar groups. Suppressed while a search
  // query is active (results are a flat answer, not a timeline) and when
  // everything falls in one bucket (a lone "Today" over the whole grid labels
  // nothing). The table keeps its own date column instead.
  const resourceGridEntries = useMemo<
    Array<{ kind: "label"; label: string } | { kind: "resource"; resource: ResourceRecord }>
  >(() => {
    const flat = cardResources.map((resource) => ({
      kind: "resource" as const,
      resource,
    }));
    if (query.trim()) {
      return flat;
    }
    const sections = groupResourcesByDateSection(cardResources);
    if (sections.length < 2) {
      return flat;
    }
    return sections.flatMap((section) => [
      { kind: "label" as const, label: section.label },
      ...section.items.map((resource) => ({
        kind: "resource" as const,
        resource,
      })),
    ]);
  }, [cardResources, query]);
  const effectiveResourceViewMode: ResourceViewMode =
    isPhone && resourceViewMode === "table" ? "cards" : resourceViewMode;
  const tableVirtualized =
    effectiveResourceViewMode === "table" &&
    cardResources.length > RESOURCE_TABLE_VIRTUALIZATION_THRESHOLD;
  const tableVisibleRowCount = tableVirtualized
    ? Math.min(
        cardResources.length,
        Math.max(RESOURCE_TABLE_FALLBACK_VIEWPORT_ROWS, tableWindow.rows) +
          RESOURCE_TABLE_OVERSCAN_ROWS * 2
      )
    : cardResources.length;
  const tableStartIndex = tableVirtualized
    ? Math.min(
        Math.max(0, cardResources.length - tableVisibleRowCount),
        Math.max(
          0,
          tableWindow.firstRow - RESOURCE_TABLE_OVERSCAN_ROWS
        )
      )
    : 0;
  const tableEndIndex = tableVirtualized
    ? Math.min(cardResources.length, tableStartIndex + tableVisibleRowCount)
    : cardResources.length;
  const tableResources = tableVirtualized
    ? cardResources.slice(tableStartIndex, tableEndIndex)
    : cardResources;
  const tableTopSpacerHeight = tableVirtualized
    ? tableStartIndex * RESOURCE_TABLE_ROW_HEIGHT
    : 0;
  const tableBottomSpacerHeight = tableVirtualized
    ? Math.max(0, (cardResources.length - tableEndIndex) * RESOURCE_TABLE_ROW_HEIGHT)
    : 0;
  // Duplicate awareness over the loaded page: identical content = same
  // sha256 + size. Deliberately pagination-blind (a server-side count is the
  // follow-up); empty checksums (bisque imports, bundles) never group.
  const duplicateShaCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const resource of cardResources) {
      const sha = String(resource.sha256 ?? "").trim().toLowerCase();
      if (!sha || resource.status === "deleted") {
        continue;
      }
      const key = `${sha}:${resource.size_bytes ?? 0}`;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return counts;
  }, [cardResources]);
  const duplicateCountFor = (resource: ResourceRecord): number => {
    const sha = String(resource.sha256 ?? "").trim().toLowerCase();
    if (!sha) {
      return 0;
    }
    return duplicateShaCounts.get(`${sha}:${resource.size_bytes ?? 0}`) ?? 0;
  };

  const selectedResourcesInOrder = useMemo(
    () =>
      cardResources.filter((resource) => selectedResourceIds[resource.file_id]),
    [cardResources, selectedResourceIds]
  );
  const selectedResourceIdsInOrder = useMemo(
    () => selectedResourcesInOrder.map((resource) => resource.file_id),
    [selectedResourcesInOrder]
  );
  const availableFolderCollections = useMemo(
    () =>
      resourceCollections.filter(
        (collection) =>
          String(collection.status || "").toLowerCase() !== "deleted" &&
          String(collection.collection_type || "").toLowerCase() === "folder"
      ),
    [resourceCollections]
  );
  const deletedFolderCollections = useMemo(
    () =>
      resourceCollections.filter(
        (collection) =>
          String(collection.status || "").toLowerCase() === "deleted" &&
          String(collection.collection_type || "").toLowerCase() === "folder"
      ),
    [resourceCollections]
  );
  // Nested browsing: the strip shows roots at the top level and children of
  // the open folder inside it. A child whose parent is not in the loaded list
  // (200-cap / filter scoping) surfaces at root rather than vanishing.
  const loadedCollectionIds = useMemo(
    () => new Set(resourceCollections.map((collection) => collection.collection_id)),
    [resourceCollections]
  );
  const visibleFolderCollections = useMemo(() => {
    const activeId = activeResourceCollection?.collection_id ?? "";
    return availableFolderCollections.filter((collection) => {
      const parentId = String(collection.parent_collection_id ?? "").trim();
      if (activeId) {
        return parentId === activeId;
      }
      return parentId === "" || !loadedCollectionIds.has(parentId);
    });
  }, [availableFolderCollections, activeResourceCollection, loadedCollectionIds]);
  const safeTotalCount = Math.max(0, Math.floor(Number(totalCount) || 0));
  const visibleCount = cardResources.length;
  const activeCollectionName = String(activeResourceCollection?.name ?? "").trim();
  const activeFolderName = activeCollectionName || "Untitled folder";
  const activeParentCollectionId = String(activeResourceCollection?.parent_collection_id ?? "").trim();
  const activeParentCollection = useMemo(
    () =>
      activeParentCollectionId
        ? (resourceCollections.find(
            (collection) => collection.collection_id === activeParentCollectionId
          ) ?? null)
        : null,
    [activeParentCollectionId, resourceCollections]
  );
  const activeParentCollectionName = String(activeParentCollection?.name ?? "").trim();
  const activeFolderNavigationLabel =
    activeParentCollection && onOpenCollection
      ? `Go up from folder ${activeFolderName}`
      : `Leave folder ${activeFolderName}`;
  const canNavigateFromActiveFolder = Boolean(
    (activeParentCollection && onOpenCollection) || onClearActiveCollection
  );
  const activeTagFilter = tagFilter.trim();
  const trimmedQuery = query.trim();
  const activeFilterCount =
    Number(kindFilter !== "all") +
    Number(sourceFilter !== "all") +
    Number(sharingFilter !== "all") +
    Number(statusFilter !== "active") +
    Number(activeTagFilter.length > 0);
  // Nothing is said while there is nothing to count: the screen itself says why.
  const itemCount = loading ? 0 : Math.max(safeTotalCount, visibleCount);
  const countLabel = itemCount > 0 ? plural(itemCount, "item") : undefined;
  const visibleUploadProgress = uploadProgress.filter(
    (item) => item.status !== "completed" && item.status !== "canceled"
  );
  const expiredUploadProgress = visibleUploadProgress.filter(isExpiredUploadProgress);
  const shouldCollapseExpiredUploads = expiredUploadProgress.length > 1;
  const renderedUploadProgress =
    shouldCollapseExpiredUploads && !expiredUploadDetailsOpen
      ? visibleUploadProgress.filter((item) => !isExpiredUploadProgress(item))
      : visibleUploadProgress;
  // Noted while it is open. By the time the keyboard moves back, these are gone.
  const dialogFileId =
    shareSheetResource?.file_id ??
    (renameTarget?.kind === "resource" ? renameTarget.resource.file_id : "");
  useEffect(() => {
    if (dialogFileId) {
      openedOnFileIdRef.current = dialogFileId;
    }
  }, [dialogFileId]);
  const renameTargetName =
    renameTarget?.kind === "resource"
      ? resourceDisplayName(renameTarget.resource)
      : renameTarget?.kind === "collection"
        ? renameTarget.collection.name
        : "";
  const trimmedRenameInput = renameInput.trim();
  const shareSheetGrants = shareSheetResource
    ? (shareGrantsByResourceId[shareSheetResource.file_id] ?? [])
    : [];
  const isDeletedResourceView = statusFilter === "deleted";
  const canUseSharing = Boolean(
    onLoadResourceShareGrants && onCreateResourceShareGrant && onRevokeResourceShareGrant
  );
  const canUseBulkShare =
    !isDeletedResourceView && Boolean(onCreateBulkResourceShareGrants || onCreateResourceShareGrant);
  const canUseBulkFolderMove = !isDeletedResourceView && Boolean(onAddSelectionToCollection);
  const selectionEnabled = Boolean(
    isDeletedResourceView
      ? onRestoreSelectedResources
      : onAddSelectionToCollection ||
          onDeleteSelectedResources ||
          onCreateBulkResourceShareGrants ||
          onCreateResourceShareGrant
  );
  const selectedResourceCount = selectedResourceIdsInOrder.length;
  const deletingSelection = selectedResourceIdsInOrder.some((fileId) => deletingFileIds[fileId]);
  const trimmedNewFolderName = newFolderName.trim();
  const canGrantShare =
    Boolean(onCreateResourceShareGrant) &&
    Boolean(shareSheetResource) &&
    hasGrantee(shareGrantee) &&
    !shareSaving;
  const canGrantBulkShare =
    canUseBulkShare && selectedResourceCount > 0 && hasGrantee(bulkShareGrantee) && !bulkShareSaving;
  const canGrantCollectionShare =
    Boolean(onCreateResourceCollectionShareGrants) &&
    Boolean(collectionShareTarget) &&
    hasGrantee(collectionShareGrantee) &&
    !collectionShareSaving;
  const canSaveRename =
    Boolean(renameTarget) &&
    trimmedRenameInput.length > 0 &&
    trimmedRenameInput !== renameTargetName &&
    !renameSaving;
  const canDeleteSelectedResources =
    Boolean(onDeleteSelectedResources) &&
    !isDeletedResourceView &&
    selectedResourceCount > 0 &&
    !deletingSelection &&
    !organizingSelection;
  const canRestoreSelectedResources =
    Boolean(onRestoreSelectedResources) &&
    isDeletedResourceView &&
    selectedResourceCount > 0 &&
    !restoringSelection &&
    !organizingSelection;
  const canCreateEmptyFolder =
    Boolean(onCreateCollectionFromSelection) &&
    trimmedNewFolderName.length > 0 &&
    !newFolderSaving;
  const canShowBulkMoveToFolder =
    canUseBulkFolderMove && (resourceCollectionsLoading || availableFolderCollections.length > 0);
  const canMoveSelectionToFolder =
    canUseBulkFolderMove &&
    selectedResourceCount > 0 &&
    availableFolderCollections.length > 0 &&
    !resourceCollectionsLoading &&
    !organizingSelection;

  const resetTableScroll = (): void => {
    setTableWindow((current) => ({ ...current, firstRow: 0 }));
    if (screenRef.current) {
      screenRef.current.scrollTop = 0;
    }
  };

  const requestUploadReselection = (item: ResourceUploadProgress): void => {
    pendingUploadReselectionRef.current = item;
    setUploadReselectionError(null);
    if (item.relativePath) {
      folderUploadInputRef.current?.click();
      return;
    }
    uploadInputRef.current?.click();
  };

  const handleUploadInputSelection = (files: File[]): void => {
    const resumeFrom = pendingUploadReselectionRef.current;
    pendingUploadReselectionRef.current = null;
    if (files.length === 0) {
      return;
    }
    // Same funnel as drops: junk filtering, nested-zarr re-rooting, cap with
    // truncated-bundle withholding. An upload that goes on needs it as well: it
    // only matches the one that stopped if it has the same files.
    const normalized = normalizePickedFiles(files);
    const message = summarizeDropIssues(normalized);
    if (!resumeFrom) {
      setUploadReselectionError(message);
      if (normalized.files.length > 0) {
        onUploadFiles?.(normalized.files);
      }
      return;
    }
    const matchingFile =
      normalized.files.find((file) => fileMatchesUploadProgress(file, resumeFrom)) ?? null;
    if (!matchingFile) {
      setUploadReselectionError(
        `That isn’t the same ${isBundleUpload(resumeFrom) ? "folder" : "file"}. Choose “${resumeFrom.fileName}” to continue this upload.`
      );
      return;
    }
    setUploadReselectionError(message);
    onUploadFiles?.(resumeFrom.relativePath ? normalized.files : [matchingFile], { resumeFrom });
  };

  const isExternalFileDrag = (event: DragEvent<HTMLElement>): boolean => {
    if (draggedResourceId) {
      return false;
    }
    // isOsFileDrag also rejects in-page image/link drags, which carry "Files"
    // alongside text/html or text/uri-list.
    return isOsFileDrag(event.dataTransfer);
  };

  const uploadDroppedFiles = (
    event: DragEvent<HTMLElement>,
    collection?: ResourceCollectionRecord | null
  ): boolean => {
    if (!onUploadFiles || !isExternalFileDrag(event)) {
      return false;
    }
    event.preventDefault();
    event.stopPropagation();
    // Entries are only readable during the drop dispatch — snapshot before the
    // async directory walk. Dropped folders traverse recursively and their
    // files carry synthesized relative paths, so zarr stores bundle and plain
    // folders get filed as folders upstream.
    const payload = snapshotDropPayload(event.dataTransfer);
    setFileDropTargetId("");
    setUploadReselectionError(null);
    void collectDroppedFiles(payload).then((dropped) => {
      const message = summarizeDropIssues(dropped);
      if (message) {
        setUploadReselectionError(message);
      }
      if (dropped.files.length === 0) {
        return;
      }
      onUploadFiles(
        dropped.files,
        collection ? { uploadTargetCollection: collection } : undefined
      );
    });
    return true;
  };

  const handleExternalFileDragOver = (
    event: DragEvent<HTMLElement>,
    targetId: string
  ): boolean => {
    if (!onUploadFiles || !isExternalFileDrag(event)) {
      return false;
    }
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    setFileDropTargetId(targetId);
    return true;
  };

  useEffect(() => {
    persistResourceViewMode(resourceViewMode);
  }, [resourceViewMode]);

  useEffect(() => {
    if (!hasMore || loading || loadingMore || loadMoreFailed) {
      return;
    }
    const node = loadMoreRef.current;
    if (!node) {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          onLoadMore();
        }
      },
      // The screen itself scrolls, so the margin has to be measured from it to reach ahead at all.
      { root: screenRef.current, rootMargin: "560px 0px 560px 0px", threshold: 0.01 }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [hasMore, loading, loadingMore, loadMoreFailed, onLoadMore]);

  const measureTableWindow = useCallback((): void => {
    const screenNode = screenRef.current;
    if (!screenNode || !tableVirtualized) {
      return;
    }
    const scrolled = Math.max(0, screenNode.scrollTop - (tableRef.current?.offsetTop ?? 0));
    const firstRow = Math.floor(scrolled / RESOURCE_TABLE_ROW_HEIGHT);
    const rows = Math.ceil(screenNode.clientHeight / RESOURCE_TABLE_ROW_HEIGHT);
    setTableWindow((current) =>
      current.firstRow === firstRow && current.rows === rows ? current : { firstRow, rows }
    );
  }, [tableVirtualized]);

  useEffect(() => {
    measureTableWindow();
    window.addEventListener("resize", measureTableWindow);
    return () => window.removeEventListener("resize", measureTableWindow);
  }, [measureTableWindow]);

  const toggleResourceSelection = (fileId: string, checked: boolean): void => {
    if (!selectionEnabled) {
      return;
    }
    setSelectionAnchorResourceId((current) => {
      if (checked) {
        return fileId;
      }
      return current === fileId ? "" : current;
    });
    setSelectedResourceIds((current) => {
      if (checked) {
        return { ...current, [fileId]: true };
      }
      if (!current[fileId]) {
        return current;
      }
      const next = { ...current };
      delete next[fileId];
      return next;
    });
  };

  const selectResourceRange = (
    current: Record<string, true>,
    anchorResourceId: string,
    targetResourceId: string
  ): Record<string, true> => {
    const anchorIndex = cardResources.findIndex(
      (candidate) => candidate.file_id === anchorResourceId
    );
    const targetIndex = cardResources.findIndex(
      (candidate) => candidate.file_id === targetResourceId
    );
    if (anchorIndex < 0 || targetIndex < 0) {
      return { ...current, [targetResourceId]: true };
    }
    const startIndex = Math.min(anchorIndex, targetIndex);
    const endIndex = Math.max(anchorIndex, targetIndex);
    const next = { ...current };
    for (const candidate of cardResources.slice(startIndex, endIndex + 1)) {
      next[candidate.file_id] = true;
    }
    return next;
  };

  /** Shift: everything between the file picked before and this one. */
  const selectRangeTo = (fileId: string): void => {
    const anchorResourceId =
      selectionAnchorResourceId &&
      cardResources.some((candidate) => candidate.file_id === selectionAnchorResourceId)
        ? selectionAnchorResourceId
        : (selectedResourceIdsInOrder[0] ?? fileId);
    setSelectionAnchorResourceId(anchorResourceId);
    setSelectedResourceIds((current) => selectResourceRange(current, anchorResourceId, fileId));
  };

  const clickStartedOnResourceControl = (
    target: EventTarget | null,
    currentTarget: HTMLElement
  ): boolean => {
    if (!(target instanceof Element)) {
      return false;
    }
    // A menu opened from here is drawn elsewhere on the page, and React still hands its clicks up to here.
    if (!currentTarget.contains(target)) {
      return true;
    }
    const control = target.closest(
      "button,a,input,label,select,textarea,[role='button'],[role='menuitem']"
    );
    return Boolean(control && currentTarget.contains(control));
  };

  const keyboardStartedInResourceControl = (
    target: EventTarget | null,
    currentTarget: HTMLElement
  ): boolean => {
    if (!(target instanceof Element)) {
      return false;
    }
    if (target instanceof HTMLElement && target.isContentEditable) {
      return true;
    }
    const control = target.closest(
      "button,a,input,label,select,textarea,[role='button'],[role='menuitem'],[contenteditable='true']"
    );
    return Boolean(control && currentTarget.contains(control));
  };

  const selectResourceFromSurfaceClick = (
    event: MouseEvent<HTMLElement>,
    resource: ResourceRecord
  ): void => {
    if (
      event.defaultPrevented ||
      clickStartedOnResourceControl(event.target, event.currentTarget)
    ) {
      return;
    }
    const fileId = resource.file_id;
    const isDeleted = isDeletedResource(resource);
    const isSelectionGesture = event.shiftKey || event.metaKey || event.ctrlKey;
    if (!selectionEnabled || (!isSelectionGesture && !isDeleted)) {
      if (!isDeleted) {
        onOpenResource(resource);
      }
      return;
    }
    if (event.shiftKey) {
      selectRangeTo(fileId);
      return;
    }
    setSelectionAnchorResourceId(fileId);
    setSelectedResourceIds((current) => {
      if (event.metaKey || event.ctrlKey) {
        if (!current[fileId]) {
          return { ...current, [fileId]: true };
        }
        const next = { ...current };
        delete next[fileId];
        return next;
      }
      if (current[fileId] && Object.keys(current).length === 1) {
        return current;
      }
      return { [fileId]: true };
    });
  };

  const clearSelection = useCallback((): void => {
    // The bar is about to leave. If the keyboard is in it, or was on an action there that is switched off by
    // now, hand it back to the screen, or Tab starts over from the top of the page.
    const focused = document.activeElement;
    if (focused === document.body || selectionBarRef.current?.contains(focused)) {
      screenRef.current?.focus({ preventScroll: true });
    }
    setSelectedResourceIds({});
    setSelectionAnchorResourceId("");
    setBulkShareOpen(false);
    setBulkShareGrantee(NO_GRANTEE);
    setBulkShareError(null);
  }, []);

  // Clearing takes the bar away, so a keyboard in it goes to a file that was picked, or to the search that
  // comes back.
  const clearSelectionFromBar = useCallback(
    (byPointer: boolean): void => {
      const picked = screenRef.current?.querySelector<HTMLElement>(
        '[role="checkbox"][aria-checked="true"]'
      );
      // The bar is in reach however far down you are, and a click there leaves the list where it was.
      picked?.focus({ preventScroll: byPointer });
      flushSync(clearSelection);
      if (!picked) {
        searchInputRef.current?.focus({ preventScroll: true });
      }
    },
    [clearSelection]
  );

  // Escape clears from anywhere on the screen. A menu, a sheet or a dialog takes its own Escape first and
  // marks it as handled.
  useEffect(() => {
    if (selectedResourceCount === 0) {
      return;
    }
    const clearOnEscape = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        if (selectionBarRef.current?.contains(document.activeElement)) {
          clearSelectionFromBar(false);
        } else {
          clearSelection();
        }
      }
    };
    document.addEventListener("keydown", clearOnEscape);
    return () => document.removeEventListener("keydown", clearOnEscape);
  }, [clearSelection, clearSelectionFromBar, selectedResourceCount]);

  // The button that was pressed is gone in the next folder. This says where the keyboard goes instead.
  const prepareFolderFocus = (
    source: HTMLButtonElement,
    destinationId: string,
    departedId?: string
  ): void => {
    pendingFolderFocusRef.current =
      document.activeElement === source ? { destinationId, departedId, source } : null;
  };

  const navigateToAllResources = (event: MouseEvent<HTMLButtonElement>): void => {
    prepareFolderFocus(event.currentTarget, "", activeFolderId);
    clearSelection();
    onClearActiveCollection?.();
  };

  const navigateFromActiveFolder = (event: MouseEvent<HTMLButtonElement>): void => {
    prepareFolderFocus(
      event.currentTarget,
      activeParentCollection && onOpenCollection ? activeParentCollection.collection_id : "",
      activeFolderId
    );
    clearSelection();
    if (activeParentCollection && onOpenCollection) {
      onOpenCollection(activeParentCollection);
      return;
    }
    onClearActiveCollection?.();
  };

  /** An action from the bar is over. The files it was done with are no longer picked, and what was picked
   *  while it ran still is. */
  const finishSelectionAction = (doneIds: string[]): void => {
    setSelectedResourceIds((current) =>
      Object.fromEntries(Object.entries(current).filter(([fileId]) => !doneIds.includes(fileId)))
    );
    setSelectionAnchorResourceId((current) => (doneIds.includes(current) ? "" : current));
    // Its button was switched off while it ran, and a button that goes off drops the keyboard.
    if (document.activeElement === document.body) {
      screenRef.current?.focus({ preventScroll: true });
    }
  };

  const deleteSelectedResources = async (): Promise<void> => {
    if (!onDeleteSelectedResources || !canDeleteSelectedResources) {
      return;
    }
    const moved = await onDeleteSelectedResources(selectedResourcesInOrder);
    finishSelectionAction(moved ? selectedResourceIdsInOrder : []);
  };

  const restoreSelectedResources = async (): Promise<void> => {
    if (
      !onRestoreSelectedResources ||
      selectedResourcesInOrder.length === 0 ||
      restoringSelection
    ) {
      return;
    }
    setRestoringSelection(true);
    try {
      const restored = await onRestoreSelectedResources(selectedResourcesInOrder);
      finishSelectionAction(restored ? selectedResourceIdsInOrder : []);
    } finally {
      setRestoringSelection(false);
    }
  };

  const selectAllVisibleResources = (): void => {
    if (!selectionEnabled || cardResources.length === 0) {
      return;
    }
    setSelectionAnchorResourceId(cardResources[0]?.file_id ?? "");
    setSelectedResourceIds(
      Object.fromEntries(cardResources.map((resource) => [resource.file_id, true]))
    );
  };

  const handleResourceBrowserKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    // React also hands over the keys pressed in menus and sheets opened from here.
    if (
      !event.currentTarget.contains(event.target as Node) ||
      keyboardStartedInResourceControl(event.target, event.currentTarget)
    ) {
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "a") {
      if (!selectionEnabled || cardResources.length === 0) {
        return;
      }
      event.preventDefault();
      selectAllVisibleResources();
      return;
    }
    if ((event.key === "Delete" || event.key === "Backspace") && selectedResourceCount > 0) {
      if (canDeleteSelectedResources) {
        event.preventDefault();
        void deleteSelectedResources();
      }
    }
  };

  const handleResourceItemKeyDown = (
    event: KeyboardEvent<HTMLElement>,
    resource: ResourceRecord,
    isDeleted: boolean
  ): void => {
    if (event.target !== event.currentTarget) {
      return;
    }
    if (event.key === "F2" && onRenameResource && !isDeleted) {
      event.preventDefault();
      event.stopPropagation();
      openResourceRenameDialog(resource);
      return;
    }
    if (event.key !== "Enter") {
      return;
    }
    if (isDeleted) {
      onRestoreResource?.(resource);
    } else {
      onOpenResource(resource);
    }
  };

  const handleCollectionKeyDown = (
    event: KeyboardEvent<HTMLElement>,
    collection: ResourceCollectionRecord
  ): void => {
    if (event.target !== event.currentTarget) {
      return;
    }
    if (event.key === "F2" && onRenameCollection) {
      event.preventDefault();
      event.stopPropagation();
      openCollectionRenameDialog(collection);
      return;
    }
    if (
      (event.key === "Delete" || event.key === "Backspace") &&
      onDeleteCollection &&
      collection.status !== "deleted"
    ) {
      event.preventDefault();
      event.stopPropagation();
      void deleteCollection(collection);
    }
  };

  const openNewFolderDialog = (): void => {
    if (!onCreateCollectionFromSelection) {
      return;
    }
    setNewFolderName("");
    setNewFolderError(null);
    setNewFolderDialogOpen(true);
  };

  const closeNewFolderDialog = (): void => {
    if (newFolderSaving) {
      return;
    }
    setNewFolderDialogOpen(false);
    setNewFolderName("");
    setNewFolderError(null);
  };

  const createEmptyFolder = async (): Promise<void> => {
    if (!onCreateCollectionFromSelection || !canCreateEmptyFolder) {
      return;
    }
    setNewFolderSaving(true);
    setNewFolderError(null);
    try {
      await onCreateCollectionFromSelection({
        collectionType: "folder",
        name: trimmedNewFolderName,
        resourceIds: [],
      });
      setNewFolderDialogOpen(false);
      setNewFolderName("");
    } catch (folderError) {
      setNewFolderError(
        folderError instanceof Error ? folderError.message : "The folder wasn’t created."
      );
    } finally {
      setNewFolderSaving(false);
    }
  };

  const addSelectionToExistingFolder = async (collectionId: string): Promise<void> => {
    const targetCollectionId = collectionId.trim();
    const resourceIds = selectedResourceIdsInOrder;
    if (
      !onAddSelectionToCollection ||
      !canMoveSelectionToFolder ||
      !targetCollectionId ||
      resourceIds.length === 0
    ) {
      return;
    }
    setOrganizingSelection(true);
    try {
      await onAddSelectionToCollection({
        collectionId: targetCollectionId,
        resourceIds,
      });
      finishSelectionAction(resourceIds);
    } catch {
      // The app says so. What was picked stays picked.
      finishSelectionAction([]);
    } finally {
      setOrganizingSelection(false);
    }
  };

  const handleResourceDragStart = (
    event: DragEvent<HTMLElement>,
    resource: ResourceRecord
  ): void => {
    const canDragResource =
      Boolean(onAddSelectionToCollection) ||
      Boolean(activeResourceCollection && onRemoveResourceFromCollection);
    if (!canDragResource || isDeletedResource(resource)) {
      event.preventDefault();
      return;
    }
    const selectedDragResourceIds =
      selectedResourceIds[resource.file_id] && selectedResourceIdsInOrder.length > 0
        ? selectedResourceIdsInOrder
        : [resource.file_id];
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData(RESOURCE_DRAG_ID_MIME, resource.file_id);
    event.dataTransfer.setData(RESOURCE_DRAG_IDS_MIME, JSON.stringify(selectedDragResourceIds));
    event.dataTransfer.setData(
      "text/plain",
      selectedDragResourceIds.length === 1
        ? resourceDisplayName(resource)
        : plural(selectedDragResourceIds.length, "resource")
    );
    setDraggedResourceId(resource.file_id);
  };

  const draggedResourceIdsFromEvent = (event: DragEvent<HTMLElement>): string[] => {
    const resourceIds = parseDraggedResourceIds(event.dataTransfer.getData(RESOURCE_DRAG_IDS_MIME));
    if (resourceIds.length > 0) {
      return resourceIds;
    }
    const resourceId = event.dataTransfer.getData(RESOURCE_DRAG_ID_MIME) || draggedResourceId;
    return resourceId ? [resourceId] : [];
  };

  const handleAllResourcesDrop = async (event: DragEvent<HTMLElement>): Promise<void> => {
    if (!activeResourceCollection || !onRemoveResourceFromCollection) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const resourceIds = draggedResourceIdsFromEvent(event);
    const resources = resourceIds
      .map((resourceId) => cardResources.find((item) => item.file_id === resourceId))
      .filter((resource): resource is ResourceRecord => Boolean(resource));
    if (resources.length === 0 || organizingSelection) {
      setDraggedResourceId("");
      return;
    }
    for (const resource of resources) {
      await removeResourceFromCurrentFolder(resource);
    }
    setDraggedResourceId("");
  };

  const handleFolderDrop = async (
    event: DragEvent<HTMLElement>,
    collection: ResourceCollectionRecord
  ): Promise<void> => {
    if (!onAddSelectionToCollection) {
      return;
    }
    event.preventDefault();
    const resourceIds = draggedResourceIdsFromEvent(event);
    if (resourceIds.length === 0 || organizingSelection) {
      setDraggedResourceId("");
      return;
    }
    setOrganizingSelection(true);
    try {
      await onAddSelectionToCollection({
        collectionId: collection.collection_id,
        resourceIds,
      });
      clearSelection();
    } catch {
      // The app says so. What was picked stays picked.
    } finally {
      setDraggedResourceId("");
      setOrganizingSelection(false);
    }
  };

  const applyTagFilter = (tag: string): void => {
    if (!onTagFilterChange) {
      return;
    }
    clearSelection();
    resetTableScroll();
    onTagFilterChange(tag);
  };

  const openResourceRenameDialog = (resource: ResourceRecord): void => {
    setRenameTarget({ kind: "resource", resource });
    setRenameInput(resourceDisplayName(resource));
    setRenameError(null);
  };

  const openCollectionRenameDialog = (collection: ResourceCollectionRecord): void => {
    setRenameTarget({ kind: "collection", collection });
    setRenameInput(collection.name);
    setRenameError(null);
  };

  const closeRenameDialog = (): void => {
    if (renameSaving) {
      return;
    }
    setRenameTarget(null);
    setRenameInput("");
    setRenameError(null);
  };

  const saveRename = async (): Promise<void> => {
    if (!renameTarget || !canSaveRename) {
      return;
    }
    setRenameSaving(true);
    setRenameError(null);
    try {
      if (renameTarget.kind === "resource") {
        await onRenameResource?.(renameTarget.resource, trimmedRenameInput);
      } else {
        await onRenameCollection?.(renameTarget.collection, trimmedRenameInput);
      }
      setRenameTarget(null);
      setRenameInput("");
    } catch (renameSaveError) {
      setRenameError(
        renameSaveError instanceof Error ? renameSaveError.message : "The name wasn’t changed."
      );
    } finally {
      setRenameSaving(false);
    }
  };

  const removeResourceFromCurrentFolder = async (resource: ResourceRecord): Promise<void> => {
    if (!activeResourceCollection || !onRemoveResourceFromCollection) {
      return;
    }
    const fileId = resource.file_id;
    setRemovingFromCollectionIds((current) => ({ ...current, [fileId]: true }));
    try {
      await onRemoveResourceFromCollection(resource);
      toggleResourceSelection(fileId, false);
    } catch {
      // The app says so.
    } finally {
      setRemovingFromCollectionIds((current) => {
        const next = { ...current };
        delete next[fileId];
        return next;
      });
    }
  };

  const renderResourceContextMenuContent = (
    resource: ResourceRecord,
    state: {
      isDeleted: boolean;
      isRestoring: boolean;
      isDeleting: boolean;
      isRemovingFromCollection: boolean;
    }
  ) => {
    if (state.isDeleted) {
      return (
        <ContextMenuItem
          onSelect={() => onRestoreResource?.(resource)}
          disabled={state.isRestoring || !onRestoreResource}
        >
          <RotateCcw data-icon="inline-start" />
          Restore
        </ContextMenuItem>
      );
    }
    return (
      <>
        <ContextMenuItem onSelect={() => onOpenResource(resource)}>
          <Eye data-icon="inline-start" />
          View
        </ContextMenuItem>
        {downloadUrlFor ? (
          <ContextMenuItem asChild>
            {/* For a store, which is a folder, the server says that the name ends in .zip. */}
            <a href={downloadUrlFor(resource)} download={resourceDisplayName(resource)}>
              <Download data-icon="inline-start" />
              {isDirectoryBundleName(resourceDisplayName(resource)) ? "Download as zip" : "Download"}
            </a>
          </ContextMenuItem>
        ) : null}
        <ContextMenuItem onSelect={() => onUseInChat(resource)}>
          <MessageSquarePlus data-icon="inline-start" />
          Use in chat
        </ContextMenuItem>
        {onPushResourceToBisque ? (
          <ContextMenuItem
            onSelect={() => {
              void onPushResourceToBisque(resource);
            }}
          >
            <CloudUpload data-icon="inline-start" />
            Push to BisQue
          </ContextMenuItem>
        ) : null}
        {onRenameResource ? (
          <ContextMenuItem onSelect={() => openResourceRenameDialog(resource)}>
            <Pencil data-icon="inline-start" />
            Rename
          </ContextMenuItem>
        ) : null}
        {canUseSharing ? (
          <ContextMenuItem onSelect={() => openShareSheet(resource)}>
            <Share2 data-icon="inline-start" />
            Share
          </ContextMenuItem>
        ) : null}
        {activeResourceCollection && onRemoveResourceFromCollection ? (
          <ContextMenuItem
            onSelect={() => {
              void removeResourceFromCurrentFolder(resource);
            }}
            disabled={state.isRemovingFromCollection}
          >
            <FolderMinus data-icon="inline-start" />
            Remove from folder
          </ContextMenuItem>
        ) : null}
        <ContextMenuSeparator />
        <ContextMenuItem
          variant="destructive"
          onSelect={() => onDeleteResource(resource)}
          disabled={state.isDeleting}
        >
          <Trash2 data-icon="inline-start" />
          Move to trash
        </ContextMenuItem>
      </>
    );
  };

  const renderCollectionContextMenuContent = (
    collection: ResourceCollectionRecord,
    options: { includeOpen: boolean }
  ) => {
    const deletingCollection = Boolean(deletingCollectionIds[collection.collection_id]);
    return (
      <>
        {options.includeOpen && onOpenCollection ? (
          <ContextMenuItem
            onSelect={() => {
              clearSelection();
              onOpenCollection(collection);
            }}
          >
            <Folder data-icon="inline-start" />
            Open
          </ContextMenuItem>
        ) : null}
        {onPushCollectionToBisque ? (
          <ContextMenuItem
            onSelect={() => {
              void onPushCollectionToBisque(collection);
            }}
          >
            <CloudUpload data-icon="inline-start" />
            Push to BisQue
          </ContextMenuItem>
        ) : null}
        {onRenameCollection ? (
          <ContextMenuItem onSelect={() => openCollectionRenameDialog(collection)}>
            <Pencil data-icon="inline-start" />
            Rename
          </ContextMenuItem>
        ) : null}
        {onCreateResourceCollectionShareGrants ? (
          <ContextMenuItem onSelect={() => openCollectionShareSheet(collection)}>
            <Share2 data-icon="inline-start" />
            Share
          </ContextMenuItem>
        ) : null}
        {collectionDownloadUrlFor ? (
          <ContextMenuItem asChild>
            {/* Server streams the folder as a zip (bundles included as trees). */}
            <a
              href={collectionDownloadUrlFor(collection)}
              download={`${String(collection.name ?? "").trim() || collection.collection_id}.zip`}
            >
              <Download data-icon="inline-start" />
              Download as zip
            </a>
          </ContextMenuItem>
        ) : null}
        {onDeleteCollection ? (
          <>
            <ContextMenuSeparator />
            <ContextMenuItem
              variant="destructive"
              onSelect={() => {
                void deleteCollection(collection);
              }}
              disabled={deletingCollection}
            >
              <Trash2 data-icon="inline-start" />
              Move folder to trash
            </ContextMenuItem>
          </>
        ) : null}
      </>
    );
  };

  const deleteCollection = async (collection: ResourceCollectionRecord): Promise<void> => {
    if (!onDeleteCollection) {
      return;
    }
    const collectionId = collection.collection_id;
    setDeletingCollectionIds((current) => ({ ...current, [collectionId]: true }));
    try {
      await onDeleteCollection(collection);
      clearSelection();
    } catch {
      // The app says so.
    } finally {
      setDeletingCollectionIds((current) => {
        const next = { ...current };
        delete next[collectionId];
        return next;
      });
    }
  };

  const openBulkShareSheet = (): void => {
    setBulkShareOpen(true);
    setBulkShareError(null);
  };

  const closeBulkShareSheet = (): void => {
    if (bulkShareSaving) {
      return;
    }
    setBulkShareOpen(false);
    setBulkShareGrantee(NO_GRANTEE);
    setBulkShareError(null);
  };

  const createBulkShareGrants = async (): Promise<void> => {
    if ((!onCreateBulkResourceShareGrants && !onCreateResourceShareGrant) || !canGrantBulkShare) {
      return;
    }
    const targetResources = selectedResourcesInOrder;
    if (targetResources.length === 0) {
      return;
    }
    const request: ResourceShareGrantRequest = {
      granteeUserId: bulkShareGrantee.userId.trim() || undefined,
      granteeOrgId: bulkShareGrantee.orgId.trim() || undefined,
      role: "read",
    };
    setBulkShareSaving(true);
    setBulkShareError(null);
    try {
      if (onCreateBulkResourceShareGrants) {
        await onCreateBulkResourceShareGrants(targetResources, request);
      } else if (onCreateResourceShareGrant) {
        for (const resource of targetResources) {
          await onCreateResourceShareGrant(resource, request);
        }
      }
      openedOnFileIdRef.current = targetResources[0].file_id;
      clearSelection();
    } catch (shareError) {
      setBulkShareError(
        shareError instanceof Error ? shareError.message : "They weren’t shared."
      );
    } finally {
      setBulkShareSaving(false);
    }
  };

  const loadShareGrantsForResource = async (resource: ResourceRecord): Promise<void> => {
    if (!onLoadResourceShareGrants) {
      return;
    }
    shareGrantsRequestRef.current += 1;
    const request = shareGrantsRequestRef.current;
    /** An answer that comes after another file was opened says nothing about that one. */
    const isCurrent = (): boolean => request === shareGrantsRequestRef.current;
    setShareGrantsLoading(true);
    setShareGrantsError(null);
    try {
      const grants = await onLoadResourceShareGrants(resource);
      setShareGrantsByResourceId((current) => ({
        ...current,
        [resource.file_id]: grants,
      }));
      if (isCurrent()) {
        setShareGrantsUnknown(false);
      }
    } catch (loadError) {
      if (isCurrent()) {
        const withheld = loadError instanceof ApiError && loadError.status === 404;
        setShareGrantsWithheld(withheld);
        setShareGrantsUnknown(!withheld);
      }
    } finally {
      if (isCurrent()) {
        setShareGrantsLoading(false);
      }
    }
  };

  const openShareSheet = (resource: ResourceRecord): void => {
    setShareSheetResource(resource);
    setShareGrantee(NO_GRANTEE);
    setShareGrantsError(null);
    setShareGrantsUnknown(false);
    setShareGrantsWithheld(false);
    void loadShareGrantsForResource(resource);
  };

  const closeShareSheet = (): void => {
    // Whether it was shared, or is still shared, is said in this sheet and nowhere else.
    if (shareSaving || Object.keys(shareRevokingById).length > 0) {
      return;
    }
    setShareSheetResource(null);
    setShareGrantee(NO_GRANTEE);
    setShareGrantsError(null);
  };

  const openCollectionShareSheet = (collection: ResourceCollectionRecord): void => {
    setCollectionShareTarget(collection);
    setCollectionShareGrantee(NO_GRANTEE);
    setCollectionShareError(null);
    setCollectionShareSaving(false);
  };

  const closeCollectionShareSheet = (): void => {
    if (collectionShareSaving) {
      return;
    }
    setCollectionShareTarget(null);
    setCollectionShareGrantee(NO_GRANTEE);
    setCollectionShareError(null);
  };

  const createCollectionShareGrantsForSheet = async (): Promise<void> => {
    if (
      !onCreateResourceCollectionShareGrants ||
      !collectionShareTarget ||
      !canGrantCollectionShare
    ) {
      return;
    }
    setCollectionShareSaving(true);
    setCollectionShareError(null);
    try {
      await onCreateResourceCollectionShareGrants(collectionShareTarget, {
        granteeUserId: collectionShareGrantee.userId.trim() || undefined,
        granteeOrgId: collectionShareGrantee.orgId.trim() || undefined,
        role: "read",
      });
      setCollectionShareTarget(null);
      setCollectionShareGrantee(NO_GRANTEE);
    } catch (shareError) {
      setCollectionShareError(
        shareError instanceof Error ? shareError.message : "The folder wasn’t shared."
      );
    } finally {
      setCollectionShareSaving(false);
    }
  };

  const createShareGrantForSheet = async (): Promise<void> => {
    if (!onCreateResourceShareGrant || !shareSheetResource || !canGrantShare) {
      return;
    }
    setShareSaving(true);
    setShareGrantsError(null);
    try {
      const grant = await onCreateResourceShareGrant(shareSheetResource, {
        granteeUserId: shareGrantee.userId.trim(),
        granteeOrgId: shareGrantee.orgId.trim() || undefined,
        role: "read",
      });
      setShareGrantsByResourceId((current) => {
        const existing = current[shareSheetResource.file_id] ?? [];
        return {
          ...current,
          [shareSheetResource.file_id]: [
            grant,
            ...existing.filter((item) => item.grant_id !== grant.grant_id),
          ],
        };
      });
      setShareGrantee(NO_GRANTEE);
    } catch (shareError) {
      setShareGrantsError(
        shareError instanceof Error ? shareError.message : "It wasn’t shared."
      );
    } finally {
      setShareSaving(false);
    }
  };

  const revokeShareGrantForSheet = async (
    grant: ResourceShareGrantRecord
  ): Promise<void> => {
    if (!onRevokeResourceShareGrant || !shareSheetResource) {
      return;
    }
    setShareGrantsError(null);
    setShareRevokingById((current) => ({ ...current, [grant.grant_id]: true }));
    try {
      const revokedGrant = await onRevokeResourceShareGrant(shareSheetResource, grant);
      setShareGrantsByResourceId((current) => {
        const existing = current[shareSheetResource.file_id] ?? [];
        const updatedExisting = existing.map((item) =>
          item.grant_id === revokedGrant.grant_id ? revokedGrant : item
        );
        return {
          ...current,
          [shareSheetResource.file_id]: existing.some(
            (item) => item.grant_id === revokedGrant.grant_id
          )
            ? updatedExisting
            : [revokedGrant, ...existing],
        };
      });
    } catch (shareError) {
      setShareGrantsError(
        shareError instanceof Error ? shareError.message : "Access wasn’t revoked."
      );
    } finally {
      setShareRevokingById((current) => {
        const next = { ...current };
        delete next[grant.grant_id];
        return next;
      });
    }
  };

  const chooseUpload = (kind: "files" | "folder"): void => {
    pendingUploadReselectionRef.current = null;
    setUploadReselectionError(null);
    (kind === "files" ? uploadInputRef : folderUploadInputRef).current?.click();
  };

  // On a phone this menu is the one action in the app's top bar, so it is written once and handed to the
  // header, which puts it where the form wants it.
  const newMenu = (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        {isPhone ? (
          <Button
            ref={newMenuTriggerRef}
            type="button"
            variant="ghost"
            size="icon-lg"
            aria-label="New"
            disabled={uploading || newFolderSaving}
          >
            <Plus aria-hidden="true" />
          </Button>
        ) : (
          <Button
            ref={newMenuTriggerRef}
            type="button"
            variant="outline"
            disabled={uploading || newFolderSaving}
          >
            <Plus aria-hidden="true" />
            {uploading ? "Uploading…" : "New"}
            <ChevronDown aria-hidden="true" />
          </Button>
        )}
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {onCreateCollectionFromSelection ? (
          <DropdownMenuItem onSelect={openNewFolderDialog}>
            <FolderPlus data-icon="inline-start" />
            New folder
          </DropdownMenuItem>
        ) : null}
        <DropdownMenuItem disabled={uploading || loading} onSelect={() => chooseUpload("files")}>
          <Upload data-icon="inline-start" />
          Upload files
        </DropdownMenuItem>
        <DropdownMenuItem disabled={uploading || loading} onSelect={() => chooseUpload("folder")}>
          <FolderUp data-icon="inline-start" />
          Upload folder
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );

  const changeQuery = (value: string): void => {
    clearSelection();
    resetTableScroll();
    onQueryChange(value);
  };

  /** Every filter goes through here: a new list starts with nothing selected and at its top. */
  const changeFilter = (apply: () => void): void => {
    clearSelection();
    resetTableScroll();
    apply();
  };

  const resetFilters = (): void =>
    changeFilter(() => {
      onKindFilterChange("all");
      onSourceFilterChange("all");
      onSharingFilterChange?.("all");
      onStatusFilterChange?.("active");
      onTagFilterChange?.("");
    });

  const searchToolbar = (
    <ScreenToolbar>
      <SearchField
        ref={searchInputRef}
        value={query}
        onChange={(event) => changeQuery(event.target.value)}
        onClear={() => changeQuery("")}
        aria-label="Search resources"
        placeholder="Search resources"
        className="flex-1"
      />
      <Button
        ref={filtersTriggerRef}
        type="button"
        variant="outline"
        size={isPhone && activeFilterCount === 0 ? "icon" : "default"}
        aria-label={
          activeFilterCount > 0 ? `Filters, ${activeFilterCount.toLocaleString()} on` : "Filters"
        }
        aria-haspopup="dialog"
        aria-expanded={resourceFiltersOpen}
        onClick={() => setResourceFiltersOpen(true)}
      >
        <SlidersHorizontal aria-hidden="true" />
        {isPhone ? null : "Filters"}
        {activeFilterCount > 0 ? (
          <span className="text-ink-secondary tabular-nums">{activeFilterCount}</span>
        ) : null}
      </Button>
      <Tip label="Refresh">
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label="Refresh resources"
          onClick={() => {
            if (loading || loadingMore) {
              return;
            }
            clearSelection();
            onRefresh();
          }}
          // Not `disabled`, which would drop the keyboard while the list comes in.
          aria-disabled={loading || loadingMore}
        >
          <RefreshCw aria-hidden="true" />
        </Button>
      </Tip>
    </ScreenToolbar>
  );

  // An action in the selection bar is a word, or its icon and a tip where words do not fit.
  const selectionActionLabel = (Icon: typeof Share2, label: string): ReactNode =>
    compactActions ? <Icon aria-hidden="true" /> : label;
  const selectionActionSize = compactActions ? "icon" : "default";
  const withTip = (label: string, control: ReactElement): ReactElement =>
    compactActions && !isPhone ? <Tip label={label}>{control}</Tip> : control;

  const selectionBar = (
    <ScreenToolbar>
      <div
        ref={selectionBarRef}
        role="toolbar"
        aria-label="Bulk resource actions"
        className="flex min-w-0 flex-1 items-center gap-2"
      >
        <p role="status" className="mr-auto min-w-0 truncate text-action tabular-nums">
          {selectedResourceCount.toLocaleString()} selected
        </p>
        {canUseBulkShare
          ? withTip(
              "Share",
              <Button
                type="button"
                variant="outline"
                size={selectionActionSize}
                aria-label="Share"
                onClick={openBulkShareSheet}
                disabled={bulkShareSaving}
              >
                {selectionActionLabel(Share2, "Share")}
              </Button>
            )
          : null}
        {onRestoreSelectedResources && isDeletedResourceView
          ? withTip(
              "Restore",
              <Button
                type="button"
                variant="outline"
                size={selectionActionSize}
                aria-label="Restore"
                onClick={() => {
                  void restoreSelectedResources();
                }}
                disabled={!canRestoreSelectedResources}
              >
                {selectionActionLabel(RotateCcw, restoringSelection ? "Restoring…" : "Restore")}
              </Button>
            )
          : null}
        {canShowBulkMoveToFolder ? (
          <DropdownMenu>
            {withTip(
              "Move to",
              <DropdownMenuTrigger asChild>
                <Button
                  type="button"
                  variant="outline"
                  size={selectionActionSize}
                  aria-label="Move to"
                  disabled={!canMoveSelectionToFolder}
                >
                  {selectionActionLabel(FolderInput, organizingSelection ? "Moving…" : "Move to")}
                  {compactActions ? null : <ChevronDown aria-hidden="true" />}
                </Button>
              </DropdownMenuTrigger>
            )}
            <DropdownMenuContent align="end" className="max-w-(--frame-list)">
              {availableFolderCollections.map((collection) => (
                <DropdownMenuItem
                  key={collection.collection_id}
                  onSelect={() => {
                    void addSelectionToExistingFolder(collection.collection_id);
                  }}
                  disabled={!canMoveSelectionToFolder}
                >
                  <Folder data-icon="inline-start" />
                  <span dir="auto" className="min-w-0 flex-1 truncate text-left">
                    {collection.name}
                  </span>
                  <span className="text-caption text-muted-foreground">
                    {collectionCountLabel(collection)}
                  </span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : null}
        {onDeleteSelectedResources && !isDeletedResourceView
          ? withTip(
              "Move to trash",
              <Button
                type="button"
                variant="outline"
                size={selectionActionSize}
                aria-label="Move to trash"
                onClick={() => {
                  void deleteSelectedResources();
                }}
                disabled={!canDeleteSelectedResources}
              >
                {selectionActionLabel(Trash2, "Move to trash")}
              </Button>
            )
          : null}
        {withTip(
          "Clear",
          <Button
            type="button"
            variant="ghost"
            size={selectionActionSize}
            aria-label="Clear"
            onClick={(event) => clearSelectionFromBar(event.detail > 0)}
            disabled={organizingSelection || deletingSelection || restoringSelection}
          >
            {selectionActionLabel(X, "Clear")}
          </Button>
        )}
      </div>
    </ScreenToolbar>
  );

  const canDragResources =
    Boolean(onAddSelectionToCollection) ||
    Boolean(activeResourceCollection && onRemoveResourceFromCollection);

  /** What a tile and a table row share: opening, selecting, dragging, renaming, and the menu. */
  const describeResource = (resource: ResourceRecord) => {
    const displayName = resourceDisplayName(resource);
    const isDeleted = isDeletedResource(resource);
    return {
      displayName,
      isDeleted,
      isSelected: Boolean(selectedResourceIds[resource.file_id]),
      sharingLabel: resourceSharingLabel(resource),
      tags: normalizeResourceTags(resource.tags),
      picker: {
        "aria-label": `Select ${displayName}`,
        checked: Boolean(selectedResourceIds[resource.file_id]),
        onClick: (event: MouseEvent<HTMLElement>) => {
          if (event.shiftKey) {
            event.preventDefault();
            selectRangeTo(resource.file_id);
          }
        },
        onCheckedChange: (checked: boolean | "indeterminate") =>
          toggleResourceSelection(resource.file_id, checked === true),
      },
      surface: {
        "aria-label": `Resource ${displayName}`,
        "data-file-id": resource.file_id,
        draggable: !isDeleted && canDragResources,
        tabIndex: 0,
        onClick: (event: MouseEvent<HTMLElement>) => selectResourceFromSurfaceClick(event, resource),
        onDragStart: (event: DragEvent<HTMLElement>) => handleResourceDragStart(event, resource),
        onDragEnd: () => setDraggedResourceId(""),
        onDoubleClick: () => {
          if (isDeleted) {
            onRestoreResource?.(resource);
          }
        },
        onKeyDown: (event: KeyboardEvent<HTMLElement>) =>
          handleResourceItemKeyDown(event, resource, isDeleted),
      },
      menu: (
        <ContextMenuContent>
          {renderResourceContextMenuContent(resource, {
            isDeleted,
            isRestoring: Boolean(restoringFileIds[resource.file_id]),
            isDeleting: Boolean(deletingFileIds[resource.file_id]),
            isRemovingFromCollection: Boolean(removingFromCollectionIds[resource.file_id]),
          })}
        </ContextMenuContent>
      ),
    };
  };

  // A tag or two and a count, on one line, so every tile in a row is as tall as its neighbours.
  const renderTags = (
    { file_id: fileId }: ResourceRecord,
    tags: string[],
    displayName: string,
    className?: string
  ): ReactNode => {
    if (tags.length === 0) {
      return null;
    }
    const shown = isPhone ? RESOURCE_TAGS_SHOWN.phone : RESOURCE_TAGS_SHOWN.desktop;
    const more = tags.slice(shown);
    return (
      <div
        className={cn("flex min-w-0 gap-1", className)}
        role="group"
        aria-label={`Tags for ${displayName}`}
      >
        {tags.slice(0, shown).map((tag) => (
          <Button
            key={tag}
            type="button"
            variant="outline"
            size="xs"
            className={tag.length > 8 ? "min-w-0 shrink" : undefined}
            onClick={() => applyTagFilter(tag)}
            disabled={!onTagFilterChange}
            aria-label={`Filter by tag ${tag}`}
          >
            <span dir="auto" className="truncate">
              {tag}
            </span>
          </Button>
        ))}
        {more.length > 0 ? (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                className="text-ink-secondary max-md:min-w-11"
                aria-label={`${plural(more.length, "more tag")} for ${displayName}`}
              >
                +{more.length}
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="start"
              className="max-w-(--frame-list)"
              onCloseAutoFocus={returnToFile}
            >
              {more.map((tag) => (
                <DropdownMenuItem
                  key={tag}
                  disabled={!onTagFilterChange}
                  onSelect={() => {
                    openedOnFileIdRef.current = fileId;
                    applyTagFilter(tag);
                  }}
                >
                  <span dir="auto" className="truncate">
                    {tag}
                  </span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : null}
      </div>
    );
  };

  const renderPreview = (resource: ResourceRecord, displayName: string): ReactNode => {
    const thumbnailUrl =
      resource.has_thumbnail === true ? withSide(thumbnailUrlFor(resource), lensPreferences) : "";
    const failureKey = thumbnailFailureKey(resource, thumbnailUrl);
    if (shouldRequestThumbnail(resource, thumbnailUrl, failedThumbnailKeys)) {
      const onError = (): void => markThumbnailFailed(failureKey, thumbnailUrl);
      if (
        resource.thumbnail_interaction === "video_hover" &&
        isVideoResource(resource) &&
        downloadUrlFor
      ) {
        // Server ffmpeg poster by default; previews on hover.
        return (
          <VideoThumbnail
            posterUrl={thumbnailUrl}
            videoUrl={downloadUrlFor(resource)}
            alt={displayName}
            className="size-full"
            onError={onError}
          />
        );
      }
      if (thumbnailFrames && resource.thumbnail_interaction === "frames") {
        return (
          <ZScrubThumbnail
            fileId={resource.file_id}
            alt={displayName}
            staticThumbnailUrl={thumbnailUrl}
            sliceUrlFor={(frame) => thumbnailFrames.urlFor(thumbnailUrl, frame)}
            loadZCount={() => thumbnailFrames.count(thumbnailUrl)}
            onError={onError}
          />
        );
      }
      if (zScrubThumbnail && resource.thumbnail_interaction === "z_scrub") {
        return (
          <ZScrubThumbnail
            fileId={resource.file_id}
            alt={displayName}
            staticThumbnailUrl={thumbnailUrl}
            sliceUrlFor={(z) => zScrubThumbnail.sliceUrlFor(resource.file_id, z)}
            loadZCount={zScrubThumbnail.loadZCount}
            onError={onError}
          />
        );
      }
      return <img src={thumbnailUrl} alt={displayName} loading="lazy" onError={onError} />;
    }
    const KindIcon = iconForResource(resource);
    const typeLabel = resourceTypeLabel(resource);
    // Text and data show their own first lines, fetched as the tile comes into view.
    const textKind =
      quickPeekFetch && !isVideoResource(resource) ? classifyTextResource(resource) : null;
    if (textKind && quickPeekFetch) {
      return (
        <ResourceThumbnailPreview
          resource={resource}
          kind={textKind}
          fetchHead={quickPeekFetch}
          fallbackIcon={KindIcon}
          fallbackLabel={typeLabel}
        />
      );
    }
    return null;
  };

  const renderTile = (resource: ResourceRecord): ReactNode => {
    const { displayName, isDeleted, isSelected, sharingLabel, tags, picker, surface, menu } =
      describeResource(resource);
    const KindIcon = iconForResource(resource);
    const typeLabel = resourceTypeLabel(resource);
    const preview = renderPreview(resource, displayName);
    const copies = isDeleted ? 0 : duplicateCountFor(resource);
    return (
      <ContextMenu key={resource.file_id}>
        <ContextMenuTrigger asChild>
          <article
            data-slot="resource-tile"
            data-preview={preview ? "true" : "false"}
            data-selected={isSelected ? "true" : undefined}
            className="group/tile relative flex min-w-0 cursor-pointer flex-col overflow-hidden rounded-card border border-raised-edge bg-raised bg-clip-padding transition-[background-color,border-color] hover:bg-[linear-gradient(var(--fill-1),var(--fill-1))] focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2 active:bg-[linear-gradient(var(--fill-2),var(--fill-2))] data-[selected=true]:border-primary"
            {...surface}
          >
            <div
              data-slot="resource-tile-preview"
              className="relative aspect-square w-full overflow-hidden bg-sunk [&_:is(img,video)]:block [&_:is(img,video)]:size-full [&_:is(img,video)]:object-contain"
            >
              {preview ?? (
                <div className="flex size-full flex-col items-center justify-center gap-2 text-caption text-muted-foreground">
                  <KindIcon className="size-6" aria-hidden="true" />
                  <span>{typeLabel}</span>
                </div>
              )}
              {selectionEnabled ? (
                <Checkbox
                  {...picker}
                  // Not here until you point at the tile, reach it with the keyboard, or have started
                  // selecting. A finger cannot point, so on a touch screen it is simply there. The tile cuts
                  // off what reaches past its corner, so a finger's 44 grows to the right and down.
                  className="absolute top-3 left-3 pointer-coarse:after:size-11 opacity-0 group-focus-within/tile:opacity-100 group-hover/tile:opacity-100 group-data-[selecting=true]/tiles:opacity-100 pointer-coarse:opacity-100"
                />
              ) : null}
              {quickPeekFetch && !isPhone ? (
                <ResourceQuickPeek
                  resource={resource}
                  fetchHead={quickPeekFetch}
                  className="absolute top-1.5 right-1.5 opacity-0 group-focus-within/tile:opacity-100 group-hover/tile:opacity-100 aria-expanded:opacity-100 pointer-coarse:opacity-100"
                />
              ) : null}
              {isDeleted || copies > 1 || sharingLabel ? (
                <div
                  data-slot="resource-tile-status"
                  className="pointer-events-none absolute inset-x-3 bottom-3 flex flex-wrap gap-1 [&>span]:inline-flex [&>span]:h-5 [&>span]:items-center [&>span]:rounded-pill [&>span]:bg-glass [&>span]:px-2 [&>span]:text-micro [&>span]:text-on-glass"
                >
                  {isDeleted ? (
                    <span aria-label={`Lifecycle status for ${displayName}`}>Deleted</span>
                  ) : null}
                  {copies > 1 ? (
                    <span aria-label={`${displayName} has identical copies in view`}>
                      Duplicate ×{copies}
                    </span>
                  ) : null}
                  {sharingLabel ? (
                    <span aria-label={`Sharing status for ${displayName}`}>{sharingLabel}</span>
                  ) : null}
                </div>
              ) : null}
            </div>
            <div data-slot="resource-tile-meta" className="flex min-w-0 flex-col gap-0.5 p-3">
              <ResourceName
                resource={resource}
                query={query}
                fetchHead={quickPeekFetch}
                className="text-small font-medium"
              />
              <p className="truncate text-caption text-muted-foreground group-hover/tile:text-ink-secondary group-active/tile:text-ink-secondary">
                {[typeLabel, formatBytes(resource.size_bytes), formatResourceDay(resource.created_at)]
                  .filter(Boolean)
                  .join(" · ")}
              </p>
              {resource.sync_error ? (
                <p className="truncate text-caption text-destructive">BisQue sync failed</p>
              ) : null}
              {renderTags(resource, tags, displayName, "mt-1.5")}
            </div>
          </article>
        </ContextMenuTrigger>
        {menu}
      </ContextMenu>
    );
  };

  const renderRow = (resource: ResourceRecord, rowIndex: number): ReactNode => {
    const { displayName, isDeleted, isSelected, sharingLabel, tags, picker, surface, menu } =
      describeResource(resource);
    const KindIcon = iconForResource(resource);
    return (
      <ContextMenu key={resource.file_id}>
        <ContextMenuTrigger asChild>
          <TableRow
            data-slot="resource-row"
            interactive
            aria-rowindex={rowIndex}
            aria-selected={isSelected}
            className="focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2"
            {...surface}
          >
            <TableCell className="first:pl-3">
              <div className="flex min-w-0 items-center gap-3">
                {selectionEnabled ? (
                  <Checkbox {...picker} />
                ) : null}
                <KindIcon className="size-4 shrink-0 text-ink-secondary" aria-hidden="true" />
                <ResourceName
                  resource={resource}
                  query={query}
                  fetchHead={quickPeekFetch}
                  className="shrink text-action tabular-nums"
                />
                {renderTags(resource, tags, displayName, "max-w-2/5 shrink-0 @max-4xl:hidden")}
              </div>
            </TableCell>
            <TableCell className={TABLE_COLUMN.type}>{resourceTypeLabel(resource)}</TableCell>
            <TableCell className={TABLE_COLUMN.source}>{sourceLabel(resource.source_type)}</TableCell>
            <TableCell className={TABLE_COLUMN.sharing}>
              {isDeleted ? (
                <span aria-label={`Lifecycle status for ${displayName}`}>Deleted</span>
              ) : (
                <span aria-label={`Sharing status for ${displayName}`}>
                  {sharingLabel ?? "Private"}
                </span>
              )}
            </TableCell>
            <TableCell numeric className={TABLE_COLUMN.size}>
              {formatBytes(resource.size_bytes)}
            </TableCell>
            <TableCell numeric className={cn(TABLE_COLUMN.added, "last:pr-3")}>
              {formatResourceDay(resource.created_at, { time: true })}
            </TableCell>
          </TableRow>
        </ContextMenuTrigger>
        {menu}
      </ContextMenu>
    );
  };

  const renderSpacer = (height: number): ReactNode =>
    height > 0 ? (
      <tr aria-hidden="true">
        <td colSpan={6} className="p-0" style={{ height }} />
      </tr>
    ) : null;

  const renderTable = (rows: ReactNode): ReactNode => (
    // Twelve out on both sides, so the fill of a row reaches past its words and the names still start on
    // the gutter.
    <div ref={tableRef} data-slot="resource-table" className="@container -mx-3">
      <Table
        aria-label="Resources table"
        aria-rowcount={loading ? undefined : cardResources.length + 1}
        className="table-fixed"
        containerClassName="overflow-visible"
      >
        {/* The heads stay under the toolbar, which stays under the top of the screen. */}
        <TableHeader className="[&_th]:sticky [&_th]:top-14 [&_th]:z-1 [&_th]:bg-background">
          <TableRow aria-rowindex={1}>
            <TableHead className="first:pl-3">Name</TableHead>
            <TableHead className={TABLE_COLUMN.type}>Type</TableHead>
            <TableHead className={TABLE_COLUMN.source}>Source</TableHead>
            <TableHead className={TABLE_COLUMN.sharing}>Sharing</TableHead>
            <TableHead numeric className={TABLE_COLUMN.size}>
              Size
            </TableHead>
            <TableHead numeric className={cn(TABLE_COLUMN.added, "last:pr-3")}>
              Added
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>{rows}</TableBody>
      </Table>
    </div>
  );

  const loadingShapes = (
    <div aria-busy="true" data-slot="resource-loading">
      {effectiveResourceViewMode === "table" ? (
        renderTable(
          Array.from({ length: RESOURCE_SKELETON_COUNT }, (_value, index) => (
            <TableRow key={index} data-slot="resource-skeleton">
              <TableCell className="first:pl-3">
                <Skeleton className="h-3.5 w-3/5" />
              </TableCell>
              <TableCell className={TABLE_COLUMN.type}>
                <Skeleton className="h-3.5 w-3/5" />
              </TableCell>
              <TableCell className={TABLE_COLUMN.source} />
              <TableCell className={TABLE_COLUMN.sharing} />
              <TableCell className={TABLE_COLUMN.size}>
                <Skeleton className="ml-auto h-3.5 w-3/5" />
              </TableCell>
              <TableCell className={cn(TABLE_COLUMN.added, "last:pr-3")}>
                <Skeleton className="ml-auto h-3.5 w-3/5" />
              </TableCell>
            </TableRow>
          ))
        )
      ) : (
        <div className={TILE_GRID}>
          {Array.from({ length: RESOURCE_SKELETON_COUNT }, (_value, index) => (
            <div
              key={index}
              data-slot="resource-skeleton"
              className="overflow-hidden rounded-card border border-raised-edge bg-raised bg-clip-padding"
            >
              <Skeleton className="aspect-square rounded-none" />
              <div className="grid gap-2 px-3 pt-4 pb-3.5">
                <Skeleton className="h-3 w-4/5" />
                <Skeleton className="h-2.5 w-3/5" />
              </div>
            </div>
          ))}
        </div>
      )}
      <LoadingWords className="pt-4 text-center">Loading resources</LoadingWords>
    </div>
  );

  // Nothing to show has several causes, and each needs its own next step.
  const emptyState = ((): {
    title: string;
    words?: string;
    step?: { label: string; does: "upload" | "clear" };
  } => {
    if (trimmedQuery) {
      return {
        title: `Nothing matches “${trimmedQuery}”`,
        ...(activeFilterCount > 0
          ? {
              words: `${plural(activeFilterCount, "filter")} on as well.`,
              step: { label: "Clear search and filters", does: "clear" },
            }
          : {
              words: "Check the spelling, or search for less of the name.",
              step: { label: "Clear search", does: "clear" },
            }),
      };
    }
    if (isDeletedResourceView && activeFilterCount === 1) {
      return {
        title: deletedFolderCollections.length > 0 ? "No deleted files" : "Trash is empty",
        step: { label: "Show all resources", does: "clear" },
      };
    }
    if (activeFilterCount > 0) {
      return {
        title:
          activeTagFilter && activeFilterCount === 1
            ? `Nothing is tagged “${activeTagFilter}”`
            : "Nothing matches these filters",
        step: { label: "Clear filters", does: "clear" },
      };
    }
    const step = onUploadFiles ? ({ label: "Upload files", does: "upload" } as const) : undefined;
    if (activeResourceCollection) {
      return {
        title: "This folder is empty",
        words: isPhone ? undefined : "Drop files here, or upload them.",
        step,
      };
    }
    return {
      title: visibleFolderCollections.length > 0 ? "No files outside folders" : "No resources yet",
      words: isPhone ? undefined : "Drop files or folders here, or upload them.",
      step,
    };
  })();
  const takeEmptyStep = (): void => {
    if (emptyState.step?.does === "upload") {
      chooseUpload("files");
      return;
    }
    // This button goes away. The next thing to do is to search, but nobody asked a phone for its keyboard.
    if (focusCameFromKeyboard()) {
      searchInputRef.current?.focus();
    }
    if (query) {
      changeQuery("");
    }
    if (activeFilterCount > 0) {
      resetFilters();
    }
  };

  // What the server says about a list that did not come is for support. What it says about something you
  // just did is for you.
  const problem = loadFailed ? { message: null, details: error } : readResourceError(error);
  const problemBlock = error || loadFailed ? (
    <Problem
      title={loadFailed ? "Your resources didn’t load." : "That didn’t go through."}
      details={problem.details}
      className={cn(loadFailed && "mx-auto max-w-(--frame-list) py-8")}
      actions={
        loadFailed ? (
          <Button type="button" variant="outline" onClick={onRefresh}>
            Try again
          </Button>
        ) : onDismissError ? (
          <Button type="button" variant="outline" onClick={onDismissError}>
            Dismiss
          </Button>
        ) : null
      }
    >
      {problem.message ?? "Check your connection, then try again."}
    </Problem>
  ) : null;

  return (
    <section
      ref={screenRef}
      // Focus comes here when what had it goes away. Not a stop on the way round.
      tabIndex={-1}
      // What the keyboard brings into view stops short of the bar and the heads that stay at the top, and
      // leaves room for its ring at the bottom.
      className="resource-browser relative flex min-h-0 w-full flex-1 scroll-pt-24 scroll-pb-2 flex-col overflow-y-auto outline-none"
      onScroll={tableVirtualized ? measureTableWindow : undefined}
      onKeyDown={handleResourceBrowserKeyDown}
      // React also hands over what happens in menus and sheets opened from here.
      onFocus={({ currentTarget, target }) => {
        if (currentTarget.contains(target)) {
          const file = target.closest<HTMLElement>("[data-file-id]");
          heldRef.current = { element: target, fileId: file?.dataset.fileId ?? "" };
        }
      }}
      onBlur={({ currentTarget, relatedTarget }) => {
        if (!currentTarget.contains(relatedTarget)) {
          heldRef.current = null;
        }
      }}
    >
      <input
        ref={uploadInputRef}
        aria-hidden="true"
        data-testid="resource-upload-files-input"
        hidden
        multiple
        tabIndex={-1}
        type="file"
        onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? []);
          event.currentTarget.value = "";
          handleUploadInputSelection(files);
        }}
      />
      <input
        ref={folderUploadInputRef}
        aria-hidden="true"
        data-testid="resource-upload-folder-input"
        hidden
        multiple
        tabIndex={-1}
        type="file"
        {...{ directory: "", webkitdirectory: "" }}
        onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? []);
          event.currentTarget.value = "";
          handleUploadInputSelection(files);
        }}
      />
      <ScreenHeader
        title="Resources"
        context={countLabel}
        actions={newMenu}
        phoneAction={newMenu}
        className="px-(--gutter)"
      />
      {/* The toolbar stays while the list scrolls, and so does what takes its place: what you can do with
          the files you picked is always in reach. Twelve above it when it has reached the top. */}
      <div className="sticky top-0 z-(--layer-sticky) shrink-0 bg-background px-(--gutter) pt-3 pb-2 md:-mt-3">
        {selectionEnabled && selectedResourceCount > 0 ? selectionBar : searchToolbar}
      </div>
      {isPhone && countLabel ? (
        <p role="status" className="sr-only">
          {countLabel}
        </p>
      ) : null}
      <div
        data-slot="resource-content"
        data-file-drop-active={fileDropTargetId === "resources" ? "true" : undefined}
        className="mx-1 mb-1 flex shrink-0 grow flex-col gap-5 rounded-panel px-[calc(var(--gutter)-var(--space-4))] pt-3 pb-8 -outline-offset-1 outline-(--line-strong) max-md:pb-6 data-[file-drop-active=true]:bg-(--fill-1) data-[file-drop-active=true]:outline-1 data-[file-drop-active=true]:outline-dashed"
        onDragLeave={(event) => {
          // Every file crossed on the way says it was left.
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
            setFileDropTargetId("");
          }
        }}
        onDragOver={(event) => {
          handleExternalFileDragOver(event, "resources");
        }}
        onDrop={(event) => {
          uploadDroppedFiles(event, activeResourceCollection ?? null);
        }}
      >
        {loadFailed ? null : problemBlock}
        {uploadReselectionError ? (
          <Notice onDismiss={() => setUploadReselectionError(null)}>{uploadReselectionError}</Notice>
        ) : null}
        {activeTagFilter && onTagFilterChange ? (
          <div role="group" aria-label="Active filters" className="flex">
            <Button
              type="button"
              variant="outline"
              size="sm"
              aria-label={`Clear tag filter ${activeTagFilter}`}
              onClick={() => applyTagFilter("")}
            >
              Tag: {activeTagFilter}
              <X aria-hidden="true" />
            </Button>
          </div>
        ) : null}
        {activeResourceCollection ? (
          <ContextMenu>
            <ContextMenuTrigger asChild>
              <div
                role="group"
                aria-label="Active folder"
                tabIndex={0}
                className="-mx-2 flex min-h-(--control) items-center rounded-row focus-visible:outline-2 focus-visible:outline-solid"
                onKeyDown={(event) => handleCollectionKeyDown(event, activeResourceCollection)}
              >
                {/* A grid, because a row takes from every name alike and leaves a short one unreadable. Here
                    only a name that is longer than its share gives way. */}
                <nav
                  aria-label="Folder path"
                  className="grid min-w-0 auto-cols-[minmax(0,max-content)] grid-flow-col grid-cols-[max-content] items-center gap-0.5"
                >
                  {onClearActiveCollection ? (
                    <Button
                      type="button"
                      variant="ghost"
                      className="px-2 text-ink-secondary data-[drop-active=true]:bg-(--fill-1)"
                      data-drop-active={draggedResourceId ? "true" : undefined}
                      onDragOver={(event) => {
                        if (onRemoveResourceFromCollection && draggedResourceId) {
                          event.preventDefault();
                          event.dataTransfer.dropEffect = "move";
                        }
                      }}
                      onDrop={(event) => {
                        void handleAllResourcesDrop(event);
                      }}
                      onClick={navigateToAllResources}
                    >
                      All resources
                    </Button>
                  ) : (
                    <span className="px-2 text-action text-ink-secondary">All resources</span>
                  )}
                  {activeParentCollection && onOpenCollection ? (
                    <>
                      <ChevronRight
                        aria-hidden="true"
                        className="size-4 shrink-0 text-muted-foreground"
                      />
                      <Button
                        type="button"
                        variant="ghost"
                        className="min-w-0 shrink px-2 text-ink-secondary"
                        aria-label={`Go up to folder ${activeParentCollectionName || "Parent folder"}`}
                        onClick={navigateFromActiveFolder}
                      >
                        <span dir="auto" className="truncate">
                          {activeParentCollectionName || "Parent folder"}
                        </span>
                      </Button>
                    </>
                  ) : null}
                  <ChevronRight aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" />
                  {canNavigateFromActiveFolder ? (
                    <Button
                      ref={activeFolderButtonRef}
                      type="button"
                      variant="ghost"
                      className="min-w-0 shrink px-2"
                      aria-current="page"
                      aria-label={activeFolderNavigationLabel}
                      onClick={navigateFromActiveFolder}
                    >
                      <span dir="auto" className="truncate">
                        {activeFolderName}
                      </span>
                    </Button>
                  ) : (
                    <span
                      dir="auto"
                      aria-current="page"
                      className="min-w-0 truncate px-2 text-action"
                    >
                      {activeFolderName}
                    </span>
                  )}
                </nav>
              </div>
            </ContextMenuTrigger>
            <ContextMenuContent>
              {renderCollectionContextMenuContent(activeResourceCollection, { includeOpen: false })}
            </ContextMenuContent>
          </ContextMenu>
        ) : null}
        {onOpenCollection && visibleFolderCollections.length > 0 ? (
          <div role="group" aria-label="Resource folders" className={TILE_GRID}>
            {visibleFolderCollections.map((collection) => (
              <ContextMenu key={collection.collection_id}>
                <ContextMenuTrigger asChild>
                  <Button
                    ref={(element) => {
                      if (element) {
                        folderButtonRefs.current.set(collection.collection_id, element);
                      } else {
                        folderButtonRefs.current.delete(collection.collection_id);
                      }
                    }}
                    type="button"
                    data-slot="resource-folder"
                    variant="outline"
                    className={cn(
                      FOLDER_ROW,
                      "group/folder border border-transparent data-[drop-active=true]:border-dashed data-[drop-active=true]:border-line-strong"
                    )}
                    aria-label={`Open folder ${collection.name}`}
                    data-drop-active={
                      draggedResourceId || fileDropTargetId === collection.collection_id
                        ? "true"
                        : undefined
                    }
                    onDragLeave={(event) => {
                      if (
                        fileDropTargetId === collection.collection_id &&
                        !event.currentTarget.contains(event.relatedTarget as Node | null)
                      ) {
                        setFileDropTargetId("");
                      }
                    }}
                    onDragOver={(event) => {
                      if (handleExternalFileDragOver(event, collection.collection_id)) {
                        event.stopPropagation();
                        return;
                      }
                      if (onAddSelectionToCollection && draggedResourceId) {
                        event.preventDefault();
                        event.dataTransfer.dropEffect = "move";
                      }
                    }}
                    onDrop={(event) => {
                      if (uploadDroppedFiles(event, collection)) {
                        return;
                      }
                      void handleFolderDrop(event, collection);
                    }}
                    onKeyDown={(event) => handleCollectionKeyDown(event, collection)}
                    onClick={(event) => {
                      prepareFolderFocus(event.currentTarget, collection.collection_id);
                      clearSelection();
                      onOpenCollection(collection);
                    }}
                  >
                    <FolderWords collection={collection} />
                  </Button>
                </ContextMenuTrigger>
                <ContextMenuContent
                  onCloseAutoFocus={(event) => {
                    // Open takes the folder away with its menu, and the keyboard goes where the folder’s own
                    // button would have put it.
                    if (!folderButtonRefs.current.has(collection.collection_id)) {
                      event.preventDefault();
                      (activeFolderButtonRef.current ?? searchInputRef.current)?.focus();
                    }
                  }}
                >
                  {renderCollectionContextMenuContent(collection, { includeOpen: true })}
                </ContextMenuContent>
              </ContextMenu>
            ))}
          </div>
        ) : null}
        {!activeResourceCollection &&
        isDeletedResourceView &&
        onRestoreCollection &&
        deletedFolderCollections.length > 0 ? (
          <div
            role="group"
            aria-label="Deleted resource folders"
            className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,17.5rem),1fr))] gap-4 max-md:gap-3"
          >
            {deletedFolderCollections.map((collection) => {
              const restoring = Boolean(restoringCollectionIds[collection.collection_id]);
              return (
                <div
                  key={collection.collection_id}
                  className={cn(FOLDER_ROW, "flex items-center border border-raised-edge bg-raised")}
                >
                  <FolderWords collection={collection} />
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    aria-label={`Restore folder ${collection.name}`}
                    disabled={restoring}
                    onClick={() => {
                      clearSelection();
                      void onRestoreCollection(collection);
                    }}
                  >
                    {restoring ? "Restoring…" : "Restore"}
                  </Button>
                </div>
              );
            })}
          </div>
        ) : null}
        {visibleUploadProgress.length > 0 ? (
          <section
            aria-label="Resource upload progress"
            className="grid grid-cols-1 gap-y-4 rounded-card border border-raised-edge bg-raised bg-clip-padding p-4 md:grid-cols-[minmax(0,1fr)_auto]"
          >
            {shouldCollapseExpiredUploads ? (
              <div className="col-span-full flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-action">
                    {expiredUploadProgress.length.toLocaleString()} uploads need attention
                  </p>
                  <p className="text-caption text-muted-foreground">
                    They took too long. Start them again when you need them.
                  </p>
                </div>
                <Button
                  type="button"
                  variant="ghost"
                  aria-expanded={expiredUploadDetailsOpen}
                  onClick={() => setExpiredUploadDetailsOpen((open) => !open)}
                >
                  {expiredUploadDetailsOpen ? "Hide details" : "Show details"}
                </Button>
              </div>
            ) : null}
            {renderedUploadProgress.map((item) => (
              <UploadRow
                key={item.id}
                item={item}
                isShared={visibleUploadProgress.some(
                  (other) =>
                    other.id !== item.id && item.sessionId && other.sessionId === item.sessionId
                )}
                onReselect={requestUploadReselection}
                onPause={onPauseUploadProgress}
                onCancel={onCancelUploadProgress}
                onDismiss={onDismissUploadProgress}
              />
            ))}
          </section>
        ) : null}
        {loading ? (
          loadingShapes
        ) : loadFailed && problemBlock ? (
          problemBlock
        ) : cardResources.length === 0 ? (
          // Folders that did not come leave this just as bare, so while something went wrong it is not
          // called empty.
          error ? null : (
            <EmptyState
              title={emptyState.title}
              className="py-24 max-md:py-16"
              action={
                emptyState.step ? (
                  <Button
                    type="button"
                    variant="outline"
                    disabled={uploading && emptyState.step.does === "upload"}
                    onClick={takeEmptyStep}
                  >
                    {emptyState.step.label}
                  </Button>
                ) : null
              }
            >
              {emptyState.words}
            </EmptyState>
          )
        ) : (
          <>
            {effectiveResourceViewMode === "table" ? (
              renderTable(
                <>
                  {renderSpacer(tableTopSpacerHeight)}
                  {tableResources.map((resource, rowOffset) =>
                    renderRow(resource, tableStartIndex + rowOffset + 2)
                  )}
                  {renderSpacer(tableBottomSpacerHeight)}
                </>
              )
            ) : (
              <div
                data-slot="resource-tiles"
                data-selecting={selectedResourceCount > 0 ? "true" : undefined}
                className={cn(TILE_GRID, "group/tiles")}
              >
                {resourceGridEntries.map((entry) =>
                  entry.kind === "label" ? (
                    <h2
                      key={`label:${entry.label}`}
                      className="col-span-full mt-2 text-caption font-medium text-muted-foreground first:mt-0"
                    >
                      {entry.label}
                    </h2>
                  ) : (
                    renderTile(entry.resource)
                  )
                )}
              </div>
            )}
            {hasMore ? (
              <div
                ref={loadMoreRef}
                // The button goes with the last of the list, and the keyboard then goes to the file above it.
                data-file-id={cardResources[cardResources.length - 1]?.file_id}
                className="flex flex-wrap items-center justify-center gap-x-3 gap-y-2"
              >
                {loadMoreFailed ? (
                  <p role="alert" className="text-body text-ink-secondary">
                    The rest of the list didn’t load.
                  </p>
                ) : null}
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => {
                    if (!loadingMore) {
                      onLoadMore();
                    }
                  }}
                  // Not `disabled`, which would drop the keyboard while the files come in.
                  aria-disabled={loadingMore}
                >
                  {loadingMore ? "Loading…" : loadMoreFailed ? "Try again" : "Load more"}
                </Button>
              </div>
            ) : null}
          </>
        )}
      </div>
      <NameDialog
        open={newFolderDialogOpen}
        onClose={closeNewFolderDialog}
        heading="New folder"
        fieldId="resource-browser-new-folder-input"
        label="Folder name"
        value={newFolderName}
        onValueChange={setNewFolderName}
        saving={newFolderSaving}
        error={newFolderError}
        canSave={canCreateEmptyFolder}
        onSave={() => {
          void createEmptyFolder();
        }}
        saveLabel="Create"
        savingLabel="Creating…"
      />
      <NameDialog
        open={Boolean(renameTarget)}
        onClose={closeRenameDialog}
        heading={renameTarget?.kind === "collection" ? "Rename folder" : "Rename resource"}
        fieldId="resource-browser-rename-input"
        label="Name"
        value={renameInput}
        onValueChange={setRenameInput}
        saving={renameSaving}
        error={renameError}
        canSave={canSaveRename}
        onSave={() => {
          void saveRename();
        }}
        saveLabel="Rename"
        savingLabel="Renaming…"
        onCloseAutoFocus={returnToFile}
      />
      <ResourceShareSheet
        open={bulkShareOpen}
        onOpenChange={(open) => {
          if (open) {
            setBulkShareOpen(true);
          } else {
            closeBulkShareSheet();
          }
        }}
        subject={plural(selectedResourceCount, "item")}
        description={`Add a person or team that can read ${
          selectedResourceCount === 1 ? "this resource" : "these resources"
        }.`}
        idPrefix="resource-bulk-share"
        grantee={bulkShareGrantee}
        onGranteeChange={setBulkShareGrantee}
        onSearchShareTargets={onSearchShareTargets}
        submitLabel="Share selected"
        saving={bulkShareSaving}
        canSubmit={canGrantBulkShare}
        onSubmit={() => {
          void createBulkShareGrants();
        }}
        error={bulkShareError}
        // Once they are shared the bar it was opened from is gone.
        onCloseAutoFocus={returnToFile}
      />
      {collectionShareTarget ? (
        <ResourceShareSheet
          open
          onOpenChange={(open) => {
            if (!open) {
              closeCollectionShareSheet();
            }
          }}
          subject={collectionShareTarget.name}
          description="Add a person or team that can read every resource in this folder."
          idPrefix="resource-folder-share"
          grantee={collectionShareGrantee}
          onGranteeChange={setCollectionShareGrantee}
          onSearchShareTargets={onSearchShareTargets}
          submitLabel="Share folder"
          saving={collectionShareSaving}
          canSubmit={canGrantCollectionShare}
          onSubmit={() => {
            void createCollectionShareGrantsForSheet();
          }}
          error={collectionShareError}
        >
          {onLoadCollectionShareGrants ? (
            <CollectionAccessList
              collection={collectionShareTarget}
              load={onLoadCollectionShareGrants}
              revoke={onRevokeCollectionShareGrant}
            />
          ) : null}
        </ResourceShareSheet>
      ) : null}
      {shareSheetResource ? (
        <ResourceShareSheet
          open
          onOpenChange={(open) => {
            if (!open) {
              closeShareSheet();
            }
          }}
          subject={resourceDisplayName(shareSheetResource)}
          description="Add a person or team that can read this resource."
          idPrefix="resource-share"
          grantee={shareGrantee}
          onGranteeChange={setShareGrantee}
          onSearchShareTargets={onSearchShareTargets}
          submitLabel="Share"
          saving={shareSaving}
          canSubmit={canGrantShare}
          onSubmit={() => {
            void createShareGrantForSheet();
          }}
          error={shareGrantsError}
          onCloseAutoFocus={returnToFile}
        >
          {shareGrantsWithheld ? null : (
            <ResourceAccessList
              grants={shareSheetGrants}
              loading={shareGrantsLoading}
              failed={shareGrantsUnknown}
              onRetry={() => {
                void loadShareGrantsForResource(shareSheetResource);
              }}
              revokingById={shareRevokingById}
              onRevoke={
                onRevokeResourceShareGrant
                  ? (grant) => {
                      void revokeShareGrantForSheet(grant);
                    }
                  : undefined
              }
            />
          )}
        </ResourceShareSheet>
      ) : null}
      <Sheet open={resourceFiltersOpen} onOpenChange={setResourceFiltersOpen}>
        <SheetContent
          side={isPhone ? "bottom" : "right"}
          aria-describedby={undefined}
          className={RESOURCE_SHEET_FRAME}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            filtersTriggerRef.current?.focus();
          }}
        >
          <SheetHeader>
            <SheetTitle>Filters</SheetTitle>
          </SheetHeader>
          <div className={RESOURCE_SHEET_BODY}>
            {/* A phone has one view, so there is nothing to choose. */}
            {isPhone ? null : (
              <ToggleField label="View">
                {(labelId) => (
                  <ToggleGroup
                    type="single"
                    aria-labelledby={labelId}
                    value={effectiveResourceViewMode}
                    onValueChange={(value) => {
                      if (value === "cards" || value === "table") {
                        resetTableScroll();
                        setResourceViewMode(value);
                      }
                    }}
                    className="flex w-full"
                  >
                    <ToggleGroupItem value="cards" className="flex-1">
                      <LayoutGrid aria-hidden="true" />
                      Cards
                    </ToggleGroupItem>
                    <ToggleGroupItem value="table" className="flex-1">
                      <Table2 aria-hidden="true" />
                      Table
                    </ToggleGroupItem>
                  </ToggleGroup>
                )}
              </ToggleField>
            )}
            <FilterGroup
              label="Type"
              options={kindFilters}
              value={kindFilter}
              onChange={(value) => changeFilter(() => onKindFilterChange(value))}
            />
            <FilterGroup
              label="Source"
              options={sourceFilters}
              value={sourceFilter}
              onChange={(value) => changeFilter(() => onSourceFilterChange(value))}
            />
            <FilterGroup
              label="Sharing"
              options={sharingFilters}
              value={sharingFilter}
              onChange={(value) => changeFilter(() => onSharingFilterChange?.(value))}
            />
            <FilterGroup
              label="Lifecycle"
              options={statusFilters}
              value={statusFilter}
              onChange={(value) => changeFilter(() => onStatusFilterChange?.(value))}
            />
            <div className="flex gap-2 pt-1 max-md:pt-2 [&>*]:flex-1">
              <Button type="button" variant="outline" onClick={resetFilters}>
                Reset
              </Button>
              <Button type="button" onClick={() => setResourceFiltersOpen(false)}>
                Done
              </Button>
            </div>
          </div>
        </SheetContent>
      </Sheet>
    </section>
  );
}

const collectionCountLabel = (collection: ResourceCollectionRecord): string =>
  plural(collection.resource_count, "item");

function FolderWords({ collection }: { collection: ResourceCollectionRecord }) {
  return (
    <>
      <Folder aria-hidden="true" className="size-4 shrink-0 text-ink-secondary" />
      <span className="grid min-w-0 flex-1 gap-0.5">
        <span dir="auto" className="truncate text-left text-small font-medium">
          {collection.name}
        </span>
        <span className="text-caption text-muted-foreground group-hover/folder:text-ink-secondary group-active/folder:text-ink-secondary">
          {collectionCountLabel(collection)}
        </span>
      </span>
    </>
  );
}

/** One upload: its name and how much has arrived, what it is doing, and what you can do about it. */
function UploadRow({
  item,
  isShared,
  onReselect,
  onPause,
  onCancel,
  onDismiss,
}: {
  item: ResourceUploadProgress;
  /** Whether other files that were chosen with this one are paused and canceled together with it. */
  isShared: boolean;
  onReselect: (item: ResourceUploadProgress) => void;
  onPause?: (item: ResourceUploadProgress) => void;
  onCancel?: (item: ResourceUploadProgress) => void;
  onDismiss?: (item: ResourceUploadProgress) => void;
}) {
  const totalBytes = Math.max(0, Number(item.totalBytes) || 0);
  const bytesVerified = Math.min(totalBytes, Math.max(0, Number(item.bytesVerified) || 0));
  const percent = totalBytes > 0 ? Math.round((bytesVerified / totalBytes) * 100) : 0;
  const recoveryLabel = uploadProgressRecoveryLabel(item.status);
  const note =
    uploadProgressErrorLabel(item.error) ??
    (recoveryLabel ? `Choose the same ${item.relativePath ? "folder" : "file"} to continue.` : null);
  const all = isShared ? " all" : "";
  const whatEnds = isShared ? `all files chosen with ${item.fileName}` : `${item.fileName} upload`;
  const actions: Array<{ label: string; name: string; tonal?: boolean; run: () => void }> = [];
  if (recoveryLabel) {
    actions.push({
      label: recoveryLabel,
      name:
        recoveryLabel === "Resume"
          ? `Resume ${item.fileName} upload`
          : `Try ${item.fileName} upload again`,
      tonal: true,
      run: () => onReselect(item),
    });
  }
  if (onPause && canPauseUploadProgress(item)) {
    actions.push({
      label: `Pause${all}`,
      name: `Pause ${whatEnds}`,
      tonal: true,
      run: () => onPause(item),
    });
  }
  if (onCancel && canCancelUploadProgress(item)) {
    actions.push({
      label: `Cancel${all}`,
      name: `Cancel ${whatEnds}`,
      run: () => onCancel(item),
    });
  }
  if (onDismiss && canDismissUploadProgress(item.status)) {
    actions.push({
      label: "Dismiss",
      name: `Dismiss ${item.fileName} upload`,
      run: () => onDismiss(item),
    });
  }
  return (
    // The columns are the card's, so every line is as long as the next whatever its buttons say.
    <div className="col-span-full grid grid-cols-subgrid items-end gap-y-2">
      <div className="grid min-w-0 grid-cols-1 gap-1.5">
        <Progress
          yours
          className="grid-cols-1"
          value={percent}
          label={
            // Drawn in two, said as one.
            <MiddleTruncate aria-label={item.fileName} tail={resourceNameTail(item.fileName)}>
              {item.fileName}
            </MiddleTruncate>
          }
          detail={
            totalBytes > 0 ? `${formatBytes(bytesVerified)} of ${formatBytes(totalBytes)}` : undefined
          }
        />
        <p className="text-caption text-muted-foreground">
          <span className="font-medium text-ink-secondary">
            {uploadProgressStatusLabel(item.status)}
          </span>
          {note ? <span> · {note}</span> : null}
        </p>
      </div>
      {actions.length > 0 ? (
        <div className="flex flex-wrap gap-2 md:pl-6">
          {actions.map((action) => (
            <Button
              key={action.label}
              type="button"
              variant={action.tonal ? "outline" : "ghost"}
              size="sm"
              aria-label={action.name}
              onClick={action.run}
            >
              {action.label}
            </Button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** A caption over a row of choices, which is also what the row is called. */
function ToggleField({
  label,
  children,
}: {
  label: string;
  children: (labelId: string) => ReactNode;
}) {
  const labelId = useId();
  return (
    <div className="grid gap-2">
      <p id={labelId} className="text-caption font-medium text-muted-foreground">
        {label}
      </p>
      {children(labelId)}
    </div>
  );
}

function FilterGroup<Value extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: ReadonlyArray<{ value: Value; label: string }>;
  value: Value;
  onChange: (value: Value) => void;
}) {
  return (
    <ToggleField label={label}>
      {(labelId) => (
        <ToggleGroup
          type="single"
          variant="chip"
          aria-labelledby={labelId}
          value={value}
          onValueChange={(next) => {
            // Pressing the chip that is on hands back nothing: there is always one choice.
            if (next) {
              onChange(next as Value);
            }
          }}
        >
          {options.map((option) => (
            <ToggleGroupItem key={option.value} value={option.value}>
              {option.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      )}
    </ToggleField>
  );
}

/** One field, one name: a new folder, or a new name for something. Enter saves. */
function NameDialog({
  open,
  onClose,
  heading,
  fieldId,
  label,
  value,
  onValueChange,
  saving,
  error,
  canSave,
  onSave,
  saveLabel,
  savingLabel,
  onCloseAutoFocus,
}: {
  open: boolean;
  onClose: () => void;
  heading: string;
  fieldId: string;
  label: string;
  value: string;
  onValueChange: (value: string) => void;
  saving: boolean;
  error: string | null;
  canSave: boolean;
  onSave: () => void;
  saveLabel: string;
  savingLabel: string;
  onCloseAutoFocus?: (event: Event) => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  // Nothing can be typed while it saves, so a name that is refused has to be given the keyboard again.
  useEffect(() => {
    if (error) {
      inputRef.current?.focus();
    }
  }, [error]);
  const submit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    if (canSave) {
      onSave();
    }
  };
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) {
          onClose();
        }
      }}
    >
      <DialogContent
        aria-describedby={undefined}
        // Not `autoFocus`, which is there before the dialog has seen where the keyboard was.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          inputRef.current?.focus();
        }}
        onCloseAutoFocus={onCloseAutoFocus}
      >
        <DialogHeader>
          <DialogTitle>{heading}</DialogTitle>
        </DialogHeader>
        <form className="grid gap-4" onSubmit={submit}>
          <Field
            label={label}
            htmlFor={fieldId}
            error={
              error
                ? (readResourceError(error).message ??
                  "It wasn’t saved. Check your connection, then try again.")
                : undefined
            }
          >
            <Input
              ref={inputRef}
              id={fieldId}
              value={value}
              onChange={(event) => onValueChange(event.target.value)}
              disabled={saving}
              aria-invalid={error ? true : undefined}
              aria-describedby={error ? `${fieldId}-note` : undefined}
              autoComplete="off"
            />
          </Field>
          <DialogFooter>
            <Button type="button" variant="ghost" onClick={onClose} disabled={saving}>
              Cancel
            </Button>
            <Button type="submit" disabled={!canSave}>
              {saving ? savingLabel : saveLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
