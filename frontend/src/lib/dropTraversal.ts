import { bundleRootForRelativePath } from "./pendingBundles";
import { firstBundleSegmentIndex, isDirectoryBundleName } from "./specialFormats";

// Drag-and-drop directory traversal for upload drops.
//
// Browsers expose dropped directories only through the (webkit-prefixed but
// universally shipped) FileSystem Entry API on DataTransferItem. Reading
// `event.dataTransfer.files` flat — what this app did before — hands Chrome's
// zero-byte directory pseudo-File to the upload pipeline, which is why dropped
// folders "uploaded" as one broken file.
//
// Two hard rules of that API shape everything here:
// 1. `webkitGetAsEntry()` is only valid DURING the drop event dispatch — the
//    entries must be snapshotted synchronously (`snapshotDropPayload`) before
//    any `await`; the async walk (`collectDroppedFiles`) then runs on the
//    snapshot.
// 2. `DirectoryReader.readEntries` returns AT MOST 100 entries per call in
//    Chromium and must be re-called until it yields an empty batch; a single
//    call silently truncates big scientific folders.
//
// Files found under a dropped directory get `webkitRelativePath` synthesized
// (Object.defineProperty — the property is a read-only getter) so the entire
// existing pipeline — upload-session `relative_path`, OME-Zarr bundle
// detection, composer bundle chips — treats a dropped folder exactly like a
// folder chosen via the `webkitdirectory` picker. Files dropped loose keep
// their native empty `webkitRelativePath`, matching picker parity.

export type DropIssue =
  | { kind: "entry-error"; path: string; message: string }
  | { kind: "too-many-files"; limit: number }
  | { kind: "empty-directory"; name: string }
  /** A store that is left out. `isTooLarge` says that it has too many files by itself. */
  | { kind: "truncated-bundle"; name: string; isTooLarge: boolean }
  /** A store that is left out, because what lies at `path` in it cannot be read. */
  | { kind: "unreadable-bundle"; name: string; path: string }
  /** A store at `path` in the drop that is left out, because one of the same name goes up. */
  | { kind: "repeated-bundle"; path: string };

/**
 * True only for drags that originate outside the page (OS file managers).
 * Browsers also put "Files" in types for in-page image/link drags, but those
 * carry text/html or text/uri-list alongside — a pure OS file drag does not.
 * Without this, dragging a chat figure summons the drop overlay.
 */
export const isOsFileDrag = (
  dataTransfer: { types?: readonly string[] } | null | undefined
): boolean => {
  const types = Array.from(dataTransfer?.types ?? []);
  return (
    types.includes("Files") &&
    !types.includes("text/html") &&
    !types.includes("text/uri-list")
  );
};

export type DropCollection = {
  files: File[];
  /** Top-level directory names, in drop order. */
  topLevelDirectories: string[];
  /** OS metadata junk skipped during the walk (.DS_Store and friends). */
  skippedJunkCount: number;
  issues: DropIssue[];
};

/** The most files of one drop. Each becomes a resource, of which one request names no more than this. */
export const MAX_DROPPED_FILES = 10_000;

/** The most files of all directory bundles in one drop, which become one resource each. It mirrors the
 * server's per-upload-session file cap (uploadSessionMaxFilesPerBatch). */
export const MAX_BUNDLE_FILES = 50_000;

/** The name of a store in `files` that one in `attached` has, too. A store goes up under its own name
 * wherever it lies, so two of one name cannot go up together: their files would be the same. */
export const repeatedBundle = (
  attached: readonly File[],
  files: readonly File[]
): string | null => {
  const roots = (list: readonly File[]) =>
    list.map((file) => bundleRootForRelativePath(file.webkitRelativePath));
  const names = new Set(roots(attached));
  return roots(files).find((name) => name !== null && names.has(name)) ?? null;
};

/** Whether so many files can go up together. */
export const fitsOneUpload = (files: readonly File[]): boolean => {
  const inBundles = files.filter((file) => bundleRootForRelativePath(file.webkitRelativePath)).length;
  return inBundles <= MAX_BUNDLE_FILES && files.length - inBundles <= MAX_DROPPED_FILES;
};

// OS metadata files that users never mean to upload. Deliberately NOT a
// blanket dotfile filter: OME-Zarr stores depend on dotfiles (.zattrs,
// .zgroup, .zarray) and stripping them would corrupt every dropped store.
const JUNK_FILE_NAMES = new Set([".ds_store", "thumbs.db", "desktop.ini"]);

const isJunkFileName = (name: string): boolean => {
  const lower = name.toLowerCase();
  // "._*" are AppleDouble resource forks shadowing real files.
  return JUNK_FILE_NAMES.has(lower) || lower.startsWith("._");
};

// Minimal structural types for the Entry API — lib.dom's typings for it are
// incomplete, and structural types keep the walker unit-testable with fakes.
export type FileEntryLike = {
  isFile: true;
  isDirectory: false;
  name: string;
  fullPath: string;
  file: (onSuccess: (file: File) => void, onError: (error: unknown) => void) => void;
};

export type DirectoryEntryLike = {
  isFile: false;
  isDirectory: true;
  name: string;
  fullPath: string;
  createReader: () => {
    readEntries: (
      onSuccess: (entries: Array<FileEntryLike | DirectoryEntryLike>) => void,
      onError: (error: unknown) => void
    ) => void;
  };
};

export type EntryLike = FileEntryLike | DirectoryEntryLike;

export type DropPayload = {
  entries: EntryLike[];
  /** Flat fallback when the browser exposes no entries (no directory support). */
  fallbackFiles: File[];
};

/**
 * Synchronous snapshot of a drop's DataTransfer. MUST be called inside the
 * drop event handler, before any await — the items list is neutered as soon
 * as the event dispatch ends.
 */
export function snapshotDropPayload(dataTransfer: DataTransfer): DropPayload {
  const entries: EntryLike[] = [];
  const items = dataTransfer.items;
  if (items) {
    for (let index = 0; index < items.length; index += 1) {
      const item = items[index];
      if (item.kind !== "file") {
        continue;
      }
      const getEntry = (
        item as DataTransferItem & { webkitGetAsEntry?: () => unknown }
      ).webkitGetAsEntry;
      const entry = typeof getEntry === "function" ? getEntry.call(item) : null;
      if (entry) {
        entries.push(entry as EntryLike);
      }
    }
  }
  return { entries, fallbackFiles: Array.from(dataTransfer.files ?? []) };
}

const entryFile = (entry: FileEntryLike): Promise<File> =>
  new Promise((resolve, reject) => {
    entry.file(resolve, reject);
  });

const readAllDirectoryEntries = async (
  directory: DirectoryEntryLike
): Promise<EntryLike[]> => {
  const reader = directory.createReader();
  const all: EntryLike[] = [];
  // Chromium batches at 100 entries per readEntries call; drain until empty.
  for (;;) {
    const batch = await new Promise<EntryLike[]>((resolve, reject) => {
      reader.readEntries(resolve, reject);
    });
    if (batch.length === 0) {
      return all;
    }
    // Loop, not push(...batch): Firefox returns entire directories in ONE
    // batch, and spreading ~125k+ arguments overflows V8's argument limit.
    for (const entry of batch) {
      all.push(entry);
    }
  }
};

const relativePathForEntry = (entry: EntryLike, pathBase: number): string =>
  entry.fullPath.slice(pathBase).replace(/^\/+/, "");

// Directory-bundle roots come from the shared special-format registry.
const isZarrDirectoryName = isDirectoryBundleName;

const defineRelativePath = (file: File, relativePath: string): File => {
  try {
    Object.defineProperty(file, "webkitRelativePath", {
      value: relativePath,
      configurable: true,
    });
  } catch {
    // Non-configurable in some exotic environment: the file still uploads,
    // just without folder placement — strictly better than dropping it.
  }
  return file;
};

const describeError = (error: unknown): string => {
  if (error instanceof Error) {
    return error.message;
  }
  const name = (error as { name?: string } | null)?.name;
  return name ? String(name) : "could not be read";
};

/**
 * Walk a snapshotted drop payload into upload-ready File objects.
 *
 * - Files inside dropped directories get `webkitRelativePath` synthesized
 *   from the entry's fullPath (picker parity); loose files keep it empty.
 * - OS junk is skipped and counted; unreadable entries become issues and the
 *   walk continues — one locked file must not sink a 5,000-file drop. A store
 *   with an unreadable entry is left out, though: it is one thing.
 * - The walk stops at MAX_DROPPED_FILES files outside of stores, with a
 *   `too-many-files` issue. A store that does not fit into MAX_BUNDLE_FILES is
 *   left out. The user hears about both before gigabytes are hashed.
 */
export async function collectDroppedFiles(payload: DropPayload): Promise<DropCollection> {
  const collection: DropCollection = {
    files: [],
    topLevelDirectories: [],
    skippedJunkCount: 0,
    issues: [],
  };

  if (payload.entries.length === 0) {
    // No Entry API: keep the flat file list (pre-existing behavior), minus junk.
    for (const file of payload.fallbackFiles) {
      if (isJunkFileName(file.name)) {
        collection.skippedJunkCount += 1;
        continue;
      }
      collection.files.push(file);
    }
    return collection;
  }

  let capped = false;
  let looseFiles = 0;
  let bundleFiles = 0;
  const bundleNames = new Set<string>();

  /** What was found of a zarr store. It goes up as a whole or not at all: the server would take a part
   * of it for all of it. `leftOut` says why it does not go up. */
  type FoundStore = { name: string; files: File[]; leftOut: DropIssue | null };

  type WalkContext = {
    underDirectory: boolean;
    /** Chars to strip from entry.fullPath when synthesizing relative paths. */
    pathBase: number;
    /** The enclosing zarr store, when inside one. */
    store: FoundStore | null;
  };

  const cannotRead = (entry: EntryLike, { pathBase, store }: WalkContext, error: unknown): void => {
    const path = relativePathForEntry(entry, pathBase);
    const issue: DropIssue = { kind: "entry-error", path, message: describeError(error) };
    if (!store) {
      collection.issues.push(issue);
      return;
    }
    const { name } = store;
    store.leftOut =
      path === name ? issue : { kind: "unreadable-bundle", name, path: path.slice(name.length + 1) };
  };

  const walk = async (entry: EntryLike, context: WalkContext): Promise<void> => {
    const { store } = context;
    if (capped || store?.leftOut) {
      return;
    }
    if (entry.isFile) {
      if (isJunkFileName(entry.name)) {
        collection.skippedJunkCount += 1;
        return;
      }
      if (store && bundleFiles + store.files.length >= MAX_BUNDLE_FILES) {
        const isTooLarge = store.files.length >= MAX_BUNDLE_FILES;
        store.leftOut = { kind: "truncated-bundle", name: store.name, isTooLarge };
        return;
      }
      if (!store && looseFiles >= MAX_DROPPED_FILES) {
        capped = true;
        collection.issues.push({ kind: "too-many-files", limit: MAX_DROPPED_FILES });
        return;
      }
      try {
        const file = await entryFile(entry);
        (store ?? collection).files.push(
          context.underDirectory
            ? defineRelativePath(file, relativePathForEntry(entry, context.pathBase))
            : file
        );
        looseFiles += store ? 0 : 1;
      } catch (error) {
        cannotRead(entry, context, error);
      }
      return;
    }
    // Re-root at the first .zarr segment: the server detects bundles by the
    // TOP relative-path segment only, so a store nested inside a dropped
    // folder (run7/scan.zarr/…) would otherwise explode into thousands of
    // loose resources. Rooting its subtree at the store (scan.zarr/…) makes a
    // nested store upload identically to a directly-dropped one. First .zarr
    // wins — zarr-within-zarr is one store.
    const found: FoundStore | null =
      !store && isZarrDirectoryName(entry.name)
        ? { name: entry.name, files: [], leftOut: null }
        : null;
    if (found && bundleNames.has(found.name)) {
      const path = relativePathForEntry(entry, context.pathBase);
      collection.issues.push({ kind: "repeated-bundle", path });
      return;
    }
    const childContext: WalkContext = found
      ? { underDirectory: true, pathBase: entry.fullPath.length - entry.name.length, store: found }
      : { ...context, underDirectory: true };
    try {
      const children = await readAllDirectoryEntries(entry);
      for (const child of children) {
        await walk(child, childContext);
        if (capped || childContext.store?.leftOut) {
          break;
        }
      }
    } catch (error) {
      cannotRead(entry, childContext, error);
    }
    if (found?.leftOut) {
      collection.issues.push(found.leftOut);
    } else if (found?.files.length) {
      collection.files = collection.files.concat(found.files);
      bundleFiles += found.files.length;
      bundleNames.add(found.name);
    }
  };

  const rootContext: WalkContext = { underDirectory: false, pathBase: 0, store: null };
  for (const entry of payload.entries) {
    if (entry.isDirectory) {
      collection.topLevelDirectories.push(entry.name);
      const before = collection.files.length;
      const issuesBefore = collection.issues.length;
      await walk(entry, rootContext);
      // A folder of which nothing goes up for another reason is not called empty as well.
      if (collection.files.length === before && collection.issues.length === issuesBefore) {
        collection.issues.push({ kind: "empty-directory", name: entry.name });
      }
    } else {
      await walk(entry, rootContext);
    }
    if (capped) {
      break;
    }
  }

  return collection;
}

/**
 * One-call convenience for drop handlers: synchronous snapshot + async walk.
 * Call synchronously inside the drop event handler and await the result.
 */
export function collectFilesFromDataTransfer(
  dataTransfer: DataTransfer
): Promise<DropCollection> {
  return collectDroppedFiles(snapshotDropPayload(dataTransfer));
}

/**
 * Human-readable summary of a drop's problems, or null when there is nothing
 * the user needs to hear. Junk skipping is deliberately silent — stripping
 * .DS_Store is the expected behavior, not news.
 */
export function summarizeDropIssues(collection: DropCollection): string | null {
  const parts: string[] = [];
  const capIssue = collection.issues.find((issue) => issue.kind === "too-many-files");
  if (capIssue && capIssue.kind === "too-many-files") {
    parts.push(
      `Drops are limited to ${capIssue.limit.toLocaleString()} files — the first ${capIssue.limit.toLocaleString()} were kept. Split larger folders into separate drops.`
    );
  }
  const emptyDirectories = collection.issues.filter(
    (issue): issue is Extract<DropIssue, { kind: "empty-directory" }> =>
      issue.kind === "empty-directory"
  );
  if (emptyDirectories.length === 1) {
    parts.push(`"${emptyDirectories[0].name}" contained no uploadable files.`);
  } else if (emptyDirectories.length > 1) {
    parts.push(`${emptyDirectories.length} dropped folders contained no uploadable files.`);
  }
  const readErrors = collection.issues.filter((issue) => issue.kind === "entry-error");
  if (readErrors.length === 1 && readErrors[0].kind === "entry-error") {
    parts.push(`"${readErrors[0].path}" could not be read and was skipped.`);
  } else if (readErrors.length > 1) {
    parts.push(`${readErrors.length} items could not be read and were skipped.`);
  }
  const repeated = collection.issues.filter((issue) => issue.kind === "repeated-bundle");
  if (repeated.length === 1) {
    parts.push(
      `"${repeated[0].path}" was skipped: another folder in this drop has the same name. Drop it on its own.`
    );
  } else if (repeated.length > 1) {
    parts.push(
      `${repeated.length} OME-Zarr folders were skipped: others in this drop have the same name. Drop them one by one.`
    );
  }
  const limit = MAX_BUNDLE_FILES.toLocaleString();
  for (const issue of collection.issues) {
    if (issue.kind === "truncated-bundle") {
      parts.push(
        issue.isTooLarge
          ? `"${issue.name}" has more than ${limit} files, which is the most for one upload. Write it with larger chunks or with shards.`
          : `"${issue.name}" was skipped: the OME-Zarr folders in this drop have more than ${limit} files together. Drop it on its own.`
      );
    } else if (issue.kind === "unreadable-bundle") {
      parts.push(`"${issue.name}" was skipped: "${issue.path}" in it could not be read.`);
    }
  }
  return parts.length > 0 ? parts.join(" ") : null;
}

/**
 * Normalize PICKER-selected files into the same hardened shape as drops —
 * this is what makes one attach affordance safe for every input: the browser
 * can't unify the pickers (a webkitdirectory input selects only directories),
 * but the funnel behind them is one code path.
 *
 * - OS junk is stripped (never inside-picker feedback, so it is counted).
 * - A directory bundle nested below the picked root is RE-ROOTED at the
 *   bundle segment, exactly like the drop walk: picking a zarr's parent must
 *   not explode the store into loose per-chunk resources.
 * - The file caps mirror the drop semantics: keep the first MAX_DROPPED_FILES,
 *   and leave out any bundle that does not fit into MAX_BUNDLE_FILES as a whole.
 * - So do the names: of two bundles with one name, only the first goes up.
 * - An empty selection (or one that was all junk) is reported, not swallowed.
 */
export function normalizePickedFiles(files: readonly File[]): DropCollection {
  const collection: DropCollection = {
    files: [],
    topLevelDirectories: [],
    skippedJunkCount: 0,
    issues: [],
  };
  const seenTopDirectories = new Set<string>();
  const picked: Array<{ file: File; bundle: string | null }> = [];
  const filesByBundle = new Map<string, number>();

  for (const file of files) {
    const nativePath = file.webkitRelativePath ?? "";
    // Record the picked folder before any skip: even an all-junk folder
    // should be reportable by name.
    const nativeTop = nativePath.includes("/") ? nativePath.split("/")[0] : "";
    if (nativeTop && !seenTopDirectories.has(nativeTop)) {
      seenTopDirectories.add(nativeTop);
      collection.topLevelDirectories.push(nativeTop);
    }
    if (isJunkFileName(file.name)) {
      collection.skippedJunkCount += 1;
      continue;
    }
    const segments = nativePath.split("/");
    const bundleIndex = firstBundleSegmentIndex(nativePath);
    const relativePath = segments.slice(Math.max(0, bundleIndex)).join("/");
    // Its place in the picked folder tells a bundle from another one of the same name.
    const bundle = bundleIndex < 0 ? null : segments.slice(0, bundleIndex + 1).join("/");
    if (bundle) {
      filesByBundle.set(bundle, (filesByBundle.get(bundle) ?? 0) + 1);
    }
    picked.push({
      file: relativePath !== nativePath ? defineRelativePath(file, relativePath) : file,
      bundle,
    });
  }

  let bundleFiles = 0;
  const bundleNames = new Set<string>();
  for (const [path, count] of filesByBundle) {
    const name = path.slice(path.lastIndexOf("/") + 1);
    if (!bundleNames.has(name) && bundleFiles + count <= MAX_BUNDLE_FILES) {
      bundleNames.add(name);
      bundleFiles += count;
      continue;
    }
    collection.issues.push(
      bundleNames.has(name)
        ? { kind: "repeated-bundle", path }
        : { kind: "truncated-bundle", name, isTooLarge: count > MAX_BUNDLE_FILES }
    );
    filesByBundle.delete(path);
  }
  let looseFiles = 0;
  for (const { file, bundle } of picked) {
    if (bundle ? filesByBundle.has(bundle) : looseFiles < MAX_DROPPED_FILES) {
      collection.files.push(file);
    }
    looseFiles += bundle ? 0 : 1;
  }
  if (looseFiles > MAX_DROPPED_FILES) {
    collection.issues.push({ kind: "too-many-files", limit: MAX_DROPPED_FILES });
  }
  if (files.length > 0 && collection.files.length === 0 && collection.issues.length === 0) {
    collection.issues.push({
      kind: "empty-directory",
      name: collection.topLevelDirectories[0] ?? "selection",
    });
  }
  return collection;
}
