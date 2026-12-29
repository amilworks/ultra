import { describe, expect, it } from "vitest";

import {
  collectDroppedFiles,
  normalizePickedFiles,
  isOsFileDrag,
  fitsOneUpload,
  MAX_BUNDLE_FILES,
  MAX_DROPPED_FILES,
  repeatedBundle,
  summarizeDropIssues,
  type DirectoryEntryLike,
  type DropPayload,
  type EntryLike,
  type FileEntryLike,
} from "./dropTraversal";

const fileEntry = (
  fullPath: string,
  options: { failWith?: string } = {}
): FileEntryLike => {
  const name = fullPath.split("/").filter(Boolean).pop() ?? "";
  return {
    isFile: true,
    isDirectory: false,
    name,
    fullPath,
    file: (onSuccess, onError) => {
      if (options.failWith) {
        onError(new Error(options.failWith));
        return;
      }
      onSuccess(new File(["x"], name, { type: "application/octet-stream" }));
    },
  };
};

/** Many files. A real one takes the browser of these tests about 50 µs. */
const manyEntries = (folder: string, count: number): FileEntryLike[] =>
  Array.from({ length: count }, (_, index) => ({
    ...fileEntry(`${folder}/${index}`),
    file: (onSuccess) => onSuccess({ name: String(index) } as File),
  }));

// batchSize models Chromium's 100-entry readEntries pagination.
const directoryEntry = (
  fullPath: string,
  children: EntryLike[],
  options: { batchSize?: number; failWith?: string } = {}
): DirectoryEntryLike => {
  const name = fullPath.split("/").filter(Boolean).pop() ?? "";
  return {
    isFile: false,
    isDirectory: true,
    name,
    fullPath,
    createReader: () => {
      let cursor = 0;
      return {
        readEntries: (onSuccess, onError) => {
          if (options.failWith) {
            onError(new Error(options.failWith));
            return;
          }
          const batch = children.slice(cursor, cursor + (options.batchSize ?? 100));
          cursor += batch.length;
          onSuccess(batch);
        },
      };
    },
  };
};

const payload = (entries: EntryLike[], fallbackFiles: File[] = []): DropPayload => ({
  entries,
  fallbackFiles,
});

describe("collectDroppedFiles", () => {
  it("synthesizes webkitRelativePath for files under a dropped directory", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/experiment_A", [
          fileEntry("/experiment_A/image1.tif"),
          directoryEntry("/experiment_A/masks", [fileEntry("/experiment_A/masks/m1.png")]),
        ]),
      ])
    );
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual([
      "experiment_A/image1.tif",
      "experiment_A/masks/m1.png",
    ]);
    expect(result.topLevelDirectories).toEqual(["experiment_A"]);
    expect(result.issues).toEqual([]);
  });

  it("does not synthesize webkitRelativePath for loose dropped files (picker parity)", async () => {
    const result = await collectDroppedFiles(payload([fileEntry("/photo.jpg")]));
    expect(result.files).toHaveLength(1);
    // jsdom Files lack the property entirely; real browsers report "". Either
    // way the walker must not have defined an own property on a loose file.
    expect(
      Object.getOwnPropertyDescriptor(result.files[0], "webkitRelativePath")
    ).toBeUndefined();
    expect(result.topLevelDirectories).toEqual([]);
  });

  it("drains readEntries past Chromium's 100-entry batches", async () => {
    const children = Array.from({ length: 250 }, (_, index) =>
      fileEntry(`/big/chunk_${index}.bin`)
    );
    const result = await collectDroppedFiles(
      payload([directoryEntry("/big", children, { batchSize: 100 })])
    );
    expect(result.files).toHaveLength(250);
  });

  it("keeps zarr dotfiles but skips OS junk, counting it", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/store.zarr", [
          fileEntry("/store.zarr/.zattrs"),
          fileEntry("/store.zarr/.zgroup"),
          fileEntry("/store.zarr/.DS_Store"),
          fileEntry("/store.zarr/._shadow"),
          fileEntry("/store.zarr/Thumbs.db"),
          fileEntry("/store.zarr/0.0"),
        ]),
      ])
    );
    expect(result.files.map((file) => file.name)).toEqual([".zattrs", ".zgroup", "0.0"]);
    expect(result.skippedJunkCount).toBe(3);
  });

  it("continues past unreadable entries and reports them as issues", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/mixed", [
          fileEntry("/mixed/ok1.dat"),
          fileEntry("/mixed/locked.dat", { failWith: "NotReadableError" }),
          fileEntry("/mixed/ok2.dat"),
        ]),
      ])
    );
    expect(result.files.map((file) => file.name)).toEqual(["ok1.dat", "ok2.dat"]);
    expect(result.issues).toEqual([
      { kind: "entry-error", path: "mixed/locked.dat", message: "NotReadableError" },
    ]);
  });

  it("reports an unreadable directory without sinking sibling entries", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/broken", [], { failWith: "SecurityError" }),
        fileEntry("/fine.txt"),
      ])
    );
    expect(result.files.map((file) => file.name)).toEqual(["fine.txt"]);
    expect(result.issues).toContainEqual({
      kind: "entry-error",
      path: "broken",
      message: "SecurityError",
    });
  });

  it("stops at MAX_DROPPED_FILES with a too-many-files issue", async () => {
    const children = Array.from({ length: MAX_DROPPED_FILES + 5 }, (_, index) =>
      fileEntry(`/huge/f${index}.bin`)
    );
    const result = await collectDroppedFiles(payload([directoryEntry("/huge", children)]));
    expect(result.files).toHaveLength(MAX_DROPPED_FILES);
    expect(result.issues).toContainEqual({
      kind: "too-many-files",
      limit: MAX_DROPPED_FILES,
    });
  });

  it("flags a directory that yields no uploadable files", async () => {
    const result = await collectDroppedFiles(
      payload([directoryEntry("/empty", [fileEntry("/empty/.DS_Store")])])
    );
    expect(result.files).toEqual([]);
    expect(result.issues).toContainEqual({ kind: "empty-directory", name: "empty" });
  });

  it("falls back to the flat file list when no entries exist, minus junk", async () => {
    const keep = new File(["x"], "data.csv");
    const junk = new File(["x"], ".DS_Store");
    const result = await collectDroppedFiles(payload([], [keep, junk]));
    expect(result.files).toEqual([keep]);
    expect(result.skippedJunkCount).toBe(1);
  });

  it("re-roots a zarr store nested inside a dropped folder at the store", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/run7", [
          fileEntry("/run7/notes.txt"),
          directoryEntry("/run7/scan.ome.zarr", [
            fileEntry("/run7/scan.ome.zarr/.zattrs"),
            directoryEntry("/run7/scan.ome.zarr/0", [
              fileEntry("/run7/scan.ome.zarr/0/0.0"),
            ]),
          ]),
        ]),
      ])
    );
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual([
      "run7/notes.txt",
      "scan.ome.zarr/.zattrs",
      "scan.ome.zarr/0/0.0",
    ]);
  });

  it("keeps a directly-dropped zarr rooted at itself and never re-roots within it", async () => {
    const result = await collectDroppedFiles(
      payload([
        directoryEntry("/outer.zarr", [
          fileEntry("/outer.zarr/.zgroup"),
          directoryEntry("/outer.zarr/inner.zarr", [
            fileEntry("/outer.zarr/inner.zarr/.zattrs"),
          ]),
        ]),
      ])
    );
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual([
      "outer.zarr/.zgroup",
      "outer.zarr/inner.zarr/.zattrs",
    ]);
  });

  const storeOf = (name: string, count: number) =>
    directoryEntry(`/${name}`, manyEntries(`/${name}`, count));

  it("takes a zarr store of more files than it takes of others", async () => {
    const entries = [fileEntry("/notes.txt"), storeOf("plate.ome.zarr", MAX_DROPPED_FILES + 1)];
    const result = await collectDroppedFiles(payload(entries));
    expect(result.files).toHaveLength(MAX_DROPPED_FILES + 2);
    expect(result.issues).toEqual([]);
  });

  it("leaves out a store that does not fit beside the others, and goes on after it", async () => {
    const half = MAX_BUNDLE_FILES / 2 + 1;
    const entries = [storeOf("a.zarr", half), storeOf("b.zarr", half), fileEntry("/notes.txt")];
    const result = await collectDroppedFiles(payload(entries));
    expect(result.files).toHaveLength(half + 1);
    expect(result.issues).toEqual([{ kind: "truncated-bundle", name: "b.zarr", isTooLarge: false }]);
    expect(summarizeDropIssues(result)).toBe(
      '"b.zarr" was skipped: the OME-Zarr folders in this drop have more than 50,000 files together. Drop it on its own.'
    );
  });

  it.each([
    ["a file", fileEntry("/run7/scan.zarr/0/1", { failWith: "NotReadableError" }), "0/1"],
    ["a folder", directoryEntry("/run7/scan.zarr/1", [], { failWith: "NotReadableError" }), "1"],
  ])("leaves out a store if %s in it cannot be read, and says so", async (_, unreadable, path) => {
    const store = directoryEntry("/run7/scan.zarr", [
      fileEntry("/run7/scan.zarr/.zattrs"),
      unreadable,
      fileEntry("/run7/scan.zarr/2"),
    ]);
    const result = await collectDroppedFiles(
      payload([directoryEntry("/run7", [store, fileEntry("/run7/notes.txt")])])
    );
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual(["run7/notes.txt"]);
    expect(summarizeDropIssues(result)).toBe(
      `"scan.zarr" was skipped: "${path}" in it could not be read.`
    );
  });

  it("says one thing of a store that cannot be read at all", async () => {
    const store = directoryEntry("/scan.zarr", [], { failWith: "NotReadableError" });
    const result = await collectDroppedFiles(payload([store]));
    expect(result.files).toEqual([]);
    expect(summarizeDropIssues(result)).toBe('"scan.zarr" could not be read and was skipped.');
  });

  it("takes one of two stores of the same name, and says which one it left out", async () => {
    const day = (name: string) => {
      const store = `/study/${name}/scan.zarr`;
      return directoryEntry(`/study/${name}`, [directoryEntry(store, [fileEntry(`${store}/0`)])]);
    };
    const study = directoryEntry("/study", [day("day 1"), day("day 2")]);
    const result = await collectDroppedFiles(payload([study]));
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual(["scan.zarr/0"]);
    expect(summarizeDropIssues(result)).toBe(
      '"study/day 2/scan.zarr" was skipped: another folder in this drop has the same name. Drop it on its own.'
    );
  });

  it("says of a store that is too large by itself that dropping it alone does not help", async () => {
    const store = storeOf("plate.ome.zarr", MAX_BUNDLE_FILES + 1);
    const result = await collectDroppedFiles(payload([directoryEntry("/run7", [store])]));
    expect(result.files).toEqual([]);
    expect(summarizeDropIssues(result)).toBe(
      '"plate.ome.zarr" has more than 50,000 files, which is the most for one upload. Write it with larger chunks or with shards.'
    );
  });
});

describe("isOsFileDrag", () => {
  it("accepts pure OS file drags and rejects in-page image/link drags", () => {
    expect(isOsFileDrag({ types: ["Files"] })).toBe(true);
    expect(isOsFileDrag({ types: ["Files", "text/html", "text/uri-list"] })).toBe(false);
    expect(isOsFileDrag({ types: ["text/plain"] })).toBe(false);
    expect(isOsFileDrag(null)).toBe(false);
  });
});

describe("normalizePickedFiles (picker parity with the drop path)", () => {
  const picked = (relativePath: string, name?: string): File => {
    const fileName = name ?? relativePath.split("/").pop() ?? "file";
    const file = new File(["x"], fileName, { type: "application/octet-stream" });
    Object.defineProperty(file, "webkitRelativePath", {
      value: relativePath,
      configurable: true,
    });
    return file;
  };

  it("re-roots a zarr picked via its PARENT folder (the exploding-store bug)", () => {
    const result = normalizePickedFiles([
      picked("parent/scan.ome.zarr/.zattrs"),
      picked("parent/scan.ome.zarr/0/0.0"),
      picked("parent/notes.txt"),
    ]);
    expect(result.files.map((file) => file.webkitRelativePath)).toEqual([
      "scan.ome.zarr/.zattrs",
      "scan.ome.zarr/0/0.0",
      "parent/notes.txt",
    ]);
  });

  it("keeps a directly-picked zarr rooted at itself", () => {
    const result = normalizePickedFiles([picked("scan.zarr/.zgroup")]);
    expect(result.files[0].webkitRelativePath).toBe("scan.zarr/.zgroup");
  });

  it("strips OS junk from picked folders, counting it", () => {
    const result = normalizePickedFiles([
      picked("store.zarr/.DS_Store", ".DS_Store"),
      picked("store.zarr/.zattrs"),
      picked("store.zarr/._shadow", "._shadow"),
    ]);
    expect(result.files.map((file) => file.name)).toEqual([".zattrs"]);
    expect(result.skippedJunkCount).toBe(2);
  });

  it("reports an all-junk selection instead of a silent no-op", () => {
    const result = normalizePickedFiles([picked("empty/.DS_Store", ".DS_Store")]);
    expect(result.files).toEqual([]);
    expect(result.issues).toContainEqual({ kind: "empty-directory", name: "empty" });
  });

  it("leaves out a bundle that does not fit, like the drop walk", () => {
    const pickedFolder = (name: string, count: number) =>
      Array.from({ length: count }, (_, index) => {
        return { name: `${index}`, webkitRelativePath: `run7/${name}/${index}` } as File;
      });
    const loose = pickedFolder("notes", MAX_DROPPED_FILES + 1);
    const result = normalizePickedFiles([
      ...pickedFolder("a.zarr", 2),
      ...loose,
      ...pickedFolder("large.zarr", MAX_BUNDLE_FILES + 1),
      ...pickedFolder("b.zarr", MAX_BUNDLE_FILES - 1),
    ]);
    expect(result.files).toHaveLength(2 + MAX_DROPPED_FILES);
    expect(result.issues).toEqual([
      { kind: "truncated-bundle", name: "large.zarr", isTooLarge: true },
      { kind: "truncated-bundle", name: "b.zarr", isTooLarge: false },
      { kind: "too-many-files", limit: MAX_DROPPED_FILES },
    ]);
  });

  it("takes one bundle of a name, like the drop walk", () => {
    const first = picked("study/day 1/scan.zarr/0");
    const result = normalizePickedFiles([
      first,
      picked("study/day 2/scan.zarr/0"),
      picked("study/day 3/scan.zarr/0"),
    ]);
    expect(result.files).toEqual([first]);
    expect(result.issues).toEqual([
      { kind: "repeated-bundle", path: "study/day 2/scan.zarr" },
      { kind: "repeated-bundle", path: "study/day 3/scan.zarr" },
    ]);
    expect(summarizeDropIssues(result)).toBe(
      "2 OME-Zarr folders were skipped: others in this drop have the same name. Drop them one by one."
    );
  });

  it("passes plain file-picker selections through untouched", () => {
    const plain = new File(["x"], "photo.png", { type: "image/png" });
    const result = normalizePickedFiles([plain]);
    expect(result.files).toEqual([plain]);
    expect(result.topLevelDirectories).toEqual([]);
    expect(result.issues).toEqual([]);
  });
});

describe("fitsOneUpload", () => {
  it("counts the files of bundles for themselves", () => {
    const file = (webkitRelativePath: string) => ({ webkitRelativePath }) as File;
    const inStore = Array.from({ length: MAX_BUNDLE_FILES }, () => file("a.zarr/0"));
    const loose = Array.from({ length: MAX_DROPPED_FILES }, () => file(""));
    expect(fitsOneUpload([...inStore, ...loose])).toBe(true);
    expect(fitsOneUpload([...inStore, file("b.zarr/0")])).toBe(false);
    expect(fitsOneUpload([...loose, file("notes/a.txt")])).toBe(false);
  });
});

describe("repeatedBundle", () => {
  it("finds a store of the same name among those that are attached, and no other folder", () => {
    const file = (webkitRelativePath: string) => ({ webkitRelativePath }) as File;
    const attached = [file(""), file("notes/a.txt"), file("a.zarr/0")];
    expect(repeatedBundle(attached, [file("b.zarr/0"), file("a.zarr/1")])).toBe("a.zarr");
    expect(repeatedBundle(attached, [file(""), file("notes/a.txt"), file("b.zarr/0")])).toBeNull();
  });
});
