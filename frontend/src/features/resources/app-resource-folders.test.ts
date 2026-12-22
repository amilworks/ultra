import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

describe("Resources app folder search wiring", () => {
  it("loads resource folders with the same debounced search query as files", () => {
    expect(appSource).toMatch(
      /loadResourceFolders\(apiClient,\s*\{\s*limit:\s*200,\s*query:\s*debouncedResourceQuery,\s*status:\s*resourceStatusFilter,\s*\}/s
    );
    expect(appSource).toMatch(
      /resourceCollectionRefreshToken,\s*resourceStatusFilter,\s*debouncedResourceQuery/s
    );
  });

  it("keeps the active folder context even when search filters the folder list", () => {
    expect(appSource).toContain("activeResourceCollectionSnapshot");
    expect(appSource).toMatch(
      /resourceCollections\.find\(\s*\(\s*collection\s*\)\s*=>\s*collection\.collection_id\s*===\s*activeResourceCollectionId\s*\)\s*\?\?\s*activeResourceCollectionSnapshot/s
    );
    expect(appSource).toMatch(/setActiveResourceCollectionSnapshot\(collection\)/);
  });

  it("adds newly uploaded Resources files to the active folder", () => {
    expect(appSource).toMatch(
      /const uploadTargetCollection\s*=\s*context\?\.uploadTargetCollection\s*\?\?\s*activeResourceCollection/s
    );
    expect(appSource).toMatch(
      /const activeUploadCollectionId\s*=\s*String\(uploadTargetCollection\?\.collection_id \?\? ""\)\.trim\(\)/s
    );
    expect(appSource).toMatch(/const response\s*=\s*await apiClient\.uploadFiles\(selectedFiles,/s);
    expect(appSource).toMatch(
      /await apiClient\.addResourcesToCollection\(\s*activeUploadCollectionId,\s*uploadedFileIds,\s*\{\s*source:\s*"resources_folder_upload",\s*\}\s*\)/s
    );
  });

  it("uses recoverable trash language for resource lifecycle confirmations", () => {
    expect(appSource).toContain('question="Move this file to trash?"');
    expect(appSource).toContain("items to trash?`");
    // As long as the server keeps it: defaultResourceRetention in the control plane's store.
    expect(appSource).toContain(
      'You can restore “${pendingResourceDelete?.original_name ?? "this file"}” from the trash for 30 days. After that it is erased.'
    );
    expect(appSource).toContain("You can restore it from the trash for 30 days. After that it is erased.");
    expect(appSource).toContain("You can restore them from the trash for 30 days. After that they are erased.");
    expect(appSource).not.toMatch(/until you restore/);
    // Nothing is lost, so neither button is the red one.
    const trash = appSource.slice(
      appSource.indexOf('question="Move this file to trash?"'),
      appSource.indexOf("</SidebarInset>")
    );
    expect(trash.match(/confirmLabel="Move to trash"/g)).toHaveLength(2);
    expect(trash).not.toMatch(/\bdestructive\b/);
    expect(appSource).not.toContain("Delete uploaded resource?");
    expect(appSource).not.toContain("Delete selected resources?");
    expect(appSource).not.toContain("from your resource browser, BisQue catalog, and local cache?");
  });

  it("offers to undo every move to trash, and only once it has happened", () => {
    // One file, a selection, a folder. Undo is the same restore the trash offers.
    expect(appSource).toMatch(
      /await apiClient\.deleteResource\(fileId\);[\s\S]{0,160}?showUndoToast\("Moved to trash", \(\) => \{\s*void restoreResource\(resource\);/
    );
    expect(appSource).toMatch(
      /await deleteBulkResourcesRequest\(apiClient, fileIds\);[\s\S]{0,160}?showUndoToast\([\s\S]{0,200}?void restoreSelectedResources\(targets\);/
    );
    expect(appSource).toMatch(
      /await deleteResourceCollectionFromResources\(collection\);\s*showUndoToast\("Folder moved to trash", \(\) => \{\s*void restoreResourceCollection\(collection\);/
    );
  });

  it("keeps an error a dialog shows out of the page behind it", () => {
    // Shown twice, one of the two is always stale. What has no dialog still says it on the page.
    const rethrows = (setsPageError: boolean): string[] =>
      [...appSource.matchAll(/\n {2}const (\w+) = useCallback\([\s\S]*?\n {2}\);/g)]
        .filter(([body]) => /throw Object\.assign\(new Error\(/.test(body))
        .filter(([body]) => /setResourcesError\(message\)/.test(body) === setsPageError)
        .map(([, name]) => name)
        .filter((name) => /^(add|create|delete|remove|rename|revoke)Resource|^create\w*Share/.test(name));
    expect(rethrows(true)).toEqual([
      "addResourcesToFolderFromSelection",
      "deleteResourceCollectionFromResources",
      "removeResourceFromActiveCollection",
    ]);
    expect(rethrows(false)).toEqual([
      "createResourceFolderFromSelection",
      "renameResourceFromResources",
      "renameResourceCollectionFromResources",
      "createResourceShareGrantFromResources",
      "createBulkResourceShareGrantsFromResources",
      "createResourceCollectionShareGrantsFromResources",
      "revokeResourceShareGrantFromResources",
      "revokeResourceCollectionShareGrantFromResources",
    ]);
  });

  it("tells a list that did not come from something else that went wrong", () => {
    expect(appSource).toMatch(
      /setResourcesError\(normalizeApiError\(error\)\);\s*setResourcesLoadFailed\(true\);/
    );
    expect(appSource.match(/setResourcesLoadFailed\(true\)/g)).toHaveLength(1);
    expect(appSource).toContain("loadFailed={resourcesLoadFailed}");
  });

  it("leaves search to the screen, which keeps its field in reach on a phone", () => {
    expect(appSource).not.toContain('aria-label="Search resources"');
    expect(appSource).not.toMatch(/focusSearchSignal/);
  });
});
