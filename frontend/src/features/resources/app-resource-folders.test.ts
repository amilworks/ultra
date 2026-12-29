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
    expect(appSource).toMatch(/await uploadInParts\(\s*apiClient,\s*\{ plainFiles, bundleFiles \},/);
    expect(appSource).toMatch(
      /await apiClient\.addResourcesToCollection\(\s*activeUploadCollectionId,\s*uploadedFileIds,\s*\{\s*source:\s*"resources_folder_upload",\s*\}\s*\)/s
    );
  });

  it("makes a folder of a folder also when its upload goes on after a stop", () => {
    // What matters is where the files lie, and not whether some of them had arrived before.
    expect(appSource).toMatch(
      /if \(!activeUploadCollectionId\) \{\s*plainFiles\.forEach\([\s\S]*?folderGroupIndices\.set\(topSegment/
    );
  });

  it("still says what went wrong with an upload when the list is loaded after it", () => {
    // Loading takes away what went wrong with the list before.
    expect(appSource).toMatch(
      /setResourceUploadProblem\(sentences\.join\(" "\)\);\s*\}\s*setResourceRefreshToken\(/
    );
    expect(appSource).toContain("error={resourcesError ?? resourceUploadProblem}");
    const uploads = appSource.slice(
      appSource.indexOf("const uploadResourceFiles = useCallback("),
      appSource.indexOf("const createResourceFolderFromSelection = useCallback(")
    );
    expect(uploads).toContain("const cancelResourceUploadProgress = useCallback(");
    expect(uploads).not.toMatch(/setResourcesError\((?!null)/);
  });

  it("does not take what has arrived of a whole upload for one of its files on Pause", () => {
    const pause = appSource.slice(
      appSource.indexOf("const pauseResourceUploadProgress = useCallback("),
      appSource.indexOf("const cancelResourceUploadProgress = useCallback(")
    );
    expect(pause).toContain("bytesVerified: item.bytesVerified,");
    expect(pause).not.toContain("bytes_verified");
  });

  it("lets nothing of an upload go on in the account of somebody else who signs in", () => {
    const upload = appSource.slice(
      appSource.indexOf("const uploadResourceFiles = useCallback("),
      appSource.indexOf("const dismissResourceUploadProgress = useCallback(")
    );
    expect(upload).toContain("const hasLeft = () => notesRecoveryScopeRef.current !== notesRecoveryScope;");
    // Neither the next piece, nor the next store, nor what follows on the files, such as their folder.
    expect(upload).toMatch(
      /isPaused: \(sessionId\) =>\s*pausedResourceUploadSessionIdsRef\.current\.has\(sessionId\) \|\| hasLeft\(\),/
    );
    expect(upload).toMatch(
      /isCanceled: [^\n]*\n\s*hasLeft,\s*\}\s*\);\s*(?:\/\/[^\n]*\s*)?if \(hasLeft\(\)\) \{\s*return;\s*\}/
    );
    // What is still said of it belongs to the one who began it.
    expect(appSource).toMatch(
      /\[resourceUploadProgress, setResourceUploadProgress\] = useAccountState\(\s*notesRecoveryScope,\s*readUploadLines\s*\);/
    );
    expect(appSource).toMatch(
      /\[resourceUploadProblem, setResourceUploadProblem\] = useAccountState<string \| null>\(\s*notesRecoveryScope,/
    );
  });

  it("says so if files are added while others go up", () => {
    // A drop reaches the page also while its own button for new files is disabled.
    expect(appSource).toMatch(
      /if \(resourcesUploading \|\| resourcesUploadingRef\.current\) \{\s*showErrorToast\(\s*"These files were not added, because another upload is still running\./
    );
  });

  it("takes the lines of a canceled upload away at once, and brings them back if that was refused", () => {
    const cancel = actions.get("cancelResourceUploadProgress");
    expect(cancel).toMatch(
      /canceledResourceUploadIdsRef\.current\.add\(item\.id\);[\s\S]*?canceledResourceUploadIdsRef\.current\.add\(sessionId\);[\s\S]*?setResourceUploadProgress\(withoutUpload\);[\s\S]*?await apiClient\.cancelUploadSession\(sessionId\);/
    );
    expect(cancel).toMatch(
      /else if \(!isUploadCanceled\(error\)\) \{\s*canceledResourceUploadIdsRef\.current\.delete\(item\.id\);\s*canceledResourceUploadIdsRef\.current\.delete\(sessionId\);[\s\S]*?setResourceUploadProgress\(\(current\) => \[\s*\.\.\.resourceUploadProgress\.filter\(isOver\)\.map\(interruptedUploadLine\),\s*\.\.\.withoutUpload\(current\),\s*\]\);/
    );
    // Everything can have arrived just before.
    expect(cancel).toMatch(/if \(isUploadCompleted\(error\)\) \{\s*setResourceUploadProblem\(`[^`]*had already arrived\./);
    // Files that were chosen together share an upload.
    expect(cancel).toMatch(/isOver = [^;]*line\.id === item\.id \|\| line\.sessionId === sessionId;/);
    // What was sent just before may still be answered, and the line must not come back for that.
    expect(appSource).toMatch(
      /const updateResourceUploadProgress = [^{]*\{\s*const canceled = canceledResourceUploadIdsRef\.current;\s*if \(canceled\.has\(event\.id\) \|\| canceled\.has\(event\.sessionId \?\? ""\)\) \{\s*return;/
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

  /** The app's own functions that do something to a file or a folder, by name. */
  const actions = new Map(
    [...appSource.matchAll(/\n {2}const (\w+) = (?:useCallback\(|async \()[\s\S]*?\n {2}(?:\);|\};)/g)].map(
      ([body, name]) => [name, body] as const
    )
  );

  it("keeps an error a dialog shows out of the page behind it", () => {
    // Shown twice, one of the two is always stale.
    const shownByTheirDialog = [...actions]
      .filter(([, body]) => /throw Object\.assign\(new Error\(/.test(body))
      .map(([name]) => name)
      .filter((name) => /^(add|create|delete|remove|rename|revoke)Resource|^create\w*Share/.test(name));
    expect(shownByTheirDialog).toEqual([
      "createResourceFolderFromSelection",
      "renameResourceFromResources",
      "renameResourceCollectionFromResources",
      "createResourceShareGrantFromResources",
      "createBulkResourceShareGrantsFromResources",
      "createResourceCollectionShareGrantsFromResources",
      "revokeResourceShareGrantFromResources",
      "revokeResourceCollectionShareGrantFromResources",
    ]);
    for (const name of shownByTheirDialog) {
      expect(actions.get(name)).not.toMatch(/setResourcesError\((?!null)|showResourceActionError/);
    }
  });

  it("says where you are that something was not done to a file, and says it once", () => {
    // The file can be far down the list, where a message at the top of it is out of sight.
    const failures = [...actions].flatMap(([name, body]) =>
      [...body.matchAll(/showResourceActionError\("([^"]+)", error\)/g)].map(([, title]) => [name, title])
    );
    expect(failures).toEqual([
      ["addResourcesToFolderFromSelection", "Not moved"],
      ["deleteResourceCollectionFromResources", "Folder not moved to trash"],
      ["removeResourceFromActiveCollection", "Not removed from the folder"],
      ["pushResourceToBisque", "Not pushed to BisQue"],
      ["pushCollectionToBisque", "Folder not pushed to BisQue"],
      ["deleteResource", "Not moved to trash"],
      ["restoreResource", "Not restored"],
      ["restoreResourceCollection", "Folder not restored"],
      ["restoreSelectedResources", "Not restored"],
      ["deleteSelectedResources", "Not moved to trash"],
    ]);
    for (const [name] of failures) {
      expect(actions.get(name)).not.toMatch(/setResourcesError\((?:message|normalizeApiError)/);
    }
  });

  it("stops after a page that did not load, and tells the end of the list so", () => {
    const loadMore = actions.get("loadMoreResources");
    expect(loadMore).toMatch(/\.catch\(\(\) => \{[\s\S]*?setResourcesLoadMoreFailed\(true\);\s*\}\)/);
    expect(loadMore).not.toContain("setResourcesError");
    expect(appSource).toContain("loadMoreFailed={resourcesLoadMoreFailed}");
  });

  it("goes on past files that a page brings a second time, so that one page is not asked for without end", () => {
    // One file was added on top meanwhile: 101 are here, the server has 102, and the page after them is the last.
    expect(appSource).toContain("const resourceOffset = resources.length + resourcesRepeated;");
    expect(appSource).toContain("const resourceHasMore = resourceOffset < resourceTotalCount;");
    expect(actions.get("loadMoreResources")).toMatch(
      /payload\.resources\.length > 0 \? previous \+ repeated : Math\.max\(0, count - loaded\.size\)/
    );
  });

  it("answers the list whether what was picked was moved to trash", () => {
    // The first answer counts, and the dialog closes after Move to trash as well as after Cancel.
    expect(appSource).toContain("onDeleteSelectedResources={requestBulkResourceDelete}");
    expect(appSource).toMatch(
      /onClose=\{\(\) => \{\s*setPendingBulkResourceDelete\(\[\]\);\s*answerBulkResourceDeleteRef\.current\(false\);/
    );
    expect(appSource).toMatch(
      /onConfirm=\{\(\) => \{[^}]*answerBulkResourceDeleteRef\.current\(deleteSelectedResources\(pendingBulkResourceDelete\)\);/
    );
    const move = actions.get("deleteSelectedResources");
    expect(move).toMatch(/showUndoToast\([\s\S]*?return true;\s*\} catch \(error\) \{[\s\S]*?return false;/);
  });

  it("answers the list whether what was picked was restored", () => {
    expect(appSource).toContain("onRestoreSelectedResources={restoreSelectedResources}");
    expect(actions.get("restoreSelectedResources")).toMatch(
      /return true;\s*\} catch \(error\) \{[\s\S]*?return false;/
    );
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
