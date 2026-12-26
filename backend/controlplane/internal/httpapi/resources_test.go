package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type recordingImageJobPublisher struct {
	jobs []eventbus.ImageJob
	err  error
}

func (p *recordingImageJobPublisher) PublishImageJob(ctx context.Context, job eventbus.ImageJob) error {
	_ = ctx
	if p.err != nil {
		return p.err
	}
	p.jobs = append(p.jobs, job)
	return nil
}

func TestV2ResourceDownloadServesOriginalBlobWithResourceScope(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	uploadedBytes := []byte("scientific field note bytes\n")
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "field-note.txt")
	if err != nil {
		t.Fatalf("create multipart file: %v", err)
	}
	if _, err := part.Write(uploadedBytes); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.Header.Set("X-Ultra-User-Id", "alice")
	uploadReq.Header.Set("X-Ultra-Org-Id", "org-a")
	uploadRec := httptest.NewRecorder()
	router.ServeHTTP(uploadRec, uploadReq)
	if uploadRec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s", uploadRec.Code, uploadRec.Body.String())
	}
	var uploadResponse uploadFilesResponse
	if err := json.Unmarshal(uploadRec.Body.Bytes(), &uploadResponse); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if len(uploadResponse.Uploaded) != 1 {
		t.Fatalf("uploaded = %+v, want one file", uploadResponse.Uploaded)
	}
	fileID := uploadResponse.Uploaded[0].FileID

	aliceDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/download", nil)
	aliceDownloadReq.Header.Set("X-Ultra-User-Id", "alice")
	aliceDownloadReq.Header.Set("X-Ultra-Org-Id", "org-a")
	aliceDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(aliceDownloadRec, aliceDownloadReq)
	if aliceDownloadRec.Code != http.StatusOK {
		t.Fatalf("alice download status = %d body=%s", aliceDownloadRec.Code, aliceDownloadRec.Body.String())
	}
	if !bytes.Equal(aliceDownloadRec.Body.Bytes(), uploadedBytes) {
		t.Fatalf("alice download body = %q, want original bytes", aliceDownloadRec.Body.String())
	}
	disposition := aliceDownloadRec.Header().Get("Content-Disposition")
	if !strings.Contains(disposition, "attachment") || !strings.Contains(disposition, "field-note.txt") {
		t.Fatalf("content disposition = %q, want attachment filename", disposition)
	}

	otherDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/download", nil)
	otherDownloadReq.Header.Set("X-Ultra-User-Id", "charlie")
	otherDownloadReq.Header.Set("X-Ultra-Org-Id", "org-c")
	otherDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(otherDownloadRec, otherDownloadReq)
	if otherDownloadRec.Code != http.StatusNotFound {
		t.Fatalf("other download status = %d body=%s, want 404", otherDownloadRec.Code, otherDownloadRec.Body.String())
	}

	shareBody := strings.NewReader(`{"grantee_user_id":"bob","grantee_org_id":"org-b","role":"read"}`)
	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resources/"+fileID+"/shares", shareBody)
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("share status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	bobDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/download", nil)
	bobDownloadReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDownloadReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(bobDownloadRec, bobDownloadReq)
	if bobDownloadRec.Code != http.StatusOK {
		t.Fatalf("bob download status = %d body=%s", bobDownloadRec.Code, bobDownloadRec.Body.String())
	}
	if !bytes.Equal(bobDownloadRec.Body.Bytes(), uploadedBytes) {
		t.Fatalf("bob download body = %q, want original bytes", bobDownloadRec.Body.String())
	}

	deleteReq := httptest.NewRequest(http.MethodDelete, "/v2/resources/"+fileID, nil)
	deleteReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusOK {
		t.Fatalf("delete status = %d body=%s", deleteRec.Code, deleteRec.Body.String())
	}
	deletedDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/download", nil)
	deletedDownloadReq.Header.Set("X-Ultra-User-Id", "alice")
	deletedDownloadReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deletedDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(deletedDownloadRec, deletedDownloadReq)
	if deletedDownloadRec.Code != http.StatusNotFound {
		t.Fatalf("deleted download status = %d body=%s, want 404", deletedDownloadRec.Code, deletedDownloadRec.Body.String())
	}
}

func TestV2ResourceDownloadRejectsCatalogPathOutsideUploadRoot(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	outsideRoot := t.TempDir()
	outsidePath := filepath.Join(outsideRoot, "private-note.txt")
	outsideBytes := []byte("must not escape upload root")
	if err := os.WriteFile(outsidePath, outsideBytes, 0o644); err != nil {
		t.Fatalf("write outside fixture: %v", err)
	}
	sum := sha256.Sum256(outsideBytes)
	mem := store.NewMemoryStore()
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   "file_outside_root",
		OriginalName: "private-note.txt",
		ContentType:  "text/plain",
		SizeBytes:    int64(len(outsideBytes)),
		SHA256:       hex.EncodeToString(sum[:]),
		StorageURI:   resources.StorageURI(outsidePath),
		StoragePath:  outsidePath,
		SourceType:   "upload",
		ResourceKind: "table",
		OwnerUserID:  "alice",
		OwnerOrgID:   "org-a",
		OwnerRole:    "researcher",
		Status:       "active",
		CreatedAt:    domain.Now(),
		UpdatedAt:    domain.Now(),
	}); err != nil {
		t.Fatalf("catalog outside resource: %v", err)
	}
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	downloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/file_outside_root/download", nil)
	downloadReq.Header.Set("X-Ultra-User-Id", "alice")
	downloadReq.Header.Set("X-Ultra-Org-Id", "org-a")
	downloadRec := httptest.NewRecorder()
	router.ServeHTTP(downloadRec, downloadReq)
	if downloadRec.Code != http.StatusNotFound {
		t.Fatalf("outside-root download status = %d body=%s, want 404", downloadRec.Code, downloadRec.Body.String())
	}
}

func TestV2ResourceMetadataPatchMergesAndAuditsOwnerEdit(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_metadata_patch",
		OwnerUserID:  "alice",
		OwnerOrgID:   "org-a",
		OriginalName: "metadata-patch.nii.gz",
		ContentType:  "application/gzip",
		SourceType:   "upload",
		ResourceKind: "image",
		Status:       "active",
		CreatedAt:    time.Date(2026, 6, 8, 14, 0, 0, 0, time.UTC),
		Metadata: domain.JSONMap{
			"source_label": "raw",
			"review": domain.JSONMap{
				"reader": "lab-a",
			},
		},
	}); err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}
	if _, err := mem.CreateResourceShareGrant(ctx, domain.CreateResourceShareGrantInput{
		ResourceID:      "file_metadata_patch",
		OwnerUserID:     "alice",
		OwnerOrgID:      "org-a",
		GranteeUserID:   "bob",
		GranteeOrgID:    "org-b",
		Role:            "read",
		Status:          "active",
		CreatedByUserID: "alice",
	}); err != nil {
		t.Fatalf("CreateResourceShareGrant: %v", err)
	}

	patchReq := httptest.NewRequest(http.MethodPatch, "/v2/resources/file_metadata_patch", strings.NewReader(`{
		"metadata": {
			"cohort": "NPH",
			"review": {"status": "checked"}
		}
	}`))
	patchReq.Header.Set("Content-Type", "application/json")
	patchReq.Header.Set("X-Ultra-User-Id", "alice")
	patchReq.Header.Set("X-Ultra-Org-Id", "org-a")
	patchRec := httptest.NewRecorder()
	router.ServeHTTP(patchRec, patchReq)
	if patchRec.Code != http.StatusOK {
		t.Fatalf("metadata patch status = %d body=%s", patchRec.Code, patchRec.Body.String())
	}
	var patched resourceResponse
	if err := json.Unmarshal(patchRec.Body.Bytes(), &patched); err != nil {
		t.Fatalf("decode patched resource: %v", err)
	}
	if patched.Resource.Metadata["cohort"] != "NPH" || patched.Resource.Metadata["source_label"] != "raw" {
		t.Fatalf("patched metadata = %+v, want merged source_label and cohort", patched.Resource.Metadata)
	}
	review, ok := patched.Resource.Metadata["review"].(map[string]any)
	if !ok {
		if typed, typedOK := patched.Resource.Metadata["review"].(domain.JSONMap); typedOK {
			review = map[string]any(typed)
			ok = true
		}
	}
	if !ok || review["reader"] != "lab-a" || review["status"] != "checked" {
		t.Fatalf("patched review metadata = %#v, want merged reader/status", patched.Resource.Metadata["review"])
	}

	events := recordedResourceEvents(t, mem, "file_metadata_patch")
	metadataEvent, ok := resourceEventByType(events, "resource.metadata_updated")
	if !ok {
		t.Fatalf("events = %+v, want resource.metadata_updated", events)
	}
	if metadataEvent.ActorUserID != "alice" || metadataEvent.ActorOrgID != "org-a" {
		t.Fatalf("metadata event actor = %+v, want alice/org-a", metadataEvent)
	}
	keys, _ := metadataEvent.Metadata["metadata_keys"].([]string)
	if !slices.Contains(keys, "cohort") || !slices.Contains(keys, "review") {
		t.Fatalf("metadata event keys = %#v, want cohort and review; metadata=%+v", keys, metadataEvent.Metadata)
	}
	if got := countResourceEvents(events, "resource.metadata_updated"); got != 1 {
		t.Fatalf("resource.metadata_updated events = %d, want 1", got)
	}

	bobPatchReq := httptest.NewRequest(http.MethodPatch, "/v2/resources/file_metadata_patch", strings.NewReader(`{"metadata":{"cohort":"tampered"}}`))
	bobPatchReq.Header.Set("Content-Type", "application/json")
	bobPatchReq.Header.Set("X-Ultra-User-Id", "bob")
	bobPatchReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobPatchRec := httptest.NewRecorder()
	router.ServeHTTP(bobPatchRec, bobPatchReq)
	if bobPatchRec.Code != http.StatusNotFound {
		t.Fatalf("bob metadata patch status = %d body=%s, want 404", bobPatchRec.Code, bobPatchRec.Body.String())
	}
}

func TestV2ResourcesFileManagerRenameAndRemoveFromFolder(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	now := domain.Now()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_manager_a",
			OriginalName: "nph-a.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    128,
			OwnerUserID:  "file-manager-user",
			OwnerOrgID:   "file-manager-org",
			ProjectID:    "nph-study",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_manager_b",
			OriginalName: "nph-b.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    256,
			OwnerUserID:  "file-manager-user",
			OwnerOrgID:   "file-manager-org",
			ProjectID:    "nph-study",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	renameFileReq := httptest.NewRequest(http.MethodPatch, "/v2/resources/file_manager_a", strings.NewReader(`{"original_name":"nph-a-reviewed.nii.gz"}`))
	renameFileReq.Header.Set("Content-Type", "application/json")
	renameFileReq.Header.Set("X-Ultra-User-Id", "file-manager-user")
	renameFileReq.Header.Set("X-Ultra-Org-Id", "file-manager-org")
	renameFileRec := httptest.NewRecorder()
	router.ServeHTTP(renameFileRec, renameFileReq)
	if renameFileRec.Code != http.StatusOK {
		t.Fatalf("rename resource status = %d body=%s, want 200", renameFileRec.Code, renameFileRec.Body.String())
	}
	var renamedFile resourceResponse
	if err := json.Unmarshal(renameFileRec.Body.Bytes(), &renamedFile); err != nil {
		t.Fatalf("decode renamed resource: %v", err)
	}
	if renamedFile.Resource.OriginalName != "nph-a-reviewed.nii.gz" {
		t.Fatalf("renamed resource = %+v, want updated original_name", renamedFile.Resource)
	}

	collection, err := mem.CreateResourceCollection(context.Background(), domain.CreateResourceCollectionInput{
		CollectionID:   "collection_file_manager",
		OwnerUserID:    "file-manager-user",
		OwnerOrgID:     "file-manager-org",
		ProjectID:      "nph-study",
		Name:           "NPH review",
		CollectionType: "folder",
		Status:         "active",
		CreatedAt:      now,
		UpdatedAt:      now,
	})
	if err != nil {
		t.Fatalf("CreateResourceCollection: %v", err)
	}
	if _, err := mem.AddResourcesToCollection(context.Background(), domain.AddResourcesToCollectionInput{
		CollectionID:  collection.CollectionID,
		OwnerUserID:   "file-manager-user",
		OwnerOrgID:    "file-manager-org",
		ResourceIDs:   []string{"file_manager_a", "file_manager_b"},
		AddedByUserID: "file-manager-user",
		AddedAt:       now.Add(2 * time.Second),
	}); err != nil {
		t.Fatalf("AddResourcesToCollection: %v", err)
	}

	renameFolderReq := httptest.NewRequest(http.MethodPatch, "/v2/resource-collections/"+collection.CollectionID, strings.NewReader(`{"name":"NPH review renamed"}`))
	renameFolderReq.Header.Set("Content-Type", "application/json")
	renameFolderReq.Header.Set("X-Ultra-User-Id", "file-manager-user")
	renameFolderReq.Header.Set("X-Ultra-Org-Id", "file-manager-org")
	renameFolderRec := httptest.NewRecorder()
	router.ServeHTTP(renameFolderRec, renameFolderReq)
	if renameFolderRec.Code != http.StatusOK {
		t.Fatalf("rename folder status = %d body=%s, want 200", renameFolderRec.Code, renameFolderRec.Body.String())
	}
	var renamedFolder resourceCollectionResponse
	if err := json.Unmarshal(renameFolderRec.Body.Bytes(), &renamedFolder); err != nil {
		t.Fatalf("decode renamed folder: %v", err)
	}
	if renamedFolder.Collection.Name != "NPH review renamed" || renamedFolder.Collection.ResourceCount != 2 {
		t.Fatalf("renamed folder = %+v, want renamed folder preserving resource count", renamedFolder.Collection)
	}

	removeReq := httptest.NewRequest(http.MethodDelete, "/v2/resource-collections/"+collection.CollectionID+"/resources/file_manager_a", nil)
	removeReq.Header.Set("X-Ultra-User-Id", "file-manager-user")
	removeReq.Header.Set("X-Ultra-Org-Id", "file-manager-org")
	removeRec := httptest.NewRecorder()
	router.ServeHTTP(removeRec, removeReq)
	if removeRec.Code != http.StatusOK {
		t.Fatalf("remove resource from folder status = %d body=%s, want 200", removeRec.Code, removeRec.Body.String())
	}
	var removed removeResourcesFromCollectionResponse
	if err := json.Unmarshal(removeRec.Body.Bytes(), &removed); err != nil {
		t.Fatalf("decode removed membership: %v", err)
	}
	if removed.RemovedCount != 1 || removed.Collection.ResourceCount != 1 {
		t.Fatalf("removed membership = %+v, want one removed and one remaining", removed)
	}

	membersReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+collection.CollectionID+"/resources?limit=10", nil)
	membersReq.Header.Set("X-Ultra-User-Id", "file-manager-user")
	membersReq.Header.Set("X-Ultra-Org-Id", "file-manager-org")
	membersRec := httptest.NewRecorder()
	router.ServeHTTP(membersRec, membersReq)
	if membersRec.Code != http.StatusOK {
		t.Fatalf("list folder resources status = %d body=%s, want 200", membersRec.Code, membersRec.Body.String())
	}
	var members resourcesResponse
	if err := json.Unmarshal(membersRec.Body.Bytes(), &members); err != nil {
		t.Fatalf("decode folder resources: %v", err)
	}
	if members.Count != 1 || len(members.Resources) != 1 || members.Resources[0].FileID != "file_manager_b" {
		t.Fatalf("folder resources = %+v, want only file_manager_b after removing file_manager_a", members)
	}

	libraryReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=nph-a-reviewed&limit=10", nil)
	libraryReq.Header.Set("X-Ultra-User-Id", "file-manager-user")
	libraryReq.Header.Set("X-Ultra-Org-Id", "file-manager-org")
	libraryRec := httptest.NewRecorder()
	router.ServeHTTP(libraryRec, libraryReq)
	if libraryRec.Code != http.StatusOK {
		t.Fatalf("library resources after folder removal status = %d body=%s, want 200", libraryRec.Code, libraryRec.Body.String())
	}
	var library resourcesResponse
	if err := json.Unmarshal(libraryRec.Body.Bytes(), &library); err != nil {
		t.Fatalf("decode library resources after folder removal: %v", err)
	}
	if library.Count != 1 || len(library.Resources) != 1 || library.Resources[0].FileID != "file_manager_a" {
		t.Fatalf("library resources after folder removal = %+v, want removed resource still present in all resources", library)
	}

	events := recordedResourceEvents(t, mem, "file_manager_a")
	seenRename := false
	seenFolderRename := false
	seenRemoved := false
	for _, event := range events {
		switch event.EventType {
		case "resource.renamed":
			seenRename = event.Metadata["previous_name"] == "nph-a.nii.gz" && event.Metadata["name"] == "nph-a-reviewed.nii.gz"
		case "resource.collection_renamed":
			seenFolderRename = event.Metadata["collection_id"] == collection.CollectionID && event.Metadata["collection_name"] == "NPH review renamed"
		case "resource.collection_removed":
			seenRemoved = event.Metadata["collection_id"] == collection.CollectionID
		}
	}
	if !seenRename || !seenFolderRename || !seenRemoved {
		t.Fatalf("resource events = %+v, want resource rename, folder rename, and folder removal events", events)
	}
}

func TestV2RunResourceSearchAndResolveAreRunAnchoredAndUserScoped(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		UploadRoot:  t.TempDir(),
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	now := domain.Now()
	seed := func(resourceID, userID, name, kind string) {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: name,
			ContentType:  "image/tiff",
			ResourceKind: kind,
			SourceType:   "upload",
			SizeBytes:    1024,
			SHA256:       "deadbeef",
			StorageURI:   "file:///srv/secret/" + resourceID,
			StoragePath:  "/srv/secret/" + resourceID,
			OwnerUserID:  userID,
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
	}
	// User A owns two images + a doc; user B owns a confidential image.
	seed("file_npm1", "user-a", "NPM1_13054_IM.tiff", "image")
	seed("file_norm_ct", "user-a", "norm_ct_scan_1.tiff", "image")
	seed("file_report", "user-a", "report.pdf", "document")
	seed("file_secret_b", "user-b", "secret_b.tiff", "image")

	thread, _ := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-a", Title: "now"})
	run, _ := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "user-a", Goal: "plot the norm CT middle slice",
		Metadata: domain.JSONMap{"org_id": "org-a"},
	})

	post := func(token, path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		if token != "" {
			req.Header.Set("X-Ultra-Worker-Token", token)
		}
		req.Header.Set("X-Ultra-Org-Id", "org-a")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	searchPath := "/v2/runs/" + run.RunID + "/resource-search"
	resolvePath := "/v2/runs/" + run.RunID + "/resource-resolve"

	// Auth: no token / bad token are rejected.
	if rec := post("", searchPath, `{"query":"norm"}`); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous resource-search status = %d, want 401", rec.Code)
	}
	if rec := post("wrong", searchPath, `{"query":"norm"}`); rec.Code != http.StatusUnauthorized {
		t.Fatalf("bad-token resource-search status = %d, want 401", rec.Code)
	}

	type hit struct {
		ResourceID   string `json:"resource_id"`
		OriginalName string `json:"original_name"`
		ResourceKind string `json:"resource_kind"`
		StorageURI   string `json:"storage_uri"`
		StoragePath  string `json:"storage_path"`
		LensURL      string `json:"lens_url"`
	}
	type searchResp struct {
		Resources  []hit `json:"resources"`
		TotalCount int   `json:"total_count"`
	}

	// Keyword "norm" matches only the norm CT scan.
	rec := post("trace-worker-secret", searchPath, `{"query":"norm"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("resource-search status = %d body=%s", rec.Code, rec.Body.String())
	}
	var sr searchResp
	if err := json.Unmarshal(rec.Body.Bytes(), &sr); err != nil {
		t.Fatalf("decode search: %v body=%s", err, rec.Body.String())
	}
	if len(sr.Resources) != 1 || sr.Resources[0].ResourceID != "file_norm_ct" {
		t.Fatalf("norm query = %+v, want only file_norm_ct", sr.Resources)
	}
	// Without a public URL the Lens link is the relative in-app deep link.
	if sr.Resources[0].LensURL != "/?view=lens&resource=file_norm_ct" {
		t.Fatalf("resource-search lens_url = %q, want relative Lens deep link", sr.Resources[0].LensURL)
	}
	// Host paths must never leak to the agent.
	if sr.Resources[0].StorageURI != "" || sr.Resources[0].StoragePath != "" {
		t.Fatalf("host path leaked in resource-search response: %+v", sr.Resources[0])
	}
	if strings.Contains(rec.Body.String(), "/srv/secret") {
		t.Fatalf("host filesystem path leaked in body: %s", rec.Body.String())
	}

	// kind=image returns A's two images, never the pdf or user B's image.
	rec = post("trace-worker-secret", searchPath, `{"kind":"image","limit":50}`)
	_ = json.Unmarshal(rec.Body.Bytes(), &sr)
	gotIDs := map[string]bool{}
	for _, h := range sr.Resources {
		gotIDs[h.ResourceID] = true
		if h.ResourceID == "file_secret_b" {
			t.Fatalf("user B's resource leaked into user A's search")
		}
	}
	if !gotIDs["file_npm1"] || !gotIDs["file_norm_ct"] || gotIDs["file_report"] {
		t.Fatalf("kind=image results = %+v, want the two A images only", sr.Resources)
	}

	// resource-resolve verifies ownership: A's id resolves; B's id and a missing id come back missing.
	type resolveResp struct {
		Resources []hit    `json:"resources"`
		Missing   []string `json:"missing"`
	}
	rec = post("trace-worker-secret", resolvePath, `{"resource_ids":["file_npm1","file_secret_b","file_nope"]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("resource-resolve status = %d body=%s", rec.Code, rec.Body.String())
	}
	var rr resolveResp
	if err := json.Unmarshal(rec.Body.Bytes(), &rr); err != nil {
		t.Fatalf("decode resolve: %v body=%s", err, rec.Body.String())
	}
	if len(rr.Resources) != 1 || rr.Resources[0].ResourceID != "file_npm1" {
		t.Fatalf("resolve resources = %+v, want only file_npm1 (owned)", rr.Resources)
	}
	if len(rr.Missing) != 2 {
		t.Fatalf("resolve missing = %+v, want B's id + nonexistent id", rr.Missing)
	}
	if rr.Resources[0].StoragePath != "" || strings.Contains(rec.Body.String(), "/srv/secret") {
		t.Fatalf("host path leaked in resource-resolve response: %s", rec.Body.String())
	}
	if rr.Resources[0].LensURL != "/?view=lens&resource=file_npm1" {
		t.Fatalf("resource-resolve lens_url = %q, want relative Lens deep link", rr.Resources[0].LensURL)
	}
}

// TestV2RunResourceHitsCarryAbsoluteLensURLWithPublicURL pins the agent-facing
// link contract: with ULTRA_CONTROL_PUBLIC_URL configured both resource-search
// and resource-resolve hits carry an absolute Lens deep link for the exact
// resource id, with the id query-escaped and the resource_id itself untouched.
func TestV2RunResourceHitsCarryAbsoluteLensURLWithPublicURL(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		UploadRoot:  t.TempDir(),
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
		PublicURL:   "https://ultra.example.com",
	})

	now := domain.Now()
	// Canonical ids admit ':' which QueryEscape still encodes, so the escaping
	// contract is exercised through a record the catalog actually accepts.
	const oddID = "file:odd.id-1"
	for i, resourceID := range []string{"file_plain", oddID} {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: "scan.tiff",
			ContentType:  "image/tiff",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    1024,
			SHA256:       fmt.Sprintf("digest-%d", i),
			StorageURI:   "file:///srv/secret/" + resourceID,
			StoragePath:  "/srv/secret/" + resourceID,
			OwnerUserID:  "user-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
	}
	thread, _ := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-a", Title: "lens"})
	run, _ := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "user-a", Goal: "open my scan",
		Metadata: domain.JSONMap{"org_id": "org-a"},
	})

	post := func(path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		req.Header.Set("X-Ultra-Worker-Token", "trace-worker-secret")
		req.Header.Set("X-Ultra-Org-Id", "org-a")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	type hit struct {
		ResourceID string `json:"resource_id"`
		LensURL    string `json:"lens_url"`
	}
	want := map[string]string{
		"file_plain": "https://ultra.example.com/?view=lens&resource=file_plain",
		oddID:        "https://ultra.example.com/?view=lens&resource=file%3Aodd.id-1",
	}
	check := func(endpoint string, hits []hit) {
		t.Helper()
		if len(hits) != len(want) {
			t.Fatalf("%s returned %d hits, want %d: %+v", endpoint, len(hits), len(want), hits)
		}
		for _, h := range hits {
			if h.LensURL != want[h.ResourceID] {
				t.Fatalf("%s lens_url for %q = %q, want %q", endpoint, h.ResourceID, h.LensURL, want[h.ResourceID])
			}
		}
	}

	rec := post("/v2/runs/"+run.RunID+"/resource-search", `{"query":"","limit":50}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("resource-search status = %d body=%s", rec.Code, rec.Body.String())
	}
	var sr struct {
		Resources []hit `json:"resources"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &sr); err != nil {
		t.Fatalf("decode search: %v body=%s", err, rec.Body.String())
	}
	check("resource-search", sr.Resources)

	rec = post("/v2/runs/"+run.RunID+"/resource-resolve", `{"resource_ids":["file_plain","file:odd.id-1"]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("resource-resolve status = %d body=%s", rec.Code, rec.Body.String())
	}
	var rr struct {
		Resources []hit    `json:"resources"`
		Missing   []string `json:"missing"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &rr); err != nil {
		t.Fatalf("decode resolve: %v body=%s", err, rec.Body.String())
	}
	if len(rr.Missing) != 0 {
		t.Fatalf("resource-resolve missing = %+v, want none", rr.Missing)
	}
	check("resource-resolve", rr.Resources)
}

func TestV2RunResourceSearchHonorsShareGrants(t *testing.T) {
	// Chosen product contract: the agent has the SAME access as the user in the
	// Resources page — the owner's own resources PLUS any shared with them. A
	// resource user B shared (publicly or to A) is reachable by A's run; a private
	// one is not.
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		UploadRoot:  t.TempDir(),
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	now := domain.Now()
	mk := func(id, owner, name string) {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID: id, OriginalName: name, ContentType: "image/tiff", ResourceKind: "image",
			SourceType: "upload", SizeBytes: 1, OwnerUserID: owner, Status: "active",
			CreatedAt: now, UpdatedAt: now,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", id, err)
		}
	}
	mk("file_shared_b", "user-b", "shared_dataset.tiff") // B shares this publicly
	mk("file_private_b", "user-b", "private_b.tiff")     // B keeps this private
	if _, err := mem.CreateResourceShareGrant(ctx, domain.CreateResourceShareGrantInput{
		GrantID: "grant_pub_1", ResourceID: "file_shared_b", OwnerUserID: "user-b",
		Public: true, Role: "read", Status: "active",
	}); err != nil {
		t.Fatalf("CreateResourceShareGrant: %v", err)
	}

	thread, _ := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-a", Title: "now"})
	run, _ := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "user-a", Goal: "analyze the shared dataset",
		Metadata: domain.JSONMap{"org_id": "org-a"},
	})
	post := func(path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		req.Header.Set("X-Ultra-Worker-Token", "trace-worker-secret")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Search: the publicly-shared resource is reachable; the private one is not.
	var sr struct {
		Resources []struct {
			ResourceID string `json:"resource_id"`
		} `json:"resources"`
	}
	rec := post("/v2/runs/"+run.RunID+"/resource-search", `{"query":"","limit":50}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s", rec.Code, rec.Body.String())
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &sr)
	got := map[string]bool{}
	for _, r := range sr.Resources {
		got[r.ResourceID] = true
	}
	if !got["file_shared_b"] {
		t.Fatalf("shared resource not reachable by grantee run: %+v", sr.Resources)
	}
	if got["file_private_b"] {
		t.Fatalf("private resource of another user leaked: %+v", sr.Resources)
	}

	// Resolve: shared id resolves; private id is missing (not readable).
	var rr struct {
		Resources []struct {
			ResourceID string `json:"resource_id"`
		} `json:"resources"`
		Missing []string `json:"missing"`
	}
	rec = post("/v2/runs/"+run.RunID+"/resource-resolve", `{"resource_ids":["file_shared_b","file_private_b"]}`)
	_ = json.Unmarshal(rec.Body.Bytes(), &rr)
	if len(rr.Resources) != 1 || rr.Resources[0].ResourceID != "file_shared_b" {
		t.Fatalf("resolve resources = %+v, want only the shared id", rr.Resources)
	}
	if len(rr.Missing) != 1 || rr.Missing[0] != "file_private_b" {
		t.Fatalf("resolve missing = %+v, want the private id", rr.Missing)
	}
}
