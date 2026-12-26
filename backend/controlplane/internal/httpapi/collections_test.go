package httpapi

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2ResourceShareGrantAllowsReadAccessForCollaborator(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "shared-nph-study.png")
	if err != nil {
		t.Fatalf("create multipart file: %v", err)
	}
	uploadedBytes := testPNGBytes(t, 3, 2)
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
	uploadReq.Header.Set("X-Ultra-Role", "researcher")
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

	bobBeforeReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	bobBeforeReq.Header.Set("X-Ultra-User-Id", "bob")
	bobBeforeReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobBeforeRec := httptest.NewRecorder()
	router.ServeHTTP(bobBeforeRec, bobBeforeReq)
	if bobBeforeRec.Code != http.StatusOK {
		t.Fatalf("bob before list status = %d body=%s", bobBeforeRec.Code, bobBeforeRec.Body.String())
	}
	var bobBefore resourcesResponse
	if err := json.Unmarshal(bobBeforeRec.Body.Bytes(), &bobBefore); err != nil {
		t.Fatalf("decode bob before resources: %v", err)
	}
	if bobBefore.Count != 0 || len(bobBefore.Resources) != 0 {
		t.Fatalf("bob resources before share = %+v, want none", bobBefore)
	}

	shareBody := strings.NewReader(`{"grantee_user_id":"bob","grantee_org_id":"org-b","role":"read","metadata":{"reason":"collaborative review"}}`)
	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resources/"+fileID+"/shares", shareBody)
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("share status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	var shareResponse struct {
		Grant domain.ResourceShareGrantRecord `json:"grant"`
	}
	if err := json.Unmarshal(shareRec.Body.Bytes(), &shareResponse); err != nil {
		t.Fatalf("decode share response: %v", err)
	}
	if shareResponse.Grant.ResourceID != fileID || shareResponse.Grant.GranteeUserID != "bob" || shareResponse.Grant.Role != "read" || shareResponse.Grant.Status != "active" {
		t.Fatalf("share response = %+v, want active read grant for Bob", shareResponse.Grant)
	}

	bobListReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=shared-nph&limit=20", nil)
	bobListReq.Header.Set("X-Ultra-User-Id", "bob")
	bobListReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobListRec := httptest.NewRecorder()
	router.ServeHTTP(bobListRec, bobListReq)
	if bobListRec.Code != http.StatusOK {
		t.Fatalf("bob list status = %d body=%s", bobListRec.Code, bobListRec.Body.String())
	}
	var bobList resourcesResponse
	if err := json.Unmarshal(bobListRec.Body.Bytes(), &bobList); err != nil {
		t.Fatalf("decode bob resources: %v", err)
	}
	if bobList.Count != 1 || len(bobList.Resources) != 1 || bobList.Resources[0].FileID != fileID {
		t.Fatalf("bob resources after share = %+v, want shared resource", bobList)
	}
	if bobList.Resources[0].Principal.UserID != "alice" {
		t.Fatalf("shared resource principal = %+v, want Alice owner preserved", bobList.Resources[0].Principal)
	}

	bobGetReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID, nil)
	bobGetReq.Header.Set("X-Ultra-User-Id", "bob")
	bobGetReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobGetRec := httptest.NewRecorder()
	router.ServeHTTP(bobGetRec, bobGetReq)
	if bobGetRec.Code != http.StatusOK {
		t.Fatalf("bob get status = %d body=%s", bobGetRec.Code, bobGetRec.Body.String())
	}

	bobDisplayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/display", nil)
	bobDisplayReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDisplayReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobDisplayRec := httptest.NewRecorder()
	router.ServeHTTP(bobDisplayRec, bobDisplayReq)
	if bobDisplayRec.Code != http.StatusOK {
		t.Fatalf("bob display status = %d body=%s", bobDisplayRec.Code, bobDisplayRec.Body.String())
	}
	if !bytes.Equal(bobDisplayRec.Body.Bytes(), uploadedBytes) {
		t.Fatalf("bob display body = %q, want uploaded bytes", bobDisplayRec.Body.String())
	}

	events := recordedResourceEvents(t, mem, fileID)
	if !resourceEventsContain(events, "resource.shared") {
		t.Fatalf("events = %+v, want resource.shared audit event", events)
	}
}

func TestV2ResourceShareGrantCanBeListedAndRevokedByOwner(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "revoked-nph-study.png")
	if err != nil {
		t.Fatalf("create multipart file: %v", err)
	}
	uploadedBytes := testPNGBytes(t, 3, 2)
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

	shareBody := strings.NewReader(`{"grantee_user_id":"bob","grantee_org_id":"org-b","role":"read","metadata":{"reason":"temporary review"}}`)
	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resources/"+fileID+"/shares", shareBody)
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("share status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	var shareResponse struct {
		Grant domain.ResourceShareGrantRecord `json:"grant"`
	}
	if err := json.Unmarshal(shareRec.Body.Bytes(), &shareResponse); err != nil {
		t.Fatalf("decode share response: %v", err)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/shares", nil)
	listReq.Header.Set("X-Ultra-User-Id", "alice")
	listReq.Header.Set("X-Ultra-Org-Id", "org-a")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list shares status = %d body=%s, want 200", listRec.Code, listRec.Body.String())
	}
	var listResponse struct {
		ResourceID string                            `json:"resource_id"`
		Count      int                               `json:"count"`
		Grants     []domain.ResourceShareGrantRecord `json:"grants"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode list shares response: %v", err)
	}
	if listResponse.ResourceID != fileID || listResponse.Count != 1 || len(listResponse.Grants) != 1 || listResponse.Grants[0].Status != "active" {
		t.Fatalf("list shares response = %+v, want one active grant", listResponse)
	}

	bobDisplayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/display", nil)
	bobDisplayReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDisplayReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobDisplayRec := httptest.NewRecorder()
	router.ServeHTTP(bobDisplayRec, bobDisplayReq)
	if bobDisplayRec.Code != http.StatusOK {
		t.Fatalf("bob display before revoke status = %d body=%s", bobDisplayRec.Code, bobDisplayRec.Body.String())
	}
	if !bytes.Equal(bobDisplayRec.Body.Bytes(), uploadedBytes) {
		t.Fatalf("bob display body before revoke = %q, want uploaded bytes", bobDisplayRec.Body.String())
	}

	revokeReq := httptest.NewRequest(http.MethodDelete, "/v2/resources/"+fileID+"/shares/"+shareResponse.Grant.GrantID, nil)
	revokeReq.Header.Set("X-Ultra-User-Id", "alice")
	revokeReq.Header.Set("X-Ultra-Org-Id", "org-a")
	revokeRec := httptest.NewRecorder()
	router.ServeHTTP(revokeRec, revokeReq)
	if revokeRec.Code != http.StatusOK {
		t.Fatalf("revoke share status = %d body=%s, want 200", revokeRec.Code, revokeRec.Body.String())
	}
	var revokeResponse struct {
		Grant domain.ResourceShareGrantRecord `json:"grant"`
	}
	if err := json.Unmarshal(revokeRec.Body.Bytes(), &revokeResponse); err != nil {
		t.Fatalf("decode revoke response: %v", err)
	}
	if revokeResponse.Grant.GrantID != shareResponse.Grant.GrantID || revokeResponse.Grant.Status != "revoked" || revokeResponse.Grant.RevokedAt.IsZero() {
		t.Fatalf("revoke response = %+v, want revoked grant with timestamp", revokeResponse.Grant)
	}

	bobGetReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID, nil)
	bobGetReq.Header.Set("X-Ultra-User-Id", "bob")
	bobGetReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobGetRec := httptest.NewRecorder()
	router.ServeHTTP(bobGetRec, bobGetReq)
	if bobGetRec.Code != http.StatusNotFound {
		t.Fatalf("bob get after revoke status = %d body=%s, want 404", bobGetRec.Code, bobGetRec.Body.String())
	}

	afterListReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+fileID+"/shares", nil)
	afterListReq.Header.Set("X-Ultra-User-Id", "alice")
	afterListReq.Header.Set("X-Ultra-Org-Id", "org-a")
	afterListRec := httptest.NewRecorder()
	router.ServeHTTP(afterListRec, afterListReq)
	if afterListRec.Code != http.StatusOK {
		t.Fatalf("list shares after revoke status = %d body=%s", afterListRec.Code, afterListRec.Body.String())
	}
	var afterListResponse struct {
		Grants []domain.ResourceShareGrantRecord `json:"grants"`
	}
	if err := json.Unmarshal(afterListRec.Body.Bytes(), &afterListResponse); err != nil {
		t.Fatalf("decode shares after revoke: %v", err)
	}
	if len(afterListResponse.Grants) != 1 || afterListResponse.Grants[0].Status != "revoked" {
		t.Fatalf("shares after revoke = %+v, want revoked grant retained", afterListResponse.Grants)
	}

	events := recordedResourceEvents(t, mem, fileID)
	if !resourceEventsContain(events, "resource.shared") || !resourceEventsContain(events, "resource.share_revoked") {
		t.Fatalf("events = %+v, want share create and revoke audit events", events)
	}
}

func TestV2ResourceCollectionShareCreatesReadGrantsForFolderMembers(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	ctx := context.Background()
	now := domain.Now()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_folder_share_a",
			OriginalName: "folder-share-a.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    128,
			SHA256:       "sha-folder-share-a",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			ProjectID:    "folder-study",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_folder_share_b",
			OriginalName: "folder-share-b.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    256,
			SHA256:       "sha-folder-share-b",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			ProjectID:    "folder-study",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
		{
			ResourceID:   "file_folder_share_outside",
			OriginalName: "folder-share-outside.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    512,
			SHA256:       "sha-folder-share-outside",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			ProjectID:    "folder-study",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			UpdatedAt:    now.Add(2 * time.Second),
		},
	} {
		if _, err := mem.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}
	collection, err := mem.CreateResourceCollection(ctx, domain.CreateResourceCollectionInput{
		CollectionID:   "collection_folder_share",
		OwnerUserID:    "alice",
		OwnerOrgID:     "org-a",
		Name:           "NPH review folder",
		CollectionType: "folder",
		Status:         "active",
		CreatedAt:      now,
		UpdatedAt:      now,
	})
	if err != nil {
		t.Fatalf("CreateResourceCollection: %v", err)
	}
	if _, err := mem.AddResourcesToCollection(ctx, domain.AddResourcesToCollectionInput{
		CollectionID:  collection.CollectionID,
		OwnerUserID:   "alice",
		OwnerOrgID:    "org-a",
		ResourceIDs:   []string{"file_folder_share_a", "file_folder_share_b"},
		AddedByUserID: "alice",
		AddedAt:       now,
	}); err != nil {
		t.Fatalf("AddResourcesToCollection: %v", err)
	}

	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections/collection_folder_share/shares", strings.NewReader(`{
		"grantee_user_id":"bob",
		"grantee_org_id":"org-b",
		"role":"read",
		"metadata":{"reason":"folder review"}
	}`))
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("folder share status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	var shareResponse struct {
		Count      int                               `json:"count"`
		Collection domain.ResourceCollectionRecord   `json:"collection"`
		Grants     []domain.ResourceShareGrantRecord `json:"grants"`
	}
	if err := json.Unmarshal(shareRec.Body.Bytes(), &shareResponse); err != nil {
		t.Fatalf("decode folder share response: %v", err)
	}
	if shareResponse.Collection.CollectionID != "collection_folder_share" {
		t.Fatalf("collection = %+v, want folder collection", shareResponse.Collection)
	}
	if shareResponse.Count != 2 || len(shareResponse.Grants) != 2 {
		t.Fatalf("folder share response = %+v, want two grants", shareResponse)
	}
	for index, wantResourceID := range []string{"file_folder_share_a", "file_folder_share_b"} {
		grant := shareResponse.Grants[index]
		if grant.ResourceID != wantResourceID || grant.GranteeUserID != "bob" || grant.GranteeOrgID != "org-b" || grant.Role != "read" || grant.Status != "active" {
			t.Fatalf("grant[%d] = %+v, want active read grant for Bob on %s", index, grant, wantResourceID)
		}
	}

	bobListReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=folder-share&limit=20", nil)
	bobListReq.Header.Set("X-Ultra-User-Id", "bob")
	bobListReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobListRec := httptest.NewRecorder()
	router.ServeHTTP(bobListRec, bobListReq)
	if bobListRec.Code != http.StatusOK {
		t.Fatalf("bob list status = %d body=%s", bobListRec.Code, bobListRec.Body.String())
	}
	var bobList resourcesResponse
	if err := json.Unmarshal(bobListRec.Body.Bytes(), &bobList); err != nil {
		t.Fatalf("decode bob resources: %v", err)
	}
	if bobList.Count != 2 || len(bobList.Resources) != 2 {
		t.Fatalf("bob resources after folder share = %+v, want two shared folder resources only", bobList)
	}

	events := recordedResourceEvents(t, mem, "file_folder_share_a")
	sharedEvent, ok := resourceEventByType(events, "resource.shared")
	if !ok {
		t.Fatalf("events = %+v, want resource.shared", events)
	}
	if sharedEvent.Metadata["collection_id"] != "collection_folder_share" || sharedEvent.Metadata["source"] != "resource_collection_share" {
		t.Fatalf("resource.shared metadata = %+v, want collection share context", sharedEvent.Metadata)
	}

	addFutureReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections/collection_folder_share/resources", strings.NewReader(`{
		"resource_ids":["file_folder_share_outside"],
		"metadata":{"source":"late_folder_add"}
	}`))
	addFutureReq.Header.Set("Content-Type", "application/json")
	addFutureReq.Header.Set("X-Ultra-User-Id", "alice")
	addFutureReq.Header.Set("X-Ultra-Org-Id", "org-a")
	addFutureRec := httptest.NewRecorder()
	router.ServeHTTP(addFutureRec, addFutureReq)
	if addFutureRec.Code != http.StatusOK {
		t.Fatalf("future folder add status = %d body=%s, want 200", addFutureRec.Code, addFutureRec.Body.String())
	}

	bobFutureReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=folder-share&limit=20", nil)
	bobFutureReq.Header.Set("X-Ultra-User-Id", "bob")
	bobFutureReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobFutureRec := httptest.NewRecorder()
	router.ServeHTTP(bobFutureRec, bobFutureReq)
	if bobFutureRec.Code != http.StatusOK {
		t.Fatalf("bob future list status = %d body=%s", bobFutureRec.Code, bobFutureRec.Body.String())
	}
	var bobFutureList resourcesResponse
	if err := json.Unmarshal(bobFutureRec.Body.Bytes(), &bobFutureList); err != nil {
		t.Fatalf("decode bob future resources: %v", err)
	}
	if bobFutureList.Count != 3 || len(bobFutureList.Resources) != 3 {
		t.Fatalf("bob resources after future folder add = %+v, want three inherited shared resources", bobFutureList)
	}

	futureEvents := recordedResourceEvents(t, mem, "file_folder_share_outside")
	futureSharedEvent, ok := resourceEventByType(futureEvents, "resource.shared")
	if !ok {
		t.Fatalf("future events = %+v, want inherited resource.shared event", futureEvents)
	}
	if futureSharedEvent.Metadata["collection_id"] != "collection_folder_share" || futureSharedEvent.Metadata["source"] != "resource_collection_share_inherited" {
		t.Fatalf("future resource.shared metadata = %+v, want inherited collection share context", futureSharedEvent.Metadata)
	}
}

func TestV2ResourceCollectionsCreateAndBulkAddResources(t *testing.T) {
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
			ResourceID:   "file_nph_a",
			OriginalName: "nph-a.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    128,
			OwnerUserID:  "nph-user",
			OwnerOrgID:   "nph-org",
			ProjectID:    "nph-study",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_nph_b",
			OriginalName: "nph-b.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    256,
			OwnerUserID:  "nph-user",
			OwnerOrgID:   "nph-org",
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

	createReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections", strings.NewReader(`{
		"name":"NPH NIfTI cohort",
		"description":"NIfTI files labeled NPH for header inspection",
		"collection_type":"folder",
		"project_id":"nph-study",
		"metadata":{"label":"NPH"}
	}`))
	createReq.Header.Set("Content-Type", "application/json")
	createReq.Header.Set("X-Ultra-User-Id", "nph-user")
	createReq.Header.Set("X-Ultra-Org-Id", "nph-org")
	createRec := httptest.NewRecorder()
	router.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("create resource collection status = %d body=%s, want 201", createRec.Code, createRec.Body.String())
	}
	var created struct {
		Collection domain.ResourceCollectionRecord `json:"collection"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created collection: %v", err)
	}
	if created.Collection.CollectionID == "" || created.Collection.Name != "NPH NIfTI cohort" || created.Collection.CollectionType != "folder" {
		t.Fatalf("created collection = %+v, want folder with id", created.Collection)
	}

	addReq := httptest.NewRequest(
		http.MethodPost,
		"/v2/resource-collections/"+created.Collection.CollectionID+"/resources",
		strings.NewReader(`{"resource_ids":["file_nph_a","file_nph_b"]}`),
	)
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Ultra-User-Id", "nph-user")
	addReq.Header.Set("X-Ultra-Org-Id", "nph-org")
	addRec := httptest.NewRecorder()
	router.ServeHTTP(addRec, addReq)
	if addRec.Code != http.StatusOK {
		t.Fatalf("add collection resources status = %d body=%s, want 200", addRec.Code, addRec.Body.String())
	}
	var added struct {
		Collection domain.ResourceCollectionRecord `json:"collection"`
		AddedCount int                             `json:"added_count"`
	}
	if err := json.Unmarshal(addRec.Body.Bytes(), &added); err != nil {
		t.Fatalf("decode add resources response: %v", err)
	}
	if added.AddedCount != 2 || added.Collection.ResourceCount != 2 {
		t.Fatalf("added response = %+v, want two members and updated count", added)
	}

	membersReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+created.Collection.CollectionID+"/resources?limit=10", nil)
	membersReq.Header.Set("X-Ultra-User-Id", "nph-user")
	membersReq.Header.Set("X-Ultra-Org-Id", "nph-org")
	membersRec := httptest.NewRecorder()
	router.ServeHTTP(membersRec, membersReq)
	if membersRec.Code != http.StatusOK {
		t.Fatalf("list collection resources status = %d body=%s, want 200", membersRec.Code, membersRec.Body.String())
	}
	var members resourcesResponse
	if err := json.Unmarshal(membersRec.Body.Bytes(), &members); err != nil {
		t.Fatalf("decode collection resources: %v", err)
	}
	if members.Count != 2 || len(members.Resources) != 2 || members.Resources[0].FileID != "file_nph_a" || members.Resources[1].FileID != "file_nph_b" {
		t.Fatalf("collection resources = %+v, want two NPH files in insertion order", members)
	}

	filteredMembersReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+created.Collection.CollectionID+"/resources?q=nph-a&kind=image&source=upload&limit=10", nil)
	filteredMembersReq.Header.Set("X-Ultra-User-Id", "nph-user")
	filteredMembersReq.Header.Set("X-Ultra-Org-Id", "nph-org")
	filteredMembersRec := httptest.NewRecorder()
	router.ServeHTTP(filteredMembersRec, filteredMembersReq)
	if filteredMembersRec.Code != http.StatusOK {
		t.Fatalf("filtered collection resources status = %d body=%s, want 200", filteredMembersRec.Code, filteredMembersRec.Body.String())
	}
	var filteredMembers resourcesResponse
	if err := json.Unmarshal(filteredMembersRec.Body.Bytes(), &filteredMembers); err != nil {
		t.Fatalf("decode filtered collection resources: %v", err)
	}
	if filteredMembers.Count != 1 || len(filteredMembers.Resources) != 1 || filteredMembers.Resources[0].FileID != "file_nph_a" {
		t.Fatalf("filtered collection resources = %+v, want only file_nph_a", filteredMembers)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections?collection_type=folder&limit=10", nil)
	listReq.Header.Set("X-Ultra-User-Id", "nph-user")
	listReq.Header.Set("X-Ultra-Org-Id", "nph-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resource collections status = %d body=%s, want 200", listRec.Code, listRec.Body.String())
	}
	var listed struct {
		Count       int                               `json:"count"`
		Collections []domain.ResourceCollectionRecord `json:"collections"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode collection list: %v", err)
	}
	if listed.Count != 1 || len(listed.Collections) != 1 || listed.Collections[0].ResourceCount != 2 {
		t.Fatalf("collection list = %+v, want one folder with resource count", listed)
	}

	events := recordedResourceEvents(t, mem, "file_nph_a")
	foundCollectionEvent := false
	for _, event := range events {
		if event.EventType == "resource.collection_added" && event.Metadata["collection_id"] == created.Collection.CollectionID {
			foundCollectionEvent = true
			break
		}
	}
	if !foundCollectionEvent {
		t.Fatalf("resource events = %+v, want collection membership audit event", events)
	}
}

func TestV2ResourceCollectionDeleteAndRestoreLifecycle(t *testing.T) {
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
			ResourceID:   "file_folder_lifecycle_a",
			OriginalName: "folder-lifecycle-a.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    128,
			OwnerUserID:  "folder-user",
			OwnerOrgID:   "folder-org",
			ProjectID:    "folder-study",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_folder_lifecycle_b",
			OriginalName: "folder-lifecycle-b.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    256,
			OwnerUserID:  "folder-user",
			OwnerOrgID:   "folder-org",
			ProjectID:    "folder-study",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}
	collection, err := mem.CreateResourceCollection(context.Background(), domain.CreateResourceCollectionInput{
		CollectionID:   "collection_folder_lifecycle",
		OwnerUserID:    "folder-user",
		OwnerOrgID:     "folder-org",
		ProjectID:      "folder-study",
		Name:           "Recoverable NPH folder",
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
		OwnerUserID:   "folder-user",
		OwnerOrgID:    "folder-org",
		ResourceIDs:   []string{"file_folder_lifecycle_a", "file_folder_lifecycle_b"},
		AddedByUserID: "folder-user",
		AddedAt:       now.Add(2 * time.Second),
	}); err != nil {
		t.Fatalf("AddResourcesToCollection: %v", err)
	}

	deleteReq := httptest.NewRequest(http.MethodDelete, "/v2/resource-collections/"+collection.CollectionID, nil)
	deleteReq.Header.Set("X-Ultra-User-Id", "folder-user")
	deleteReq.Header.Set("X-Ultra-Org-Id", "folder-org")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusOK {
		t.Fatalf("delete resource collection status = %d body=%s, want 200", deleteRec.Code, deleteRec.Body.String())
	}
	var deleted resourceCollectionResponse
	if err := json.Unmarshal(deleteRec.Body.Bytes(), &deleted); err != nil {
		t.Fatalf("decode deleted collection: %v", err)
	}
	if deleted.Collection.Status != "deleted" || deleted.Collection.ResourceCount != 2 {
		t.Fatalf("deleted collection = %+v, want deleted folder preserving member count", deleted.Collection)
	}

	activeListReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections?collection_type=folder&limit=10", nil)
	activeListReq.Header.Set("X-Ultra-User-Id", "folder-user")
	activeListReq.Header.Set("X-Ultra-Org-Id", "folder-org")
	activeListRec := httptest.NewRecorder()
	router.ServeHTTP(activeListRec, activeListReq)
	if activeListRec.Code != http.StatusOK {
		t.Fatalf("active collection list status = %d body=%s, want 200", activeListRec.Code, activeListRec.Body.String())
	}
	var activeListed resourceCollectionsResponse
	if err := json.Unmarshal(activeListRec.Body.Bytes(), &activeListed); err != nil {
		t.Fatalf("decode active collection list: %v", err)
	}
	if activeListed.Count != 0 {
		t.Fatalf("active collection list = %+v, want deleted folder hidden", activeListed.Collections)
	}

	deletedListReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections?collection_type=folder&status=deleted&limit=10", nil)
	deletedListReq.Header.Set("X-Ultra-User-Id", "folder-user")
	deletedListReq.Header.Set("X-Ultra-Org-Id", "folder-org")
	deletedListRec := httptest.NewRecorder()
	router.ServeHTTP(deletedListRec, deletedListReq)
	if deletedListRec.Code != http.StatusOK {
		t.Fatalf("deleted collection list status = %d body=%s, want 200", deletedListRec.Code, deletedListRec.Body.String())
	}
	var deletedListed resourceCollectionsResponse
	if err := json.Unmarshal(deletedListRec.Body.Bytes(), &deletedListed); err != nil {
		t.Fatalf("decode deleted collection list: %v", err)
	}
	if deletedListed.Count != 1 || deletedListed.Collections[0].Status != "deleted" || deletedListed.Collections[0].ResourceCount != 2 {
		t.Fatalf("deleted collection list = %+v, want recoverable deleted folder", deletedListed.Collections)
	}

	membersWhileDeletedReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+collection.CollectionID+"/resources?limit=10", nil)
	membersWhileDeletedReq.Header.Set("X-Ultra-User-Id", "folder-user")
	membersWhileDeletedReq.Header.Set("X-Ultra-Org-Id", "folder-org")
	membersWhileDeletedRec := httptest.NewRecorder()
	router.ServeHTTP(membersWhileDeletedRec, membersWhileDeletedReq)
	if membersWhileDeletedRec.Code != http.StatusNotFound {
		t.Fatalf("deleted collection members status = %d body=%s, want 404", membersWhileDeletedRec.Code, membersWhileDeletedRec.Body.String())
	}

	restoreReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections/"+collection.CollectionID+"/restore", nil)
	restoreReq.Header.Set("X-Ultra-User-Id", "folder-user")
	restoreReq.Header.Set("X-Ultra-Org-Id", "folder-org")
	restoreRec := httptest.NewRecorder()
	router.ServeHTTP(restoreRec, restoreReq)
	if restoreRec.Code != http.StatusOK {
		t.Fatalf("restore resource collection status = %d body=%s, want 200", restoreRec.Code, restoreRec.Body.String())
	}
	var restored resourceCollectionResponse
	if err := json.Unmarshal(restoreRec.Body.Bytes(), &restored); err != nil {
		t.Fatalf("decode restored collection: %v", err)
	}
	if restored.Collection.Status != "active" || restored.Collection.ResourceCount != 2 {
		t.Fatalf("restored collection = %+v, want active folder preserving member count", restored.Collection)
	}

	events := recordedResourceEvents(t, mem, "file_folder_lifecycle_a")
	seenDelete := false
	seenRestore := false
	for _, event := range events {
		if event.Metadata["collection_id"] != collection.CollectionID {
			continue
		}
		switch event.EventType {
		case "resource.collection_deleted":
			seenDelete = true
		case "resource.collection_restored":
			seenRestore = true
		}
	}
	if !seenDelete || !seenRestore {
		t.Fatalf("resource events = %+v, want folder delete and restore audit events", events)
	}
}

// filesInFolder names the files that stand directly in a folder.
func filesInFolder(t testing.TB, folder string) []string {
	t.Helper()
	entries, err := os.ReadDir(folder)
	if err != nil {
		t.Fatal(err)
	}
	files := []string{}
	for _, entry := range entries {
		if entry.Type().IsRegular() {
			files = append(files, entry.Name())
		}
	}
	return files
}

func TestNestedResourceCollectionLifecycle(t *testing.T) {
	t.Parallel()

	memoryStore := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    runcontrol.NewService(memoryStore, eventbus.NewMemoryBus()),
		Store:   memoryStore,
	})

	createCollectionAnswer := func(t *testing.T, user string, body string) (int, string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodPost, "/v2/resource-collections", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-User-Id", user)
		req.Header.Set("X-Ultra-Org-Id", "org-a")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec.Code, rec.Body.String()
	}
	createCollection := func(t *testing.T, user string, body string) (int, resourceCollectionResponse) {
		t.Helper()
		code, answer := createCollectionAnswer(t, user, body)
		var decoded resourceCollectionResponse
		_ = json.Unmarshal([]byte(answer), &decoded)
		return code, decoded
	}

	code, parent := createCollection(t, "alice", `{"name":"experiments","collection_type":"folder"}`)
	if code != http.StatusCreated {
		t.Fatalf("create parent status = %d, want 201", code)
	}

	code, child := createCollection(t, "alice",
		fmt.Sprintf(`{"name":"run7","collection_type":"folder","parent_collection_id":%q}`, parent.Collection.CollectionID))
	if code != http.StatusCreated {
		t.Fatalf("create child status = %d, want 201", code)
	}
	if child.Collection.ParentCollectionID != parent.Collection.CollectionID {
		t.Fatalf("child parent = %q, want %q", child.Collection.ParentCollectionID, parent.Collection.CollectionID)
	}

	// A new folder goes only into a folder of its owner. Whoever reads a shared one gets the answer for a missing one.
	if _, err := memoryStore.CreateResourceCollectionShareGrant(t.Context(), domain.CreateResourceCollectionShareGrantInput{
		CollectionID: parent.Collection.CollectionID, OwnerUserID: "alice", OwnerOrgID: "org-a", GranteeUserID: "bob",
	}); err != nil {
		t.Fatal(err)
	}
	for user, parentID := range map[string]string{
		"alice": "collection_missing", "bob": parent.Collection.CollectionID, "carol": parent.Collection.CollectionID,
	} {
		code, answer := createCollectionAnswer(t, user, fmt.Sprintf(`{"name":"late","collection_type":"folder","parent_collection_id":%q}`, parentID))
		if code != http.StatusNotFound || !strings.Contains(answer, "parent collection not found") {
			t.Fatalf("a folder of %s in %s = %d %s, want 404", user, parentID, code, answer)
		}
	}
	code, dataset := createCollection(t, "alice", `{"name":"cells","collection_type":"dataset"}`)
	if code != http.StatusCreated {
		t.Fatalf("create dataset status = %d, want 201", code)
	}
	code, answer := createCollectionAnswer(t, "alice", fmt.Sprintf(`{"name":"late","collection_type":"folder","parent_collection_id":%q}`, dataset.Collection.CollectionID))
	if code != http.StatusBadRequest || !strings.Contains(answer, "parent collection must be a folder") {
		t.Fatalf("a folder in a dataset = %d %s, want 400", code, answer)
	}

	// Deleting a folder with an active subfolder is blocked with 409.
	deleteReq := httptest.NewRequest(http.MethodDelete, "/v2/resource-collections/"+parent.Collection.CollectionID, nil)
	deleteReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusConflict {
		t.Fatalf("delete parent with child status = %d body=%s, want 409", deleteRec.Code, deleteRec.Body.String())
	}

	// Delete child first, then the parent succeeds.
	deleteChildReq := httptest.NewRequest(http.MethodDelete, "/v2/resource-collections/"+child.Collection.CollectionID, nil)
	deleteChildReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteChildReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deleteChildRec := httptest.NewRecorder()
	router.ServeHTTP(deleteChildRec, deleteChildReq)
	if deleteChildRec.Code != http.StatusOK {
		t.Fatalf("delete child status = %d, want 200", deleteChildRec.Code)
	}
	deleteParentRec := httptest.NewRecorder()
	deleteParentReq := httptest.NewRequest(http.MethodDelete, "/v2/resource-collections/"+parent.Collection.CollectionID, nil)
	deleteParentReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteParentReq.Header.Set("X-Ultra-Org-Id", "org-a")
	router.ServeHTTP(deleteParentRec, deleteParentReq)
	if deleteParentRec.Code != http.StatusOK {
		t.Fatalf("delete parent after child status = %d, want 200", deleteParentRec.Code)
	}

	code, _ = createCollection(t, "alice",
		fmt.Sprintf(`{"name":"late","collection_type":"folder","parent_collection_id":%q}`, parent.Collection.CollectionID))
	if code != http.StatusNotFound {
		t.Fatalf("nest under deleted parent status = %d, want 404", code)
	}
}

func TestDownloadResourceCollectionAsZip(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})

	uploadFile := func(t *testing.T, name string, payload []byte) string {
		t.Helper()
		var body bytes.Buffer
		writer := multipart.NewWriter(&body)
		part, err := writer.CreateFormFile("files", name)
		if err != nil {
			t.Fatalf("CreateFormFile: %v", err)
		}
		if _, err := part.Write(payload); err != nil {
			t.Fatalf("write multipart file: %v", err)
		}
		if err := writer.Close(); err != nil {
			t.Fatalf("close writer: %v", err)
		}
		req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
		req.Header.Set("Content-Type", writer.FormDataContentType())
		req.Header.Set("X-Ultra-User-Id", "zipper")
		req.Header.Set("X-Ultra-Org-Id", "org-z")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("upload %s status = %d body=%s", name, rec.Code, rec.Body.String())
		}
		var decoded struct {
			Uploaded []struct {
				FileID string `json:"file_id"`
			} `json:"uploaded"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &decoded); err != nil || len(decoded.Uploaded) != 1 {
			t.Fatalf("decode upload response: %v body=%s", err, rec.Body.String())
		}
		return decoded.Uploaded[0].FileID
	}

	fileA := uploadFile(t, "reading.csv", []byte("a,b\n1,2\n"))
	fileB := uploadFile(t, "reading.csv", []byte("a,b\n3,4\n")) // same name → dedupe suffix in archive

	createReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections",
		strings.NewReader(`{"name":"field run","collection_type":"folder"}`))
	createReq.Header.Set("Content-Type", "application/json")
	createReq.Header.Set("X-Ultra-User-Id", "zipper")
	createReq.Header.Set("X-Ultra-Org-Id", "org-z")
	createRec := httptest.NewRecorder()
	router.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("create folder status = %d body=%s", createRec.Code, createRec.Body.String())
	}
	var folder resourceCollectionResponse
	if err := json.Unmarshal(createRec.Body.Bytes(), &folder); err != nil {
		t.Fatalf("decode folder: %v", err)
	}

	addReq := httptest.NewRequest(http.MethodPost,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/resources",
		strings.NewReader(fmt.Sprintf(`{"resource_ids":[%q,%q]}`, fileA, fileB)))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Ultra-User-Id", "zipper")
	addReq.Header.Set("X-Ultra-Org-Id", "org-z")
	addRec := httptest.NewRecorder()
	router.ServeHTTP(addRec, addReq)
	if addRec.Code != http.StatusOK {
		t.Fatalf("add resources status = %d body=%s", addRec.Code, addRec.Body.String())
	}

	// Owner downloads the folder as a zip with both members, names deduped.
	downloadReq := httptest.NewRequest(http.MethodGet,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/download", nil)
	downloadReq.Header.Set("X-Ultra-User-Id", "zipper")
	downloadReq.Header.Set("X-Ultra-Org-Id", "org-z")
	downloadRec := httptest.NewRecorder()
	router.ServeHTTP(downloadRec, downloadReq)
	if downloadRec.Code != http.StatusOK {
		t.Fatalf("download status = %d body=%s", downloadRec.Code, downloadRec.Body.String())
	}
	if contentType := downloadRec.Header().Get("Content-Type"); contentType != "application/zip" {
		t.Fatalf("content type = %q, want application/zip", contentType)
	}
	if disposition := downloadRec.Header().Get("Content-Disposition"); !strings.Contains(disposition, "field run.zip") {
		t.Fatalf("disposition = %q, want field run.zip", disposition)
	}
	archive, err := zip.NewReader(bytes.NewReader(downloadRec.Body.Bytes()), int64(downloadRec.Body.Len()))
	if err != nil {
		t.Fatalf("open zip: %v", err)
	}
	names := map[string][]byte{}
	for _, entry := range archive.File {
		reader, openErr := entry.Open()
		if openErr != nil {
			t.Fatalf("open entry %s: %v", entry.Name, openErr)
		}
		content, readErr := io.ReadAll(reader)
		reader.Close()
		if readErr != nil {
			t.Fatalf("read entry %s: %v", entry.Name, readErr)
		}
		names[entry.Name] = content
	}
	if string(names["reading.csv"]) != "a,b\n1,2\n" {
		t.Fatalf("first entry = %q, want original bytes", names["reading.csv"])
	}
	if string(names["reading (1).csv"]) != "a,b\n3,4\n" {
		t.Fatalf("deduped entry = %q, want second file bytes", names["reading (1).csv"])
	}

	// Non-owner gets 404, never a zip of someone else's data.
	foreignReq := httptest.NewRequest(http.MethodGet,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/download", nil)
	foreignReq.Header.Set("X-Ultra-User-Id", "mallory")
	foreignReq.Header.Set("X-Ultra-Org-Id", "org-z")
	foreignRec := httptest.NewRecorder()
	router.ServeHTTP(foreignRec, foreignReq)
	if foreignRec.Code != http.StatusNotFound {
		t.Fatalf("foreign download status = %d, want 404", foreignRec.Code)
	}
}

func TestSharingRedesignBackend(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:   mem,
	})
	ctx := context.Background()

	// Directory: two same-org users + one outsider.
	for _, account := range []domain.CreateUserInput{
		{UserID: "workos:alice", Email: "alice@lab.edu", DisplayName: "Alice", OrgID: "org-lab"},
		{UserID: "workos:bob", Email: "bob@lab.edu", DisplayName: "Bob", OrgID: "org-lab"},
		{UserID: "workos:eve", Email: "eve@other.org", DisplayName: "Eve", OrgID: "org-other"},
	} {
		if _, err := mem.CreateUser(ctx, account); err != nil {
			t.Fatalf("seed user %s: %v", account.UserID, err)
		}
	}

	// Share targets: alice sees bob and her org, never eve or herself.
	targetsReq := httptest.NewRequest(http.MethodGet, "/v2/share-targets", nil)
	targetsReq.Header.Set("X-Ultra-User-Id", "workos:alice")
	targetsReq.Header.Set("X-Ultra-Org-Id", "org-lab")
	targetsRec := httptest.NewRecorder()
	router.ServeHTTP(targetsRec, targetsReq)
	if targetsRec.Code != http.StatusOK {
		t.Fatalf("share-targets status = %d body=%s", targetsRec.Code, targetsRec.Body.String())
	}
	body := targetsRec.Body.String()
	for _, want := range []string{`"kind":"org"`, `"grantee_org_id":"org-lab"`, `"grantee_user_id":"workos:bob"`} {
		if !strings.Contains(body, want) {
			t.Fatalf("share-targets body missing %s: %s", want, body)
		}
	}
	for _, reject := range []string{"workos:eve", "workos:alice\""} {
		if strings.Contains(body, reject) {
			t.Fatalf("share-targets leaked %s: %s", reject, body)
		}
	}

	// Seed an owned resource + folder for alice.
	resource, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_share_scan",
		OwnerUserID:  "workos:alice",
		OwnerOrgID:   "org-lab",
		OriginalName: "scan.tif",
		SizeBytes:    10,
		SHA256:       "sha-share",
		Status:       "active",
		SourceType:   "upload",
	})
	if err != nil {
		t.Fatalf("seed resource: %v", err)
	}

	// Idempotent share: same grantee twice → one active grant.
	shareBody := `{"grantee_user_id":"workos:bob"}`
	for i := 0; i < 2; i++ {
		shareReq := httptest.NewRequest(http.MethodPost, "/v2/resources/"+resource.ResourceID+"/shares", strings.NewReader(shareBody))
		shareReq.Header.Set("Content-Type", "application/json")
		shareReq.Header.Set("X-Ultra-User-Id", "workos:alice")
		shareReq.Header.Set("X-Ultra-Org-Id", "org-lab")
		shareRec := httptest.NewRecorder()
		router.ServeHTTP(shareRec, shareReq)
		if shareRec.Code != http.StatusOK && shareRec.Code != http.StatusCreated {
			t.Fatalf("share #%d status = %d body=%s", i+1, shareRec.Code, shareRec.Body.String())
		}
	}
	grants, err := mem.ListResourceShareGrantsForResource(ctx, domain.ListResourceShareGrantsInput{
		ResourceID: resource.ResourceID, OwnerUserID: "workos:alice", OwnerOrgID: "org-lab", Limit: 10,
	})
	if err != nil {
		t.Fatalf("list grants: %v", err)
	}
	active := 0
	for _, grant := range grants {
		if grant.Status == "active" {
			active++
		}
	}
	if active != 1 {
		t.Fatalf("active grants after double share = %d, want 1 (idempotent)", active)
	}

	// Folder share → list → revoke cascades to inherited member grants.
	createFolder := httptest.NewRequest(http.MethodPost, "/v2/resource-collections",
		strings.NewReader(`{"name":"cohort","collection_type":"folder"}`))
	createFolder.Header.Set("Content-Type", "application/json")
	createFolder.Header.Set("X-Ultra-User-Id", "workos:alice")
	createFolder.Header.Set("X-Ultra-Org-Id", "org-lab")
	folderRec := httptest.NewRecorder()
	router.ServeHTTP(folderRec, createFolder)
	var folder resourceCollectionResponse
	if err := json.Unmarshal(folderRec.Body.Bytes(), &folder); err != nil {
		t.Fatalf("decode folder: %v", err)
	}
	addMember := httptest.NewRequest(http.MethodPost,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/resources",
		strings.NewReader(fmt.Sprintf(`{"resource_ids":[%q]}`, resource.ResourceID)))
	addMember.Header.Set("Content-Type", "application/json")
	addMember.Header.Set("X-Ultra-User-Id", "workos:alice")
	addMember.Header.Set("X-Ultra-Org-Id", "org-lab")
	addRec := httptest.NewRecorder()
	router.ServeHTTP(addRec, addMember)
	if addRec.Code != http.StatusOK {
		t.Fatalf("add member status = %d", addRec.Code)
	}
	shareFolder := httptest.NewRequest(http.MethodPost,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/shares",
		strings.NewReader(`{"grantee_org_id":"org-lab"}`))
	shareFolder.Header.Set("Content-Type", "application/json")
	shareFolder.Header.Set("X-Ultra-User-Id", "workos:alice")
	shareFolder.Header.Set("X-Ultra-Org-Id", "org-lab")
	shareFolderRec := httptest.NewRecorder()
	router.ServeHTTP(shareFolderRec, shareFolder)
	if shareFolderRec.Code != http.StatusOK && shareFolderRec.Code != http.StatusCreated {
		t.Fatalf("share folder status = %d body=%s", shareFolderRec.Code, shareFolderRec.Body.String())
	}

	listShares := httptest.NewRequest(http.MethodGet,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/shares", nil)
	listShares.Header.Set("X-Ultra-User-Id", "workos:alice")
	listShares.Header.Set("X-Ultra-Org-Id", "org-lab")
	listSharesRec := httptest.NewRecorder()
	router.ServeHTTP(listSharesRec, listShares)
	if listSharesRec.Code != http.StatusOK {
		t.Fatalf("list folder shares status = %d body=%s", listSharesRec.Code, listSharesRec.Body.String())
	}
	var folderShares struct {
		Grants []struct {
			GrantID string `json:"grant_id"`
			Status  string `json:"status"`
		} `json:"grants"`
	}
	if err := json.Unmarshal(listSharesRec.Body.Bytes(), &folderShares); err != nil || len(folderShares.Grants) == 0 {
		t.Fatalf("decode folder shares: %v body=%s", err, listSharesRec.Body.String())
	}

	// Eve (other org) sees nothing.
	foreignList := httptest.NewRequest(http.MethodGet,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/shares", nil)
	foreignList.Header.Set("X-Ultra-User-Id", "workos:eve")
	foreignList.Header.Set("X-Ultra-Org-Id", "org-other")
	foreignRec := httptest.NewRecorder()
	router.ServeHTTP(foreignRec, foreignList)
	if foreignRec.Code != http.StatusNotFound {
		t.Fatalf("foreign folder share list status = %d, want 404", foreignRec.Code)
	}

	revokeReq := httptest.NewRequest(http.MethodDelete,
		"/v2/resource-collections/"+folder.Collection.CollectionID+"/shares/"+folderShares.Grants[0].GrantID, nil)
	revokeReq.Header.Set("X-Ultra-User-Id", "workos:alice")
	revokeReq.Header.Set("X-Ultra-Org-Id", "org-lab")
	revokeRec := httptest.NewRecorder()
	router.ServeHTTP(revokeRec, revokeReq)
	if revokeRec.Code != http.StatusOK {
		t.Fatalf("revoke folder share status = %d body=%s", revokeRec.Code, revokeRec.Body.String())
	}
	// Inherited org grant on the member must be revoked too (cascade).
	grants, err = mem.ListResourceShareGrantsForResource(ctx, domain.ListResourceShareGrantsInput{
		ResourceID: resource.ResourceID, OwnerUserID: "workos:alice", OwnerOrgID: "org-lab", Limit: 20,
	})
	if err != nil {
		t.Fatalf("list grants after revoke: %v", err)
	}
	for _, grant := range grants {
		if grant.Status == "active" && strings.TrimSpace(grant.GranteeOrgID) == "org-lab" && strings.TrimSpace(grant.GranteeUserID) == "" {
			t.Fatalf("inherited org grant still active after collection revoke: %+v", grant)
		}
	}
}
