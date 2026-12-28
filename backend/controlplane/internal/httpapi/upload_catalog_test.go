package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2UploadAndResourceHandlers(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       service,
		Store:      mem,
		UploadRoot: uploadRoot,
	})

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "prairie.jpg")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	pngBytes := testPNGBytes(t, 3, 2)
	if _, err := part.Write(pngBytes); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}

	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	uploadReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	uploadReq.Header.Set("X-Ultra-Role", "admin")
	uploadRec := httptest.NewRecorder()
	router.ServeHTTP(uploadRec, uploadReq)
	if uploadRec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s", uploadRec.Code, uploadRec.Body.String())
	}
	var uploadResponse struct {
		FileCount int `json:"file_count"`
		Uploaded  []struct {
			FileID       string `json:"file_id"`
			OriginalName string `json:"original_name"`
			ContentType  string `json:"content_type"`
			SizeBytes    int64  `json:"size_bytes"`
			SHA256       string `json:"sha256"`
			PreviewURL   string `json:"preview_url"`
			Principal    struct {
				UserID string `json:"user_id"`
				OrgID  string `json:"org_id"`
				Role   string `json:"role"`
			} `json:"principal"`
		} `json:"uploaded"`
	}
	if err := json.Unmarshal(uploadRec.Body.Bytes(), &uploadResponse); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if uploadResponse.FileCount != 1 || len(uploadResponse.Uploaded) != 1 {
		t.Fatalf("upload response = %+v, want one uploaded file", uploadResponse)
	}
	uploaded := uploadResponse.Uploaded[0]
	if uploaded.FileID == "" || uploaded.OriginalName != "prairie.jpg" || uploaded.SHA256 == "" {
		t.Fatalf("uploaded metadata = %+v, want id/name/checksum", uploaded)
	}
	if uploaded.Principal.UserID != "field-researcher" || uploaded.Principal.OrgID != "smithsonian" || uploaded.Principal.Role != "admin" {
		t.Fatalf("uploaded principal = %+v, want request principal", uploaded.Principal)
	}

	matches, err := filepath.Glob(filepath.Join(uploadRoot, uploaded.FileID+"__*"))
	if err != nil {
		t.Fatalf("glob uploaded file: %v", err)
	}
	if len(matches) != 1 {
		t.Fatalf("uploaded files under root = %v, want one match for file id", matches)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20&kind=image&source=upload", nil)
	listReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	listReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	listReq.Header.Set("X-Ultra-Role", "admin")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resources status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listResponse struct {
		Count     int `json:"count"`
		Resources []struct {
			FileID       string `json:"file_id"`
			OriginalName string `json:"original_name"`
			SourceType   string `json:"source_type"`
			ResourceKind string `json:"resource_kind"`
			PreviewURL   string `json:"preview_url"`
			Principal    struct {
				UserID string `json:"user_id"`
				OrgID  string `json:"org_id"`
				Role   string `json:"role"`
			} `json:"principal"`
		} `json:"resources"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode resources response: %v", err)
	}
	if listResponse.Count != 1 || listResponse.Resources[0].FileID != uploaded.FileID {
		t.Fatalf("resources = %+v, want uploaded resource", listResponse)
	}
	if listResponse.Resources[0].SourceType != "upload" || listResponse.Resources[0].ResourceKind != "image" {
		t.Fatalf("resource classification = %+v, want uploaded image", listResponse.Resources[0])
	}
	if listResponse.Resources[0].Principal.UserID != "field-researcher" || listResponse.Resources[0].Principal.OrgID != "smithsonian" || listResponse.Resources[0].Principal.Role != "admin" {
		t.Fatalf("resource principal = %+v, want upload principal", listResponse.Resources[0].Principal)
	}

	otherUserReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20&kind=image", nil)
	otherUserReq.Header.Set("X-Ultra-User-Id", "other-researcher")
	otherUserReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	otherUserRec := httptest.NewRecorder()
	router.ServeHTTP(otherUserRec, otherUserReq)
	if otherUserRec.Code != http.StatusOK {
		t.Fatalf("other-user list resources status = %d body=%s", otherUserRec.Code, otherUserRec.Body.String())
	}
	var otherUserResponse struct {
		Count     int              `json:"count"`
		Resources []resourceRecord `json:"resources"`
	}
	if err := json.Unmarshal(otherUserRec.Body.Bytes(), &otherUserResponse); err != nil {
		t.Fatalf("decode other-user resources response: %v", err)
	}
	if otherUserResponse.Count != 0 || len(otherUserResponse.Resources) != 0 {
		t.Fatalf("other-user resources = %+v, want no field-researcher uploads", otherUserResponse)
	}

	otherUserGetReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+uploaded.FileID, nil)
	otherUserGetReq.Header.Set("X-Ultra-User-Id", "other-researcher")
	otherUserGetReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	otherUserGetRec := httptest.NewRecorder()
	router.ServeHTTP(otherUserGetRec, otherUserGetReq)
	if otherUserGetRec.Code != http.StatusNotFound {
		t.Fatalf("other-user get status = %d body=%s, want 404", otherUserGetRec.Code, otherUserGetRec.Body.String())
	}

	otherUserDisplayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/display", nil)
	otherUserDisplayReq.Header.Set("X-Ultra-User-Id", "other-researcher")
	otherUserDisplayReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	otherUserDisplayRec := httptest.NewRecorder()
	router.ServeHTTP(otherUserDisplayRec, otherUserDisplayReq)
	if otherUserDisplayRec.Code != http.StatusNotFound {
		t.Fatalf("other-user display status = %d body=%s, want 404", otherUserDisplayRec.Code, otherUserDisplayRec.Body.String())
	}

	bisqueFilterReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20&source=bisque_import", nil)
	bisqueFilterReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	bisqueFilterReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	bisqueFilterRec := httptest.NewRecorder()
	router.ServeHTTP(bisqueFilterRec, bisqueFilterReq)
	if bisqueFilterRec.Code != http.StatusOK {
		t.Fatalf("bisque-filter list resources status = %d body=%s", bisqueFilterRec.Code, bisqueFilterRec.Body.String())
	}
	var bisqueFilterResponse struct {
		Count     int              `json:"count"`
		Resources []resourceRecord `json:"resources"`
	}
	if err := json.Unmarshal(bisqueFilterRec.Body.Bytes(), &bisqueFilterResponse); err != nil {
		t.Fatalf("decode bisque-filter resources response: %v", err)
	}
	if bisqueFilterResponse.Count != 0 || len(bisqueFilterResponse.Resources) != 0 {
		t.Fatalf("bisque-filter resources = %+v, want no local uploads", bisqueFilterResponse)
	}

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/display", nil)
	displayReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	displayReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusOK {
		t.Fatalf("display status = %d body=%s", displayRec.Code, displayRec.Body.String())
	}
	if !bytes.Equal(displayRec.Body.Bytes(), pngBytes) {
		t.Fatalf("display body = %q, want uploaded PNG bytes", displayRec.Body.String())
	}

	sliceReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/slice?axis=z&z=0", nil)
	sliceReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	sliceReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	sliceRec := httptest.NewRecorder()
	router.ServeHTTP(sliceRec, sliceReq)
	if sliceRec.Code != http.StatusNotImplemented {
		t.Fatalf("selector-bearing photo slice status = %d body=%s, want 501", sliceRec.Code, sliceRec.Body.String())
	}

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "field-researcher")
	viewerReq.Header.Set("X-Ultra-Org-Id", "smithsonian")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		Kind         string `json:"kind"`
		FileID       string `json:"file_id"`
		OriginalName string `json:"original_name"`
		AxisSizes    struct {
			X int `json:"X"`
			Y int `json:"Y"`
			Z int `json:"Z"`
			C int `json:"C"`
			T int `json:"T"`
		} `json:"axis_sizes"`
		ServiceURLs struct {
			Display   string `json:"display"`
			Preview   string `json:"preview"`
			Histogram string `json:"histogram"`
		} `json:"service_urls"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.Kind != "image" || viewerResponse.FileID != uploaded.FileID || viewerResponse.OriginalName != "prairie.jpg" {
		t.Fatalf("viewer identity = %+v, want uploaded image metadata", viewerResponse)
	}
	if viewerResponse.AxisSizes.X != 3 || viewerResponse.AxisSizes.Y != 2 || viewerResponse.AxisSizes.Z != 1 || viewerResponse.AxisSizes.T != 1 {
		t.Fatalf("viewer axis sizes = %+v, want 3x2 image", viewerResponse.AxisSizes)
	}
	if viewerResponse.ServiceURLs.Display != "/v2/uploads/"+uploaded.FileID+"/display" {
		t.Fatalf("viewer display URL = %q, want V2 display URL", viewerResponse.ServiceURLs.Display)
	}
	if viewerResponse.ServiceURLs.Histogram != "/v2/uploads/"+uploaded.FileID+"/histogram" {
		t.Fatalf("viewer histogram URL = %q, want V2 histogram URL", viewerResponse.ServiceURLs.Histogram)
	}
}

func TestV2UploadCatalogPersistsImageHeaderMetadataForResourceSearch(t *testing.T) {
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
	part, err := writer.CreateFormFile("files", "header-rich.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write(testPNGBytes(t, 6, 4)); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.Header.Set("X-Ultra-User-Id", "metadata-user")
	uploadReq.Header.Set("X-Ultra-Org-Id", "metadata-org")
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

	resource, err := mem.GetResourceForUser(context.Background(), uploadResponse.Uploaded[0].FileID, "metadata-user", "metadata-org")
	if err != nil {
		t.Fatalf("GetResourceForUser: %v", err)
	}
	header, ok := resource.Metadata["image_header"].(domain.JSONMap)
	if !ok {
		t.Fatalf("metadata.image_header = %T, want persisted image header map", resource.Metadata["image_header"])
	}
	if header["width"] != float64(6) || header["height"] != float64(4) || header["array_dtype"] != "uint8" {
		t.Fatalf("image_header = %+v, want width/height/array dtype", header)
	}
	matches, err := mem.ListResourcesForUser(context.Background(), domain.ResourceListInput{
		UserID: "metadata-user",
		OrgID:  "metadata-org",
		Query:  "width > 4",
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser width predicate: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != resource.ResourceID {
		t.Fatalf("width predicate resources = %+v, want uploaded image", matches)
	}
}

func TestV2UploadRejectsResourceQuotaAndCleansBlob(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name      string
		metadata  domain.JSONMap
		projectID string
		existing  domain.UpsertResourceInput
	}{
		{
			name: "user quota",
			metadata: domain.JSONMap{
				"resource_quota_count": 1,
			},
			existing: domain.UpsertResourceInput{
				ResourceID:   "file_existing_user_quota",
				OriginalName: "existing.png",
				SizeBytes:    32,
				SourceType:   "upload",
				ResourceKind: "image",
				OwnerUserID:  "quota-user",
				Status:       "active",
			},
		},
		{
			name: "project quota",
			metadata: domain.JSONMap{
				"resource_project_quotas": map[string]any{
					"project-alpha": map[string]any{"max_resources": 1},
				},
			},
			projectID: "project-alpha",
			existing: domain.UpsertResourceInput{
				ResourceID:   "file_existing_project_quota",
				OriginalName: "existing-project.png",
				SizeBytes:    32,
				SourceType:   "upload",
				ResourceKind: "image",
				ProjectID:    "project-alpha",
				OwnerUserID:  "quota-user",
				Status:       "active",
			},
		},
	} {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			uploadRoot := t.TempDir()
			mem := store.NewMemoryStore()
			router := NewRouter(ServerDeps{
				Version:    "test-version",
				Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
				Store:      mem,
				UploadRoot: uploadRoot,
			})
			if _, err := mem.CreateUser(context.Background(), domain.CreateUserInput{
				UserID:   "quota-user",
				Email:    "quota@example.org",
				Metadata: tc.metadata,
			}); err != nil {
				t.Fatalf("CreateUser: %v", err)
			}
			if _, err := mem.UpsertResource(context.Background(), tc.existing); err != nil {
				t.Fatalf("UpsertResource existing: %v", err)
			}

			var body bytes.Buffer
			writer := multipart.NewWriter(&body)
			if tc.projectID != "" {
				if err := writer.WriteField("project_id", tc.projectID); err != nil {
					t.Fatalf("WriteField project_id: %v", err)
				}
			}
			part, err := writer.CreateFormFile("files", "blocked.png")
			if err != nil {
				t.Fatalf("CreateFormFile: %v", err)
			}
			if _, err := part.Write(testPNGBytes(t, 2, 2)); err != nil {
				t.Fatalf("write multipart file: %v", err)
			}
			if err := writer.Close(); err != nil {
				t.Fatalf("close multipart writer: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
			req.Header.Set("Content-Type", writer.FormDataContentType())
			req.Header.Set("X-Ultra-User-Id", "quota-user")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusRequestEntityTooLarge {
				t.Fatalf("upload status = %d body=%s, want quota response", rec.Code, rec.Body.String())
			}
			if !strings.Contains(rec.Body.String(), "resource_quota_exceeded") {
				t.Fatalf("quota body = %s, want resource_quota_exceeded", rec.Body.String())
			}
			page, err := mem.ListResourcesForUser(context.Background(), domain.ResourceListInput{UserID: "quota-user", Limit: 20})
			if err != nil {
				t.Fatalf("ListResourcesForUser: %v", err)
			}
			if page.TotalCount != 1 || len(page.Resources) != 1 || page.Resources[0].ResourceID != tc.existing.ResourceID {
				t.Fatalf("catalog resources = %+v, want only pre-existing resource", page)
			}
			if files := filesInFolder(t, uploadRoot); len(files) != 0 {
				t.Fatalf("upload root resources after quota failure = %+v, want cleaned root", files)
			}
		})
	}
}

func TestV2UploadReconcilesCommitAcknowledgementLossWithoutDeletingSource(t *testing.T) {
	t.Parallel()
	uploadRoot := t.TempDir()
	catalog := &commitThenErrorUploadStore{MemoryStore: store.NewMemoryStore(), failOnce: true}
	router := NewRouter(ServerDeps{
		Version: "test-version", Runs: runcontrol.NewService(catalog, eventbus.NewMemoryBus()),
		Store: catalog, UploadRoot: uploadRoot,
	})

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "ack-loss.png")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write(testPNGBytes(t, 3, 2)); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.Header.Set("X-Ultra-User-Id", "ack-user")
	req.Header.Set("X-Ultra-Org-Id", "ack-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s, want reconciled success", rec.Code, rec.Body.String())
	}
	var response uploadFilesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if len(response.Uploaded) != 1 {
		t.Fatalf("uploaded = %+v, want one", response.Uploaded)
	}
	resource, err := catalog.GetResourceForUser(context.Background(), response.Uploaded[0].FileID, "ack-user", "ack-org")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(uploadRoot, resource.StoragePath)); err != nil {
		t.Fatalf("catalog row points at removed data: %v", err)
	}
}

func TestV2UploadRetainsDurableReconciliationIntentOnUnknownCatalogOutcome(t *testing.T) {
	t.Parallel()
	uploadRoot := t.TempDir()
	catalog := &refusingCatalog{MemoryStore: store.NewMemoryStore(), err: store.ErrOutcomeUnknown}
	router := NewRouter(ServerDeps{
		Version: "test-version", Runs: runcontrol.NewService(catalog, eventbus.NewMemoryBus()),
		Store: catalog, UploadRoot: uploadRoot,
	})

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "unknown.png")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write(testPNGBytes(t, 2, 2)); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.Header.Set("X-Ultra-User-Id", "unknown-user")
	req.Header.Set("X-Ultra-Org-Id", "unknown-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("upload status = %d body=%s, want ambiguous 500", rec.Code, rec.Body.String())
	}
	files := filesInFolder(t, uploadRoot)
	if len(files) != 1 {
		t.Fatalf("retained files = %v, want one", files)
	}
	retained := resourceRecord{}
	retained.FileID, retained.OriginalName = uploadNameParts(files[0])
	source := filepath.Join(uploadRoot, files[0])
	recoveryFile := filepath.Join(uploadRoot, ".catalog-reconcile", retained.FileID+".catalog-reconcile.json")
	for _, path := range []string{
		source,
		uploadMetadataPath(uploadRoot, retained.FileID),
		recoveryFile,
	} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("ambiguous catalog outcome did not retain %q: %v", path, err)
		}
	}

	catalog.err = nil
	recovery, err := NewResources(ServerDeps{Store: catalog, UploadRoot: uploadRoot})
	if err != nil {
		t.Fatal(err)
	}
	// The second pass finds nothing left to do.
	for range 2 {
		if err := recovery.Recover(context.Background()); err != nil {
			t.Fatal(err)
		}
		page, err := catalog.ListResourcesForUser(context.Background(), domain.ResourceListInput{
			UserID: "unknown-user", OrgID: "unknown-org", Limit: 20,
		})
		if err != nil || page.TotalCount != 1 || page.Resources[0].ResourceID != retained.FileID {
			t.Fatalf("catalog after the recovery = %+v err=%v, want the uploaded file", page, err)
		}
		if _, err := os.Stat(filepath.Join(uploadRoot, page.Resources[0].StoragePath)); err != nil {
			t.Fatalf("recovered catalog row points at removed data: %v", err)
		}
		if _, err := os.Stat(recoveryFile); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("the recovery file survived the recovery: %v", err)
		}
	}
}

func TestV2UploadRejectsDeclaredBodyAboveDirectUploadLimit(t *testing.T) {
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
	part, err := writer.CreateFormFile("files", "too-large.bin")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write([]byte("small body")); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v2/uploads", bytes.NewReader(body.Bytes()))
	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.Header.Set("X-Ultra-User-Id", "direct-limit-user")
	req.ContentLength = 6 << 30
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("upload status = %d body=%s, want 413", rec.Code, rec.Body.String())
	}
}

type commitThenErrorUploadStore struct {
	*store.MemoryStore
	mu       sync.Mutex
	failOnce bool
}

func (s *commitThenErrorUploadStore) AdoptResource(ctx context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	result, err := s.MemoryStore.AdoptResource(ctx, input)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	s.mu.Lock()
	fail := s.failOnce
	s.failOnce = false
	s.mu.Unlock()
	if fail {
		return domain.AdoptResourceResult{}, store.ErrOutcomeUnknown
	}
	return result, nil
}

func TestWorkerUploadAttributesFilesToRunOwner(t *testing.T) {
	t.Parallel()

	memory := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{6}, 32), "worker-upload-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	const bisqueRoot = "https://bisque.example.test"
	credentialStore := NewPersistentBisqueCredentialStore(memory, cipher, bisqueRoot)
	sessionID, err := credentialStore.PutLinked(context.Background(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "worker-user", Password: "worker-password"},
		UserID:      "workos:user_e2e",
		OrgID:       "workos-org",
		RootURL:     bisqueRoot,
	})
	if err != nil {
		t.Fatalf("PutLinked: %v", err)
	}
	thread, err := memory.CreateThread(context.Background(), domain.CreateThreadInput{Title: "worker uploads"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := memory.CreateRun(context.Background(), domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   "workos:user_e2e",
		Goal:     "stage outputs",
		Metadata: testRunAuthorityMetadata(
			"workos:user_e2e", "workos-org", bisqueRoot, sessionID,
			domain.RemoteMutationIntentBisqueUpload,
		),
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	lease := startTestWorkerRunLease(t, memory, run.RunID, "worker-upload")

	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             memory,
		UploadRoot:        t.TempDir(),
		WorkerToken:       "worker-secret",
		WorkOS:            testWorkOSAuth(t, WorkOSAuthConfig{}),
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL: bisqueRoot, AllowedRoots: []string{bisqueRoot},
		}),
	})

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "overlay.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write(testPNGBytes(t, 4, 3)); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	setTestWorkerRunHeaders(req, run.RunID, "worker-upload", lease.LeaseToken, sessionID)
	req.Header.Set("X-Ultra-User-Id", "spoofed-user")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("worker upload status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var uploadResponse uploadFilesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &uploadResponse); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if len(uploadResponse.Uploaded) != 1 {
		t.Fatalf("uploaded = %+v, want one file", uploadResponse.Uploaded)
	}
	if uploadResponse.Uploaded[0].Principal.UserID != "workos:user_e2e" {
		t.Fatalf("uploaded principal = %q, want run owner workos:user_e2e", uploadResponse.Uploaded[0].Principal.UserID)
	}
}

func TestADirectUploadLeavesNoTemporaryFiles(t *testing.T) {
	for _, test := range []struct {
		name  string
		query string
		want  int
	}{
		{"accepted", "", http.StatusOK},
		{"refused after the form was read", "?broken=%zz", http.StatusBadRequest},
	} {
		temporary := t.TempDir()
		t.Setenv("TMPDIR", temporary)
		mem := store.NewMemoryStore()
		router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: t.TempDir()})
		reader, writer := io.Pipe()
		form := multipart.NewWriter(writer)
		go func() { // one byte more than a form keeps in memory
			part, err := form.CreateFormFile("files", "large.bin")
			if err == nil {
				_, err = io.CopyN(part, zeros{}, 64<<20+1)
			}
			_ = writer.CloseWithError(errors.Join(err, form.Close()))
		}()
		request := httptest.NewRequest(http.MethodPost, "/v2/uploads"+test.query, reader)
		request.Header.Set("Content-Type", form.FormDataContentType())
		request.Header.Set("X-Ultra-User-Id", "ada")
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		if answer.Code != test.want {
			t.Fatalf("%s: answer = %d %s, want %d", test.name, answer.Code, answer.Body, test.want)
		}
		if left := filesInFolder(t, temporary); len(left) != 0 {
			t.Fatalf("%s: temporary files left behind: %v", test.name, left)
		}
	}
}

type zeros struct{}

func (zeros) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}
