package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2ResourcesSearchMatchesMetadata(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	createdAt := time.Date(2026, 6, 8, 15, 30, 0, 0, time.UTC)
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   "file_metadata_search",
		OwnerUserID:  "metadata-user",
		OwnerOrgID:   "metadata-org",
		OriginalName: "image-001.png",
		ContentType:  "image/png",
		SizeBytes:    128,
		SHA256:       "sha-metadata-search",
		SourceType:   "upload",
		ResourceKind: "image",
		Status:       "active",
		CreatedAt:    createdAt,
		UpdatedAt:    createdAt,
		Metadata: domain.JSONMap{
			"label":      "NPH",
			"descriptor": "Prairie microscopy image of a dividing cell.",
		},
	}); err != nil {
		t.Fatalf("UpsertResource metadata search: %v", err)
	}
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   "file_metadata_other",
		OwnerUserID:  "metadata-user",
		OwnerOrgID:   "metadata-org",
		OriginalName: "control-image.png",
		ContentType:  "image/png",
		SizeBytes:    64,
		SHA256:       "sha-metadata-other",
		SourceType:   "upload",
		ResourceKind: "image",
		Status:       "active",
		CreatedAt:    createdAt.Add(time.Second),
		UpdatedAt:    createdAt.Add(time.Second),
		Metadata:     domain.JSONMap{"label": "Control"},
	}); err != nil {
		t.Fatalf("UpsertResource other: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?q=dividing%20cell&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "metadata-user")
	req.Header.Set("X-Ultra-Org-Id", "metadata-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("metadata search status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode metadata search response: %v", err)
	}
	if response.Count != 1 || len(response.Resources) != 1 || response.Resources[0].FileID != "file_metadata_search" {
		t.Fatalf("metadata search response = %+v, want the described resource only", response)
	}
	if response.Resources[0].Metadata["label"] != "NPH" {
		t.Fatalf("metadata search result metadata = %#v, want exposed NPH metadata", response.Resources[0].Metadata)
	}
}

func TestV2ResourcesSearchParsesScientificPredicatesAndFilePatterns(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	createdAt := time.Date(2026, 6, 27, 9, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_search_nph_64",
			OwnerUserID:  "scientific-search-user",
			OwnerOrgID:   "scientific-search-org",
			OriginalName: "Norm_old_004_64yo.nii.gz",
			ContentType:  "application/x-nifti",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt,
			UpdatedAt:    createdAt,
			Metadata:     domain.JSONMap{"label": "NPH"},
		},
		{
			ResourceID:   "file_search_control_81",
			OwnerUserID:  "scientific-search-user",
			OwnerOrgID:   "scientific-search-org",
			OriginalName: "Norm_old_001_81yo.nii.gz",
			ContentType:  "application/x-nifti",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(time.Second),
			UpdatedAt:    createdAt.Add(time.Second),
			Metadata:     domain.JSONMap{"label": "control"},
		},
		{
			ResourceID:   "file_search_nph_40",
			OwnerUserID:  "scientific-search-user",
			OwnerOrgID:   "scientific-search-org",
			OriginalName: "Norm_young_005_40yo.nii.gz",
			ContentType:  "application/x-nifti",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(2 * time.Second),
			UpdatedAt:    createdAt.Add(2 * time.Second),
			Metadata:     domain.JSONMap{"label": "NPH"},
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?q=NPH+age+%3E+60&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "scientific-search-user")
	req.Header.Set("X-Ultra-Org-Id", "scientific-search-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("scientific search status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode scientific search response: %v", err)
	}
	if response.Count != 1 || len(response.Resources) != 1 || response.Resources[0].FileID != "file_search_nph_64" {
		t.Fatalf("scientific search response = %+v, want only NPH subject over 60", response)
	}

	req = httptest.NewRequest(http.MethodGet, "/v2/resources?q=*.nii&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "scientific-search-user")
	req.Header.Set("X-Ultra-Org-Id", "scientific-search-org")
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("NIfTI glob search status = %d body=%s", rec.Code, rec.Body.String())
	}
	response = resourcesResponse{}
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode NIfTI glob search response: %v", err)
	}
	if response.Count != 3 || len(response.Resources) != 3 {
		t.Fatalf("NIfTI glob search response = %+v, want all NIfTI-family resources", response)
	}
}

func TestV2ResourcesFilterScientificMetadata(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	createdAt := time.Date(2026, 6, 9, 14, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_filter_nph_under_70",
			OwnerUserID:  "metadata-filter-user",
			OwnerOrgID:   "metadata-filter-org",
			OriginalName: "nph-under-70.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-filter-nph-under",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt,
			UpdatedAt:    createdAt,
			Metadata: domain.JSONMap{
				"label":       "NPH",
				"format":      "nifti",
				"subject_age": float64(68),
			},
		},
		{
			ResourceID:   "file_filter_nph_over_70",
			OwnerUserID:  "metadata-filter-user",
			OwnerOrgID:   "metadata-filter-org",
			OriginalName: "nph-over-70.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-filter-nph-over",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(time.Second),
			UpdatedAt:    createdAt.Add(time.Second),
			Metadata: domain.JSONMap{
				"label":       "NPH",
				"format":      "nifti",
				"subject_age": float64(73),
			},
		},
		{
			ResourceID:   "file_filter_control_under_70",
			OwnerUserID:  "metadata-filter-user",
			OwnerOrgID:   "metadata-filter-org",
			OriginalName: "control-under-70.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-filter-control",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(2 * time.Second),
			UpdatedAt:    createdAt.Add(2 * time.Second),
			Metadata: domain.JSONMap{
				"label":       "control",
				"format":      "nifti",
				"subject_age": float64(64),
			},
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?metadata_filter=label:eq:NPH&metadata_filter=format:eq:nifti&metadata_filter=subject_age:lt:70&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "metadata-filter-user")
	req.Header.Set("X-Ultra-Org-Id", "metadata-filter-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("metadata filter status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode metadata filter response: %v", err)
	}
	if response.Count != 1 || len(response.Resources) != 1 || response.Resources[0].FileID != "file_filter_nph_under_70" {
		t.Fatalf("metadata filter response = %+v, want only NPH under-70 NIfTI", response)
	}
}

func TestV2ResourcesFilterScientificDescriptors(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	createdAt := time.Date(2026, 6, 9, 14, 15, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_descriptor_nph",
			OwnerUserID:  "descriptor-filter-user",
			OwnerOrgID:   "descriptor-filter-org",
			OriginalName: "nph-ventriculomegaly.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-descriptor-nph",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt,
			UpdatedAt:    createdAt,
			Metadata: domain.JSONMap{
				"label":                  "NPH",
				"scientific_descriptors": []any{"ventriculomegaly", "MRI cohort"},
				"descriptors":            []any{"Evans index high"},
			},
		},
		{
			ResourceID:   "file_descriptor_control",
			OwnerUserID:  "descriptor-filter-user",
			OwnerOrgID:   "descriptor-filter-org",
			OriginalName: "control-normal.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-descriptor-control",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(time.Second),
			UpdatedAt:    createdAt.Add(time.Second),
			Metadata: domain.JSONMap{
				"label":                  "control",
				"scientific_descriptors": []any{"normal ventricles", "MRI cohort"},
				"descriptors":            []any{"Evans index normal"},
			},
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?descriptor=ventriculomegaly&descriptors=Evans%20index%20high&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "descriptor-filter-user")
	req.Header.Set("X-Ultra-Org-Id", "descriptor-filter-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("descriptor filter status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode descriptor filter response: %v", err)
	}
	if response.Count != 1 || len(response.Resources) != 1 || response.Resources[0].FileID != "file_descriptor_nph" {
		t.Fatalf("descriptor filter response = %+v, want only NPH descriptor resource", response)
	}
}

// A tab that was open during an update may send a filter that is gone.
func TestV2ResourcesIgnoreAFilterTheyDoNotKnow(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID:   "file_plain",
		OwnerUserID:  "unknown-filter-user",
		OriginalName: "plain.tif",
		SourceType:   "upload",
		ResourceKind: "image",
	}); err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?processing_status=caption_ready", nil)
	req.Header.Set("X-Ultra-User-Id", "unknown-filter-user")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if rec.Code != http.StatusOK || response.Count != 1 {
		t.Fatalf("status = %d, response = %+v, want the file", rec.Code, response)
	}
}

func TestV2ResourcesFilterCreatedDate(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	createdAt := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_before_date_window",
			OwnerUserID:  "date-filter-user",
			OwnerOrgID:   "date-filter-org",
			OriginalName: "before-window.nii.gz",
			SizeBytes:    256,
			SHA256:       "sha-date-before",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt,
			UpdatedAt:    createdAt,
		},
		{
			ResourceID:   "file_inside_date_window",
			OwnerUserID:  "date-filter-user",
			OwnerOrgID:   "date-filter-org",
			OriginalName: "inside-window.nii.gz",
			SizeBytes:    256,
			SHA256:       "sha-date-inside",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(48 * time.Hour),
			UpdatedAt:    createdAt.Add(48 * time.Hour),
		},
		{
			ResourceID:   "file_after_date_window",
			OwnerUserID:  "date-filter-user",
			OwnerOrgID:   "date-filter-org",
			OriginalName: "after-window.nii.gz",
			SizeBytes:    256,
			SHA256:       "sha-date-after",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    createdAt.Add(96 * time.Hour),
			UpdatedAt:    createdAt.Add(96 * time.Hour),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?created_after=2026-06-02T00:00:00Z&created_before=2026-06-04T23:59:59Z&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "date-filter-user")
	req.Header.Set("X-Ultra-Org-Id", "date-filter-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("date filter status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode date filter response: %v", err)
	}
	if response.Count != 1 || len(response.Resources) != 1 || response.Resources[0].FileID != "file_inside_date_window" {
		t.Fatalf("date filter response = %+v, want only inside-window resource", response)
	}
}

func TestV2ResourcesListFiltersByEveryRequestedTag(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	for resourceID, tags := range map[string][]string{
		"file_tag_both": {"raw", "NPH", "Under 70"},
		"file_tag_one":  {"NPH"},
		"file_tag_none": nil,
	} {
		if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OwnerUserID:  "tag-user",
			OwnerOrgID:   "tag-org",
			OriginalName: resourceID + ".nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			Tags:         tags,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/resources?tag=nph&tag=under+70&limit=20", nil)
	req.Header.Set("X-Ultra-User-Id", "tag-user")
	req.Header.Set("X-Ultra-Org-Id", "tag-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode resources: %v", err)
	}
	if len(listed.Resources) != 1 || listed.Resources[0].FileID != "file_tag_both" {
		t.Fatalf("resources = %+v, want only the one with both tags", listed.Resources)
	}
}

func TestV2ResourcesListExposesAndFiltersShareSummary(t *testing.T) {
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
			ResourceID:   "file_private_alice",
			OriginalName: "private-alice.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    64,
			SHA256:       "sha-private-alice",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_shared_by_alice",
			OriginalName: "shared-by-alice.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    96,
			SHA256:       "sha-shared-by-alice",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
		{
			ResourceID:   "file_shared_with_bob",
			OriginalName: "shared-with-bob.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    128,
			SHA256:       "sha-shared-with-bob",
			OwnerUserID:  "carol",
			OwnerOrgID:   "org-c",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			UpdatedAt:    now.Add(2 * time.Second),
		},
		{
			ResourceID:   "file_public_alice",
			OriginalName: "public-alice.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    160,
			SHA256:       "sha-public-alice",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(3 * time.Second),
			UpdatedAt:    now.Add(3 * time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}
	if _, err := mem.CreateResourceShareGrant(context.Background(), domain.CreateResourceShareGrantInput{
		ResourceID:      "file_shared_by_alice",
		OwnerUserID:     "alice",
		OwnerOrgID:      "org-a",
		GranteeUserID:   "bob",
		GranteeOrgID:    "org-b",
		Role:            "read",
		Status:          "active",
		CreatedByUserID: "alice",
	}); err != nil {
		t.Fatalf("CreateResourceShareGrant alice->bob: %v", err)
	}
	if _, err := mem.CreateResourceShareGrant(context.Background(), domain.CreateResourceShareGrantInput{
		ResourceID:      "file_shared_with_bob",
		OwnerUserID:     "carol",
		OwnerOrgID:      "org-c",
		GranteeUserID:   "bob",
		GranteeOrgID:    "org-b",
		Role:            "read",
		Status:          "active",
		CreatedByUserID: "carol",
	}); err != nil {
		t.Fatalf("CreateResourceShareGrant carol->bob: %v", err)
	}
	publicReq := httptest.NewRequest(http.MethodPost, "/v2/resources/file_public_alice/shares", strings.NewReader(`{
		"public":true,
		"role":"read",
		"metadata":{"reason":"publication supplement"}
	}`))
	publicReq.Header.Set("Content-Type", "application/json")
	publicReq.Header.Set("X-Ultra-User-Id", "alice")
	publicReq.Header.Set("X-Ultra-Org-Id", "org-a")
	publicRec := httptest.NewRecorder()
	router.ServeHTTP(publicRec, publicReq)
	if publicRec.Code != http.StatusCreated {
		t.Fatalf("public share status = %d body=%s, want 201", publicRec.Code, publicRec.Body.String())
	}

	type listedResource struct {
		FileID       string         `json:"file_id"`
		ShareSummary map[string]any `json:"share_summary"`
	}
	decodeResources := func(rec *httptest.ResponseRecorder) []listedResource {
		t.Helper()
		var response struct {
			Resources []listedResource `json:"resources"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
			t.Fatalf("decode resources response: %v", err)
		}
		return response.Resources
	}

	aliceReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=shared_by_me&limit=20", nil)
	aliceReq.Header.Set("X-Ultra-User-Id", "alice")
	aliceReq.Header.Set("X-Ultra-Org-Id", "org-a")
	aliceRec := httptest.NewRecorder()
	router.ServeHTTP(aliceRec, aliceReq)
	if aliceRec.Code != http.StatusOK {
		t.Fatalf("alice shared_by_me status = %d body=%s", aliceRec.Code, aliceRec.Body.String())
	}
	aliceResources := decodeResources(aliceRec)
	if len(aliceResources) != 1 || aliceResources[0].FileID != "file_shared_by_alice" {
		t.Fatalf("alice shared_by_me resources = %+v, want shared owned resource only", aliceResources)
	}
	if aliceResources[0].ShareSummary["share_status"] != "shared_by_me" || int(aliceResources[0].ShareSummary["active_grant_count"].(float64)) != 1 {
		t.Fatalf("alice share summary = %+v, want shared_by_me with one active grant", aliceResources[0].ShareSummary)
	}

	privateReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=private&limit=20", nil)
	privateReq.Header.Set("X-Ultra-User-Id", "alice")
	privateReq.Header.Set("X-Ultra-Org-Id", "org-a")
	privateRec := httptest.NewRecorder()
	router.ServeHTTP(privateRec, privateReq)
	if privateRec.Code != http.StatusOK {
		t.Fatalf("alice private status = %d body=%s", privateRec.Code, privateRec.Body.String())
	}
	privateResources := decodeResources(privateRec)
	if len(privateResources) != 1 || privateResources[0].FileID != "file_private_alice" || privateResources[0].ShareSummary["share_status"] != "private" {
		t.Fatalf("alice private resources = %+v, want private resource with private summary", privateResources)
	}

	alicePublicReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=public&limit=20", nil)
	alicePublicReq.Header.Set("X-Ultra-User-Id", "alice")
	alicePublicReq.Header.Set("X-Ultra-Org-Id", "org-a")
	alicePublicRec := httptest.NewRecorder()
	router.ServeHTTP(alicePublicRec, alicePublicReq)
	if alicePublicRec.Code != http.StatusOK {
		t.Fatalf("alice public status = %d body=%s", alicePublicRec.Code, alicePublicRec.Body.String())
	}
	alicePublicResources := decodeResources(alicePublicRec)
	if len(alicePublicResources) != 1 || alicePublicResources[0].FileID != "file_public_alice" || alicePublicResources[0].ShareSummary["share_status"] != "public" {
		t.Fatalf("alice public resources = %+v, want public resource with public summary", alicePublicResources)
	}

	bobReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=shared_with_me&limit=20", nil)
	bobReq.Header.Set("X-Ultra-User-Id", "bob")
	bobReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobRec := httptest.NewRecorder()
	router.ServeHTTP(bobRec, bobReq)
	if bobRec.Code != http.StatusOK {
		t.Fatalf("bob shared_with_me status = %d body=%s", bobRec.Code, bobRec.Body.String())
	}
	bobResources := decodeResources(bobRec)
	if len(bobResources) != 2 {
		t.Fatalf("bob shared_with_me resources = %+v, want two shared resources", bobResources)
	}
	for _, resource := range bobResources {
		if resource.ShareSummary["share_status"] != "shared_with_me" {
			t.Fatalf("bob resource %s share summary = %+v, want shared_with_me", resource.FileID, resource.ShareSummary)
		}
	}

	bobPublicReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=public&limit=20", nil)
	bobPublicReq.Header.Set("X-Ultra-User-Id", "bob")
	bobPublicReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobPublicRec := httptest.NewRecorder()
	router.ServeHTTP(bobPublicRec, bobPublicReq)
	if bobPublicRec.Code != http.StatusOK {
		t.Fatalf("bob public status = %d body=%s", bobPublicRec.Code, bobPublicRec.Body.String())
	}
	bobPublicResources := decodeResources(bobPublicRec)
	if len(bobPublicResources) != 1 || bobPublicResources[0].FileID != "file_public_alice" || bobPublicResources[0].ShareSummary["share_status"] != "public" {
		t.Fatalf("bob public resources = %+v, want public resource with public summary", bobPublicResources)
	}
	bobPrivateReq := httptest.NewRequest(http.MethodGet, "/v2/resources?sharing=private&limit=20", nil)
	bobPrivateReq.Header.Set("X-Ultra-User-Id", "bob")
	bobPrivateReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobPrivateRec := httptest.NewRecorder()
	router.ServeHTTP(bobPrivateRec, bobPrivateReq)
	if bobPrivateRec.Code != http.StatusOK {
		t.Fatalf("bob private status = %d body=%s", bobPrivateRec.Code, bobPrivateRec.Body.String())
	}
	if resources := decodeResources(bobPrivateRec); len(resources) != 0 {
		t.Fatalf("bob private resources = %+v, want no private resources leaked", resources)
	}
}

func TestV2ResourcesListComesFromCatalogWhenNFSFileIsMissing(t *testing.T) {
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
	part, err := writer.CreateFormFile("files", "catalog-only.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write(testPNGBytes(t, 4, 3)); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.Header.Set("X-Ultra-User-Id", "catalog-user")
	uploadReq.Header.Set("X-Ultra-Org-Id", "catalog-org")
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
	uploaded := uploadResponse.Uploaded[0]
	matches, err := filepath.Glob(filepath.Join(uploadRoot, uploaded.FileID+"__*"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("uploaded files = %v err=%v, want one file", matches, err)
	}
	if err := os.Remove(matches[0]); err != nil {
		t.Fatalf("remove uploaded blob to prove list is catalog-backed: %v", err)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20&kind=image&source=upload", nil)
	listReq.Header.Set("X-Ultra-User-Id", "catalog-user")
	listReq.Header.Set("X-Ultra-Org-Id", "catalog-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resources status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listResponse resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode resources response: %v", err)
	}
	if listResponse.Count != 1 || len(listResponse.Resources) != 1 {
		t.Fatalf("resources = %+v, want catalog row even when blob is missing", listResponse)
	}
	if got := listResponse.Resources[0].FileID; got != uploaded.FileID {
		t.Fatalf("resource file_id = %q, want %q", got, uploaded.FileID)
	}
	if listResponse.Resources[0].StagedLocally {
		t.Fatalf("staged_locally = true, want false after blob was removed")
	}
}

func TestV2ResourcesListDeletedStatusIsOwnerOnlyAndRestorable(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	now := time.Now().UTC()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "deleted_alice_resource",
			OriginalName: "deleted-alice.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SHA256:       "sha-deleted-alice",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "active_alice_resource",
			OriginalName: "active-alice.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
			SHA256:       "sha-active-alice",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}
	if _, err := mem.CreateResourceShareGrant(context.Background(), domain.CreateResourceShareGrantInput{
		ResourceID:      "deleted_alice_resource",
		OwnerUserID:     "alice",
		OwnerOrgID:      "org-a",
		GranteeUserID:   "bob",
		GranteeOrgID:    "org-b",
		Role:            "read",
		Status:          "active",
		CreatedByUserID: "alice",
		CreatedAt:       now,
	}); err != nil {
		t.Fatalf("CreateResourceShareGrant: %v", err)
	}
	softDelete(t, mem, "deleted_alice_resource", "alice", "org-a", now.Add(time.Minute))

	activeReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	activeReq.Header.Set("X-Ultra-User-Id", "alice")
	activeReq.Header.Set("X-Ultra-Org-Id", "org-a")
	activeRec := httptest.NewRecorder()
	router.ServeHTTP(activeRec, activeReq)
	if activeRec.Code != http.StatusOK {
		t.Fatalf("active list status = %d body=%s", activeRec.Code, activeRec.Body.String())
	}
	var active resourcesResponse
	if err := json.Unmarshal(activeRec.Body.Bytes(), &active); err != nil {
		t.Fatalf("decode active resources: %v", err)
	}
	if active.Count != 1 || active.Resources[0].FileID != "active_alice_resource" {
		t.Fatalf("active resources = %+v, want only active resource", active)
	}

	deletedReq := httptest.NewRequest(http.MethodGet, "/v2/resources?status=deleted&limit=20", nil)
	deletedReq.Header.Set("X-Ultra-User-Id", "alice")
	deletedReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deletedRec := httptest.NewRecorder()
	router.ServeHTTP(deletedRec, deletedReq)
	if deletedRec.Code != http.StatusOK {
		t.Fatalf("deleted list status = %d body=%s", deletedRec.Code, deletedRec.Body.String())
	}
	var deleted resourcesResponse
	if err := json.Unmarshal(deletedRec.Body.Bytes(), &deleted); err != nil {
		t.Fatalf("decode deleted resources: %v", err)
	}
	if deleted.Count != 1 || deleted.Resources[0].FileID != "deleted_alice_resource" || deleted.Resources[0].Status != "deleted" {
		t.Fatalf("deleted resources = %+v, want owner-visible deleted resource", deleted)
	}

	bobDeletedReq := httptest.NewRequest(http.MethodGet, "/v2/resources?status=deleted&limit=20", nil)
	bobDeletedReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDeletedReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobDeletedRec := httptest.NewRecorder()
	router.ServeHTTP(bobDeletedRec, bobDeletedReq)
	if bobDeletedRec.Code != http.StatusOK {
		t.Fatalf("bob deleted list status = %d body=%s", bobDeletedRec.Code, bobDeletedRec.Body.String())
	}
	var bobDeleted resourcesResponse
	if err := json.Unmarshal(bobDeletedRec.Body.Bytes(), &bobDeleted); err != nil {
		t.Fatalf("decode bob deleted resources: %v", err)
	}
	if bobDeleted.Count != 0 || len(bobDeleted.Resources) != 0 {
		t.Fatalf("bob deleted resources = %+v, want no deleted resource leak through stale share", bobDeleted)
	}

	restoreReq := httptest.NewRequest(http.MethodPost, "/v2/resources/deleted_alice_resource/restore", nil)
	restoreReq.Header.Set("X-Ultra-User-Id", "alice")
	restoreReq.Header.Set("X-Ultra-Org-Id", "org-a")
	restoreRec := httptest.NewRecorder()
	router.ServeHTTP(restoreRec, restoreReq)
	if restoreRec.Code != http.StatusOK {
		t.Fatalf("restore status = %d body=%s", restoreRec.Code, restoreRec.Body.String())
	}
	var restored resourceResponse
	if err := json.Unmarshal(restoreRec.Body.Bytes(), &restored); err != nil {
		t.Fatalf("decode restored resource: %v", err)
	}
	if restored.Resource.FileID != "deleted_alice_resource" || restored.Resource.Status != "active" {
		t.Fatalf("restored resource = %+v, want active restored resource", restored.Resource)
	}
}
