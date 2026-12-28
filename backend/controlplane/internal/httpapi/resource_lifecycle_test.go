package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2ResourceBulkShareGrantCreatesReadGrantsForOwnedResources(t *testing.T) {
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
			ResourceID:   "file_bulk_share_a",
			OriginalName: "bulk-share-a.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    128,
			SHA256:       "sha-bulk-share-a",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			ProjectID:    "bulk-study",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "file_bulk_share_b",
			OriginalName: "bulk-share-b.nii.gz",
			ContentType:  "application/gzip",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    256,
			SHA256:       "sha-bulk-share-b",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			ProjectID:    "bulk-study",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resources/shares/bulk", strings.NewReader(`{
		"resource_ids":[" file_bulk_share_a ","file_bulk_share_b","file_bulk_share_a"],
		"grantee_user_id":"bob",
		"grantee_org_id":"org-b",
		"role":"read",
		"metadata":{"reason":"bulk review"}
	}`))
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("bulk share status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	var shareResponse struct {
		Count  int                               `json:"count"`
		Grants []domain.ResourceShareGrantRecord `json:"grants"`
	}
	if err := json.Unmarshal(shareRec.Body.Bytes(), &shareResponse); err != nil {
		t.Fatalf("decode bulk share response: %v", err)
	}
	if shareResponse.Count != 2 || len(shareResponse.Grants) != 2 {
		t.Fatalf("bulk share response = %+v, want two grants", shareResponse)
	}
	for index, wantResourceID := range []string{"file_bulk_share_a", "file_bulk_share_b"} {
		grant := shareResponse.Grants[index]
		if grant.ResourceID != wantResourceID || grant.GranteeUserID != "bob" || grant.GranteeOrgID != "org-b" || grant.Role != "read" || grant.Status != "active" {
			t.Fatalf("grant[%d] = %+v, want active read grant for Bob on %s", index, grant, wantResourceID)
		}
	}

	bobListReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=bulk-share&limit=20", nil)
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
		t.Fatalf("bob resources after bulk share = %+v, want two shared resources", bobList)
	}

	for _, resourceID := range []string{"file_bulk_share_a", "file_bulk_share_b"} {
		events := recordedResourceEvents(t, mem, resourceID)
		if !resourceEventsContain(events, "resource.shared") {
			t.Fatalf("events for %s = %+v, want resource.shared audit event", resourceID, events)
		}
	}
}

// recordedResourceEvents returns the audit records of one resource.
func recordedResourceEvents(t *testing.T, mem *store.MemoryStore, resourceID string) []domain.ResourceEventRecord {
	t.Helper()
	events, err := mem.ListResourceEvents(context.Background(), resourceID, 100)
	if err != nil {
		t.Fatalf("ListResourceEvents(%s): %v", resourceID, err)
	}
	return events
}

func resourceEventsContain(events []domain.ResourceEventRecord, eventType string) bool {
	for _, event := range events {
		if event.EventType == eventType {
			return true
		}
	}
	return false
}

func countResourceEvents(events []domain.ResourceEventRecord, eventType string) int {
	count := 0
	for _, event := range events {
		if event.EventType == eventType {
			count++
		}
	}
	return count
}

func resourceEventByType(events []domain.ResourceEventRecord, eventType string) (domain.ResourceEventRecord, bool) {
	for _, event := range events {
		if event.EventType == eventType {
			return event, true
		}
	}
	return domain.ResourceEventRecord{}, false
}

type commitThenErrorResourceLifecycleStore struct {
	*store.MemoryStore
	mu              sync.Mutex
	failDeleteOnce  bool
	failRestoreOnce bool
}

type failBeforeRestoreResourceLifecycleStore struct {
	*store.MemoryStore
	mu             sync.Mutex
	failResourceID string
	failed         bool
}

type failBeforeDeleteResourceLifecycleStore struct {
	*store.MemoryStore
	mu             sync.Mutex
	failResourceID string
	failed         bool
}

func (s *failBeforeRestoreResourceLifecycleStore) RestoreResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	s.mu.Lock()
	shouldFail := input.ResourceID == s.failResourceID && !s.failed
	if shouldFail {
		s.failed = true
	}
	s.mu.Unlock()
	if shouldFail {
		return domain.ResourceLifecycleMutationResult{}, errors.New("injected restore failure before commit")
	}
	return s.MemoryStore.RestoreResourceForUser(ctx, input)
}

func (s *failBeforeDeleteResourceLifecycleStore) SoftDeleteResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	s.mu.Lock()
	shouldFail := input.ResourceID == s.failResourceID && !s.failed
	if shouldFail {
		s.failed = true
	}
	s.mu.Unlock()
	if shouldFail {
		return domain.ResourceLifecycleMutationResult{}, errors.New("injected delete failure before commit")
	}
	return s.MemoryStore.SoftDeleteResourceForUser(ctx, input)
}

func (s *commitThenErrorResourceLifecycleStore) SoftDeleteResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	result, err := s.MemoryStore.SoftDeleteResourceForUser(ctx, input)
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.mu.Lock()
	fail := s.failDeleteOnce
	s.failDeleteOnce = false
	s.mu.Unlock()
	if fail {
		return domain.ResourceLifecycleMutationResult{}, errors.New("soft-delete commit acknowledgement lost")
	}
	return result, nil
}

func (s *commitThenErrorResourceLifecycleStore) RestoreResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	result, err := s.MemoryStore.RestoreResourceForUser(ctx, input)
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.mu.Lock()
	fail := s.failRestoreOnce
	s.failRestoreOnce = false
	s.mu.Unlock()
	if fail {
		return domain.ResourceLifecycleMutationResult{}, errors.New("restore commit acknowledgement lost")
	}
	return result, nil
}

func TestV2ResourceDeleteIsSoftAndRestoreReactivatesCatalogRow(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(t, router, "restore-me.png", testPNGBytes(t, 2, 2))

	matches, err := filepath.Glob(filepath.Join(uploadRoot, fileID+"__*"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("uploaded fixture files = %v err=%v, want one file", matches, err)
	}
	originalBytes, err := os.ReadFile(matches[0])
	if err != nil {
		t.Fatal(err)
	}
	originalDigest := sha256.Sum256(originalBytes)
	deleteReq := httptest.NewRequest(http.MethodDelete, "/v2/resources/"+fileID, nil)
	deleteReq.Header.Set("X-Ultra-User-Id", "test-user")
	deleteReq.Header.Set("X-Ultra-Org-Id", "test-org")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusOK {
		t.Fatalf("delete status = %d body=%s", deleteRec.Code, deleteRec.Body.String())
	}
	if _, err := os.Stat(matches[0]); err != nil {
		t.Fatalf("soft delete removed the physical blob: %v", err)
	}
	if _, err := os.Stat(filepath.Join(uploadRoot, ".tombstones", "deleted", fileID)); err != nil {
		t.Fatalf("soft delete did not publish its reversible filesystem fence: %v", err)
	}
	root, err := os.OpenRoot(uploadRoot)
	if err != nil {
		t.Fatal(err)
	}
	if lock, lockErr := resources.AcquireLock(context.Background(), root, fileID, filepath.Base(matches[0])); !errors.Is(lockErr, resources.ErrDeleted) {
		if lock != nil {
			_ = lock.Release()
		}
		_ = root.Close()
		t.Fatalf("replayed producer lock error = %v, want delete-fence rejection", lockErr)
	}
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: fileID, OwnerUserID: "test-user", OwnerOrgID: "test-org", Status: domain.ResourceStatusActive,
	}); !errors.Is(err, store.ErrConflict) {
		_ = root.Close()
		t.Fatalf("replayed resource registration error = %v, want lifecycle conflict", err)
	}
	retainedBytes, err := os.ReadFile(matches[0])
	if err != nil {
		_ = root.Close()
		t.Fatal(err)
	}
	if retainedDigest := sha256.Sum256(retainedBytes); retainedDigest != originalDigest {
		_ = root.Close()
		t.Fatalf("soft-deleted source generation changed: got %x want %x", retainedDigest, originalDigest)
	}
	if err := root.Close(); err != nil {
		t.Fatal(err)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", "test-user")
	listReq.Header.Set("X-Ultra-Org-Id", "test-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list after delete status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listResponse resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode list after delete: %v", err)
	}
	if listResponse.Count != 0 || len(listResponse.Resources) != 0 {
		t.Fatalf("resources after delete = %+v, want hidden soft-deleted resource", listResponse)
	}

	restoreReq := httptest.NewRequest(http.MethodPost, "/v2/resources/"+fileID+"/restore", nil)
	restoreReq.Header.Set("X-Ultra-User-Id", "test-user")
	restoreReq.Header.Set("X-Ultra-Org-Id", "test-org")
	restoreRec := httptest.NewRecorder()
	router.ServeHTTP(restoreRec, restoreReq)
	if restoreRec.Code != http.StatusOK {
		t.Fatalf("restore status = %d body=%s", restoreRec.Code, restoreRec.Body.String())
	}
	if _, err := os.Stat(filepath.Join(uploadRoot, ".tombstones", "deleted", fileID)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("restore retained reversible filesystem fence: %v", err)
	}
	restoredBytes, err := os.ReadFile(matches[0])
	if err != nil {
		t.Fatal(err)
	}
	if restoredDigest := sha256.Sum256(restoredBytes); restoredDigest != originalDigest {
		t.Fatalf("restored source generation = %x, want original %x", restoredDigest, originalDigest)
	}
	listAgainRec := httptest.NewRecorder()
	router.ServeHTTP(listAgainRec, listReq)
	if listAgainRec.Code != http.StatusOK {
		t.Fatalf("list after restore status = %d body=%s", listAgainRec.Code, listAgainRec.Body.String())
	}
	var restoredResponse resourcesResponse
	if err := json.Unmarshal(listAgainRec.Body.Bytes(), &restoredResponse); err != nil {
		t.Fatalf("decode list after restore: %v", err)
	}
	if restoredResponse.Count != 1 || restoredResponse.Resources[0].FileID != fileID {
		t.Fatalf("resources after restore = %+v, want restored resource", restoredResponse)
	}

	events := recordedResourceEvents(t, mem, fileID)
	for _, want := range []string{"resource.uploaded", "resource.deleted", "resource.restored"} {
		if !resourceEventsContain(events, want) {
			t.Fatalf("resource events = %+v, missing %s", events, want)
		}
	}
}

func TestV2ResourceLifecycleMutationReturnsRetryableBusyWhilePublisherOwnsFence(t *testing.T) {
	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(t, router, "busy-lifecycle.png", testPNGBytes(t, 2, 2))

	matches, err := filepath.Glob(filepath.Join(uploadRoot, fileID+"__*"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("uploaded fixture files = %v err=%v, want one file", matches, err)
	}
	root, err := os.OpenRoot(uploadRoot)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()

	request := func(method, path string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, nil)
		req.Header.Set("X-Ultra-User-Id", "test-user")
		req.Header.Set("X-Ultra-Org-Id", "test-org")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	assertRetryableBusy := func(rec *httptest.ResponseRecorder, elapsed time.Duration) {
		t.Helper()
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("busy lifecycle status = %d body=%s, want 503", rec.Code, rec.Body.String())
		}
		if retryAfter := rec.Header().Get("Retry-After"); retryAfter != "1" {
			t.Fatalf("Retry-After = %q, want 1", retryAfter)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("busy lifecycle request took %s, want bounded near a second", elapsed)
		}
	}

	publisherLock, err := resources.AcquireLock(
		context.Background(),
		root,
		fileID,
		filepath.Base(matches[0]),
	)
	if err != nil {
		t.Fatal(err)
	}
	started := time.Now()
	busyDelete := request(http.MethodDelete, "/v2/resources/"+fileID)
	assertRetryableBusy(busyDelete, time.Since(started))
	if err := publisherLock.Release(); err != nil {
		t.Fatal(err)
	}
	if deleted := request(http.MethodDelete, "/v2/resources/"+fileID); deleted.Code != http.StatusOK {
		t.Fatalf("delete after publisher release = %d body=%s", deleted.Code, deleted.Body.String())
	}

	// The fence of the deleted file turns publishers away, so this one still holds the lock from before.
	mutationLock, err := os.OpenFile(filepath.Join(uploadRoot, ".locks", "."+fileID+"__pyramid.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	if err := syscall.Flock(int(mutationLock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	started = time.Now()
	busyRestore := request(http.MethodPost, "/v2/resources/"+fileID+"/restore")
	assertRetryableBusy(busyRestore, time.Since(started))
	if err := mutationLock.Close(); err != nil {
		t.Fatal(err)
	}
	if restored := request(http.MethodPost, "/v2/resources/"+fileID+"/restore"); restored.Code != http.StatusOK {
		t.Fatalf("restore after lifecycle release = %d body=%s", restored.Code, restored.Body.String())
	}
}

func TestV2ResourceLifecycleAmbiguousCommitsEmitExactlyOneAuditEvent(t *testing.T) {
	t.Parallel()
	uploadRoot := t.TempDir()
	baseStore := store.NewMemoryStore()
	faultStore := &commitThenErrorResourceLifecycleStore{
		MemoryStore:     baseStore,
		failDeleteOnce:  true,
		failRestoreOnce: true,
	}
	router := NewRouter(ServerDeps{Version: "test-version", Store: faultStore, UploadRoot: uploadRoot})
	fileID := writeTestUploadFile(t, router, "ambiguous-lifecycle.png", testPNGBytes(t, 2, 2))

	request := func(method string, path string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, nil)
		req.Header.Set("X-Ultra-User-Id", "test-user")
		req.Header.Set("X-Ultra-Org-Id", "test-org")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	deleted := request(http.MethodDelete, "/v2/resources/"+fileID)
	if deleted.Code != http.StatusOK {
		t.Fatalf("ambiguous committed delete = %d body=%s", deleted.Code, deleted.Body.String())
	}
	restored := request(http.MethodPost, "/v2/resources/"+fileID+"/restore")
	if restored.Code != http.StatusOK {
		t.Fatalf("ambiguous committed restore = %d body=%s", restored.Code, restored.Body.String())
	}

	events, err := baseStore.ListResourceEvents(context.Background(), fileID, 20)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, event := range events {
		counts[event.EventType]++
	}
	for _, eventType := range []string{"resource.deleted", "resource.restored"} {
		if counts[eventType] != 1 {
			t.Fatalf("%s event count = %d, want exactly one; events=%+v", eventType, counts[eventType], events)
		}
	}
}

func TestV2ResourceBulkDeleteIsAtomicAndAudited(t *testing.T) {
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
			ResourceID:   "bulk_delete_a",
			OriginalName: "bulk-delete-a.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    64,
			SHA256:       "sha-bulk-delete-a",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "bulk_delete_b",
			OriginalName: "bulk-delete-b.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    96,
			SHA256:       "sha-bulk-delete-b",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
		{
			ResourceID:   "bulk_delete_foreign",
			OriginalName: "foreign.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SHA256:       "sha-bulk-delete-foreign",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "carol",
			OwnerOrgID:   "org-c",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			UpdatedAt:    now.Add(2 * time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	atomicReq := httptest.NewRequest(http.MethodPost, "/v2/resources/delete/bulk", strings.NewReader(`{
		"resource_ids":["bulk_delete_a","bulk_delete_foreign"]
	}`))
	atomicReq.Header.Set("Content-Type", "application/json")
	atomicReq.Header.Set("X-Ultra-User-Id", "alice")
	atomicReq.Header.Set("X-Ultra-Org-Id", "org-a")
	atomicRec := httptest.NewRecorder()
	router.ServeHTTP(atomicRec, atomicReq)
	if atomicRec.Code != http.StatusNotFound {
		t.Fatalf("atomic delete status = %d body=%s, want 404", atomicRec.Code, atomicRec.Body.String())
	}
	if _, err := mem.GetResourceForUser(context.Background(), "bulk_delete_a", "alice", "org-a"); err != nil {
		t.Fatalf("owned resource was mutated after failed atomic bulk delete: %v", err)
	}

	deleteReq := httptest.NewRequest(http.MethodPost, "/v2/resources/delete/bulk", strings.NewReader(`{
		"resource_ids":["bulk_delete_a","bulk_delete_b","bulk_delete_a"]
	}`))
	deleteReq.Header.Set("Content-Type", "application/json")
	deleteReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteReq.Header.Set("X-Ultra-Org-Id", "org-a")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusOK {
		t.Fatalf("bulk delete status = %d body=%s, want 200", deleteRec.Code, deleteRec.Body.String())
	}
	var deleted bulkLifecycleResourcesResponse
	if err := json.Unmarshal(deleteRec.Body.Bytes(), &deleted); err != nil {
		t.Fatalf("decode bulk delete response: %v", err)
	}
	if deleted.Count != 2 || len(deleted.Resources) != 2 || len(deleted.Events) != 2 {
		t.Fatalf("bulk delete response = %+v, want two resources and events", deleted)
	}
	for _, resource := range deleted.Resources {
		if resource.Status != "deleted" {
			t.Fatalf("deleted resource %s status = %q, want deleted", resource.FileID, resource.Status)
		}
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", "alice")
	listReq.Header.Set("X-Ultra-Org-Id", "org-a")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list after bulk delete status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode list after bulk delete: %v", err)
	}
	if listed.Count != 0 || len(listed.Resources) != 0 {
		t.Fatalf("active resources after bulk delete = %+v, want none", listed)
	}

	for _, resourceID := range []string{"bulk_delete_a", "bulk_delete_b"} {
		if got := countResourceEvents(recordedResourceEvents(t, mem, resourceID), "resource.deleted"); got != 1 {
			t.Fatalf("resource.deleted events of %s = %d, want 1", resourceID, got)
		}
	}
}

func TestV2ResourceBulkDeleteHonorsRequestWideDeadline(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	now := time.Now().UTC()
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   "bulk_deadline_a",
		OriginalName: "bulk-deadline-a.nii.gz",
		ContentType:  "application/gzip",
		SizeBytes:    64,
		SHA256:       "sha-bulk-deadline-a",
		SourceType:   "upload",
		ResourceKind: "file",
		OwnerUserID:  "alice",
		OwnerOrgID:   "org-a",
		Status:       domain.ResourceStatusActive,
		CreatedAt:    now,
		UpdatedAt:    now,
	}); err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}
	uploadRootHandle, err := os.OpenRoot(uploadRoot)
	if err != nil {
		t.Fatalf("OpenRoot: %v", err)
	}
	defer uploadRootHandle.Close()
	heldLock, err := resources.AcquireLock(context.Background(), uploadRootHandle, "bulk_deadline_a", "")
	if err != nil {
		t.Fatalf("AcquireLock: %v", err)
	}
	defer heldLock.Release() //nolint:errcheck // test cleanup

	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	requestCtx, cancelRequest := context.WithTimeout(context.Background(), 75*time.Millisecond)
	defer cancelRequest()
	req := httptest.NewRequest(
		http.MethodPost,
		"/v2/resources/delete/bulk",
		strings.NewReader(`{"resource_ids":["bulk_deadline_a"]}`),
	).WithContext(requestCtx)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "alice")
	req.Header.Set("X-Ultra-Org-Id", "org-a")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("bulk delete deadline status = %d body=%s, want 503", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("Retry-After") != "1" {
		t.Fatalf("Retry-After = %q, want 1", rec.Header().Get("Retry-After"))
	}
	resource, err := mem.GetResourceForUser(
		context.Background(), "bulk_deadline_a", "alice", "org-a",
	)
	if err != nil || resource.Status != domain.ResourceStatusActive {
		t.Fatalf("resource after timed-out bulk delete = %+v err=%v, want active", resource, err)
	}
}

func TestV2ResourceBulkDeleteRetryResumesWithoutDuplicateEvents(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	faultStore := &failBeforeDeleteResourceLifecycleStore{
		MemoryStore:    mem,
		failResourceID: "bulk_delete_resume_b",
	}
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(faultStore, eventbus.NewMemoryBus()),
		Store:      faultStore,
		UploadRoot: uploadRoot,
	})
	now := time.Now().UTC()
	for index, resourceID := range []string{"bulk_delete_resume_a", "bulk_delete_resume_b"} {
		if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: resourceID + ".nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    int64(64 + index),
			SHA256:       "sha-" + resourceID,
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       domain.ResourceStatusActive,
			CreatedAt:    now,
			UpdatedAt:    now,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
	}

	requestDelete := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v2/resources/delete/bulk", strings.NewReader(`{
			"resource_ids":["bulk_delete_resume_a","bulk_delete_resume_b"]
		}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-User-Id", "alice")
		req.Header.Set("X-Ultra-Org-Id", "org-a")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	first := requestDelete()
	if first.Code != http.StatusInternalServerError {
		t.Fatalf("first bulk delete status = %d body=%s, want 500", first.Code, first.Body.String())
	}
	if resource, err := mem.GetResourceForOwner(context.Background(), "bulk_delete_resume_a", "alice", "org-a"); err != nil || resource.Status != domain.ResourceStatusDeleted {
		t.Fatalf("first resource after partial delete = %+v err=%v, want deleted", resource, err)
	}
	if resource, err := mem.GetResourceForUser(context.Background(), "bulk_delete_resume_b", "alice", "org-a"); err != nil || resource.Status != domain.ResourceStatusActive {
		t.Fatalf("second resource after injected failure = %+v err=%v, want active", resource, err)
	}

	second := requestDelete()
	if second.Code != http.StatusOK {
		t.Fatalf("retried bulk delete status = %d body=%s, want 200", second.Code, second.Body.String())
	}
	for _, resourceID := range []string{"bulk_delete_resume_a", "bulk_delete_resume_b"} {
		resource, err := mem.GetResourceForOwner(context.Background(), resourceID, "alice", "org-a")
		if err != nil || resource.Status != domain.ResourceStatusDeleted {
			t.Fatalf("resource %s after retry = %+v err=%v, want deleted", resourceID, resource, err)
		}
	}

	for _, resourceID := range []string{"bulk_delete_resume_a", "bulk_delete_resume_b"} {
		if got := countResourceEvents(recordedResourceEvents(t, mem, resourceID), "resource.deleted"); got != 1 {
			t.Fatalf("resource.deleted events of %s after replay = %d, want 1", resourceID, got)
		}
	}
}

func TestV2ResourceBulkRestoreIsAtomicAndAudited(t *testing.T) {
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
			ResourceID:   "bulk_restore_a",
			OriginalName: "bulk-restore-a.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    64,
			SHA256:       "sha-bulk-restore-a",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
		},
		{
			ResourceID:   "bulk_restore_b",
			OriginalName: "bulk-restore-b.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    96,
			SHA256:       "sha-bulk-restore-b",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
		{
			ResourceID:   "bulk_restore_foreign",
			OriginalName: "foreign-restore.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SHA256:       "sha-bulk-restore-foreign",
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "carol",
			OwnerOrgID:   "org-c",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			UpdatedAt:    now.Add(2 * time.Second),
		},
	} {
		if _, err := mem.UpsertResource(context.Background(), resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}
	for _, resourceID := range []string{"bulk_restore_a", "bulk_restore_b"} {
		softDelete(t, mem, resourceID, "alice", "org-a", now.Add(time.Minute))
	}
	softDelete(t, mem, "bulk_restore_foreign", "carol", "org-c", now.Add(time.Minute))

	atomicReq := httptest.NewRequest(http.MethodPost, "/v2/resources/restore/bulk", strings.NewReader(`{
		"resource_ids":["bulk_restore_a","bulk_restore_foreign"]
	}`))
	atomicReq.Header.Set("Content-Type", "application/json")
	atomicReq.Header.Set("X-Ultra-User-Id", "alice")
	atomicReq.Header.Set("X-Ultra-Org-Id", "org-a")
	atomicRec := httptest.NewRecorder()
	router.ServeHTTP(atomicRec, atomicReq)
	if atomicRec.Code != http.StatusNotFound {
		t.Fatalf("atomic restore status = %d body=%s, want 404", atomicRec.Code, atomicRec.Body.String())
	}
	deletedAfterFailedRestore, err := mem.ListResourcesForUser(context.Background(), domain.ResourceListInput{
		UserID: "alice",
		OrgID:  "org-a",
		Status: "deleted",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser deleted after failed restore: %v", err)
	}
	if deletedAfterFailedRestore.TotalCount != 2 {
		t.Fatalf("deleted resources after failed restore = %+v, want both owned resources untouched", deletedAfterFailedRestore)
	}

	restoreReq := httptest.NewRequest(http.MethodPost, "/v2/resources/restore/bulk", strings.NewReader(`{
		"resource_ids":["bulk_restore_a","bulk_restore_b","bulk_restore_a"]
	}`))
	restoreReq.Header.Set("Content-Type", "application/json")
	restoreReq.Header.Set("X-Ultra-User-Id", "alice")
	restoreReq.Header.Set("X-Ultra-Org-Id", "org-a")
	restoreRec := httptest.NewRecorder()
	router.ServeHTTP(restoreRec, restoreReq)
	if restoreRec.Code != http.StatusOK {
		t.Fatalf("bulk restore status = %d body=%s, want 200", restoreRec.Code, restoreRec.Body.String())
	}
	var restored bulkLifecycleResourcesResponse
	if err := json.Unmarshal(restoreRec.Body.Bytes(), &restored); err != nil {
		t.Fatalf("decode bulk restore response: %v", err)
	}
	if restored.Count != 2 || len(restored.Resources) != 2 || len(restored.Events) != 2 {
		t.Fatalf("bulk restore response = %+v, want two resources and events", restored)
	}
	for _, resource := range restored.Resources {
		if resource.Status != "active" {
			t.Fatalf("restored resource %s status = %q, want active", resource.FileID, resource.Status)
		}
	}

	for _, resourceID := range []string{"bulk_restore_a", "bulk_restore_b"} {
		if got := countResourceEvents(recordedResourceEvents(t, mem, resourceID), "resource.restored"); got != 1 {
			t.Fatalf("resource.restored events of %s = %d, want 1", resourceID, got)
		}
	}
}

func TestV2ResourceBulkRestoreRetryResumesWithoutDuplicateEvents(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	faultStore := &failBeforeRestoreResourceLifecycleStore{
		MemoryStore:    mem,
		failResourceID: "bulk_resume_b",
	}
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(faultStore, eventbus.NewMemoryBus()),
		Store:      faultStore,
		UploadRoot: uploadRoot,
	})
	now := time.Now().UTC()
	for index, resourceID := range []string{"bulk_resume_a", "bulk_resume_b"} {
		if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: resourceID + ".nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    int64(64 + index),
			SHA256:       "sha-" + resourceID,
			SourceType:   "upload",
			ResourceKind: "file",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       domain.ResourceStatusActive,
			CreatedAt:    now,
			UpdatedAt:    now,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
		softDelete(t, mem, resourceID, "alice", "org-a", now.Add(time.Minute))
	}

	requestRestore := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v2/resources/restore/bulk", strings.NewReader(`{
			"resource_ids":["bulk_resume_a","bulk_resume_b"]
		}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-User-Id", "alice")
		req.Header.Set("X-Ultra-Org-Id", "org-a")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	first := requestRestore()
	if first.Code != http.StatusInternalServerError {
		t.Fatalf("first bulk restore status = %d body=%s, want 500", first.Code, first.Body.String())
	}
	if resource, err := mem.GetResourceForUser(context.Background(), "bulk_resume_a", "alice", "org-a"); err != nil || resource.Status != domain.ResourceStatusActive {
		t.Fatalf("first resource after partial restore = %+v err=%v, want active", resource, err)
	}
	if resource, err := mem.GetResourceForOwner(context.Background(), "bulk_resume_b", "alice", "org-a"); err != nil || resource.Status != domain.ResourceStatusDeleted {
		t.Fatalf("second resource after injected failure = %+v err=%v, want deleted", resource, err)
	}

	second := requestRestore()
	if second.Code != http.StatusOK {
		t.Fatalf("retried bulk restore status = %d body=%s, want 200", second.Code, second.Body.String())
	}
	for _, resourceID := range []string{"bulk_resume_a", "bulk_resume_b"} {
		resource, err := mem.GetResourceForUser(context.Background(), resourceID, "alice", "org-a")
		if err != nil || resource.Status != domain.ResourceStatusActive {
			t.Fatalf("resource %s after retry = %+v err=%v, want active", resourceID, resource, err)
		}
	}

	for _, resourceID := range []string{"bulk_resume_a", "bulk_resume_b"} {
		if got := countResourceEvents(recordedResourceEvents(t, mem, resourceID), "resource.restored"); got != 1 {
			t.Fatalf("resource.restored events of %s after replay = %d, want 1", resourceID, got)
		}
	}
}
