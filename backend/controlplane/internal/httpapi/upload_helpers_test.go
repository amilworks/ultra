package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

type uploadSessionEventPayload struct {
	EventType   string         `json:"event_type"`
	ActorUserID string         `json:"actor_user_id"`
	ActorOrgID  string         `json:"actor_org_id"`
	Metadata    map[string]any `json:"metadata"`
}

func uploadSessionEventsContain(events []uploadSessionEventPayload, eventType string) bool {
	for _, event := range events {
		if event.EventType == eventType {
			return true
		}
	}
	return false
}

func TestV2UploadSessionLargeFolderCatalogsManySmallFilesWithoutPerFileChunkScans(t *testing.T) {
	t.Parallel()

	const fileCount = 64
	uploadRoot := t.TempDir()
	counted := &countingUploadStore{
		MemoryStore:     store.NewMemoryStore(),
		chunksBySession: map[string][]domain.UploadChunkRecord{},
	}
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(counted, eventbus.NewMemoryBus()),
		Store:      counted,
		UploadRoot: uploadRoot,
	})

	files, body, totalBytes := largeFolderUploadFixture(t, fileCount, "large-folder-session-1")

	created := createUploadSessionForTest(t, router, string(body), "large-folder-user", "large-folder-org", http.StatusCreated)
	if len(created.Files) != fileCount || created.Session.TotalBytes != totalBytes {
		t.Fatalf("created large folder session files=%d total=%d, want files=%d total=%d", len(created.Files), created.Session.TotalBytes, fileCount, totalBytes)
	}
	if counted.listSessionFilesCalls != 0 {
		t.Fatalf("large folder create re-listed all session files %d times; want create response to reuse inserted file records", counted.listSessionFilesCalls)
	}
	if counted.listChunksBySessionCalls != 0 || counted.listChunkByFileCalls != 0 {
		t.Fatalf("large folder create listed chunks by session=%d by file=%d; want no chunk hydration before uploads start", counted.listChunksBySessionCalls, counted.listChunkByFileCalls)
	}
	if counted.upsertSessionFileCalls != 0 {
		t.Fatalf("large folder create upserted files individually %d times; want batched manifest insert", counted.upsertSessionFileCalls)
	}
	for _, file := range created.Files {
		if file.RelativePath == "" {
			t.Fatalf("created file %q lost relative path", file.FileToken)
		}
	}
	counted.listSessionFilesCalls = 0
	counted.updateSessionCalls = 0
	counted.listResourcesCalls = 0

	var lastComplete uploadSessionFileCompleteResponse
	for _, file := range files {
		uploadChunkForTest(t, router, created.Session.SessionID, file.token, 0, 0, file.payload, file.sha, "large-folder-user", "large-folder-org")
		lastComplete = completeUploadSessionFileForTest(t, router, created.Session.SessionID, file.token, "large-folder-user", "large-folder-org", http.StatusOK)
	}
	if lastComplete.Session.Status != "completed" || lastComplete.Session.BytesCommitted != totalBytes {
		t.Fatalf("completed large folder session = %+v, want completed with %d committed bytes", lastComplete.Session, totalBytes)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=100", nil)
	listReq.Header.Set("X-Ultra-User-Id", "large-folder-user")
	listReq.Header.Set("X-Ultra-Org-Id", "large-folder-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list large folder resources status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode large folder resources: %v", err)
	}
	if listed.Count != fileCount || len(listed.Resources) != fileCount {
		t.Fatalf("listed large folder resources count=%d len=%d, want %d", listed.Count, len(listed.Resources), fileCount)
	}
	if counted.listChunkByFileCalls > fileCount+2 {
		t.Fatalf("large folder upload made %d per-file chunk scans for %d files; want aggregate session accounting", counted.listChunkByFileCalls, fileCount)
	}
	if counted.sessionTotalsCalls > 2 {
		t.Fatalf("large folder upload read aggregate session totals %d times for %d files; want stored counters on the hot path", counted.sessionTotalsCalls, fileCount)
	}
	if counted.listChunksBySessionCalls > 1 {
		t.Fatalf("large folder upload materialized session chunks %d times; want totals aggregation for byte accounting", counted.listChunksBySessionCalls)
	}
	if counted.listSessionFilesCalls > 2 {
		t.Fatalf("large folder upload listed all session files %d times after create for %d files; want direct file lookup during chunk and complete", counted.listSessionFilesCalls, fileCount)
	}
	if counted.updateSessionCalls > 2 {
		t.Fatalf("large folder upload updated session %d times for %d one-chunk files; want stored accounting to avoid per-file session writes", counted.updateSessionCalls, fileCount)
	}
	if counted.listResourcesCalls != 0 {
		t.Fatalf("large folder upload scanned the full resource catalog %d times with no configured quotas; want quota accounting to stay lazy", counted.listResourcesCalls)
	}
}

func BenchmarkV2UploadSessionManySmallFiles(b *testing.B) {
	for _, fileCount := range []int{1000, 10000} {
		b.Run(fmt.Sprintf("%d_files", fileCount), func(b *testing.B) {
			files, body, totalBytes := largeFolderUploadFixture(b, fileCount, "bench-folder-session")
			b.ReportAllocs()
			b.SetBytes(totalBytes)
			for i := 0; i < b.N; i++ {
				uploadRoot := b.TempDir()
				mem := store.NewMemoryStore()
				router := NewRouter(ServerDeps{
					Version:    "test-version",
					Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
					Store:      mem,
					UploadRoot: uploadRoot,
				})
				created := createUploadSessionForBench(b, router, string(body), "bench-folder-user", "bench-folder-org", http.StatusCreated)
				for _, file := range files {
					uploadChunkForBench(b, router, created.Session.SessionID, file.token, 0, 0, file.payload, file.sha, "bench-folder-user", "bench-folder-org")
					completeUploadSessionFileForBench(b, router, created.Session.SessionID, file.token, "bench-folder-user", "bench-folder-org", http.StatusOK)
				}
				totalListed := 0
				for offset := 0; offset < fileCount; offset += 1000 {
					listReq := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/v2/resources?limit=1000&offset=%d", offset), nil)
					listReq.Header.Set("X-Ultra-User-Id", "bench-folder-user")
					listReq.Header.Set("X-Ultra-Org-Id", "bench-folder-org")
					listRec := httptest.NewRecorder()
					router.ServeHTTP(listRec, listReq)
					if listRec.Code != http.StatusOK {
						b.Fatalf("list benchmark resources status = %d body=%s", listRec.Code, listRec.Body.String())
					}
					var listed resourcesResponse
					if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
						b.Fatalf("decode benchmark resources: %v", err)
					}
					totalListed += len(listed.Resources)
					if listed.Count != fileCount {
						b.Fatalf("benchmark listed resources count=%d, want %d", listed.Count, fileCount)
					}
				}
				if totalListed != fileCount {
					b.Fatalf("benchmark listed resources across pages=%d, want %d", totalListed, fileCount)
				}
			}
		})
	}
}

func BenchmarkV2UploadSessionManySmallFilesPostgres(b *testing.B) {
	pool := testdb.Pool(b)
	if err := store.ApplyPostgresSchema(context.Background(), pool); err != nil {
		b.Fatalf("ApplyPostgresSchema: %v", err)
	}

	for _, fileCount := range []int{1000, 10000} {
		b.Run(fmt.Sprintf("%d_files", fileCount), func(b *testing.B) {
			files, body, totalBytes := largeFolderUploadFixture(b, fileCount, "bench-postgres-folder-session")
			b.ReportAllocs()
			b.SetBytes(totalBytes)
			for i := 0; i < b.N; i++ {
				uploadRoot := b.TempDir()
				pgStore := store.NewPostgresStore(pool)
				router := NewRouter(ServerDeps{
					Version:    "test-version",
					Runs:       runcontrol.NewService(pgStore, eventbus.NewMemoryBus()),
					Store:      pgStore,
					UploadRoot: uploadRoot,
				})
				suffix := strings.ReplaceAll(domain.NewID("pg_bench"), "-", "_")
				userID := "bench-postgres-folder-user-" + suffix
				orgID := "bench-postgres-folder-org-" + suffix
				created := createUploadSessionForBench(b, router, string(body), userID, orgID, http.StatusCreated)
				for _, file := range files {
					uploadChunkForBench(b, router, created.Session.SessionID, file.token, 0, 0, file.payload, file.sha, userID, orgID)
					completeUploadSessionFileForBench(b, router, created.Session.SessionID, file.token, userID, orgID, http.StatusOK)
				}
				totalListed := 0
				for offset := 0; offset < fileCount; offset += 1000 {
					listReq := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/v2/resources?limit=1000&offset=%d", offset), nil)
					listReq.Header.Set("X-Ultra-User-Id", userID)
					listReq.Header.Set("X-Ultra-Org-Id", orgID)
					listRec := httptest.NewRecorder()
					router.ServeHTTP(listRec, listReq)
					if listRec.Code != http.StatusOK {
						b.Fatalf("list postgres benchmark resources status = %d body=%s", listRec.Code, listRec.Body.String())
					}
					var listed resourcesResponse
					if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
						b.Fatalf("decode postgres benchmark resources: %v", err)
					}
					totalListed += len(listed.Resources)
					if listed.Count != fileCount {
						b.Fatalf("postgres benchmark listed resources count=%d, want %d", listed.Count, fileCount)
					}
				}
				if totalListed != fileCount {
					b.Fatalf("postgres benchmark listed resources across pages=%d, want %d", totalListed, fileCount)
				}
			}
		})
	}
}

type countingUploadStore struct {
	*store.MemoryStore
	listSessionFilesCalls    int
	listChunkByFileCalls     int
	listChunksBySessionCalls int
	sessionTotalsCalls       int
	updateSessionCalls       int
	listResourcesCalls       int
	upsertSessionFileCalls   int
	chunksBySession          map[string][]domain.UploadChunkRecord
}

func largeFolderUploadFixture(tb testHelper, fileCount int, idempotencyKey string) ([]uploadFileFixture, []byte, int64) {
	tb.Helper()
	files := make([]uploadFileFixture, 0, fileCount)
	createReq := createUploadSessionRequest{
		IdempotencyKey:     idempotencyKey,
		BrowserFingerprint: "field-folder-2026-06",
		ProjectID:          "frontier-field-project",
		Files:              make([]createUploadSessionFileRequest, 0, fileCount),
	}
	var totalBytes int64
	for i := 0; i < fileCount; i++ {
		payload := []byte(fmt.Sprintf("small microscopy tile %03d", i))
		sum := sha256.Sum256(payload)
		name := fmt.Sprintf("tile_%03d.ome.tiff", i)
		token := fmt.Sprintf("tile-%03d", i)
		relativePath := fmt.Sprintf("field-run-a/plate-%02d/%s", i/16, name)
		files = append(files, uploadFileFixture{
			token:   token,
			name:    name,
			path:    relativePath,
			payload: payload,
			sha:     hex.EncodeToString(sum[:]),
		})
		totalBytes += int64(len(payload))
		createReq.Files = append(createReq.Files, createUploadSessionFileRequest{
			FileToken:      token,
			OriginalName:   name,
			RelativePath:   relativePath,
			ContentType:    "image/tiff",
			SizeBytes:      int64(len(payload)),
			DeclaredSHA256: hex.EncodeToString(sum[:]),
		})
	}
	createReq.TotalBytes = totalBytes
	body, err := json.Marshal(createReq)
	if err != nil {
		tb.Fatalf("marshal large folder create request: %v", err)
	}
	return files, body, totalBytes
}

func (s *countingUploadStore) UpsertUploadChunk(ctx context.Context, input domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error) {
	chunk, err := s.MemoryStore.UpsertUploadChunk(ctx, input)
	if err != nil {
		return domain.UploadChunkRecord{}, err
	}
	existing := s.chunksBySession[chunk.SessionID]
	replaced := false
	for i := range existing {
		if existing[i].FileToken == chunk.FileToken && existing[i].ChunkIndex == chunk.ChunkIndex {
			existing[i] = chunk
			replaced = true
			break
		}
	}
	if !replaced {
		existing = append(existing, chunk)
	}
	s.chunksBySession[chunk.SessionID] = existing
	return chunk, nil
}

func (s *countingUploadStore) UpdateUploadSession(ctx context.Context, input domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error) {
	s.updateSessionCalls++
	return s.MemoryStore.UpdateUploadSession(ctx, input)
}

func (s *countingUploadStore) UpsertUploadSessionFile(ctx context.Context, input domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error) {
	s.upsertSessionFileCalls++
	return s.MemoryStore.UpsertUploadSessionFile(ctx, input)
}

func (s *countingUploadStore) ListResources(ctx context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error) {
	s.listResourcesCalls++
	return s.MemoryStore.ListResources(ctx, afterResourceID, limit)
}

func (s *countingUploadStore) ListUploadSessionFiles(ctx context.Context, sessionID string) ([]domain.UploadSessionFileRecord, error) {
	s.listSessionFilesCalls++
	return s.MemoryStore.ListUploadSessionFiles(ctx, sessionID)
}

func (s *countingUploadStore) ListUploadChunks(ctx context.Context, sessionID string, fileToken string) ([]domain.UploadChunkRecord, error) {
	s.listChunkByFileCalls++
	return s.MemoryStore.ListUploadChunks(ctx, sessionID, fileToken)
}

func (s *countingUploadStore) ListUploadSessionChunks(ctx context.Context, sessionID string) ([]domain.UploadChunkRecord, error) {
	_ = ctx
	s.listChunksBySessionCalls++
	chunks := append([]domain.UploadChunkRecord(nil), s.chunksBySession[strings.TrimSpace(sessionID)]...)
	sort.Slice(chunks, func(i, j int) bool {
		if chunks[i].FileToken == chunks[j].FileToken {
			return chunks[i].ChunkIndex < chunks[j].ChunkIndex
		}
		return chunks[i].FileToken < chunks[j].FileToken
	})
	return chunks, nil
}

func (s *countingUploadStore) GetUploadSessionTotals(ctx context.Context, sessionID string) (domain.UploadSessionTotals, error) {
	s.sessionTotalsCalls++
	return s.MemoryStore.GetUploadSessionTotals(ctx, sessionID)
}

func uploadSessionCreateBody(idempotencyKey string, fileToken string, originalName string, contentType string, payload []byte, declaredSHA string) string {
	declaredField := ""
	if declaredSHA != "" {
		declaredField = fmt.Sprintf(`,"declared_sha256":%q`, declaredSHA)
	}
	return fmt.Sprintf(`{
		"idempotency_key":%q,
		"total_bytes":%d,
		"files":[{
			"file_token":%q,
			"original_name":%q,
			"content_type":%q,
			"size_bytes":%d%s
		}]
	}`, idempotencyKey, len(payload), fileToken, originalName, contentType, len(payload), declaredField)
}

func createUploadSessionForTest(t *testing.T, router http.Handler, body string, userID string, orgID string, wantStatus int) uploadSessionResponse {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != wantStatus {
		t.Fatalf("create upload session status = %d body=%s, want %d", rec.Code, rec.Body.String(), wantStatus)
	}
	var response uploadSessionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode upload session response: %v", err)
	}
	return response
}

func createUploadSessionForBench(b *testing.B, router http.Handler, body string, userID string, orgID string, wantStatus int) uploadSessionResponse {
	b.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != wantStatus {
		b.Fatalf("create upload session status = %d body=%s, want %d", rec.Code, rec.Body.String(), wantStatus)
	}
	var response uploadSessionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		b.Fatalf("decode upload session response: %v", err)
	}
	return response
}

func uploadChunkForTest(t *testing.T, router http.Handler, sessionID string, fileToken string, chunkIndex int, offset int64, payload []byte, chunkSHA string, userID string, orgID string) uploadChunkResponse {
	t.Helper()
	req := httptest.NewRequest(
		http.MethodPut,
		fmt.Sprintf("/v2/upload-sessions/%s/files/%s/chunks/%d", sessionID, fileToken, chunkIndex),
		bytes.NewReader(payload),
	)
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	req.Header.Set("X-Upload-Offset", strconv.FormatInt(offset, 10))
	req.Header.Set("X-Upload-Chunk-Sha256", chunkSHA)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload chunk status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var response uploadChunkResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode upload chunk response: %v", err)
	}
	return response
}

func uploadChunkForBench(b *testing.B, router http.Handler, sessionID string, fileToken string, chunkIndex int, offset int64, payload []byte, chunkSHA string, userID string, orgID string) uploadChunkResponse {
	b.Helper()
	req := httptest.NewRequest(
		http.MethodPut,
		fmt.Sprintf("/v2/upload-sessions/%s/files/%s/chunks/%d", sessionID, fileToken, chunkIndex),
		bytes.NewReader(payload),
	)
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	req.Header.Set("X-Upload-Offset", strconv.FormatInt(offset, 10))
	req.Header.Set("X-Upload-Chunk-Sha256", chunkSHA)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		b.Fatalf("upload chunk status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var response uploadChunkResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		b.Fatalf("decode upload chunk response: %v", err)
	}
	return response
}

func completeUploadSessionFileForTest(t *testing.T, router http.Handler, sessionID string, fileToken string, userID string, orgID string, wantStatus int) uploadSessionFileCompleteResponse {
	t.Helper()
	rec := completeUploadSessionFileRaw(t, router, sessionID, fileToken, userID, orgID)
	if rec.Code != wantStatus {
		t.Fatalf("complete upload session file status = %d body=%s, want %d", rec.Code, rec.Body.String(), wantStatus)
	}
	var response uploadSessionFileCompleteResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode upload session complete response: %v", err)
	}
	return response
}

func completeUploadSessionFileForBench(b *testing.B, router http.Handler, sessionID string, fileToken string, userID string, orgID string, wantStatus int) uploadSessionFileCompleteResponse {
	b.Helper()
	req := httptest.NewRequest(http.MethodPost, fmt.Sprintf("/v2/upload-sessions/%s/files/%s/complete", sessionID, fileToken), nil)
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != wantStatus {
		b.Fatalf("complete upload session file status = %d body=%s, want %d", rec.Code, rec.Body.String(), wantStatus)
	}
	var response uploadSessionFileCompleteResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		b.Fatalf("decode upload session complete response: %v", err)
	}
	return response
}

func completeUploadSessionFileRaw(t *testing.T, router http.Handler, sessionID string, fileToken string, userID string, orgID string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, fmt.Sprintf("/v2/upload-sessions/%s/files/%s/complete", sessionID, fileToken), nil)
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}
