package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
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

func TestDecodeJSONRejectsTrailingValuesAndOversizedBodies(t *testing.T) {
	t.Run("trailing json value", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/test", strings.NewReader(`{"title":"ok"} {"title":"smuggled"}`))
		rec := httptest.NewRecorder()
		var target struct {
			Title string `json:"title"`
		}

		if decodeJSON(rec, req, &target) {
			t.Fatalf("decodeJSON accepted multiple JSON values")
		}
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400 body=%s", rec.Code, rec.Body.String())
		}
	})

	t.Run("oversized json body", func(t *testing.T) {
		body := `{"title":"` + strings.Repeat("x", 17<<20) + `"}`
		req := httptest.NewRequest(http.MethodPost, "/test", strings.NewReader(body))
		rec := httptest.NewRecorder()
		var target struct {
			Title string `json:"title"`
		}

		if decodeJSON(rec, req, &target) {
			t.Fatalf("decodeJSON accepted oversized JSON body")
		}
		if rec.Code != http.StatusRequestEntityTooLarge {
			t.Fatalf("status = %d, want 413 body=%s", rec.Code, rec.Body.String())
		}
	})
}

func TestV2ThreadRunArtifactHandlers(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	createThreadBody := strings.NewReader(`{"title":"Research","initial_messages":[{"role":"user","content":"hello"}]}`)
	createThreadReq := httptest.NewRequest(http.MethodPost, "/v2/threads", createThreadBody)
	createThreadReq.Header.Set("Content-Type", "application/json")
	createThreadRec := httptest.NewRecorder()
	router.ServeHTTP(createThreadRec, createThreadReq)
	if createThreadRec.Code != http.StatusOK {
		t.Fatalf("create thread status = %d body=%s", createThreadRec.Code, createThreadRec.Body.String())
	}
	var thread map[string]any
	if err := json.Unmarshal(createThreadRec.Body.Bytes(), &thread); err != nil {
		t.Fatalf("decode thread: %v", err)
	}
	threadID, ok := thread["thread_id"].(string)
	if !ok || threadID == "" {
		t.Fatalf("thread response missing thread_id: %+v", thread)
	}
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   "file-1",
		OwnerUserID:  "local-user",
		OwnerOrgID:   "local-org",
		OwnerRole:    "researcher",
		OriginalName: "selected.dat",
		ContentType:  "application/octet-stream",
		SourceType:   "upload",
		ResourceKind: "file",
		Status:       "active",
		CreatedAt:    domain.Now(),
		UpdatedAt:    domain.Now(),
	}); err != nil {
		t.Fatalf("seed selected resource: %v", err)
	}

	createRunBody := strings.NewReader(`{"goal":"hello","messages":[{"role":"user","content":"hello"}],"file_ids":["file-1"],"resource_uris":["bisque://resource/1"],"dataset_uris":["bisque://dataset/2"],"selected_tool_names":["rarespot_ecology_inference"],"knowledge_context":{"active_paper":"arxiv:2509.26626"},"workflow_hint":{"id":"rarespot_ecology"},"selection_context":{"source":"sidebar"},"budgets":{"max_runtime_seconds":1800},"reasoning_mode":"deep","benchmark":{"suite":"http-context"}}`)
	createRunReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+threadID+"/runs", createRunBody)
	createRunReq.Header.Set("Content-Type", "application/json")
	createRunRec := httptest.NewRecorder()
	router.ServeHTTP(createRunRec, createRunReq)
	if createRunRec.Code != http.StatusOK {
		t.Fatalf("create run status = %d body=%s", createRunRec.Code, createRunRec.Body.String())
	}
	var run map[string]any
	if err := json.Unmarshal(createRunRec.Body.Bytes(), &run); err != nil {
		t.Fatalf("decode run: %v", err)
	}
	runID, ok := run["run_id"].(string)
	if !ok || runID == "" {
		t.Fatalf("run response missing run_id: %+v", run)
	}
	if run["thread_id"] != threadID {
		t.Fatalf("run thread = %v, want %s", run["thread_id"], threadID)
	}
	// RareSpot dispatch is retired (now the prairie-dog-detection Skill), so a run
	// that requests the old tool now takes the default deep_agents path.
	if run["workflow_kind"] != "deep_agents" {
		t.Fatalf("run workflow_kind = %v, want deep_agents", run["workflow_kind"])
	}
	metadata, ok := run["metadata"].(map[string]any)
	if !ok {
		t.Fatalf("run metadata missing: %+v", run)
	}
	if got := metadata["file_ids"]; !jsonArrayEquals(got, []string{"file-1"}) {
		t.Fatalf("metadata file_ids = %#v, want file-1", got)
	}
	if got := metadata["resource_uris"]; !jsonArrayEquals(got, []string{"bisque://resource/1"}) {
		t.Fatalf("metadata resource_uris = %#v, want resource URI", got)
	}
	if got := metadata["dataset_uris"]; !jsonArrayEquals(got, []string{"bisque://dataset/2"}) {
		t.Fatalf("metadata dataset_uris = %#v, want dataset URI", got)
	}
	knowledge, ok := metadata["knowledge_context"].(map[string]any)
	if !ok || knowledge["active_paper"] != "arxiv:2509.26626" {
		t.Fatalf("metadata knowledge_context = %#v, want active paper", metadata["knowledge_context"])
	}
	if metadata["reasoning_mode"] != "deep" {
		t.Fatalf("metadata reasoning_mode = %#v, want deep", metadata["reasoning_mode"])
	}
	benchmark, ok := metadata["benchmark"].(map[string]any)
	if !ok || benchmark["suite"] != "http-context" {
		t.Fatalf("metadata benchmark = %#v, want http context", metadata["benchmark"])
	}

	eventsReq := httptest.NewRequest(http.MethodGet, "/v2/runs/"+runID+"/events?limit=10", nil)
	eventsRec := httptest.NewRecorder()
	router.ServeHTTP(eventsRec, eventsReq)
	if eventsRec.Code != http.StatusOK {
		t.Fatalf("events status = %d body=%s", eventsRec.Code, eventsRec.Body.String())
	}
	var events struct {
		RunID  string                  `json:"run_id"`
		Count  int                     `json:"count"`
		Events []domain.RunEventRecord `json:"events"`
	}
	if err := json.Unmarshal(eventsRec.Body.Bytes(), &events); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	if events.Count != 1 || events.Events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want run.accepted", events)
	}
}

func TestV2ThreadListHonorsOffsetAndReturnsPageMetadata(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	for _, title := range []string{"first chat", "second chat", "third chat"} {
		req := httptest.NewRequest(
			http.MethodPost,
			"/v2/threads",
			strings.NewReader(`{"title":"`+title+`"}`),
		)
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("create %q status = %d body=%s", title, rec.Code, rec.Body.String())
		}
		time.Sleep(time.Millisecond)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/threads?limit=1&offset=1", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("list status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Count      int                   `json:"count"`
		TotalCount int                   `json:"total_count"`
		Limit      int                   `json:"limit"`
		Offset     int                   `json:"offset"`
		HasMore    bool                  `json:"has_more"`
		Threads    []domain.ThreadRecord `json:"threads"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode list: %v", err)
	}
	if payload.Count != 1 || payload.TotalCount != 3 || payload.Limit != 1 || payload.Offset != 1 || !payload.HasMore {
		t.Fatalf("payload metadata = count %d total %d limit %d offset %d has_more %v",
			payload.Count, payload.TotalCount, payload.Limit, payload.Offset, payload.HasMore)
	}
	if len(payload.Threads) != 1 || payload.Threads[0].Title != "second chat" {
		t.Fatalf("paged threads = %+v, want second chat", payload.Threads)
	}
}

func TestV2ThreadAndRunCreationUsesDevPrincipalHeaders(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	createThreadReq := httptest.NewRequest(http.MethodPost, "/v2/threads", strings.NewReader(`{"user_id":"body-user","title":"Principal thread"}`))
	createThreadReq.Header.Set("Content-Type", "application/json")
	createThreadReq.Header.Set("X-Ultra-User-Id", "ada")
	createThreadReq.Header.Set("X-Ultra-Org-Id", "allen-institute")
	createThreadReq.Header.Set("X-Ultra-Role", "admin")
	createThreadRec := httptest.NewRecorder()
	router.ServeHTTP(createThreadRec, createThreadReq)
	if createThreadRec.Code != http.StatusOK {
		t.Fatalf("create thread status = %d body=%s", createThreadRec.Code, createThreadRec.Body.String())
	}
	var thread domain.ThreadRecord
	if err := json.Unmarshal(createThreadRec.Body.Bytes(), &thread); err != nil {
		t.Fatalf("decode thread: %v", err)
	}
	if thread.UserID != "ada" {
		t.Fatalf("thread user_id = %q, want principal header user", thread.UserID)
	}
	threadPrincipal, ok := thread.Metadata["principal"].(map[string]any)
	if !ok {
		t.Fatalf("thread metadata = %+v, want principal metadata", thread.Metadata)
	}
	if threadPrincipal["user_id"] != "ada" || threadPrincipal["org_id"] != "allen-institute" || threadPrincipal["role"] != "admin" {
		t.Fatalf("thread principal = %+v, want header principal", threadPrincipal)
	}

	createRunReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(`{"user_id":"body-user","goal":"Run attributed work","messages":[{"role":"user","content":"Run attributed work"}],"metadata":{"existing":"kept"}}`))
	createRunReq.Header.Set("Content-Type", "application/json")
	createRunReq.Header.Set("X-Ultra-User-Id", "ada")
	createRunReq.Header.Set("X-Ultra-Org-Id", "allen-institute")
	createRunReq.Header.Set("X-Ultra-Role", "admin")
	createRunRec := httptest.NewRecorder()
	router.ServeHTTP(createRunRec, createRunReq)
	if createRunRec.Code != http.StatusOK {
		t.Fatalf("create run status = %d body=%s", createRunRec.Code, createRunRec.Body.String())
	}
	var run domain.RunRecord
	if err := json.Unmarshal(createRunRec.Body.Bytes(), &run); err != nil {
		t.Fatalf("decode run: %v", err)
	}
	if run.UserID != "ada" {
		t.Fatalf("run user_id = %q, want principal header user", run.UserID)
	}
	if run.Metadata["existing"] != "kept" {
		t.Fatalf("run metadata existing = %+v, want caller metadata preserved", run.Metadata)
	}
	runPrincipal, ok := run.Metadata["principal"].(map[string]any)
	if !ok {
		t.Fatalf("run metadata = %+v, want principal metadata", run.Metadata)
	}
	if runPrincipal["user_id"] != "ada" || runPrincipal["org_id"] != "allen-institute" || runPrincipal["role"] != "admin" {
		t.Fatalf("run principal = %+v, want header principal", runPrincipal)
	}
}

func TestV2ThreadAndRunCreationDefaultsLocalDevPrincipal(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	createThreadReq := httptest.NewRequest(http.MethodPost, "/v2/threads", strings.NewReader(`{"title":"Default principal thread"}`))
	createThreadReq.Header.Set("Content-Type", "application/json")
	createThreadRec := httptest.NewRecorder()
	router.ServeHTTP(createThreadRec, createThreadReq)
	if createThreadRec.Code != http.StatusOK {
		t.Fatalf("create thread status = %d body=%s", createThreadRec.Code, createThreadRec.Body.String())
	}
	var thread domain.ThreadRecord
	if err := json.Unmarshal(createThreadRec.Body.Bytes(), &thread); err != nil {
		t.Fatalf("decode thread: %v", err)
	}
	if thread.UserID != "local-user" {
		t.Fatalf("thread user_id = %q, want default local-user", thread.UserID)
	}
	principal, ok := thread.Metadata["principal"].(map[string]any)
	if !ok || principal["org_id"] != "local-org" || principal["role"] != "researcher" {
		t.Fatalf("thread principal = %+v, want default local principal", thread.Metadata["principal"])
	}

	createRunReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(`{"goal":"Run default principal work"}`))
	createRunReq.Header.Set("Content-Type", "application/json")
	createRunRec := httptest.NewRecorder()
	router.ServeHTTP(createRunRec, createRunReq)
	if createRunRec.Code != http.StatusOK {
		t.Fatalf("create run status = %d body=%s", createRunRec.Code, createRunRec.Body.String())
	}
	var run domain.RunRecord
	if err := json.Unmarshal(createRunRec.Body.Bytes(), &run); err != nil {
		t.Fatalf("decode run: %v", err)
	}
	if run.UserID != "local-user" {
		t.Fatalf("run user_id = %q, want default local-user", run.UserID)
	}
	runPrincipal, ok := run.Metadata["principal"].(map[string]any)
	if !ok || runPrincipal["user_id"] != "local-user" || runPrincipal["org_id"] != "local-org" || runPrincipal["role"] != "researcher" {
		t.Fatalf("run principal = %+v, want default local principal", run.Metadata["principal"])
	}
}

// queueWithSizeLimit refuses every job, as NATS does with one that is too large.
type queueWithSizeLimit struct{ *eventbus.MemoryBus }

func (queueWithSizeLimit) PublishJob(context.Context, eventbus.Job) error {
	return fmt.Errorf("%w: 9 bytes, the server accepts 8", eventbus.ErrMessageTooLarge)
}

func TestV2CreateRunAnswersWhenTheJobIsTooLarge(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := queueWithSizeLimit{eventbus.NewMemoryBus()}
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})
	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{UserID: "local-user", Title: "Long chat"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(`{"goal":"Go on"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	var answer struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &answer); err != nil {
		t.Fatalf("decode answer: %v", err)
	}
	if rec.Code != http.StatusRequestEntityTooLarge || answer.Error != runcontrol.ErrJobTooLarge.Error() {
		t.Fatalf("create run = %d %q, want 413 and the reason alone", rec.Code, answer.Error)
	}
}

func TestV2ThreadUpsertIsTenantScopedAndPersistsManualTitleState(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "alice",
		Title:  "Initial automatic title",
		Metadata: domain.JSONMap{
			"frontend_bridge": "v2-chat",
			"conversation_id": "conversation-alice",
			"title_state": domain.JSONMap{
				"source": "auto",
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	req := httptest.NewRequest(
		http.MethodPut,
		"/v2/threads/"+thread.ThreadID,
		strings.NewReader(`{"title":"Manual ecology review","metadata":{"conversation_id":"conversation-alice","title_state":{"source":"manual","updated_by":"user"}}}`),
	)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "alice")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upsert status = %d body=%s", rec.Code, rec.Body.String())
	}
	var updated domain.ThreadRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &updated); err != nil {
		t.Fatalf("decode updated thread: %v", err)
	}
	if updated.Title != "Manual ecology review" {
		t.Fatalf("updated title = %q, want manual title", updated.Title)
	}
	titleState, ok := updated.Metadata["title_state"].(map[string]any)
	if !ok || titleState["source"] != "manual" || titleState["updated_by"] != "user" {
		t.Fatalf("title_state = %+v, want manual metadata", updated.Metadata["title_state"])
	}
	if updated.Metadata["frontend_bridge"] != "v2-chat" {
		t.Fatalf("metadata = %+v, want existing frontend_bridge preserved", updated.Metadata)
	}

	bobReq := httptest.NewRequest(
		http.MethodPut,
		"/v2/threads/"+thread.ThreadID,
		strings.NewReader(`{"title":"Bob should not write"}`),
	)
	bobReq.Header.Set("Content-Type", "application/json")
	bobReq.Header.Set("X-Ultra-User-Id", "bob")
	bobRec := httptest.NewRecorder()
	router.ServeHTTP(bobRec, bobReq)
	if bobRec.Code != http.StatusNotFound {
		t.Fatalf("bob upsert status = %d body=%s, want 404", bobRec.Code, bobRec.Body.String())
	}
}

func TestV2ThreadDeleteErasesThreadAndTranscript(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "alice",
		Title:  "Alice delete me",
	})
	if err != nil {
		t.Fatalf("CreateThread alice: %v", err)
	}

	bobDeleteReq := httptest.NewRequest(http.MethodDelete, "/v2/threads/"+thread.ThreadID, nil)
	bobDeleteReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDeleteRec := httptest.NewRecorder()
	router.ServeHTTP(bobDeleteRec, bobDeleteReq)
	if bobDeleteRec.Code != http.StatusNotFound {
		t.Fatalf("bob delete status = %d body=%s, want 404", bobDeleteRec.Code, bobDeleteRec.Body.String())
	}

	deleteReq := httptest.NewRequest(http.MethodDelete, "/v2/threads/"+thread.ThreadID, nil)
	deleteReq.Header.Set("X-Ultra-User-Id", "alice")
	deleteRec := httptest.NewRecorder()
	router.ServeHTTP(deleteRec, deleteReq)
	if deleteRec.Code != http.StatusNoContent {
		t.Fatalf("delete status = %d body=%s, want 204", deleteRec.Code, deleteRec.Body.String())
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/threads?limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", "alice")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list active status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var activeList listThreadsResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &activeList); err != nil {
		t.Fatalf("decode active list: %v", err)
	}
	if activeList.TotalCount != 0 || len(activeList.Threads) != 0 {
		t.Fatalf("active threads after delete = %+v, want none", activeList.Threads)
	}

	getReq := httptest.NewRequest(http.MethodGet, "/v2/threads/"+thread.ThreadID, nil)
	getReq.Header.Set("X-Ultra-User-Id", "alice")
	getRec := httptest.NewRecorder()
	router.ServeHTTP(getRec, getReq)
	if getRec.Code != http.StatusNotFound {
		t.Fatalf("get deleted status = %d body=%s, want 404", getRec.Code, getRec.Body.String())
	}

	// This block used to assert the OPPOSITE — that ?status=deleted returns the
	// deleted thread. That assertion was the proof the product was concealing
	// rather than erasing: the row survived with the whole transcript in
	// metadata.frontend_state, and its owner could read it straight back over
	// the authenticated API.
	//
	// Delete is now true erasure, so there is nothing to list. If this ever goes
	// back to returning a row, the dialog is lying again.
	deletedReq := httptest.NewRequest(http.MethodGet, "/v2/threads?status=deleted&limit=20", nil)
	deletedReq.Header.Set("X-Ultra-User-Id", "alice")
	deletedRec := httptest.NewRecorder()
	router.ServeHTTP(deletedRec, deletedReq)
	if deletedRec.Code != http.StatusOK {
		t.Fatalf("list deleted status = %d body=%s", deletedRec.Code, deletedRec.Body.String())
	}
	var deletedList listThreadsResponse
	if err := json.Unmarshal(deletedRec.Body.Bytes(), &deletedList); err != nil {
		t.Fatalf("decode deleted list: %v", err)
	}
	if deletedList.TotalCount != 0 || len(deletedList.Threads) != 0 {
		t.Fatalf("deleted threads = %+v, want none — delete must erase, not conceal", deletedList.Threads)
	}

	// The transcript itself must be unreachable too, not merely unlisted.
	messagesReq := httptest.NewRequest(http.MethodGet, "/v2/threads/"+thread.ThreadID+"/messages", nil)
	messagesReq.Header.Set("X-Ultra-User-Id", "alice")
	messagesRec := httptest.NewRecorder()
	router.ServeHTTP(messagesRec, messagesReq)
	if messagesRec.Code == http.StatusOK && strings.Contains(messagesRec.Body.String(), "Segment") {
		t.Fatalf("transcript still readable after delete: %s", messagesRec.Body.String())
	}
}

func TestV2RunLeaseClaimRenewAndRelease(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "lease",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(context.Background(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long worker run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long worker run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	claim := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(`{"worker_id":"worker-a","ttl_seconds":60}`))
	claim.Header.Set("Content-Type", "application/json")
	claim.Header.Set("X-Ultra-User-Id", "user-1")
	claimRec := httptest.NewRecorder()
	router.ServeHTTP(claimRec, claim)
	if claimRec.Code != http.StatusOK {
		t.Fatalf("claim status = %d body=%s", claimRec.Code, claimRec.Body.String())
	}
	var lease domain.RunLeaseRecord
	if err := json.Unmarshal(claimRec.Body.Bytes(), &lease); err != nil {
		t.Fatalf("decode lease: %v body=%s", err, claimRec.Body.String())
	}
	if lease.RunID != run.RunID || lease.WorkerID != "worker-a" || lease.LeaseToken == "" {
		t.Fatalf("lease = %+v, want worker-a token", lease)
	}

	competing := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(`{"worker_id":"worker-b","ttl_seconds":60}`))
	competing.Header.Set("Content-Type", "application/json")
	competing.Header.Set("X-Ultra-User-Id", "user-1")
	competingRec := httptest.NewRecorder()
	router.ServeHTTP(competingRec, competing)
	if competingRec.Code != http.StatusConflict {
		t.Fatalf("competing claim status = %d body=%s", competingRec.Code, competingRec.Body.String())
	}

	renewBody := `{"lease_token":"` + lease.LeaseToken + `","ttl_seconds":120}`
	renew := httptest.NewRequest(http.MethodPatch, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(renewBody))
	renew.Header.Set("Content-Type", "application/json")
	renew.Header.Set("X-Ultra-User-Id", "user-1")
	renewRec := httptest.NewRecorder()
	router.ServeHTTP(renewRec, renew)
	if renewRec.Code != http.StatusOK {
		t.Fatalf("renew status = %d body=%s", renewRec.Code, renewRec.Body.String())
	}

	releaseBody := `{"lease_token":"` + lease.LeaseToken + `"}`
	release := httptest.NewRequest(http.MethodDelete, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(releaseBody))
	release.Header.Set("Content-Type", "application/json")
	release.Header.Set("X-Ultra-User-Id", "user-1")
	releaseRec := httptest.NewRecorder()
	router.ServeHTTP(releaseRec, release)
	if releaseRec.Code != http.StatusOK {
		t.Fatalf("release status = %d body=%s", releaseRec.Code, releaseRec.Body.String())
	}

	reclaim := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(`{"worker_id":"worker-b","ttl_seconds":60}`))
	reclaim.Header.Set("Content-Type", "application/json")
	reclaim.Header.Set("X-Ultra-User-Id", "user-1")
	reclaimRec := httptest.NewRecorder()
	router.ServeHTTP(reclaimRec, reclaim)
	if reclaimRec.Code != http.StatusOK {
		t.Fatalf("reclaim status = %d body=%s", reclaimRec.Code, reclaimRec.Body.String())
	}
}

func TestCreateRunReusesIdempotencyKeyFromHeader(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "idempotency",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	body := `{"goal":"hello","messages":[{"role":"user","content":"hello"}]}`
	firstReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(body))
	firstReq.Header.Set("Content-Type", "application/json")
	firstReq.Header.Set("Idempotency-Key", "prompt-key-http")
	firstReq.Header.Set("X-Ultra-User-Id", "user-1")
	firstRec := httptest.NewRecorder()
	router.ServeHTTP(firstRec, firstReq)
	if firstRec.Code != http.StatusOK {
		t.Fatalf("first create run status = %d body=%s", firstRec.Code, firstRec.Body.String())
	}

	secondReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(body))
	secondReq.Header.Set("Content-Type", "application/json")
	secondReq.Header.Set("Idempotency-Key", "prompt-key-http")
	secondReq.Header.Set("X-Ultra-User-Id", "user-1")
	secondRec := httptest.NewRecorder()
	router.ServeHTTP(secondRec, secondReq)
	if secondRec.Code != http.StatusOK {
		t.Fatalf("second create run status = %d body=%s", secondRec.Code, secondRec.Body.String())
	}

	var firstRun domain.RunRecord
	if err := json.Unmarshal(firstRec.Body.Bytes(), &firstRun); err != nil {
		t.Fatalf("decode first run: %v", err)
	}
	var secondRun domain.RunRecord
	if err := json.Unmarshal(secondRec.Body.Bytes(), &secondRun); err != nil {
		t.Fatalf("decode second run: %v", err)
	}
	if secondRun.RunID != firstRun.RunID {
		t.Fatalf("second run id = %q, want original %q", secondRun.RunID, firstRun.RunID)
	}

	events, err := mem.ListRunEvents(context.Background(), firstRun.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("events = %d, want exactly one accepted event", len(events))
	}
	select {
	case <-bus.Jobs():
	case <-time.After(time.Second):
		t.Fatalf("expected first job")
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected duplicate job: %+v", job)
	default:
	}
}

func TestListRunEventsSupportsAfterSequenceCursor(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "long trace",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "run a long trace",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "run a long trace"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	for idx := 0; idx < 5; idx++ {
		if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "message.delta",
			Message:   "chunk",
			Payload:   domain.JSONMap{"idx": idx},
		}); err != nil {
			t.Fatalf("AppendRunEvent %d: %v", idx, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/events?limit=2&after_sequence=3", nil)
	req.Header.Set("X-Ultra-User-Id", "user-1")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("events status = %d body=%s", rec.Code, rec.Body.String())
	}

	var response runEventsResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	if response.Count != 2 {
		t.Fatalf("count = %d, want 2", response.Count)
	}
	got := []int64{response.Events[0].Sequence, response.Events[1].Sequence}
	want := []int64{4, 5}
	if got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("sequences = %v, want %v", got, want)
	}
}

func TestCancelRunPublishesCanceledEventAndCancelSignal(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "cancel",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(context.Background(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	req := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/cancel", strings.NewReader(`{"reason":"user requested"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "user-1")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("cancel status = %d body=%s", rec.Code, rec.Body.String())
	}

	select {
	case event := <-bus.Events():
		if event.EventKind != "run.canceled" || event.RunID != run.RunID {
			t.Fatalf("event = %+v, want run.canceled for run", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected canceled event fanout")
	}
	select {
	case cancel := <-bus.Cancellations():
		if cancel.RunID != run.RunID || cancel.Reason != "user requested" {
			t.Fatalf("cancel signal = %+v, want run/reason", cancel)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected cancel signal")
	}
}

func TestArtifactDownloadServesFilesUnderArtifactRootAndRejectsTraversal(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	artifactRoot := t.TempDir()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:      "test-version",
		Runs:         service,
		Store:        mem,
		ArtifactRoot: artifactRoot,
	})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-1", Title: "artifacts"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "artifact",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	reportPath := filepath.Join(artifactRoot, run.RunID, "report.md")
	if err := os.MkdirAll(filepath.Dir(reportPath), 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(reportPath, []byte("# RareSpot report\n"), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	artifact, err := mem.CreateArtifact(ctx, domain.CreateArtifactInput{
		RunID:    run.RunID,
		ThreadID: thread.ThreadID,
		Kind:     "report",
		Path:     "report.md",
		MimeType: "text/markdown",
		Title:    "RareSpot report",
	})
	if err != nil {
		t.Fatalf("CreateArtifact report: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/artifacts/"+artifact.ArtifactID+"/download", nil)
	req.Header.Set("X-Ultra-User-Id", "user-1")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("download status = %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "RareSpot report") {
		t.Fatalf("download body = %q, want report content", rec.Body.String())
	}
	if got := rec.Header().Get("Content-Type"); !strings.Contains(got, "text/markdown") {
		t.Fatalf("content type = %q, want markdown", got)
	}

	pathReq := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/artifacts/download?path=report.md", nil)
	pathReq.Header.Set("X-Ultra-User-Id", "user-1")
	pathRec := httptest.NewRecorder()
	router.ServeHTTP(pathRec, pathReq)
	if pathRec.Code != http.StatusOK {
		t.Fatalf("path download status = %d body=%s", pathRec.Code, pathRec.Body.String())
	}
	if !strings.Contains(pathRec.Body.String(), "RareSpot report") {
		t.Fatalf("path download body = %q, want report content", pathRec.Body.String())
	}

	traversal, err := mem.CreateArtifact(ctx, domain.CreateArtifactInput{
		RunID:    run.RunID,
		ThreadID: thread.ThreadID,
		Kind:     "report",
		Path:     "../secret.md",
		MimeType: "text/markdown",
	})
	if err != nil {
		t.Fatalf("CreateArtifact traversal: %v", err)
	}
	traversalReq := httptest.NewRequest(http.MethodGet, "/v2/artifacts/"+traversal.ArtifactID+"/download", nil)
	traversalReq.Header.Set("X-Ultra-User-Id", "user-1")
	traversalRec := httptest.NewRecorder()
	router.ServeHTTP(traversalRec, traversalReq)
	if traversalRec.Code != http.StatusBadRequest {
		t.Fatalf("traversal status = %d body=%s, want 400", traversalRec.Code, traversalRec.Body.String())
	}
}

func drainRunEvents(bus *eventbus.MemoryBus) {
	for {
		select {
		case <-bus.Events():
		default:
			return
		}
	}
}

func drainJobs(bus *eventbus.MemoryBus) {
	for {
		select {
		case <-bus.Jobs():
		default:
			return
		}
	}
}

func TestV2EpisodicSearchIsRunAnchoredAndUserScoped(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	// Helper: create a thread + run for a user and complete it with response text.
	completeRun := func(userID, title, goal, response string) domain.RunRecord {
		thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: userID, Title: title})
		if err != nil {
			t.Fatalf("CreateThread: %v", err)
		}
		run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
			ThreadID: thread.ThreadID,
			UserID:   userID,
			Goal:     goal,
			Messages: []domain.ThreadMessage{{Role: "user", Content: goal}},
		})
		if err != nil {
			t.Fatalf("CreateRun: %v", err)
		}
		if _, err := mem.CompleteRun(ctx, domain.CompleteRunInput{RunID: run.RunID, ResponseText: response}); err != nil {
			t.Fatalf("CompleteRun: %v", err)
		}
		return run
	}

	// User A's history: a RareSpot conclusion and an unrelated run.
	completeRun("user-a", "Prairie dog density 2024", "Compare 2024 prairie dog burrow density",
		"The 2024 RareSpot run found a mean burrow density of 12.3 per hectare.")
	completeRun("user-a", "Pendulum", "Run a damped pendulum study", "Only A=1.5 is chaotic.")
	// This response remains in its source conversation, but a later ordinary
	// run must not retrieve it through unscoped episodic memory.
	noteSentinel := "note-derived-episodic-sentinel-45cf"
	noteThread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-a", Title: "Private Note work"})
	if err != nil {
		t.Fatalf("CreateThread(Note source): %v", err)
	}
	noteRun, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: noteThread.ThreadID, UserID: "user-a", Goal: "Use my Note for " + noteSentinel,
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Use my Note"}},
		SelectionContext: domain.JSONMap{domain.NoteAccessSelectionKey: domain.JSONMap{
			"mode": "search", "notes": []any{},
		}},
	})
	if err != nil {
		t.Fatalf("CreateRun(Note source): %v", err)
	}
	if _, err := mem.CompleteRun(ctx, domain.CompleteRunInput{
		RunID: noteRun.RunID, ResponseText: "Private answer containing " + noteSentinel,
	}); err != nil {
		t.Fatalf("CompleteRun(Note source): %v", err)
	}
	// User B's history mentions RareSpot too — must never leak to A.
	completeRun("user-b", "Other lab RareSpot", "RareSpot detection for site Z",
		"User B's confidential RareSpot density was 99.9 per hectare.")

	// The current run (user A) issuing the search; must be excluded from results.
	currentThread, _ := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-a", Title: "now"})
	currentRun, _ := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: currentThread.ThreadID, UserID: "user-a", Goal: "What did the RareSpot run find?",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "What did the RareSpot run find?"}},
	})

	search := func(token, runID, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v2/runs/"+runID+"/episodic-search", strings.NewReader(body))
		if token != "" {
			req.Header.Set("X-Ultra-Worker-Token", token)
		}
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Anonymous (no worker token) is rejected by the WorkOS gate.
	if rec := search("", currentRun.RunID, `{"query":"rarespot"}`); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous episodic status = %d, want 401", rec.Code)
	}
	// Invalid worker token is rejected.
	if rec := search("wrong-secret", currentRun.RunID, `{"query":"rarespot"}`); rec.Code != http.StatusUnauthorized {
		t.Fatalf("bad-token episodic status = %d, want 401", rec.Code)
	}

	// Worker token, run-anchored to user A: keyword search returns only A's RareSpot run.
	rec := search("trace-worker-secret", currentRun.RunID, `{"query":"rarespot"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("episodic status = %d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Hits []struct {
			RunID           string `json:"run_id"`
			Title           string `json:"title"`
			Goal            string `json:"goal"`
			ResponseSnippet string `json:"response_snippet"`
		} `json:"hits"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v body=%s", err, rec.Body.String())
	}
	if len(resp.Hits) != 1 {
		t.Fatalf("rarespot hits = %d, want 1: %+v", len(resp.Hits), resp.Hits)
	}
	if !strings.Contains(resp.Hits[0].ResponseSnippet, "12.3 per hectare") {
		t.Fatalf("hit snippet = %q, want A's 2024 density", resp.Hits[0].ResponseSnippet)
	}
	for _, hit := range resp.Hits {
		if strings.Contains(hit.ResponseSnippet, "99.9") {
			t.Fatalf("user B's confidential history leaked into user A's search: %+v", hit)
		}
	}
	noteRec := search("trace-worker-secret", currentRun.RunID, `{"query":"note-derived-episodic-sentinel-45cf"}`)
	if noteRec.Code != http.StatusOK {
		t.Fatalf("Note-derived episodic status = %d body=%s", noteRec.Code, noteRec.Body.String())
	}
	if err := json.Unmarshal(noteRec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode Note-derived episodic response: %v", err)
	}
	if len(resp.Hits) != 0 {
		t.Fatalf("later ordinary run retrieved Note-derived response: %+v", resp.Hits)
	}
	if source, err := mem.GetRunForUser(ctx, noteRun.RunID, "user-a"); err != nil ||
		!strings.Contains(source.ResponseText, noteSentinel) {
		t.Fatalf("source Note conversation response was removed: %+v err=%v", source, err)
	}

	// A natural multi-word query matches even when terms are not contiguous and span
	// goal + response + title ("prairie"/"2024" in goal/title, "hectare" only in response).
	recMulti := search("trace-worker-secret", currentRun.RunID, `{"query":"prairie 2024 hectare"}`)
	if recMulti.Code != http.StatusOK {
		t.Fatalf("multiword episodic status = %d", recMulti.Code)
	}
	_ = json.Unmarshal(recMulti.Body.Bytes(), &resp)
	if len(resp.Hits) != 1 || !strings.Contains(resp.Hits[0].ResponseSnippet, "12.3") {
		t.Fatalf("multiword query should match A's 2024 run via all-terms-AND: %+v", resp.Hits)
	}

	// Empty query returns A's two ordinary completed runs, never the Note-derived
	// run, B's run, or the current run.
	recAll := search("trace-worker-secret", currentRun.RunID, `{}`)
	if recAll.Code != http.StatusOK {
		t.Fatalf("recency episodic status = %d", recAll.Code)
	}
	_ = json.Unmarshal(recAll.Body.Bytes(), &resp)
	if len(resp.Hits) != 2 {
		t.Fatalf("recency hits = %d, want 2 (A's completed runs, excluding current): %+v", len(resp.Hits), resp.Hits)
	}
	for _, hit := range resp.Hits {
		if hit.RunID == currentRun.RunID {
			t.Fatalf("current run must be excluded from its own episodic search")
		}
	}
}
