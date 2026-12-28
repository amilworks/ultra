package httpapi

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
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
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

func TestV2AdminOverviewCountsUsageByTheHour(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
	now := domain.Now()
	for id, created := range map[string]time.Time{"new": now, "older": now.Add(-2 * time.Hour), "old": now.Add(-26 * time.Hour)} {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: id, OriginalName: id, OwnerUserID: "ada", CreatedAt: created}); err != nil {
			t.Fatal(err)
		}
	}
	accounts, err := mem.ListUsers(ctx, 100, "") // the router has just made them
	if err != nil || len(accounts) == 0 {
		t.Fatalf("accounts = %v, %v", accounts, err)
	}
	thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "ada"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: "ada", Goal: "count"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusFailed, "", "broken"); err != nil {
		t.Fatal(err)
	}

	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil))
	var payload struct {
		UsageLast24h []adminUsageBucket `json:"usage_last_24h"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("admin overview %d: %v", rec.Code, err)
	}
	if len(payload.UsageLast24h) != 24 {
		t.Fatalf("hours = %d, want 24", len(payload.UsageLast24h))
	}
	hour := func(at time.Time) string { return at.Truncate(time.Hour).Format(time.RFC3339) }
	if last := payload.UsageLast24h[23].BucketStart; last != hour(now) && last != hour(domain.Now()) {
		t.Errorf("last hour = %s, want the current one", last)
	}
	want := map[string]adminUsageBucket{
		hour(now):                     {BucketStart: hour(now), Uploads: 1, NewUsers: len(accounts), RunsTotal: 1, RunsFailed: 1},
		hour(now.Add(-2 * time.Hour)): {BucketStart: hour(now.Add(-2 * time.Hour)), Uploads: 1},
	}
	for _, bucket := range payload.UsageLast24h {
		if expected := cmp.Or(want[bucket.BucketStart], adminUsageBucket{BucketStart: bucket.BucketStart}); bucket != expected {
			t.Errorf("hour = %+v, want %+v", bucket, expected)
		}
	}
}

func TestV2AdminRunsFindsOlderRunsOfAUser(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
	for _, user := range []string{"ada", "ben", "ben"} {
		thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: user})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: user, Goal: "Goal of " + user}); err != nil {
			t.Fatal(err)
		}
	}
	for _, query := range []string{"user_id=ada", "q=OF+Ada", "user_id=ada&q=goal&status=queued"} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/admin/runs?limit=1&"+query, nil))
		var page adminRunListResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &page); err != nil {
			t.Fatalf("admin runs %d: %v", rec.Code, err)
		}
		if page.Count != 1 || page.Runs[0].UserID != "ada" {
			t.Errorf("runs for %s = %+v, want the one of ada", query, page)
		}
	}
}

// The longest list that a client can ask for is the one that api/openapi.yaml names.
func TestV2ListsEndAtTheDocumentedMaximum(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
	thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "local-user"})
	if err != nil {
		t.Fatal(err)
	}
	var runID string
	for i := range 1001 {
		id := fmt.Sprintf("many-%d", i)
		run, runErr := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: "local-user", Goal: id})
		_, statusErr := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusFailed, "", "broken")
		_, userErr := mem.CreateUser(ctx, domain.CreateUserInput{UserID: id})
		_, orgErr := mem.CreateOrganization(ctx, domain.CreateOrganizationInput{OrgID: id, Name: id})
		runID = cmp.Or(runID, run.RunID) // the first run gets all the artifacts
		_, artifactErr := mem.CreateArtifact(ctx, domain.CreateArtifactInput{RunID: runID, ThreadID: thread.ThreadID, Path: id})
		_, fileErr := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: id, OriginalName: id, OwnerUserID: id, ProjectID: id})
		if err := errors.Join(runErr, statusErr, userErr, orgErr, artifactErr, fileErr); err != nil {
			t.Fatal(err)
		}
	}
	for _, list := range []struct {
		path, field string
		want        int
	}{
		{"/v2/admin/overview?top_users=5000", "top_users", 500},
		{"/v2/admin/overview?issue_limit=5000", "recent_issues", 500},
		{"/v2/admin/overview?resource_project_limit=5000", "resource_projects", 500},
		{"/v2/admin/users?limit=5000", "users", 1000},
		{"/v2/admin/orgs?limit=5000", "organizations", 1000},
		{"/v2/admin/runs?limit=5000", "runs", 1000},
		{"/v2/admin/issues?limit=5000", "issues", 500},
		{"/v2/runs/" + runID + "/artifacts?limit=5000", "artifacts", 1000},
	} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, list.path, nil))
		var answer map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &answer); err != nil {
			t.Fatalf("%s %d: %v", list.path, rec.Code, err)
		}
		if entries, _ := answer[list.field].([]any); len(entries) != list.want {
			t.Errorf("%s answers %d with %d entries, want %d", list.path, rec.Code, len(entries), list.want)
		}
	}
}

func TestV2AdminDeletesAConversationForGood(t *testing.T) {
	test := func(t *testing.T, db Store) {
		ctx := context.Background()
		artifactRoot := t.TempDir()
		router := NewRouter(ServerDeps{Runs: runcontrol.NewService(db, eventbus.NewMemoryBus()), Store: db, ArtifactRoot: artifactRoot})
		owner, other := domain.NewID("owner"), domain.NewID("other")

		// chat makes a conversation with a run and the file of one result.
		chat := func() (domain.ThreadRecord, domain.RunRecord, string) {
			thread, err := db.CreateThread(ctx, domain.CreateThreadInput{
				UserID: owner, Title: "Private", InitialMessages: []domain.ThreadMessage{{Role: "user", Content: "Private"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			run, err := db.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: owner, Goal: "Private"})
			if err != nil {
				t.Fatal(err)
			}
			file := filepath.Join(artifactRoot, run.RunID+".png")
			if err := os.WriteFile(file, []byte("figure"), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := db.CreateArtifact(ctx, domain.CreateArtifactInput{
				RunID: run.RunID, ThreadID: thread.ThreadID, Kind: "figure", StorageURI: "file://" + file,
			}); err != nil {
				t.Fatal(err)
			}
			return thread, run, file
		}
		exists := func(thread domain.ThreadRecord, run domain.RunRecord, file string) bool {
			t.Helper()
			_, threadErr := db.GetThread(ctx, thread.ThreadID)
			_, runErr := db.GetRun(ctx, run.RunID)
			_, fileErr := os.Stat(file)
			if threadErr == nil && runErr == nil && fileErr == nil {
				return true
			}
			if !errors.Is(threadErr, store.ErrNotFound) || !errors.Is(runErr, store.ErrNotFound) || !errors.Is(fileErr, fs.ErrNotExist) {
				t.Fatalf("a part of the conversation is left: thread %v, run %v, file %v", threadErr, runErr, fileErr)
			}
			return false
		}
		erase := func(target string) *httptest.ResponseRecorder {
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, httptest.NewRequest(http.MethodDelete, "/v2/admin/conversations/"+target, nil))
			return rec
		}

		thread, run, file := chat()
		kept, keptRun, keptFile := chat()
		for _, target := range []string{"unknown", thread.ThreadID + "?user_id=" + other} {
			if rec := erase(target); rec.Code != http.StatusNotFound || !exists(thread, run, file) {
				t.Fatalf("delete %s = %d %s, want 404 and the conversation untouched", target, rec.Code, rec.Body)
			}
		}

		rec := erase(thread.ThreadID + "?user_id=" + owner)
		var answer adminConversationActionResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &answer); err != nil || rec.Code != http.StatusOK {
			t.Fatalf("delete = %d %s, want 200", rec.Code, rec.Body)
		}
		if want := (adminConversationActionResponse{ConversationID: thread.ThreadID, UserID: owner, Deleted: true}); answer != want {
			t.Errorf("answer = %+v, want %+v", answer, want)
		}
		if exists(thread, run, file) {
			t.Error("the conversation still exists")
		}
		if !exists(kept, keptRun, keptFile) {
			t.Error("another conversation of the same user is gone")
		}
		if rec := erase(thread.ThreadID); rec.Code != http.StatusNotFound {
			t.Errorf("second delete = %d, want 404", rec.Code)
		}
		if rec := erase(kept.ThreadID); rec.Code != http.StatusOK || exists(kept, keptRun, keptFile) {
			t.Errorf("delete without the owner = %d %s, want 200 and the conversation gone", rec.Code, rec.Body)
		}
	}
	t.Run("memory", func(t *testing.T) { test(t, store.NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		pool := testdb.Pool(t)
		if err := store.ApplyPostgresSchema(t.Context(), pool); err != nil {
			t.Fatal(err)
		}
		test(t, store.NewPostgresStore(pool))
	})
}

// Not parallel: it reads the default log.
func TestV2AdminConversationDeleteNeedsAnAdminAndIsLogged(t *testing.T) {
	var log bytes.Buffer
	defer slog.SetDefault(slog.Default())
	slog.SetDefault(slog.New(slog.NewTextHandler(&log, nil)))

	ctx := context.Background()
	mem := store.NewMemoryStore()
	for id, role := range map[string]string{"workos:researcher": "researcher", "workos:admin": "admin"} {
		if _, err := mem.CreateUser(ctx, domain.CreateUserInput{UserID: id, Role: role, Status: "active", OrgID: "lab"}); err != nil {
			t.Fatal(err)
		}
	}
	thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "workos:owner", Title: "Private"})
	if err != nil {
		t.Fatal(err)
	}
	router := NewRouter(ServerDeps{
		Runs:   runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:  mem,
		WorkOS: testWorkOSAuth(t, WorkOSAuthConfig{}),
	})
	erase := func(user string) int {
		req := httptest.NewRequest(http.MethodDelete, "/v2/admin/conversations/"+thread.ThreadID, nil)
		if user != "" {
			req.AddCookie(testWorkOSSessionCookie(t, user, user+"@example.org", "lab", "admin"))
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec.Code
	}
	if code := erase(""); code != http.StatusUnauthorized {
		t.Errorf("without a session = %d, want 401", code)
	}
	if code := erase("researcher"); code != http.StatusForbidden {
		t.Errorf("as a researcher = %d, want 403", code)
	}
	if _, err := mem.GetThread(ctx, thread.ThreadID); err != nil {
		t.Fatalf("the refused calls removed the conversation: %v", err)
	}
	if code := erase("admin"); code != http.StatusOK {
		t.Fatalf("as an admin = %d, want 200", code)
	}
	want := "conversation_id=" + thread.ThreadID + " user_id=workos:owner admin_user_id=workos:admin"
	if got := log.String(); !strings.Contains(got, want) || strings.Contains(got, thread.Title) {
		t.Errorf("log = %s, want %s without the title", got, want)
	}
}
