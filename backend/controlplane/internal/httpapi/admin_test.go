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
	"maps"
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

func getJSON(t *testing.T, router http.Handler, path string, answer any) {
	t.Helper()
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
	if err := json.Unmarshal(rec.Body.Bytes(), answer); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("%s = %d %s", path, rec.Code, rec.Body)
	}
}

// Time stands still in this test except where it sleeps, so every figure is exact.
func TestV2AdminOverviewAddsUpAllUsers(t *testing.T) {
	t.Parallel()
	inBubble(t, func(t *testing.T) {
		ctx := t.Context()
		mem := store.NewMemoryStore()
		router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
		const day = 24 * time.Hour
		must := func(err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
		}
		account := func(input domain.CreateUserInput) {
			t.Helper()
			_, err := mem.CreateUser(ctx, input)
			must(err)
		}
		chat := func(user string, roles ...string) string {
			t.Helper()
			messages := []domain.ThreadMessage{}
			for _, role := range roles {
				messages = append(messages, domain.ThreadMessage{Role: role, Content: "text"})
			}
			thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: user, InitialMessages: messages})
			must(err)
			return thread.ThreadID
		}
		run := func(user, threadID string, status domain.RunStatus) string {
			t.Helper()
			run, err := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: threadID, UserID: user, Goal: "count"})
			must(err)
			time.Sleep(time.Millisecond)
			_, err = mem.UpdateRunStatus(ctx, run.RunID, status, "", "")
			must(err)
			return run.RunID
		}

		var empty map[string]any
		getJSON(t, router, "/v2/admin/issues", &empty)
		if issues, ok := empty["issues"].([]any); !ok || len(issues) != 0 || empty["count"] != 0.0 {
			t.Errorf("without a run the issues are %v, want an empty list", empty)
		}

		// ada has an account and works, ben works without one, cyd has only just come, dan has only a file.
		account(domain.CreateUserInput{UserID: "ada", Email: "ada@example.org", Role: "researcher"})
		signedUp := domain.Now()
		run("ada", chat("ada", "user", "assistant"), domain.RunStatusSucceeded)
		time.Sleep(20 * day)
		bens := chat("ben", "user")
		run("ben", bens, domain.RunStatusFailed)
		time.Sleep(17 * day)
		adas := chat("ada", "user")
		adaFailed := run("ada", adas, domain.RunStatusFailed)
		time.Sleep(3*day - 2*time.Hour)
		stalled := run("ada", adas, domain.RunStatusRunning)
		time.Sleep(time.Hour)
		run("ada", adas, domain.RunStatusSucceeded)
		time.Sleep(time.Until(time.Now().Truncate(time.Second).Add(1509 * time.Millisecond)))
		benFailed := run("ben", bens, domain.RunStatusFailed)      // ends at .51 seconds
		benFailedAgain := run("ben", bens, domain.RunStatusFailed) // at .511, which is later, but not as text
		account(domain.CreateUserInput{UserID: "cyd"})
		chat("cyd")
		_, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: "f", OriginalName: "f", OwnerUserID: "dan", SizeBytes: 7})
		must(err)
		time.Sleep(time.Hour) // the first work is now 40 days old
		run("ada", adas, domain.RunStatusRunning)
		lastWork := domain.Now()
		accounts, err := mem.ListUsers(ctx, 100, "") // the router makes some as well
		must(err)

		var overview adminOverviewResponse
		getJSON(t, router, "/v2/admin/overview?top_users=1&issue_limit=1", &overview)
		if want := (adminPlatformKPIs{
			TotalUsers: len(accounts) + 2, ActiveUsers24h: 3,
			TotalConversations: 4, ConversationsStarted24h: 1, AvgMessagesPerConversation: 1, TotalMessages: 4,
			TotalRuns: 8, RunsLast24h: 5, SuccessRateLast24h: 0.2, RunningRuns: 2, StaleRunningRuns: 1, FailedRuns24h: 2,
			TotalUploads: 1, TotalStorageBytes: 7,
		}); overview.KPIs != want {
			t.Errorf("kpis = %+v\nwant %+v", overview.KPIs, want)
		}
		if want := []adminActivityPeriod{
			{Label: "Daily", Window: "24h", ActiveUsers: 2, Runs: 5, FailedRuns: 2},
			{Label: "Weekly", Window: "7d", ActiveUsers: 2, Runs: 6, FailedRuns: 3, Messages: 1, UserMessages: 1},
			{Label: "Monthly", Window: "30d", ActiveUsers: 2, Runs: 7, FailedRuns: 4, Messages: 2, UserMessages: 2},
			{Label: "Total", Window: "all", ActiveUsers: 2, Runs: 8, FailedRuns: 4, Messages: 4, UserMessages: 3, AssistantMessages: 1},
		}; !slices.Equal(overview.Activity, want) {
			t.Errorf("activity = %+v\nwant %+v", overview.Activity, want)
		}
		if hour, want := overview.UsageLast24h[22], (adminUsageBucket{
			BucketStart: overview.UsageLast24h[22].BucketStart, RunsTotal: 3, RunsSucceeded: 1, RunsFailed: 2, Uploads: 1, NewUsers: 1,
		}); hour != want {
			t.Errorf("an hour ago = %+v, want %+v", hour, want)
		}

		var people adminUserListResponse
		getJSON(t, router, "/v2/admin/users", &people)
		var ids []string
		for _, user := range people.Users {
			ids = append(ids, user.UserID)
		}
		want := []string{"cyd", "dan"} // and the accounts of the router
		for _, account := range accounts {
			if account.UserID != "ada" && account.UserID != "cyd" {
				want = append(want, account.UserID)
			}
		}
		slices.Sort(want)
		want = append([]string{"ada", "ben"}, want...) // the most runs first
		if !slices.Equal(ids, want) || people.Count != len(want) {
			t.Fatalf("%d users = %v, want %v", people.Count, ids, want)
		}
		ada, active := people.Users[0], lastWork.Format(time.RFC3339Nano)
		if ada.LastActivityAt == nil || *ada.LastActivityAt != active {
			t.Errorf("ada = %+v, want the last activity at %s", ada, active)
		}
		ada.LastActivityAt = nil
		if want := (adminUserSummary{
			UserID: "ada", Email: "ada@example.org", Role: "researcher", Status: "active", CreatedAt: signedUp.Format(time.RFC3339Nano),
			Conversations: 2, Messages: 3, RunsTotal: 5, RunsRunning: 2, RunsFailed: 1, RunsSucceeded: 2,
		}); ada != want {
			t.Errorf("ada = %+v\nwant %+v", ada, want)
		}
		if len(overview.TopUsers) != 1 || overview.TopUsers[0].UserID != "ada" {
			t.Errorf("top users = %+v, want ada", overview.TopUsers)
		}

		var issues adminIssueListResponse
		getJSON(t, router, "/v2/admin/issues?limit=4", &issues)
		var latest []string
		for _, issue := range issues.Issues {
			latest = append(latest, issue.IssueType+" "+issue.RunID)
		}
		wantIssues := []string{"failed_run " + benFailedAgain, "failed_run " + benFailed, "stalled_run " + stalled, "failed_run " + adaFailed}
		if !slices.Equal(latest, wantIssues) || issues.Count != 5 {
			t.Errorf("the last of %d issues = %v, want %v", issues.Count, latest, wantIssues)
		}
		if len(overview.RecentIssues) != 1 || overview.RecentIssues[0].RunID != benFailedAgain {
			t.Errorf("recent issues = %+v, want the last one", overview.RecentIssues)
		}
	})
}

// Totals are counted: they stay right when there is more than a list may hold.
func TestV2AdminOverviewCountsHoweverMuchThereIs(t *testing.T) {
	ctx := t.Context()
	pool := testdb.Pool(t)
	if err := store.ApplyPostgresSchema(ctx, pool); err != nil {
		t.Fatal(err)
	}
	const many = 10_001
	owner := domain.NewID("owner")
	t.Cleanup(func() {
		if _, err := pool.Exec(context.Background(), `DELETE FROM control_threads WHERE user_id = $1`, owner); err != nil {
			t.Error(err)
		}
	})
	for _, seed := range []string{
		`INSERT INTO control_threads (thread_id, user_id, status, created_at, updated_at)
SELECT $1 || '-chat-' || i, $1, 'active', now(), now() FROM generate_series(1, $2::int) i`,
		`INSERT INTO control_runs (run_id, thread_id, user_id, goal, status, workflow_kind, created_at, updated_at)
SELECT $1 || '-run-' || i, $1 || '-chat-' || i, $1, 'count', 'failed', 'deep_agents', now(), now() FROM generate_series(1, $2::int) i`,
	} {
		if _, err := pool.Exec(ctx, seed, owner, many); err != nil {
			t.Fatal(err)
		}
	}
	db := store.NewPostgresStore(pool)
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(db, eventbus.NewMemoryBus()), Store: db})

	var people adminUserListResponse
	getJSON(t, router, "/v2/admin/users?q="+owner, &people)
	if user := people.Users[0]; user.Conversations != many || user.RunsTotal != many || user.RunsFailed != many {
		t.Errorf("the user = %+v, want %d chats and failed runs", user, many)
	}
	// Other tests use the same database.
	var overview adminOverviewResponse
	getJSON(t, router, "/v2/admin/overview", &overview)
	if kpis := overview.KPIs; kpis.TotalConversations < many || kpis.TotalRuns < many || kpis.FailedRuns24h < many {
		t.Errorf("kpis = %+v, want at least %d chats and failed runs", kpis, many)
	}
	var issues adminIssueListResponse
	getJSON(t, router, "/v2/admin/issues?limit=500", &issues)
	if issues.Count < many || len(issues.Issues) != 500 {
		t.Errorf("%d issues, %d listed, want at least %d and 500", issues.Count, len(issues.Issues), many)
	}
}

// noBacklogStore cannot sum up the storage of deleted files.
type noBacklogStore struct{ *store.MemoryStore }

func (noBacklogStore) RetentionBacklog(context.Context, time.Time) (domain.ResourceRetentionBacklog, error) {
	return domain.ResourceRetentionBacklog{}, errors.New("no answer from the database")
}

func TestV2AdminOverviewFailsWithoutTheStorageBacklog(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: noBacklogStore{mem}})
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil))
	if rec.Code != http.StatusInternalServerError {
		t.Errorf("overview = %d %s, want 500", rec.Code, rec.Body)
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

// allRunsAtOnce fails when somebody reads about a single run.
type allRunsAtOnce struct {
	*store.MemoryStore
	t *testing.T
}

func (s allRunsAtOnce) ListRunEvents(context.Context, string, int) ([]domain.RunEventRecord, error) {
	s.t.Error("read the events of a single run")
	return nil, nil
}

func (s allRunsAtOnce) GetRunLease(context.Context, string) (domain.RunLeaseRecord, bool, error) {
	s.t.Error("read the lease of a single run")
	return domain.RunLeaseRecord{}, false, nil
}

func TestV2AdminRunsCountsAllEventsOfAllRunsAtOnce(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: allRunsAtOnce{mem, t}})
	want := map[string]int{}
	for _, events := range []int{10_001, 2, 0} {
		thread, threadErr := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "ada"})
		run, runErr := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: "ada", Goal: "count"})
		if err := errors.Join(threadErr, runErr); err != nil {
			t.Fatal(err)
		}
		for range events {
			if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{RunID: run.RunID, EventKind: domain.EventMessageDelta}); err != nil {
				t.Fatal(err)
			}
		}
		want[run.RunID] = events
	}

	var answer adminRunListResponse
	getJSON(t, router, "/v2/admin/runs", &answer)
	got := map[string]int{}
	for _, run := range answer.Runs {
		got[run.RunID] = run.EventCount
	}
	if !maps.Equal(got, want) {
		t.Errorf("events of the runs = %v, want %v", got, want)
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
