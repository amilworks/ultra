package httpapi

import (
	"cmp"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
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
