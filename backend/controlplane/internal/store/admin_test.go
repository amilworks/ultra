package store

import (
	"cmp"
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// adminTestStore is a store with the counts of the admin screens and all it takes to fill it.
type adminTestStore interface {
	CreateUser(context.Context, domain.CreateUserInput) (domain.UserAccount, error)
	CreateThread(context.Context, domain.CreateThreadInput) (domain.ThreadRecord, error)
	AppendThreadMessage(context.Context, domain.ThreadMessage) (domain.ThreadMessage, error)
	CreateRun(context.Context, domain.CreateRunInput) (domain.RunRecord, error)
	UpdateRunStatus(ctx context.Context, runID string, status domain.RunStatus, responseText, runError string) (domain.RunRecord, error)
	AppendRunEvent(context.Context, domain.AppendRunEventInput) (domain.RunEventRecord, error)
	CreateArtifact(context.Context, domain.CreateArtifactInput) (domain.ArtifactRecord, error)
	RecordRunTokenUsage(context.Context, domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error)
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)

	ListRuns(context.Context, domain.RunListInput) ([]domain.RunRecord, error)
	AdminUserMessageStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserMessageStats, error)
	AdminUserEventStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserEventStats, error)
	AdminResourceStats(context.Context) (domain.AdminResourceStats, error)
	AdminUploadsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourCount, error)
	AdminToolUsage(ctx context.Context, since time.Time) ([]domain.AdminToolUsage, error)
	AdminMetrics(context.Context, domain.AdminMetricsParams) (domain.AdminMetrics, error)
}

func TestAdminStatsAreTheSameInBothStores(t *testing.T) {
	t.Run("memory", func(t *testing.T) {
		mem := NewMemoryStore()
		testAdminStats(t, mem, func(userID string, at time.Time) {
			user := mem.users[userID]
			user.CreatedAt = at
			mem.users[userID] = user
		}, func(runID string, at time.Time) {
			run := mem.runs[runID]
			run.CreatedAt = at
			mem.runs[runID] = run
		})
	})
	t.Run("postgres", func(t *testing.T) {
		ctx, db := freshPostgresDatabase(t)
		if err := ApplyPostgresSchema(ctx, db); err != nil {
			t.Fatal(err)
		}
		setCreated := func(query string) func(string, time.Time) {
			return func(id string, at time.Time) {
				if _, err := db.Exec(ctx, query, id, at); err != nil {
					t.Fatal(err)
				}
			}
		}
		testAdminStats(t, NewPostgresStore(db),
			setCreated(`UPDATE control_users SET created_at = $2 WHERE user_id = $1`),
			setCreated(`UPDATE control_runs SET created_at = $2 WHERE run_id = $1`))
	})
}

func testAdminStats(t *testing.T, store adminTestStore, setUserCreated, setRunCreated func(id string, at time.Time)) {
	ctx := context.Background()
	at := func(month time.Month, day, hour int) time.Time {
		return time.Date(2026, month, day, hour, 0, 0, 0, time.UTC)
	}
	now := at(time.June, 24, 12) // a Wednesday
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}

	threads := map[string]string{}
	for user, signedUp := range map[string]time.Time{
		"ada": at(time.June, 2, 9),
		"ben": at(time.June, 16, 9),
		"cyd": at(time.June, 23, 9), // and wrote a week before
		"dan": at(time.January, 2, 9),
	} {
		_, err := store.CreateUser(ctx, domain.CreateUserInput{UserID: user})
		must(err)
		setUserCreated(user, signedUp)
		thread, err := store.CreateThread(ctx, domain.CreateThreadInput{UserID: user})
		must(err)
		threads[user] = thread.ThreadID
	}
	for _, message := range []struct {
		user, role string
		at         time.Time
	}{
		{"ada", "user", at(time.June, 10, 9)},
		{"ada", "assistant", at(time.June, 10, 10)},
		{"ben", "user", at(time.June, 24, 9)},
		{"cyd", "user", at(time.June, 16, 9)},
		{"dan", "user", at(time.June, 16, 9)},
		{"dan", "assistant", at(time.June, 16, 10)},
		{"dan", "user", at(time.May, 10, 9)},
	} {
		_, err := store.AppendThreadMessage(ctx, domain.ThreadMessage{
			ThreadID: threads[message.user], Role: message.role, Content: "text", CreatedAt: message.at,
		})
		must(err)
	}
	for _, seed := range []struct {
		user     string
		at       time.Time
		status   domain.RunStatus
		artifact bool
		tools    []string
		model    string
		tokens   int64
	}{
		{"ada", at(time.June, 3, 9), domain.RunStatusSucceeded, true, []string{"python"}, "large", 60},
		{"ada", at(time.June, 24, 9), domain.RunStatusSucceeded, true, []string{"execute", "execute", "python"}, "large", 120},
		{"ben", at(time.June, 17, 9), domain.RunStatusFailed, true, nil, "small", 15},
		{"ben", at(time.June, 24, 9), domain.RunStatusSucceeded, true, []string{"python"}, "", 0},
		{"dan", at(time.June, 10, 9), domain.RunStatusSucceeded, false, nil, "", 0},
		{"dan", at(time.June, 20, 9), domain.RunStatusFailed, false, []string{"python"}, "", 0},
		{"dan", at(time.January, 15, 9), domain.RunStatusSucceeded, true, []string{"archive"}, "large", 900},
	} {
		run, err := store.CreateRun(ctx, domain.CreateRunInput{ThreadID: threads[seed.user], UserID: seed.user, Goal: "count"})
		must(err)
		setRunCreated(run.RunID, seed.at)
		for _, tool := range seed.tools {
			for _, kind := range []string{"tool_call.started", "tool_call.completed"} {
				_, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
					RunID: run.RunID, ThreadID: run.ThreadID, EventKind: kind, TS: seed.at, Payload: domain.JSONMap{"tool_name": tool},
				})
				must(err)
			}
		}
		if seed.artifact {
			_, err := store.CreateArtifact(ctx, domain.CreateArtifactInput{RunID: run.RunID, ThreadID: run.ThreadID, Kind: "file", Path: "out.txt"})
			must(err)
			_, err = store.AppendRunEvent(ctx, domain.AppendRunEventInput{RunID: run.RunID, ThreadID: run.ThreadID, EventKind: "artifact.created", TS: seed.at})
			must(err)
		}
		if seed.tokens > 0 {
			_, _, err := store.RecordRunTokenUsage(ctx, domain.RecordRunTokenUsageInput{
				RunID: run.RunID, UsageEventID: "usage", UserID: seed.user, Model: seed.model,
				InputTokens: seed.tokens - 5, OutputTokens: 5, TotalTokens: seed.tokens, OccurredAt: seed.at,
			})
			must(err)
		}
		_, err = store.UpdateRunStatus(ctx, run.RunID, seed.status, "", "")
		must(err)
	}
	for _, resource := range []domain.UpsertResourceInput{
		{ResourceID: "a", OwnerUserID: "ada", OwnerOrgID: "lab", ProjectID: "cells", SizeBytes: 1000, CreatedAt: at(time.June, 24, 9)},
		{ResourceID: "b", OwnerUserID: "ada", SizeBytes: 2000, CreatedAt: at(time.June, 2, 9)},
		{ResourceID: "c", OwnerUserID: "ben", OwnerOrgID: "lab", SizeBytes: 4000, CreatedAt: at(time.June, 24, 9).Add(59 * time.Minute)},
		{ResourceID: "d", OwnerUserID: "ben", OwnerOrgID: "lab", SizeBytes: 8000, CreatedAt: at(time.June, 24, 11), Status: "deleted"},
	} {
		resource.OriginalName = resource.ResourceID + ".tif"
		_, err := store.UpsertResource(ctx, resource)
		must(err)
	}

	check := func(what string, got any, err error, want any) {
		t.Helper()
		must(err)
		gotJSON, err := json.MarshalIndent(got, "", " ")
		must(err)
		wantJSON, err := json.MarshalIndent(want, "", " ")
		must(err)
		if string(gotJSON) != string(wantJSON) {
			t.Errorf("%s = %s\nwant %s", what, gotJSON, wantJSON)
		}
	}
	since24h, since7d, since30d := now.AddDate(0, 0, -1), now.AddDate(0, 0, -7), now.AddDate(0, 0, -30)

	messages, err := store.AdminUserMessageStats(ctx, since24h, since7d, since30d)
	slices.SortFunc(messages, func(a, b domain.AdminUserMessageStats) int { return cmp.Compare(a.UserID, b.UserID) })
	month := domain.AdminWindowCounts{Total: 1, Last30d: 1}
	day := domain.AdminWindowCounts{Total: 1, Last24h: 1, Last7d: 1, Last30d: 1}
	check("messages", messages, err, []domain.AdminUserMessageStats{
		{UserID: "ada", Messages: domain.AdminWindowCounts{Total: 2, Last30d: 2}, UserMessages: month, AssistantMessages: month},
		{UserID: "ben", Messages: day, UserMessages: day},
		{UserID: "cyd", Messages: month, UserMessages: month},
		{UserID: "dan", Messages: domain.AdminWindowCounts{Total: 3, Last30d: 2}, UserMessages: domain.AdminWindowCounts{Total: 2, Last30d: 1}, AssistantMessages: month},
	})

	events, err := store.AdminUserEventStats(ctx, since24h, since7d, since30d)
	slices.SortFunc(events, func(a, b domain.AdminUserEventStats) int { return cmp.Compare(a.UserID, b.UserID) })
	check("events", events, err, []domain.AdminUserEventStats{
		{UserID: "ada", ToolCalls: domain.AdminWindowCounts{Total: 4, Last24h: 3, Last7d: 3, Last30d: 4}, Artifacts: domain.AdminWindowCounts{Total: 2, Last24h: 1, Last7d: 1, Last30d: 2}},
		{UserID: "ben", ToolCalls: day, Artifacts: domain.AdminWindowCounts{Total: 2, Last24h: 1, Last7d: 1, Last30d: 2}},
		{UserID: "dan", ToolCalls: domain.AdminWindowCounts{Total: 2, Last7d: 1, Last30d: 1}, Artifacts: domain.AdminWindowCounts{Total: 1}},
	})

	tools, err := store.AdminToolUsage(ctx, since7d)
	check("tools", tools, err, []domain.AdminToolUsage{
		{ToolName: "python", Runs: 3, Succeeded: 2, Failed: 1},
		{ToolName: "execute", Runs: 1, Succeeded: 1},
	})

	resources, err := store.AdminResourceStats(ctx)
	slices.SortFunc(resources.Users, func(a, b domain.AdminResourceOwnerStats) int { return cmp.Compare(a.Owner, b.Owner) })
	check("resources", resources, err, domain.AdminResourceStats{
		ActiveResources: 3, SoftDeletedResources: 1, ActiveBytes: 7000,
		Users:    []domain.AdminResourceOwnerStats{{Owner: "ada", Uploads: 2, StorageBytes: 3000}, {Owner: "ben", Uploads: 1, StorageBytes: 4000}},
		Orgs:     []domain.AdminResourceOwnerStats{{Owner: "lab", Uploads: 2, StorageBytes: 5000}},
		Projects: []domain.AdminResourceOwnerStats{{Owner: "cells", Uploads: 1, StorageBytes: 1000}},
	})

	uploads, err := store.AdminUploadsByHour(ctx, now.Add(-23*time.Hour))
	check("uploads by hour", uploads, err, []domain.AdminHourCount{{Hour: at(time.June, 24, 9), Count: 2}, {Hour: at(time.June, 24, 11), Count: 1}})

	metrics, err := store.AdminMetrics(ctx, domain.AdminMetricsParams{
		Now: now, RangeStart: now.AddDate(0, 0, -90), CohortMaxPeriods: 4, ActivationWindowDays: 7,
		PowerUserWindowDays: 28, PowerUserThreshold: 3, CostSince: now.AddDate(0, 0, -10),
	})
	june := func(day int) time.Time { return at(time.June, day, 0) }
	check("metrics", metrics, err, domain.AdminMetrics{
		NorthStar: domain.AdminNorthStar{Weekly: []domain.AdminWeekPoint{{WeekStart: june(1), Value: 1}, {WeekStart: june(22), Value: 2}}},
		WAU:       3, MAU: 4, NewUsers: 3,
		ActivationActivated: 1, ActivationCohort: 2, ActivationWindowDays: 7,
		RetentionCohorts: []domain.AdminRetentionCohort{
			{CohortStart: june(1), Size: 1, Retained: []int{1, 1, 0, 1}},
			{CohortStart: june(15), Size: 1, Retained: []int{1, 1, 0, 0}},
			{CohortStart: june(22), Size: 1, Retained: []int{0, 0, 0, 0}},
		},
		PowerUserCurve: powerUserCurve(28, 3, map[int]int{1: 1, 2: 1, 3: 2}),
		Funnel:         activationFunnel(3, 2, 2, 2),
		UsefulRuns:     3, TotalRuns: 6,
		TokensByModel: []domain.AdminModelTokens{
			{Model: "large", InputTokens: 170, OutputTokens: 10, TotalTokens: 180, Runs: 2},
			{Model: "small", InputTokens: 10, OutputTokens: 5, TotalTokens: 15, Runs: 1},
		},
		TokensDaily: []domain.AdminDayModelTokens{
			{Day: june(17), Model: "small", InputTokens: 10, OutputTokens: 5, TotalTokens: 15},
			{Day: june(24), Model: "large", InputTokens: 115, OutputTokens: 5, TotalTokens: 120},
		},
	})
}

func TestListRunsLooksForTheUserAndTheTextInAllRuns(t *testing.T) {
	test := func(t *testing.T, store adminTestStore) {
		ctx := context.Background()
		start := func(user, goal string) domain.RunRecord {
			thread, err := store.CreateThread(ctx, domain.CreateThreadInput{UserID: user})
			if err != nil {
				t.Fatal(err)
			}
			run, err := store.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: user, Goal: goal})
			if err != nil {
				t.Fatal(err)
			}
			return run
		}
		oldest := start("ada", "Count 100% of the Cells")
		start("ben", "Count some")
		start("ben", "Count others")

		for _, input := range []domain.RunListInput{
			{UserID: "ada", Limit: 1},
			{Query: "100% OF the cells", Limit: 1},
			{Query: strings.ToUpper(oldest.RunID), Limit: 1},
			{UserID: "ada", Status: string(oldest.Status), Query: "count", Limit: 1},
		} {
			runs, err := store.ListRuns(ctx, input)
			if err != nil || len(runs) != 1 || runs[0].RunID != oldest.RunID {
				t.Errorf("ListRuns(%+v) = %+v, %v, want only %s", input, runs, err, oldest.RunID)
			}
		}
		for _, input := range []domain.RunListInput{
			{UserID: "ada", Query: "some"},
			{UserID: "ada", Status: string(domain.RunStatusFailed)},
			{Query: "100_ of"},
			{UserID: "ben", Offset: 2},
		} {
			if runs, err := store.ListRuns(ctx, input); err != nil || len(runs) != 0 {
				t.Errorf("ListRuns(%+v) = %+v, %v, want none", input, runs, err)
			}
		}
	}
	t.Run("memory", func(t *testing.T) { test(t, NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		ctx, db := freshPostgresDatabase(t)
		if err := ApplyPostgresSchema(ctx, db); err != nil {
			t.Fatal(err)
		}
		test(t, NewPostgresStore(db))
	})
}
