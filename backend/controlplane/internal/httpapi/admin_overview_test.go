package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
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
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type fakeQueueDiagnosticsProvider struct {
	diagnostics eventbus.QueueDiagnostics
	err         error
}

func (p fakeQueueDiagnosticsProvider) QueueDiagnostics(context.Context) (eventbus.QueueDiagnostics, error) {
	return p.diagnostics, p.err
}

type fakeDatabaseDiagnosticsProvider struct {
	diagnostics adminDatabaseDiagnostics
	err         error
}

func (p fakeDatabaseDiagnosticsProvider) DatabaseDiagnostics(context.Context, int) (adminDatabaseDiagnostics, error) {
	return p.diagnostics, p.err
}

func TestV2AdminAndTrainingReadEndpointsAreOwnedByGo(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "admin",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "inspect me",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusFailed, "", "synthetic failure"); err != nil {
		t.Fatalf("UpdateRunStatus: %v", err)
	}

	cases := []struct {
		path       string
		wantKeys   []string
		statusCode int
	}{
		{path: "/v2/admin/overview", wantKeys: []string{"generated_at", "runtime", "kpis", "recent_issues"}, statusCode: http.StatusOK},
		{path: "/v2/admin/orgs", wantKeys: []string{"count", "organizations"}, statusCode: http.StatusOK},
		{path: "/v2/admin/users", wantKeys: []string{"count", "users"}, statusCode: http.StatusOK},
		{path: "/v2/admin/runs?status=failed", wantKeys: []string{"count", "runs"}, statusCode: http.StatusOK},
		{path: "/v2/admin/issues", wantKeys: []string{"count", "issues"}, statusCode: http.StatusOK},
		{path: "/v2/training/models", wantKeys: []string{"count", "models"}, statusCode: http.StatusOK},
		{path: "/v2/training/models/yolov5_rarespot/status", wantKeys: []string{"dataset_name", "model_health", "retrain_gate_reasons"}, statusCode: http.StatusOK},
		{path: "/v2/training/models/yolov5_rarespot/retrain-requests", wantKeys: []string{"count", "requests"}, statusCode: http.StatusOK},
		{path: "/v2/training/domains", wantKeys: []string{"count", "domains"}, statusCode: http.StatusOK},
		{path: "/v2/training/domains/prairie/lineages", wantKeys: []string{"count", "lineages"}, statusCode: http.StatusOK},
		{path: "/v2/training/lineages/prairie-default/versions", wantKeys: []string{"count", "versions"}, statusCode: http.StatusOK},
	}
	for _, tc := range cases {
		req := httptest.NewRequest(http.MethodGet, tc.path, nil)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != tc.statusCode {
			t.Fatalf("%s status = %d body=%s", tc.path, rec.Code, rec.Body.String())
		}
		var payload map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
			t.Fatalf("%s decode: %v body=%s", tc.path, err, rec.Body.String())
		}
		for _, key := range tc.wantKeys {
			if _, ok := payload[key]; !ok {
				t.Fatalf("%s missing key %q in %#v", tc.path, key, payload)
			}
		}
	}
}

func TestV2AdminOverviewIncludesRuntimeTransportSummary(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:      "test-version",
		Runs:         service,
		Store:        mem,
		ArtifactRoot: "/tmp/ultra-artifacts",
		UploadRoot:   "/tmp/ultra-uploads",
		Runtime: RuntimeSummary{
			AppVersion:        "test-version",
			StoreBackend:      "memory",
			DispatchMode:      "nats_jetstream",
			JobTransport:      "nats_jetstream",
			EventTransport:    "nats_jetstream_to_local_fanout",
			NATSConfigured:    true,
			NATSStream:        "ULTRA_RUNS",
			NATSJobsSubject:   "ultra.runs.jobs",
			NATSEventsSubject: "ultra.runs.events",
			NATSCancelSubject: "ultra.runs.cancel",
			NATSEventConsumer: "ultra-control-event-ingest",
			ArtifactRoot:      "/tmp/ultra-artifacts",
			UploadRoot:        "/tmp/ultra-uploads",
		},
		QueueDiagnostics: fakeQueueDiagnosticsProvider{
			diagnostics: eventbus.QueueDiagnostics{
				Available:      true,
				Mode:           "nats_jetstream",
				Stream:         "ULTRA_RUNS",
				StreamSubjects: []string{"ultra.runs.jobs", "ultra.runs.events", "ultra.runs.cancel"},
				StreamMessages: 42,
				StreamBytes:    4096,
				FirstSequence:  10,
				LastSequence:   52,
				ConsumerCount:  2,
				Consumers: []eventbus.QueueConsumerDiagnostics{{
					Name:                "ultra-deepagents-worker",
					Role:                "deepagents",
					Subject:             "ultra.runs.jobs",
					Active:              true,
					AckWaitSeconds:      600,
					MaxDeliver:          5,
					PendingMessages:     3,
					InFlightMessages:    1,
					RedeliveredMessages: 2,
					WaitingPullRequests: 1,
				}},
			},
		},
	})

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Runtime RuntimeSummary        `json:"runtime"`
		Queue   adminQueueDiagnostics `json:"queue"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	runtime := payload.Runtime
	if runtime.DispatchMode != "nats_jetstream" || runtime.JobTransport != "nats_jetstream" {
		t.Fatalf("runtime transport = %+v, want nats dispatch/job transport", runtime)
	}
	if !runtime.NATSConfigured || runtime.NATSStream != "ULTRA_RUNS" || runtime.NATSJobsSubject != "ultra.runs.jobs" {
		t.Fatalf("nats runtime fields = %+v, want configured subjects", runtime)
	}
	if runtime.ArtifactRoot == "" || runtime.UploadRoot == "" {
		t.Fatalf("runtime roots = %+v, want artifact/upload roots for operator diagnostics", runtime)
	}
	if !payload.Queue.Available || payload.Queue.Stream != "ULTRA_RUNS" || payload.Queue.StreamMessages != 42 {
		t.Fatalf("queue diagnostics = %+v, want stream health", payload.Queue)
	}
	if len(payload.Queue.Consumers) != 1 {
		t.Fatalf("queue consumers = %+v, want one worker consumer", payload.Queue.Consumers)
	}
	consumer := payload.Queue.Consumers[0]
	if consumer.Name != "ultra-deepagents-worker" || consumer.PendingMessages != 3 || consumer.InFlightMessages != 1 || consumer.RedeliveredMessages != 2 {
		t.Fatalf("consumer diagnostics = %+v, want pending/in-flight/redelivery counts", consumer)
	}
}

func TestV2AdminOverviewIncludesDatabaseDiagnostics(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    service,
		Store:   mem,
		Runtime: RuntimeSummary{StoreBackend: "postgres"},
		DatabaseDiagnostics: fakeDatabaseDiagnosticsProvider{diagnostics: adminDatabaseDiagnostics{
			Available: true,
			Pool: adminDatabasePoolStats{
				MaxConns:                8,
				TotalConns:              6,
				AcquiredConns:           4,
				IdleConns:               2,
				AcquireCount:            120,
				EmptyAcquireCount:       12,
				CanceledAcquireCount:    1,
				AcquireDurationSeconds:  3.5,
				EmptyAcquireWaitSeconds: 0.8,
				Saturation:              0.5,
				WaitRatio:               0.1,
			},
			TopQueries: []adminDatabaseQueryStats{{
				QueryID:           "42",
				Calls:             17,
				MeanExecMs:        1.25,
				TotalExecMs:       21.25,
				Rows:              8500,
				SharedBlocksHit:   96,
				SharedBlocksRead:  4,
				TempBlocksWritten: 0,
				Query:             "SELECT * FROM control_run_events WHERE run_id = $1",
			}},
		}},
	})

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Database adminDatabaseDiagnostics `json:"database"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	if !payload.Database.Available {
		t.Fatalf("database diagnostics unavailable: %+v", payload.Database)
	}
	if payload.Database.Pool.MaxConns != 8 || payload.Database.Pool.AcquiredConns != 4 || payload.Database.Pool.WaitRatio != 0.1 {
		t.Fatalf("database pool stats = %+v, want saturation/wait counters", payload.Database.Pool)
	}
	if len(payload.Database.TopQueries) != 1 || payload.Database.TopQueries[0].QueryID != "42" || payload.Database.TopQueries[0].MeanExecMs != 1.25 {
		t.Fatalf("database top queries = %+v, want pg_stat_statements sample", payload.Database.TopQueries)
	}
}

func TestAdminDatabaseDiagnosticsUnavailableWithoutProvider(t *testing.T) {
	t.Parallel()

	got := (ServerDeps{}).adminDatabaseDiagnostics(context.Background())
	if got.Available {
		t.Fatalf("database diagnostics available = true without provider: %+v", got)
	}
	if got.Pool.MaxConns != 0 || len(got.TopQueries) != 0 {
		t.Fatalf("empty database diagnostics = %+v, want no fabricated stats", got)
	}
}

func TestV2AdminOverviewIncludesUploadSessionMetrics(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    runcontrol.NewService(mem, bus),
		Store:   mem,
		Bus:     bus,
	})

	for _, input := range []domain.CreateUploadSessionInput{
		{
			SessionID:      "upload_session_active",
			OwnerUserID:    "lab-user",
			OwnerOrgID:     "org-lab",
			Status:         "active",
			TotalBytes:     1000,
			BytesReceived:  512,
			BytesVerified:  256,
			BytesCommitted: 0,
		},
		{
			SessionID:      "upload_session_paused",
			OwnerUserID:    "lab-user",
			OwnerOrgID:     "org-lab",
			Status:         "paused",
			TotalBytes:     2000,
			BytesReceived:  1000,
			BytesVerified:  1000,
			BytesCommitted: 0,
		},
		{
			SessionID:     "upload_session_canceled",
			OwnerUserID:   "lab-user",
			OwnerOrgID:    "org-lab",
			Status:        "canceled",
			TotalBytes:    300,
			BytesReceived: 100,
		},
		{
			SessionID:      "upload_session_completed",
			OwnerUserID:    "lab-user",
			OwnerOrgID:     "org-lab",
			Status:         "completed",
			TotalBytes:     700,
			BytesReceived:  700,
			BytesVerified:  700,
			BytesCommitted: 700,
		},
		{
			SessionID:     "upload_session_failed",
			OwnerUserID:   "lab-user",
			OwnerOrgID:    "org-lab",
			Status:        "failed",
			TotalBytes:    400,
			BytesReceived: 128,
		},
	} {
		if _, err := mem.CreateUploadSession(ctx, input); err != nil {
			t.Fatalf("CreateUploadSession(%s): %v", input.SessionID, err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", rec.Code, rec.Body.String())
	}

	var payload struct {
		UploadSessions struct {
			Total          int   `json:"total"`
			Active         int   `json:"active"`
			Paused         int   `json:"paused"`
			Completed      int   `json:"completed"`
			Failed         int   `json:"failed"`
			Canceled       int   `json:"canceled"`
			Other          int   `json:"other"`
			BytesTotal     int64 `json:"bytes_total"`
			BytesReceived  int64 `json:"bytes_received"`
			BytesVerified  int64 `json:"bytes_verified"`
			BytesCommitted int64 `json:"bytes_committed"`
		} `json:"upload_sessions"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	metrics := payload.UploadSessions
	if metrics.Total != 5 || metrics.Active != 1 || metrics.Paused != 1 || metrics.Completed != 1 || metrics.Failed != 1 || metrics.Canceled != 1 || metrics.Other != 0 {
		t.Fatalf("upload session counts = %+v, want one session in each lifecycle state", metrics)
	}
	if metrics.BytesTotal != 4400 || metrics.BytesReceived != 2440 || metrics.BytesVerified != 1956 || metrics.BytesCommitted != 700 {
		t.Fatalf("upload session bytes = %+v, want summed total/received/verified/committed bytes", metrics)
	}
}

func TestV2AdminOverviewIncludesPeriodizedActivityMetrics(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	now := domain.Now()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    runcontrol.NewService(mem, bus),
		Store:   mem,
		Bus:     bus,
	})

	threadOne, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "user-lab-1", Title: "first lab thread"})
	if err != nil {
		t.Fatalf("CreateThread one: %v", err)
	}
	threadTwo, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "user-lab-2", Title: "second lab thread"})
	if err != nil {
		t.Fatalf("CreateThread two: %v", err)
	}
	for _, message := range []domain.ThreadMessage{
		{ThreadID: threadOne.ThreadID, Role: "user", Content: "daily prompt", CreatedAt: now.Add(-2 * time.Hour)},
		{ThreadID: threadOne.ThreadID, Role: "assistant", Content: "daily answer", CreatedAt: now.Add(-90 * time.Minute)},
		{ThreadID: threadTwo.ThreadID, Role: "user", Content: "daily second user", CreatedAt: now.Add(-30 * time.Minute)},
		{ThreadID: threadOne.ThreadID, Role: "user", Content: "weekly prompt", CreatedAt: now.Add(-3 * 24 * time.Hour)},
		{ThreadID: threadOne.ThreadID, Role: "user", Content: "monthly prompt", CreatedAt: now.Add(-20 * 24 * time.Hour)},
		{ThreadID: threadOne.ThreadID, Role: "user", Content: "older prompt", CreatedAt: now.Add(-45 * 24 * time.Hour)},
	} {
		if _, err := mem.AppendThreadMessage(ctx, message); err != nil {
			t.Fatalf("AppendThreadMessage: %v", err)
		}
	}

	run, err := mem.CreateRun(ctx, domain.CreateRunInput{
		ThreadID: threadOne.ThreadID,
		UserID:   "user-lab-1",
		Goal:     "tool metric run",
		Metadata: domain.JSONMap{"selected_tool_names": []string{"execute"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	for _, event := range []domain.AppendRunEventInput{
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "tool_call.started", TS: now.Add(-2 * time.Hour), Payload: domain.JSONMap{"tool_name": "execute"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "tool_call.completed", TS: now.Add(-119 * time.Minute), Payload: domain.JSONMap{"tool_name": "execute"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "tool_call.started", TS: now.Add(-3 * 24 * time.Hour), Payload: domain.JSONMap{"tool_name": "python"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "tool_call.started", TS: now.Add(-20 * 24 * time.Hour), Payload: domain.JSONMap{"tool_name": "rarespot"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "tool_call.started", TS: now.Add(-45 * 24 * time.Hour), Payload: domain.JSONMap{"tool_name": "archive"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "artifact.created", TS: now.Add(-2 * time.Hour), Payload: domain.JSONMap{"artifact_id": "artifact-daily"}},
		{RunID: run.RunID, ThreadID: threadOne.ThreadID, EventKind: "artifact.created", TS: now.Add(-20 * 24 * time.Hour), Payload: domain.JSONMap{"artifact_id": "artifact-monthly"}},
	} {
		if _, err := mem.AppendRunEvent(ctx, event); err != nil {
			t.Fatalf("AppendRunEvent: %v", err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Activity []struct {
			Label             string `json:"label"`
			Window            string `json:"window"`
			Messages          int    `json:"messages"`
			UserMessages      int    `json:"user_messages"`
			AssistantMessages int    `json:"assistant_messages"`
			ToolCalls         int    `json:"tool_calls"`
			ActiveUsers       int    `json:"active_users"`
			Runs              int    `json:"runs"`
			Artifacts         int    `json:"artifacts"`
		} `json:"activity"`
		ToolUsage7d []adminToolUsageRecord `json:"tool_usage_7d"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	activity := map[string]struct {
		Label             string `json:"label"`
		Window            string `json:"window"`
		Messages          int    `json:"messages"`
		UserMessages      int    `json:"user_messages"`
		AssistantMessages int    `json:"assistant_messages"`
		ToolCalls         int    `json:"tool_calls"`
		ActiveUsers       int    `json:"active_users"`
		Runs              int    `json:"runs"`
		Artifacts         int    `json:"artifacts"`
	}{}
	for _, period := range payload.Activity {
		activity[period.Label] = period
	}
	for _, label := range []string{"Daily", "Weekly", "Monthly", "Total"} {
		if _, ok := activity[label]; !ok {
			t.Fatalf("activity labels = %+v, want %s period", payload.Activity, label)
		}
	}
	if daily := activity["Daily"]; daily.Window != "24h" || daily.Messages != 3 || daily.UserMessages != 2 || daily.AssistantMessages != 1 || daily.ToolCalls != 1 || daily.ActiveUsers != 2 || daily.Artifacts != 1 {
		t.Fatalf("daily activity = %+v, want 3 messages, 1 tool call, 2 active users, 1 artifact", daily)
	}
	if weekly := activity["Weekly"]; weekly.Window != "7d" || weekly.Messages != 4 || weekly.ToolCalls != 2 || weekly.ActiveUsers != 2 || weekly.Artifacts != 1 {
		t.Fatalf("weekly activity = %+v, want cumulative 7d metrics", weekly)
	}
	if monthly := activity["Monthly"]; monthly.Window != "30d" || monthly.Messages != 5 || monthly.ToolCalls != 3 || monthly.ActiveUsers != 2 || monthly.Artifacts != 2 {
		t.Fatalf("monthly activity = %+v, want cumulative 30d metrics", monthly)
	}
	if total := activity["Total"]; total.Window != "all" || total.Messages != 6 || total.ToolCalls != 4 || total.ActiveUsers != 2 || total.Artifacts != 2 {
		t.Fatalf("total activity = %+v, want all-time metrics", total)
	}
	if want := []adminToolUsageRecord{{ToolName: "execute", Count: 1}, {ToolName: "python", Count: 1}}; !slices.Equal(payload.ToolUsage7d, want) {
		t.Fatalf("tool usage = %+v, want the tools called in the last 7 days %+v", payload.ToolUsage7d, want)
	}
}

func TestV2WorkerHeartbeatFeedsAdminOverview(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    service,
		Store:   mem,
		Bus:     bus,
	})

	body := `{
		"worker_id":"deepagents-worker-a",
		"worker_kind":"deepagents",
		"status":"busy",
		"current_run_id":"run_123",
		"hostname":"host-a",
		"version":"worker-test-version",
		"metadata":{"active_tasks":1}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v2/workers/heartbeat", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("worker heartbeat status = %d body=%s", rec.Code, rec.Body.String())
	}
	var heartbeat domain.WorkerHeartbeatRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &heartbeat); err != nil {
		t.Fatalf("decode heartbeat: %v", err)
	}
	if heartbeat.WorkerID != "deepagents-worker-a" || heartbeat.Status != "busy" || heartbeat.CurrentRunID != "run_123" {
		t.Fatalf("heartbeat response = %+v, want busy worker", heartbeat)
	}

	overviewReq := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	overviewRec := httptest.NewRecorder()
	router.ServeHTTP(overviewRec, overviewReq)
	if overviewRec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", overviewRec.Code, overviewRec.Body.String())
	}
	var overview struct {
		Workers []adminWorkerRecord `json:"workers"`
	}
	if err := json.Unmarshal(overviewRec.Body.Bytes(), &overview); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	if len(overview.Workers) != 1 {
		t.Fatalf("workers = %+v, want one worker", overview.Workers)
	}
	worker := overview.Workers[0]
	if worker.WorkerID != "deepagents-worker-a" || worker.WorkerKind != "deepagents" || !worker.Active || worker.Stale {
		t.Fatalf("admin worker = %+v, want active deepagents worker", worker)
	}
	if worker.CurrentRunID == nil || *worker.CurrentRunID != "run_123" {
		t.Fatalf("admin worker current_run_id = %v, want run_123", worker.CurrentRunID)
	}
	if worker.HeartbeatAgeSeconds == nil || *worker.HeartbeatAgeSeconds > 5 {
		t.Fatalf("heartbeat age = %v, want fresh worker heartbeat", worker.HeartbeatAgeSeconds)
	}
}

func TestV2AdminSurfacesStaleRunningRunSignals(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "stale admin",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long autonomous run",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusRunning, "", ""); err != nil {
		t.Fatalf("UpdateRunStatus: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_stale_tool",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "tool_call.started",
		TS:        domain.Now().Add(-24 * time.Minute),
		Payload:   domain.JSONMap{"tool_name": "execute"},
	}); err != nil {
		t.Fatalf("AppendRunEvent tool: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_stale_delta",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "message.delta",
		TS:        domain.Now().Add(-23 * time.Minute),
		Payload:   domain.JSONMap{"delta": "working"},
	}); err != nil {
		t.Fatalf("AppendRunEvent delta: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_stale_artifact",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		TS:        domain.Now().Add(-22 * time.Minute),
		Payload:   domain.JSONMap{"artifact_id": "artifact-1"},
	}); err != nil {
		t.Fatalf("AppendRunEvent artifact: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_stale_heartbeat",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.heartbeat",
		TS:        domain.Now().Add(-20 * time.Minute),
		Payload:   domain.JSONMap{"stage": "silent_compute"},
	}); err != nil {
		t.Fatalf("AppendRunEvent: %v", err)
	}

	runsReq := httptest.NewRequest(http.MethodGet, "/v2/admin/runs?status=running", nil)
	runsRec := httptest.NewRecorder()
	router.ServeHTTP(runsRec, runsReq)
	if runsRec.Code != http.StatusOK {
		t.Fatalf("admin runs status = %d body=%s", runsRec.Code, runsRec.Body.String())
	}
	var runsPayload struct {
		Runs []struct {
			RunID                string   `json:"run_id"`
			Status               string   `json:"status"`
			Stale                bool     `json:"stale"`
			StaleReason          *string  `json:"stale_reason"`
			LastEventKind        *string  `json:"last_event_kind"`
			LastEventAt          *string  `json:"last_event_at"`
			LastEventSequence    *int64   `json:"last_event_sequence"`
			LastActivitySeconds  *float64 `json:"last_activity_age_seconds"`
			EventCount           int      `json:"event_count"`
			MessageDeltaCount    int      `json:"message_delta_count"`
			ToolCallCount        int      `json:"tool_call_count"`
			ArtifactCount        int      `json:"artifact_count"`
			HeartbeatCount       int      `json:"heartbeat_count"`
			LastToolName         *string  `json:"last_tool_name"`
			LastToolAt           *string  `json:"last_tool_at"`
			FirstDeltaSeconds    *float64 `json:"first_delta_latency_seconds"`
			FirstToolSeconds     *float64 `json:"first_tool_latency_seconds"`
			FirstArtifactSeconds *float64 `json:"first_artifact_latency_seconds"`
		} `json:"runs"`
	}
	if err := json.Unmarshal(runsRec.Body.Bytes(), &runsPayload); err != nil {
		t.Fatalf("decode admin runs: %v", err)
	}
	if len(runsPayload.Runs) != 1 {
		t.Fatalf("runs = %+v, want one stale running run", runsPayload.Runs)
	}
	record := runsPayload.Runs[0]
	if record.RunID != run.RunID || record.Status != "running" {
		t.Fatalf("run record = %+v, want running %s", record, run.RunID)
	}
	if !record.Stale || record.StaleReason == nil || !strings.Contains(*record.StaleReason, "No worker event") {
		t.Fatalf("stale fields = %+v, want stale worker-event reason", record)
	}
	if record.LastEventKind == nil || *record.LastEventKind != "run.heartbeat" {
		t.Fatalf("last_event_kind = %v, want run.heartbeat", record.LastEventKind)
	}
	if record.LastEventAt == nil || record.LastEventSequence == nil || *record.LastEventSequence < 1 || record.EventCount < 1 {
		t.Fatalf("event metadata = %+v, want latest event details", record)
	}
	if record.LastActivitySeconds == nil || *record.LastActivitySeconds < 600 {
		t.Fatalf("last_activity_age_seconds = %v, want stale age", record.LastActivitySeconds)
	}
	if record.MessageDeltaCount != 1 || record.ToolCallCount != 1 || record.ArtifactCount != 1 || record.HeartbeatCount != 1 {
		t.Fatalf("event counts = %+v, want one delta/tool/artifact/heartbeat", record)
	}
	if record.LastToolName == nil || *record.LastToolName != "execute" || record.LastToolAt == nil {
		t.Fatalf("last tool metadata = %+v, want execute", record)
	}
	if record.FirstDeltaSeconds == nil || record.FirstToolSeconds == nil || record.FirstArtifactSeconds == nil {
		t.Fatalf("first event latencies = %+v, want latency diagnostics", record)
	}

	issuesReq := httptest.NewRequest(http.MethodGet, "/v2/admin/issues", nil)
	issuesRec := httptest.NewRecorder()
	router.ServeHTTP(issuesRec, issuesReq)
	if issuesRec.Code != http.StatusOK {
		t.Fatalf("admin issues status = %d body=%s", issuesRec.Code, issuesRec.Body.String())
	}
	var issuesPayload struct {
		Issues []adminIssueRecord `json:"issues"`
	}
	if err := json.Unmarshal(issuesRec.Body.Bytes(), &issuesPayload); err != nil {
		t.Fatalf("decode admin issues: %v", err)
	}
	if len(issuesPayload.Issues) != 1 {
		t.Fatalf("issues = %+v, want one stalled_run issue", issuesPayload.Issues)
	}
	issue := issuesPayload.Issues[0]
	if issue.IssueType != "stalled_run" || issue.RunID != run.RunID || issue.Severity != "high" {
		t.Fatalf("issue = %+v, want high stalled_run for %s", issue, run.RunID)
	}
	if issue.Metadata["last_event_kind"] != "run.heartbeat" {
		t.Fatalf("issue metadata = %+v, want last_event_kind", issue.Metadata)
	}
}

func TestV2AdminRunsIncludeActiveRunLeaseOwnership(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-lease",
		Title:  "lease admin",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-lease",
		Goal:     "long autonomous run with a lease",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	lease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    run.RunID,
		WorkerID: "deepagents-worker-a",
		TTL:      10 * time.Minute,
		Now:      domain.Now(),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/runs?status=running", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin runs status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Runs []struct {
			RunID                      string   `json:"run_id"`
			LeaseWorkerID              *string  `json:"lease_worker_id"`
			LeaseExpiresAt             *string  `json:"lease_expires_at"`
			LeaseActive                bool     `json:"lease_active"`
			LeaseExpired               bool     `json:"lease_expired"`
			LeaseSecondsRemaining      *float64 `json:"lease_seconds_remaining"`
			LeaseLastRenewedAt         *string  `json:"lease_last_renewed_at"`
			LeaseLastRenewedAgeSeconds *float64 `json:"lease_last_renewed_age_seconds"`
		} `json:"runs"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin runs: %v", err)
	}
	if len(payload.Runs) != 1 {
		t.Fatalf("runs = %+v, want one running run", payload.Runs)
	}
	record := payload.Runs[0]
	if record.RunID != run.RunID {
		t.Fatalf("run_id = %q, want %q", record.RunID, run.RunID)
	}
	if record.LeaseWorkerID == nil || *record.LeaseWorkerID != "deepagents-worker-a" {
		t.Fatalf("lease_worker_id = %v, want worker owner", record.LeaseWorkerID)
	}
	if record.LeaseExpiresAt == nil || *record.LeaseExpiresAt != lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano) {
		t.Fatalf("lease_expires_at = %v, want %s", record.LeaseExpiresAt, lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano))
	}
	if !record.LeaseActive || record.LeaseExpired {
		t.Fatalf("lease active/expired = %t/%t, want active non-expired", record.LeaseActive, record.LeaseExpired)
	}
	if record.LeaseSecondsRemaining == nil || *record.LeaseSecondsRemaining <= 0 {
		t.Fatalf("lease_seconds_remaining = %v, want positive", record.LeaseSecondsRemaining)
	}
	if record.LeaseLastRenewedAt == nil || record.LeaseLastRenewedAgeSeconds == nil {
		t.Fatalf("lease renewal fields missing: %+v", record)
	}
}

func TestAdminMeasuresARunLeaseWithTheClockOfTheStore(t *testing.T) {
	t.Parallel()
	taken := domain.Now()
	diagnostic := diagnoseAdminRun(
		domain.RunRecord{Status: domain.RunStatusRunning, UpdatedAt: taken},
		domain.AdminRunActivity{Lease: &domain.RunLeaseRecord{Lease: domain.Lease{
			WorkerID: "worker-a", UpdatedAt: taken, LeaseExpiresAt: taken.Add(time.Hour), ReadAt: taken.Add(24 * time.Hour),
		}}},
		taken,
	)
	if diagnostic.LeaseActive || !diagnostic.LeaseExpired || *diagnostic.LeaseSecondsRemaining != 0 ||
		*diagnostic.LeaseLastRenewedAgeSeconds != 24*60*60 || diagnostic.StaleReason != "Run lease expired 23.0h ago for worker worker-a." {
		t.Fatalf("diagnostic = %+v, want a lease that ran out 23 hours ago", diagnostic)
	}
}

func TestAdminMeasuresAHeartbeatWithTheClockOfTheStore(t *testing.T) {
	t.Parallel()
	// The first two were read by a clock that is a day ahead of this host.
	tomorrow := time.Now().Add(24 * time.Hour)
	workers := adminWorkerRecords([]domain.WorkerHeartbeatRecord{
		{WorkerID: "fresh", LastHeartbeatAt: tomorrow, ReadAt: tomorrow.Add(time.Minute)},
		{WorkerID: "gone", LastHeartbeatAt: tomorrow, ReadAt: tomorrow.Add(time.Hour)},
		{WorkerID: "early", LastHeartbeatAt: tomorrow, ReadAt: time.Now()},
	})
	for i, want := range []struct {
		seconds float64
		stale   bool
	}{{60, false}, {3600, true}, {0, false}} {
		if got := workers[i]; *got.HeartbeatAgeSeconds != want.seconds || got.Stale != want.stale || got.Active == want.stale {
			t.Errorf("worker %s = %v seconds, stale %v, active %v, want %v", got.WorkerID, *got.HeartbeatAgeSeconds, got.Stale, got.Active, want)
		}
	}
}

func TestV2AdminRunsFlagExpiredRunLeaseAsStale(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-lease",
		Title:  "expired lease admin",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-lease",
		Goal:     "long autonomous run with an expired lease",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	_, err = mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    run.RunID,
		WorkerID: "deepagents-worker-expired",
		TTL:      time.Minute,
		Now:      domain.Now().Add(-10 * time.Minute),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/runs?status=running", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin runs status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Runs []struct {
			RunID                 string   `json:"run_id"`
			Stale                 bool     `json:"stale"`
			StaleReason           *string  `json:"stale_reason"`
			LeaseWorkerID         *string  `json:"lease_worker_id"`
			LeaseActive           bool     `json:"lease_active"`
			LeaseExpired          bool     `json:"lease_expired"`
			LeaseSecondsRemaining *float64 `json:"lease_seconds_remaining"`
		} `json:"runs"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin runs: %v", err)
	}
	if len(payload.Runs) != 1 {
		t.Fatalf("runs = %+v, want one running run", payload.Runs)
	}
	record := payload.Runs[0]
	if record.RunID != run.RunID {
		t.Fatalf("run_id = %q, want %q", record.RunID, run.RunID)
	}
	if record.LeaseWorkerID == nil || *record.LeaseWorkerID != "deepagents-worker-expired" {
		t.Fatalf("lease_worker_id = %v, want expired worker owner", record.LeaseWorkerID)
	}
	if record.LeaseActive || !record.LeaseExpired {
		t.Fatalf("lease active/expired = %t/%t, want expired inactive", record.LeaseActive, record.LeaseExpired)
	}
	if record.LeaseSecondsRemaining == nil || *record.LeaseSecondsRemaining != 0 {
		t.Fatalf("lease_seconds_remaining = %v, want zero for expired lease", record.LeaseSecondsRemaining)
	}
	if !record.Stale || record.StaleReason == nil || !strings.Contains(*record.StaleReason, "lease expired") {
		t.Fatalf("stale fields = %+v, want expired lease reason", record)
	}
}

func TestAdminRequeueRunPublishesRecoveryJob(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem, Bus: bus})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "requeue",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_started",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}
	drainRunEvents(bus)

	req := httptest.NewRequest(http.MethodPost, "/v2/admin/runs/"+run.RunID+"/requeue", strings.NewReader(`{"reason":"expired lease"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin requeue status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response adminRunActionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode requeue response: %v", err)
	}
	if response.RunID != run.RunID || response.Status != string(domain.RunStatusRunning) || !response.Updated {
		t.Fatalf("requeue response = %+v, want running updated response", response)
	}
	select {
	case job := <-bus.Jobs():
		if job.RunID != run.RunID || job.DispatchID == "" {
			t.Fatalf("job = %+v, want original run with fresh dispatch id", job)
		}
		if got := job.Metadata["requeue_reason"]; got != "expired lease" {
			t.Fatalf("job requeue reason = %#v, want expired lease", got)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected requeued job")
	}
	select {
	case event := <-bus.Events():
		if event.EventKind != "run.requeued" || event.RunID != run.RunID {
			t.Fatalf("event = %+v, want run.requeued", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected run.requeued fanout")
	}
}

func TestAdminResourceReconcilerDetectsUploadCatalogDrift(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	uploadRoot := t.TempDir()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       service,
		Store:      mem,
		Bus:        bus,
		UploadRoot: uploadRoot,
	})

	orphanPath := filepath.Join(uploadRoot, "file_orphan__orphan.txt")
	if err := os.WriteFile(orphanPath, []byte("orphan"), 0o644); err != nil {
		t.Fatalf("WriteFile orphan: %v", err)
	}

	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_missing",
		OriginalName: "missing.txt",
		ContentType:  "text/plain",
		StoragePath:  "file_missing__missing.txt",
		SourceType:   "upload",
		ResourceKind: "file",
		OwnerUserID:  "local-user",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource missing: %v", err)
	}

	driftPath := filepath.Join(uploadRoot, "file_drift__drift.txt")
	if err := os.WriteFile(driftPath, []byte("new-bytes"), 0o644); err != nil {
		t.Fatalf("WriteFile drift: %v", err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_drift",
		OriginalName: "drift.txt",
		ContentType:  "text/plain",
		StoragePath:  filepath.Base(driftPath),
		SourceType:   "upload",
		ResourceKind: "file",
		OwnerUserID:  "local-user",
		Status:       "active",
		SHA256:       strings.Repeat("0", 64),
	}); err != nil {
		t.Fatalf("UpsertResource drift: %v", err)
	}

	previewPath := filepath.Join(uploadRoot, "file_preview__preview.png")
	previewBytes := []byte("not-a-png")
	if err := os.WriteFile(previewPath, previewBytes, 0o644); err != nil {
		t.Fatalf("WriteFile preview: %v", err)
	}
	previewSHA, err := sha256File(previewPath)
	if err != nil {
		t.Fatalf("sha preview: %v", err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_preview",
		OriginalName: "preview.png",
		ContentType:  "image/png",
		StoragePath:  filepath.Base(previewPath),
		SourceType:   "upload",
		ResourceKind: "image",
		OwnerUserID:  "local-user",
		Status:       "active",
		SizeBytes:    int64(len(previewBytes)),
		SHA256:       previewSHA,
	}); err != nil {
		t.Fatalf("UpsertResource preview: %v", err)
	}

	response := reconcileResources(t, router)
	issueTypes := map[string]bool{}
	for _, issue := range response.Issues {
		issueTypes[issue.IssueType] = true
	}
	for _, want := range []string{"missing_catalog_row", "missing_sidecar", "missing_blob", "checksum_drift", "failed_preview"} {
		if !issueTypes[want] {
			t.Fatalf("issue types = %#v, missing %s; response=%+v", issueTypes, want, response)
		}
	}
	if response.IssueCount != len(response.Issues) || response.Summary["checksum_drift"] != 1 {
		t.Fatalf("reconcile response = %+v, want issue count and drift summary", response)
	}
}

func TestAdminResourceReconcilerChecksFoldersByTheirManifest(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})

	addFolder := func(resourceID string) string {
		t.Helper()
		storagePath := filepath.Join(resources.BundlesDir, resourceID, "scan.ome.zarr")
		manifest := filepath.Join(uploadRoot, storagePath, filepath.FromSlash(treeManifestPath))
		if err := os.MkdirAll(filepath.Dir(manifest), 0o755); err != nil {
			t.Fatalf("create folder %s: %v", resourceID, err)
		}
		if err := os.WriteFile(manifest, []byte(`{"entries":[]}`), 0o644); err != nil {
			t.Fatalf("write manifest of %s: %v", resourceID, err)
		}
		digest, err := sha256File(manifest)
		if err != nil {
			t.Fatalf("hash manifest of %s: %v", resourceID, err)
		}
		if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: "scan.ome.zarr",
			StoragePath:  storagePath,
			ResourceKind: "image",
			OwnerUserID:  "local-user",
			Status:       "active",
			SHA256:       digest,
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
		return manifest
	}
	addFolder("folder_intact")
	if err := os.WriteFile(addFolder("folder_changed"), []byte(`{"entries":[1]}`), 0o644); err != nil {
		t.Fatalf("change manifest: %v", err)
	}
	addFolder("folder_gone")
	if err := os.RemoveAll(filepath.Join(uploadRoot, resources.BundlesDir, "folder_gone")); err != nil {
		t.Fatalf("remove folder: %v", err)
	}

	issues := map[string]string{}
	for _, issue := range reconcileResources(t, router).Issues {
		issues[issue.ResourceID] += issue.IssueType
	}
	want := map[string]string{"folder_changed": "checksum_drift", "folder_gone": "missing_blob"}
	if !maps.Equal(issues, want) {
		t.Fatalf("issues = %v, want %v", issues, want)
	}
}

func TestAdminResourceReconcilerReadsTheWholeCatalog(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	const count = 10_001
	for i := range count {
		if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID:   fmt.Sprintf("file_%05d", i),
			OriginalName: "missing.txt",
			Status:       "active",
		}); err != nil {
			t.Fatalf("UpsertResource: %v", err)
		}
	}
	if got := reconcileResources(t, router).Summary["missing_blob"]; got != count {
		t.Fatalf("missing blobs = %d, want %d", got, count)
	}
}

func reconcileResources(t *testing.T, router http.Handler) resourceReconcileResponse {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v2/admin/resources/reconcile", nil)
	req.Header.Set("X-Ultra-User-Id", "local-user")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("reconcile status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response resourceReconcileResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode reconcile response: %v", err)
	}
	return response
}
