package app

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestNewAppServesHealth(t *testing.T) {
	t.Parallel()
	application, err := New(config.Config{AppVersion: "test-version"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	req := httptest.NewRequest(http.MethodGet, "/v1/health", nil)
	rec := httptest.NewRecorder()
	application.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
}

func TestAdminOverviewWorksWithoutNATS(t *testing.T) {
	t.Parallel()
	application, err := New(config.Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	rec := httptest.NewRecorder()
	application.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil))
	var overview struct {
		Queue struct {
			Available bool   `json:"available"`
			Mode      string `json:"mode"`
		} `json:"queue"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &overview); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("overview = %d %s, want 200", rec.Code, rec.Body)
	}
	if overview.Queue.Available || overview.Queue.Mode != "local_memory" {
		t.Fatalf("queue = %+v, want none, in local memory", overview.Queue)
	}
}

func TestNewRejectsProductionWithoutDurableBackends(t *testing.T) {
	t.Parallel()
	_, err := New(config.Config{Environment: "production", AppVersion: "test-version"})
	if err == nil {
		t.Fatalf("New() error = nil, want production durability validation error")
	}
}

func TestNewRejectsUnreachablePostgresBeforeServing(t *testing.T) {
	t.Parallel()

	_, err := New(config.Config{
		AppVersion:  "test-version",
		DatabaseURL: "postgresql://postgres:postgres@127.0.0.1:1/ultra?connect_timeout=1",
	})

	if err == nil {
		t.Fatalf("New() error = nil, want unreachable Postgres to fail before serving")
	}
	if !strings.Contains(strings.ToLower(err.Error()), "postgres") {
		t.Fatalf("New() error = %q, want Postgres context", err)
	}
}

func TestPostgresPoolConfigAppliesConnectionLimits(t *testing.T) {
	t.Parallel()

	poolConfig, err := postgresPoolConfig(config.Config{
		DatabaseURL:      "postgresql://postgres:postgres@127.0.0.1:55432/ultra",
		DatabaseMaxConns: 7,
		DatabaseMinConns: 2,
	})
	if err != nil {
		t.Fatalf("postgresPoolConfig: %v", err)
	}
	if poolConfig.MaxConns != 7 {
		t.Fatalf("MaxConns = %d, want 7", poolConfig.MaxConns)
	}
	if poolConfig.MinConns != 2 {
		t.Fatalf("MinConns = %d, want 2", poolConfig.MinConns)
	}
}

func TestPostgresPoolConfigRejectsMinAboveMax(t *testing.T) {
	t.Parallel()

	_, err := postgresPoolConfig(config.Config{
		DatabaseURL:      "postgresql://postgres:postgres@127.0.0.1:55432/ultra",
		DatabaseMaxConns: 4,
		DatabaseMinConns: 5,
	})
	if err == nil {
		t.Fatalf("postgresPoolConfig error = nil, want min/max validation error")
	}
}

func TestApplyStatementTimeout(t *testing.T) {
	t.Parallel()

	newPoolConfig := func(t *testing.T) *pgxpool.Config {
		t.Helper()
		pc, err := postgresPoolConfig(config.Config{
			DatabaseURL: "postgresql://postgres:postgres@127.0.0.1:55432/ultra",
		})
		if err != nil {
			t.Fatalf("postgresPoolConfig: %v", err)
		}
		return pc
	}

	// A positive timeout becomes the Postgres statement_timeout runtime param, in ms.
	pc := newPoolConfig(t)
	applyStatementTimeout(pc, 30*time.Second)
	if got := pc.ConnConfig.RuntimeParams["statement_timeout"]; got != "30000" {
		t.Fatalf("statement_timeout = %q, want %q", got, "30000")
	}

	// Disabled (0) and negative are no-ops — the param is never set, so behavior is
	// unchanged by default and migrations (which skip this helper) are never bounded.
	for _, d := range []time.Duration{0, -1 * time.Second} {
		pc := newPoolConfig(t)
		applyStatementTimeout(pc, d)
		if _, ok := pc.ConnConfig.RuntimeParams["statement_timeout"]; ok {
			t.Fatalf("statement_timeout set for timeout=%v, want unset", d)
		}
	}
}

func TestNATSBusConfigClassifiesPredecessorPending(t *testing.T) {
	t.Parallel()

	cfg := natsBusConfig(config.Config{
		NATSURL:              "nats://127.0.0.1:4222",
		NATSStream:           "ULTRA_TEST",
		NATSJobsSubject:      "ultra.test.jobs",
		NATSImageJobsSubject: "ultra.test.image.jobs",
		NATSEventsSubject:    "ultra.test.events",
		NATSCancelSubject:    "ultra.test.cancel",
		NATSEventConsumer:    "ultra-test-event-ingest",
		NATSWorkerDurable:    "ultra-test-worker",
	})

	if cfg.IngestErrorClassifier == nil {
		t.Fatal("IngestErrorClassifier is nil; predecessor-pending gaps will be retried as unknown errors")
	}
	if got := cfg.IngestErrorClassifier(runcontrol.ErrRunEventPredecessorPending); got != eventbus.IngestErrorPredecessorPending {
		t.Fatalf("predecessor-pending class = %v, want %v", got, eventbus.IngestErrorPredecessorPending)
	}
}

func TestAppStartBackfillsLegacyDeletedResourceFence(t *testing.T) {
	t.Parallel()
	uploadRoot := t.TempDir()
	application, err := New(config.Config{AppVersion: "test-version", UploadRoot: uploadRoot})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	mem, ok := application.Store.(*store.MemoryStore)
	if !ok {
		t.Fatalf("store = %T, want memory store", application.Store)
	}
	const resourceID = "file_preupgrade_deleted"
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusDeleted,
	}); err != nil {
		t.Fatalf("seed legacy deleted resource: %v", err)
	}
	if err := application.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	marker := filepath.Join(uploadRoot, ".tombstones", "deleted", resourceID)
	if info, err := os.Stat(marker); err != nil || !info.Mode().IsRegular() {
		t.Fatalf("legacy deleted marker = %v err=%v, want regular reversible fence", info, err)
	}
}

func TestAppStartRecoversExpiredRunLeases(t *testing.T) {
	t.Parallel()
	application, err := New(config.Config{
		AppVersion:                "test-version",
		RunRecoveryEnabled:        true,
		RunRecoveryInterval:       10 * time.Millisecond,
		RunRecoveryFirstPassDelay: time.Millisecond,
		RunRecoveryBatchLimit:     10,
		NATSJobsSubject:           "ultra.runs.jobs",
		NATSEventsSubject:         "ultra.runs.events",
		NATSCancelSubject:         "ultra.runs.cancel",
		NATSEventConsumer:         "ultra-control-event-ingest",
		NATSWorkerDurable:         "ultra-deepagents-worker",
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	thread, err := application.Runs.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "auto recovery",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := application.Runs.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "recover me",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "recover me"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	jobs := application.Bus.(*eventbus.MemoryBus).Jobs()
	select {
	case <-jobs:
	case <-time.After(time.Second):
		t.Fatalf("expected initial job")
	}
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	if _, err := application.Store.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    run.RunID,
		WorkerID: "worker-expired",
		TTL:      time.Minute,
		Now:      now.Add(-2 * time.Minute),
	}); err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}
	if err := application.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	select {
	case job := <-jobs:
		if job.RunID != run.RunID || job.DispatchID == "" {
			t.Fatalf("recovery job = %+v, want fresh dispatch for %s", job, run.RunID)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected recovery job")
	}
}

func TestAppStartRecoversTrainingJobs(t *testing.T) {
	t.Parallel()
	application, err := New(config.Config{
		AppVersion:                "test-version",
		RunRecoveryEnabled:        true,
		RunRecoveryInterval:       10 * time.Millisecond,
		RunRecoveryFirstPassDelay: time.Millisecond,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	jobs := application.Store.(*store.MemoryStore)
	job, err := jobs.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{ModelKey: store.TrainingSeedModelKey, JobType: "training.sync"})
	if err != nil {
		t.Fatalf("CreateTrainingJob: %v", err)
	}
	if _, _, err := jobs.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{
		JobID:    job.JobID,
		WorkerID: "worker-expired",
		TTL:      time.Minute,
		Now:      domain.Now().Add(-time.Hour),
	}); err != nil {
		t.Fatalf("AcquireTrainingJobLease: %v", err)
	}
	if err := application.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	sent := application.Bus.(*eventbus.MemoryBus).TrainingJobs
	for deadline := time.Now().Add(5 * time.Second); len(sent()) == 0 && time.Now().Before(deadline); {
		time.Sleep(time.Millisecond)
	}
	if messages := sent(); len(messages) != 1 || messages[0].JobID != job.JobID || messages[0].DispatchID == "" {
		t.Fatalf("messages = %+v, want a fresh dispatch for %s", messages, job.JobID)
	}
}

func TestSettingsThatCannotBeReadStopServeAndMigrate(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_IDLE_TIMEOUT_SECONDS", "soon")
	cfg := config.Load()
	cfg.DatabaseURL = "postgres://127.0.0.1:1/nobody_listens"

	_, serveErr := New(cfg)
	migrateErr := MigratePostgres(context.Background(), cfg)

	for command, err := range map[string]error{"serve": serveErr, "migrate": migrateErr} {
		if err == nil || !strings.Contains(err.Error(), "ULTRA_CONTROL_IDLE_TIMEOUT_SECONDS") {
			t.Errorf("%s: %v, want the name of the setting", command, err)
		}
	}
}

func TestCommandsRequireDatabaseURL(t *testing.T) {
	t.Parallel()

	err := MigratePostgres(context.Background(), config.Config{})

	if err == nil {
		t.Fatalf("MigratePostgres() error = nil, want database URL validation error")
	}
	if !strings.Contains(err.Error(), "ULTRA_CONTROL_DATABASE_URL") {
		t.Fatalf("MigratePostgres() error = %q, want database URL guidance", err)
	}
	if _, err := ScanUploads(context.Background(), config.Config{}); err == nil || !strings.Contains(err.Error(), "ULTRA_CONTROL_DATABASE_URL") {
		t.Fatalf("ScanUploads() error = %v, want database URL guidance", err)
	}
}

func TestMigratePostgresRejectsUnreachablePostgres(t *testing.T) {
	t.Parallel()

	err := MigratePostgres(context.Background(), config.Config{
		DatabaseURL: "postgresql://postgres:postgres@127.0.0.1:1/ultra?connect_timeout=1",
	})

	if err == nil {
		t.Fatalf("MigratePostgres() error = nil, want unreachable Postgres to fail")
	}
	if !strings.Contains(strings.ToLower(err.Error()), "postgres") {
		t.Fatalf("MigratePostgres() error = %q, want Postgres context", err)
	}
}

// Production migrations run with the single serving role and must not impose
// any additional role/URL topology requirement.
func TestMigratePostgresUsesSingleServingRole(t *testing.T) {
	t.Parallel()
	err := MigratePostgres(context.Background(), config.Config{
		Environment: "production",
		DatabaseURL: "postgresql://single:pw@127.0.0.1:1/ultra",
	})
	// It must not reject on any role split; it proceeds to connect (and fails on
	// the unreachable :1 host, which is the expected path).
	if err == nil {
		t.Fatalf("MigratePostgres() error = nil, want an unreachable-Postgres error")
	}
	for _, forbidden := range []string{"distinct non-empty roles", "MIGRATION_DATABASE_URL is required", "same database"} {
		if strings.Contains(err.Error(), forbidden) {
			t.Fatalf("MigratePostgres() error=%q must not enforce a two-role split", err)
		}
	}
}
