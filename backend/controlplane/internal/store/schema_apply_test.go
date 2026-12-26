package store

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgconn"
)

func TestApplyPostgresSchemaExecutesCurrentControlSchema(t *testing.T) {
	t.Parallel()

	execer := &fakeSchemaExecer{}
	if err := ApplyPostgresSchema(context.Background(), execer); err != nil {
		t.Fatalf("ApplyPostgresSchema() error = %v, want nil", err)
	}
	if execer.sql == "" {
		t.Fatalf("ApplyPostgresSchema() did not execute SQL")
	}
	for _, table := range requiredPostgresControlTables {
		if !strings.Contains(execer.sql, "CREATE TABLE IF NOT EXISTS "+table) {
			t.Fatalf("ApplyPostgresSchema() SQL missing table %s", table)
		}
	}
	if !strings.Contains(execer.sql, "control_runs_idempotency_unique_idx") {
		t.Fatalf("ApplyPostgresSchema() SQL missing control_runs idempotency unique index")
	}
}

// The version is only worth something when it moves with the file.
func TestSchemaVersionMovesWithTheSchema(t *testing.T) {
	t.Parallel()

	const version, digest = 8, "c8f9337e017a29ab5f25e5ad7d7403e518df244e4363733e4f41a91230406c95"
	got := fmt.Sprintf("%x", sha256.Sum256([]byte(postgresControlSchemaSQL)))
	if SchemaVersion != version || got != digest {
		t.Fatalf("schema.sql or SchemaVersion has changed: raise SchemaVersion, then record it here with digest %s", got)
	}
}

func TestApplyPostgresSchemaDropsRedundantHotPathIndexes(t *testing.T) {
	t.Parallel()

	execer := &fakeSchemaExecer{}
	if err := ApplyPostgresSchema(context.Background(), execer); err != nil {
		t.Fatalf("ApplyPostgresSchema() error = %v, want nil", err)
	}
	for _, indexName := range []string{
		"control_run_events_run_sequence_idx",
		"control_run_events_run_event_idx",
		"control_resources_source_uri_idx",
		"control_resource_search_documents_vector_idx",
		"control_resource_search_documents_owner_status_idx",
		"control_resource_search_documents_project_status_idx",
		"control_resource_events_ts_idx",
		"control_resource_events_type_ts_idx",
		"control_run_leases_expires_idx",
		"control_worker_heartbeats_kind_status_idx",
		"control_artifacts_sha_idx",
		"control_organizations_status_updated_idx",
		"control_users_org_status_idx",
		"control_user_token_usage_daily_user_day_idx",
		"control_run_token_usage_user_day_idx",
		"control_run_token_usage_run_idx",
		"control_training_gold_items_set_slice_idx",
		"control_training_benchmark_runs_gold_hash_idx",
		"control_training_replay_pool_priority_idx",
		"control_training_job_events_job_ts_idx",
	} {
		if !strings.Contains(execer.sql, "DROP INDEX IF EXISTS "+indexName) {
			t.Fatalf("ApplyPostgresSchema() SQL missing redundant index drop for %s", indexName)
		}
		if strings.Contains(execer.sql, "CREATE INDEX IF NOT EXISTS "+indexName) {
			t.Fatalf("ApplyPostgresSchema() SQL recreates redundant index %s", indexName)
		}
	}
}

func TestApplyPostgresSchemaWrapsExecutionErrors(t *testing.T) {
	t.Parallel()

	execer := &fakeSchemaExecer{err: errors.New("permission denied")}
	err := ApplyPostgresSchema(context.Background(), execer)
	if err == nil {
		t.Fatalf("ApplyPostgresSchema() error = nil, want execution error")
	}
	if !strings.Contains(err.Error(), "apply postgres schema") {
		t.Fatalf("ApplyPostgresSchema() error = %q, want migration context", err)
	}
}

type fakeSchemaExecer struct {
	sql string
	err error
}

func (e *fakeSchemaExecer) Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error) {
	_ = ctx
	_ = args
	e.sql = sql
	return pgconn.CommandTag{}, e.err
}
