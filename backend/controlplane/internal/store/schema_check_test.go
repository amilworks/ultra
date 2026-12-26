package store

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5"
)

func TestVerifyPostgresSchemaReportsMissingControlTables(t *testing.T) {
	t.Parallel()

	err := VerifyPostgresSchema(context.Background(), fakeSchemaQuerier{
		presentTables: []string{"control_threads", "control_runs"},
	})

	if err == nil {
		t.Fatalf("VerifyPostgresSchema() error = nil, want missing table error")
	}
	message := err.Error()
	for _, want := range []string{"control_organizations", "control_users", "control_run_events", "control_run_leases", "control_worker_heartbeats", "control_artifacts", "control_resources", "control_resource_purge_tombstones", "control_resource_search_documents", "control_resource_search_facts", "control_resource_events", "control_resource_collections", "control_resource_collection_share_grants", "control_resource_collection_members", "control_upload_sessions", "control_upload_session_files", "control_upload_session_events", "control_upload_chunks", "control_bisque_credentials"} {
		if !strings.Contains(message, want) {
			t.Fatalf("VerifyPostgresSchema() error = %q, want mention %s", message, want)
		}
	}
}

func TestVerifyPostgresSchemaAcceptsCurrentControlSchema(t *testing.T) {
	t.Parallel()

	err := VerifyPostgresSchema(context.Background(), fakeSchemaQuerier{
		presentTables:        requiredPostgresControlTables,
		checkpointRunCascade: true,
	})

	if err != nil {
		t.Fatalf("VerifyPostgresSchema() error = %v, want nil", err)
	}
}

func TestVerifyPostgresSchemaRejectsMissingCheckpointRunCascade(t *testing.T) {
	t.Parallel()

	err := VerifyPostgresSchema(context.Background(), fakeSchemaQuerier{
		presentTables: requiredPostgresControlTables,
	})
	if err == nil {
		t.Fatal("VerifyPostgresSchema() error = nil, want missing checkpoint cascade error")
	}
	if !strings.Contains(err.Error(), "deepagents_checkpoint_threads") ||
		!strings.Contains(err.Error(), "ON DELETE CASCADE") {
		t.Fatalf("VerifyPostgresSchema() error = %q, want checkpoint cascade guidance", err)
	}
}

func TestVerifyPostgresSchemaWrapsDatabaseErrors(t *testing.T) {
	t.Parallel()

	err := VerifyPostgresSchema(context.Background(), fakeSchemaQuerier{
		err: errors.New("catalog unavailable"),
	})

	if err == nil {
		t.Fatalf("VerifyPostgresSchema() error = nil, want catalog error")
	}
	if !strings.Contains(err.Error(), "verify postgres schema") {
		t.Fatalf("VerifyPostgresSchema() error = %q, want schema context", err)
	}
}

// fakeSchemaQuerier is a database that has never recorded a schema version.
type fakeSchemaQuerier struct {
	presentTables        []string
	checkpointRunCascade bool
	err                  error
}

func (q fakeSchemaQuerier) QueryRow(_ context.Context, query string, _ ...any) pgx.Row {
	if strings.Contains(query, "control_schema_version") && q.err == nil {
		return fakeSchemaRow{err: pgx.ErrNoRows}
	}
	return fakeSchemaRow{
		presentTables:        q.presentTables,
		checkpointRunCascade: q.checkpointRunCascade,
		checkpointQuery:      strings.Contains(query, "pg_constraint"),
		err:                  q.err,
	}
}

type fakeSchemaRow struct {
	presentTables        []string
	checkpointRunCascade bool
	checkpointQuery      bool
	err                  error
}

func (r fakeSchemaRow) Scan(dest ...any) error {
	if r.err != nil {
		return r.err
	}
	if r.checkpointQuery {
		target, ok := dest[0].(*bool)
		if !ok {
			return errors.New("expected *bool destination")
		}
		*target = r.checkpointRunCascade
		return nil
	}
	target, ok := dest[0].(*[]string)
	if !ok {
		return errors.New("expected *[]string destination")
	}
	*target = append([]string(nil), r.presentTables...)
	return nil
}
