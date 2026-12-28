package store

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/jackc/pgx/v5/pgxpool"
)

// freshPostgresDatabase creates an empty database that is dropped after the test.
func freshPostgresDatabase(t *testing.T) (context.Context, *pgxpool.Pool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	t.Cleanup(cancel)
	admin := testdb.Pool(t)

	name := fmt.Sprintf("ultra_fresh_apply_%d", time.Now().UnixNano())
	if _, err := admin.Exec(ctx, "CREATE DATABASE "+name); err != nil {
		t.Fatalf("create fresh database: %v", err)
	}
	t.Cleanup(func() {
		dropCtx, dropCancel := context.WithTimeout(context.Background(), time.Minute)
		defer dropCancel()
		if _, err := admin.Exec(dropCtx, "DROP DATABASE IF EXISTS "+name+" WITH (FORCE)"); err != nil {
			t.Errorf("drop fresh database %s: %v", name, err)
		}
	})

	parsed, err := url.Parse(testdb.DatabaseURL(t))
	if err != nil {
		t.Fatalf("parse test DSN: %v", err)
	}
	parsed.Path = "/" + name
	fresh, err := pgxpool.New(ctx, parsed.String())
	if err != nil {
		t.Fatalf("pgxpool.New(fresh): %v", err)
	}
	t.Cleanup(fresh.Close)
	return ctx, fresh
}

func TestPostgresSchemaVersionDecidesWhetherTheProgramStarts(t *testing.T) {
	ctx, db := freshPostgresDatabase(t)
	var logs bytes.Buffer
	defaultLogger := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	defer slog.SetDefault(defaultLogger)

	migrate := func() {
		t.Helper()
		if err := ApplyPostgresSchema(ctx, db); err != nil {
			t.Fatalf("ApplyPostgresSchema: %v", err)
		}
	}
	record := func(version int) {
		t.Helper()
		if _, err := db.Exec(ctx, "UPDATE control_schema_version SET version = $1", version); err != nil {
			t.Fatalf("record version %d: %v", version, err)
		}
	}
	requireVersion := func(want int) {
		t.Helper()
		version, recorded, err := recordedSchemaVersion(ctx, db)
		if err != nil || !recorded || version != want {
			t.Fatalf("recorded version = %d (recorded %v, err %v), want %d", version, recorded, err, want)
		}
	}
	requireStart := func() {
		t.Helper()
		if err := VerifyPostgresSchema(ctx, db); err != nil {
			t.Fatalf("VerifyPostgresSchema: %v", err)
		}
	}

	if err := VerifyPostgresSchema(ctx, db); err == nil || !strings.Contains(err.Error(), "ultra-control migrate") {
		t.Fatalf("empty database: err = %v, want a refusal that names the command", err)
	}

	migrate()
	requireVersion(SchemaVersion)
	logs.Reset()
	requireStart()
	if logs.Len() != 0 {
		t.Fatalf("a database with a recorded version logs %q, want nothing", logs.String())
	}

	record(SchemaVersion - 1)
	if err := VerifyPostgresSchema(ctx, db); err == nil || !strings.Contains(err.Error(), "ultra-control migrate") {
		t.Fatalf("older database: err = %v, want a refusal that names the command", err)
	}
	migrate()
	requireVersion(SchemaVersion)
	requireStart()

	// After a rollback the program is older than the database, and it migrates first.
	record(SchemaVersion + 1)
	requireStart()
	migrate()
	requireVersion(SchemaVersion + 1)
	requireStart()

	if _, err := db.Exec(ctx, "DROP TABLE control_schema_version"); err != nil {
		t.Fatalf("drop version table: %v", err)
	}
	logs.Reset()
	requireStart()
	if !strings.Contains(logs.String(), "level=WARN") || !strings.Contains(logs.String(), "ultra-control migrate") {
		t.Fatalf("a database without a version logs %q, want a warning that names the command", logs.String())
	}
}

// TestApplyPostgresSchemaOnFreshDatabase applies the consolidated schema.sql
// to a brand-new, empty database. The routine store Postgres tests reuse an
// already-migrated database, which can hide ordering defects between dependent
// DDL statements. Only a truly fresh apply exercises the statement order end
// to end.
func TestApplyPostgresSchemaOnFreshDatabase(t *testing.T) {
	ctx, fresh := freshPostgresDatabase(t)
	if err := ApplyPostgresSchema(ctx, fresh); err != nil {
		t.Fatalf("ApplyPostgresSchema on a fresh database: %v", err)
	}
	// Applying again must stay idempotent: the reapply bridges in schema.sql
	// are exercised with the schema now fully present.
	if err := ApplyPostgresSchema(ctx, fresh); err != nil {
		t.Fatalf("ApplyPostgresSchema reapply: %v", err)
	}

	// Recreate the pre-000015 Notes shape and prove the consolidated schema's
	// lazy bridge preserves historical recency without a table-wide backfill,
	// while restoring both content-free receipt tables.
	if _, err := fresh.Exec(ctx, `
INSERT INTO control_notes (
  note_id, user_id, title, body_markdown, pinned, editor_mode, revision,
  content_digest, created_at, updated_at, content_updated_at
) VALUES (
  'legacy-note-recency', 'legacy-note-owner', 'Legacy', 'body', false,
  'markdown', 1, '', now() - interval '2 hours', now() - interval '1 hour',
  now() - interval '1 hour'
);
DROP TABLE control_note_direct_append_operations;
DROP TABLE control_note_create_receipts;
ALTER TABLE control_notes DROP COLUMN content_updated_at CASCADE`); err != nil {
		t.Fatalf("seed legacy Notes schema: %v", err)
	}
	if err := ApplyPostgresSchema(ctx, fresh); err != nil {
		t.Fatalf("ApplyPostgresSchema legacy Notes upgrade: %v", err)
	}
	var rawContentRecencyIsNull, effectiveContentRecencyMatches bool
	if err := fresh.QueryRow(ctx, `
SELECT content_updated_at IS NULL,
       COALESCE(content_updated_at, updated_at) = updated_at
FROM control_notes WHERE note_id = 'legacy-note-recency'`).Scan(&rawContentRecencyIsNull, &effectiveContentRecencyMatches); err != nil {
		t.Fatalf("inspect lazy Note content recency upgrade: %v", err)
	}
	if !rawContentRecencyIsNull || !effectiveContentRecencyMatches {
		t.Fatalf("legacy Note recency raw_null=%t effective_matches=%t", rawContentRecencyIsNull, effectiveContentRecencyMatches)
	}
	var directReceiptTable, createReceiptTable string
	if err := fresh.QueryRow(ctx, `
SELECT to_regclass('control_note_direct_append_operations')::text,
       to_regclass('control_note_create_receipts')::text`).Scan(&directReceiptTable, &createReceiptTable); err != nil {
		t.Fatalf("inspect Note receipt tables: %v", err)
	}
	if directReceiptTable != "control_note_direct_append_operations" || createReceiptTable != "control_note_create_receipts" {
		t.Fatalf("Note receipt tables direct=%q create=%q", directReceiptTable, createReceiptTable)
	}
	var upgradeNullable bool
	var upgradeDefault string
	if err := fresh.QueryRow(ctx, `
SELECT is_nullable = 'YES', column_default
FROM information_schema.columns
WHERE table_schema = 'public' AND table_name = 'control_notes'
  AND column_name = 'content_updated_at'`).Scan(&upgradeNullable, &upgradeDefault); err != nil {
		t.Fatalf("inspect lazy content_updated_at shape: %v", err)
	}
	if !upgradeNullable || !strings.Contains(upgradeDefault, "now()") {
		t.Fatalf("lazy content_updated_at nullable=%t default=%q", upgradeNullable, upgradeDefault)
	}
	if _, err := fresh.Exec(ctx, `
INSERT INTO control_notes (
  note_id, user_id, org_id, title, body_markdown, pinned, editor_mode,
  revision, content_digest, created_at, updated_at
) VALUES (
  'rolling-old-writer', 'rolling-old-owner', NULL, 'Old writer', 'initial',
  false, 'markdown', 1, '', now() - interval '2 hours', now() - interval '1 hour'
)`); err != nil {
		t.Fatalf("old binary Note insert after upgrade: %v", err)
	}
	var insertedContentUpdatedAt, insertedUpdatedAt time.Time
	if err := fresh.QueryRow(ctx, `
SELECT content_updated_at, updated_at FROM control_notes
WHERE note_id = 'rolling-old-writer'`).Scan(&insertedContentUpdatedAt, &insertedUpdatedAt); err != nil {
		t.Fatalf("inspect old binary Note insert: %v", err)
	}
	if !insertedContentUpdatedAt.After(insertedUpdatedAt) {
		t.Fatalf("old binary insert default content_updated_at=%s updated_at=%s", insertedContentUpdatedAt, insertedUpdatedAt)
	}
	if _, err := fresh.Exec(ctx, `
UPDATE control_notes SET
  title = 'Old writer changed content', body_markdown = 'changed',
  pinned = false, editor_mode = 'markdown', revision = revision + 1,
  content_digest = '', updated_at = now()
WHERE note_id = 'rolling-old-writer'`); err != nil {
		t.Fatalf("old binary content update after upgrade: %v", err)
	}
	var contentWriteContentUpdatedAt, contentWriteUpdatedAt time.Time
	if err := fresh.QueryRow(ctx, `
SELECT content_updated_at, updated_at FROM control_notes
WHERE note_id = 'rolling-old-writer'`).Scan(&contentWriteContentUpdatedAt, &contentWriteUpdatedAt); err != nil {
		t.Fatalf("inspect old binary content update: %v", err)
	}
	if !contentWriteContentUpdatedAt.Equal(contentWriteUpdatedAt) {
		t.Fatalf("old binary content update recency=%s updated_at=%s", contentWriteContentUpdatedAt, contentWriteUpdatedAt)
	}
	if _, err := fresh.Exec(ctx, `
UPDATE control_notes SET
  title = 'Old writer changed content', body_markdown = 'changed',
  pinned = true, editor_mode = 'markdown', revision = revision + 1,
  content_digest = '', updated_at = now()
WHERE note_id = 'rolling-old-writer'`); err != nil {
		t.Fatalf("old binary metadata update after upgrade: %v", err)
	}
	var metadataContentUpdatedAt time.Time
	if err := fresh.QueryRow(ctx, `
SELECT content_updated_at FROM control_notes
WHERE note_id = 'rolling-old-writer'`).Scan(&metadataContentUpdatedAt); err != nil {
		t.Fatalf("inspect old binary metadata update: %v", err)
	}
	if !metadataContentUpdatedAt.Equal(contentWriteContentUpdatedAt) {
		t.Fatalf("old binary metadata update advanced content recency from %s to %s", contentWriteContentUpdatedAt, metadataContentUpdatedAt)
	}
	if _, err := fresh.Exec(ctx, `
INSERT INTO control_note_create_receipts (
  user_id, idempotency_key, request_digest, note_id, created_at
) VALUES (
  'rolling-old-owner', 'deleted-create-key', 'content-derived-digest',
  'rolling-old-writer', now()
);
DELETE FROM control_notes WHERE note_id = 'rolling-old-writer'`); err != nil {
		t.Fatalf("hard delete Note with create receipt: %v", err)
	}
	var tombstoneNoteID, tombstoneDigest *string
	if err := fresh.QueryRow(ctx, `
SELECT note_id, request_digest
FROM control_note_create_receipts
WHERE user_id = 'rolling-old-owner' AND idempotency_key = 'deleted-create-key'`).Scan(&tombstoneNoteID, &tombstoneDigest); err != nil {
		t.Fatalf("inspect create receipt tombstone: %v", err)
	}
	if tombstoneNoteID != nil || tombstoneDigest != nil {
		t.Fatalf("create tombstone retained note_id=%v digest=%v", tombstoneNoteID, tombstoneDigest)
	}
	if err := ApplyPostgresSchema(ctx, fresh); err != nil {
		t.Fatalf("ApplyPostgresSchema post-000015 steady replay: %v", err)
	}

	// Hold open the same RowExclusiveLock a worker checkpoint upsert takes. A
	// steady-state schema reapply must inspect the already-correct index and
	// return without executing CREATE INDEX, whose ShareLock would otherwise
	// wait for this transaction until the apply context expires.
	if _, err := fresh.Exec(ctx, `
INSERT INTO control_threads (
  thread_id, user_id, title, status, created_at, updated_at, metadata
) VALUES (
  'thread-live-checkpoint', 'user-live-checkpoint', 'Live checkpoint lock test',
  'active', now(), now(), '{}'::jsonb
);
INSERT INTO control_runs (
  run_id, thread_id, user_id, goal, status, workflow_kind,
  created_at, updated_at, metadata
) VALUES (
  'run-live-checkpoint', 'thread-live-checkpoint', 'user-live-checkpoint',
  'Exercise checkpoint schema locking', 'running', 'deep_agents',
  now(), now(), '{}'::jsonb
)`); err != nil {
		t.Fatalf("seed live checkpoint run: %v", err)
	}
	checkpointWriter, err := fresh.Begin(ctx)
	if err != nil {
		t.Fatalf("begin live checkpoint writer: %v", err)
	}
	defer func() { _ = checkpointWriter.Rollback(context.Background()) }()
	if _, err := checkpointWriter.Exec(ctx, `
INSERT INTO deepagents_checkpoint_threads (thread_id, state, updated_at)
VALUES ('run-live-checkpoint', '\x01'::bytea, now())
ON CONFLICT (thread_id) DO UPDATE SET
  state = EXCLUDED.state,
  updated_at = EXCLUDED.updated_at`); err != nil {
		t.Fatalf("hold live checkpoint upsert: %v", err)
	}
	steadyStateCtx, steadyStateCancel := context.WithTimeout(ctx, 10*time.Second)
	if err := ApplyPostgresSchema(steadyStateCtx, fresh); err != nil {
		steadyStateCancel()
		t.Fatalf("steady-state schema reapply blocked behind live checkpoint writer: %v", err)
	}
	steadyStateCancel()
	if err := checkpointWriter.Rollback(ctx); err != nil {
		t.Fatalf("rollback live checkpoint writer: %v", err)
	}

	// Recreate the exact legacy worker-owned shape: valid columns, no run FK,
	// a mismatched same-name index, and an orphan left by a deleted run. A
	// rolling upgrade must repair the index, erase that orphan, and install the
	// cascade before a worker can write another row.
	if _, err := fresh.Exec(ctx, `
DROP TABLE deepagents_checkpoint_threads;
CREATE TABLE deepagents_checkpoint_threads (
  thread_id text PRIMARY KEY,
  state bytea NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX deepagents_checkpoint_threads_updated_at_idx
  ON deepagents_checkpoint_threads(thread_id);
INSERT INTO deepagents_checkpoint_threads (thread_id, state)
VALUES ('deleted-run', '\x01'::bytea)`); err != nil {
		t.Fatalf("seed legacy checkpoint table: %v", err)
	}
	if err := ApplyPostgresSchema(ctx, fresh); err != nil {
		t.Fatalf("ApplyPostgresSchema legacy checkpoint upgrade: %v", err)
	}
	var orphanCount int
	if err := fresh.QueryRow(ctx, `
SELECT COUNT(*) FROM deepagents_checkpoint_threads WHERE thread_id = 'deleted-run'`).Scan(&orphanCount); err != nil {
		t.Fatalf("count upgraded checkpoint orphans: %v", err)
	}
	if orphanCount != 0 {
		t.Fatalf("legacy checkpoint upgrade retained %d orphan rows", orphanCount)
	}
	var cascadeFKs int
	if err := fresh.QueryRow(ctx, `
SELECT COUNT(*)
FROM pg_constraint constraint_row
WHERE constraint_row.conrelid = 'deepagents_checkpoint_threads'::regclass
  AND constraint_row.confrelid = 'control_runs'::regclass
  AND constraint_row.contype = 'f'
  AND constraint_row.confdeltype = 'c'`).Scan(&cascadeFKs); err != nil {
		t.Fatalf("inspect checkpoint run cascade: %v", err)
	}
	if cascadeFKs != 1 {
		t.Fatalf("checkpoint run cascade count = %d, want 1", cascadeFKs)
	}
	var checkpointIndexDefinition string
	if err := fresh.QueryRow(ctx, `
SELECT pg_get_indexdef('deepagents_checkpoint_threads_updated_at_idx'::regclass)`).Scan(&checkpointIndexDefinition); err != nil {
		t.Fatalf("inspect reconciled checkpoint index: %v", err)
	}
	if !strings.Contains(checkpointIndexDefinition, "USING btree (updated_at)") {
		t.Fatalf("checkpoint index was not reconciled: %s", checkpointIndexDefinition)
	}

	requireFolderSharesUpgrade(t, fresh)
}
