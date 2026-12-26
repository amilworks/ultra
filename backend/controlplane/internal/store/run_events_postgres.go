package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// insertRunEventSQL needs the sequence number from a part of the statement that is called next, and these arguments:
//
// $1 event_id, $2 run_id, $3 thread_id, $4 event_kind, $5 event_type,
// $6 node_name, $7 task_id, $8 checkpoint_id, $9 scope_id, $10 agent_role,
// $11 level, $12 ts, $13 message, $14 payload, $15 source_sequence.
const insertRunEventSQL = `
INSERT INTO control_run_events AS e (
  event_id, sequence_number, source_sequence, run_id, thread_id, event_kind, event_type,
  node_name, task_id, checkpoint_id, scope_id, agent_role, level, ts, message, payload
)
SELECT $1, next.last_sequence, $15, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14
FROM next`

// appendRunEventSQL inserts one event in a single statement. The CTE chain
// allocates the next sequence from control_run_event_sequences: writers for
// the same run serialize on that row's lock, and the outer INSERT reads the
// CTE's output, so the allocation is ordered by data dependency. GREATEST
// against the events table's actual MAX makes the allocator self-healing if
// the counter is ever stale (missing backfill, mixed-version writers); the
// UNIQUE(run_id, sequence_number) constraint remains the final guard.
const appendRunEventSQL = `
WITH next AS (
  INSERT INTO control_run_event_sequences AS s (run_id, last_sequence)
  VALUES ($2, COALESCE((SELECT MAX(sequence_number) FROM control_run_events WHERE run_id = $2), 0) + 1)
  ON CONFLICT (run_id) DO UPDATE
    SET last_sequence = GREATEST(
      s.last_sequence,
      COALESCE((SELECT MAX(e.sequence_number) FROM control_run_events e WHERE e.run_id = s.run_id), 0)
    ) + 1
  RETURNING last_sequence
)` + insertRunEventSQL + `
RETURNING ` + runEventColumns

// appendRunEventIfRunActiveSQL is the single-statement ingest path. Outcome
// is encoded in the returned row's "appended" column:
//
//   - (row, appended=true): the event was inserted; the run was live.
//   - (row, appended=false): an event with this ID already exists; the stored
//     row is returned untouched so a redelivered (possibly mutated) duplicate
//     can never win over what was first ingested. Checked BEFORE the live-run
//     gate: duplicates of a terminal event must still be reported as
//     duplicates so their side effects and fanout can be replayed.
//   - no row: no duplicate and the run is missing or terminal; the event is
//     deliberately dropped and the sequence counter is left untouched.
//
// A concurrent insert of the same event ID on another replica can still
// surface as a primary-key ErrConflict; callers handle that by re-reading.
const appendRunEventIfRunActiveSQL = `
WITH live_run AS (
  SELECT run_id FROM control_runs
  WHERE run_id = $2 AND status NOT IN ('succeeded', 'failed', 'canceled')
    AND NOT EXISTS (SELECT 1 FROM control_run_events d WHERE d.event_id = $1)
), next AS (
  INSERT INTO control_run_event_sequences AS s (run_id, last_sequence)
  SELECT live_run.run_id, COALESCE((SELECT MAX(sequence_number) FROM control_run_events WHERE run_id = live_run.run_id), 0) + 1
  FROM live_run
  ON CONFLICT (run_id) DO UPDATE
    SET last_sequence = GREATEST(
      s.last_sequence,
      COALESCE((SELECT MAX(e.sequence_number) FROM control_run_events e WHERE e.run_id = s.run_id), 0)
    ) + 1
  RETURNING last_sequence
), inserted AS (` + insertRunEventSQL + `
  RETURNING e.*
)
SELECT ` + runEventColumns + `, true AS appended
FROM inserted e
UNION ALL
SELECT ` + runEventColumns + `, false
FROM control_run_events e
WHERE e.event_id = $1 AND NOT EXISTS (SELECT 1 FROM inserted)`

func (s *PostgresStore) AppendRunEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	// The sequence allocator makes collisions on (run_id, sequence_number)
	// impossible among writers that go through it; the bounded retry covers
	// writers that bypassed it (e.g. an older binary during a rolling deploy).
	const maxSequenceCollisionRetries = 3
	args := appendRunEventArgs(input)
	var lastErr error
	for attempt := 0; attempt < maxSequenceCollisionRetries; attempt++ {
		var row sqlc.ControlRunEvent
		err := s.pool.QueryRow(ctx, appendRunEventSQL, args...).Scan(runEventRowDestinations(&row)...)
		if err == nil {
			return runEventFromRow(row), nil
		}
		if isRunEventSequenceCollision(err) {
			lastErr = err
			continue
		}
		return domain.RunEventRecord{}, mapPgError(err)
	}
	return domain.RunEventRecord{}, mapPgError(lastErr)
}

// AppendRunEventIfRunActive performs ingest's dedupe-or-append-or-drop in a
// single statement; see appendRunEventIfRunActiveSQL for outcome semantics.
func (s *PostgresStore) AppendRunEventIfRunActive(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, RunEventAppendOutcome, error) {
	const maxSequenceCollisionRetries = 3
	args := appendRunEventArgs(input)
	var lastErr error
	for attempt := 0; attempt < maxSequenceCollisionRetries; attempt++ {
		var row sqlc.ControlRunEvent
		var appended bool
		err := s.pool.QueryRow(ctx, appendRunEventIfRunActiveSQL, args...).
			Scan(append(runEventRowDestinations(&row), &appended)...)
		if err == nil {
			if appended {
				return runEventFromRow(row), RunEventAppendOutcomeAppended, nil
			}
			return runEventFromRow(row), RunEventAppendOutcomeDuplicate, nil
		}
		if errors.Is(err, pgx.ErrNoRows) {
			return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, nil
		}
		if isRunEventSequenceCollision(err) {
			lastErr = err
			continue
		}
		return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, mapPgError(err)
	}
	return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, mapPgError(lastErr)
}

func appendRunEventArgs(input domain.AppendRunEventInput) []any {
	eventID := input.EventID
	if eventID == "" {
		eventID = domain.NewID("event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	return []any{
		eventID,
		input.RunID,
		nullableText(input.ThreadID),
		input.EventKind,
		nullableText(input.EventType),
		nullableText(input.NodeName),
		nullableText(input.TaskID),
		nullableText(input.CheckpointID),
		nullableText(input.ScopeID),
		nullableText(input.AgentRole),
		nullableText(input.Level),
		timestamptz(ts),
		nullableText(input.Message),
		jsonBytes(input.Payload),
		nullableInt8(input.SourceSequence),
	}
}

// e is an event of a run.
const runEventColumns = `e.event_id, e.sequence_number, e.source_sequence, e.run_id, e.thread_id, e.event_kind, e.event_type,
  e.node_name, e.task_id, e.checkpoint_id, e.scope_id, e.agent_role, e.level, e.ts, e.message, e.payload`

func runEventRowDestinations(row *sqlc.ControlRunEvent) []any {
	return []any{
		&row.EventID,
		&row.SequenceNumber,
		&row.SourceSequence,
		&row.RunID,
		&row.ThreadID,
		&row.EventKind,
		&row.EventType,
		&row.NodeName,
		&row.TaskID,
		&row.CheckpointID,
		&row.ScopeID,
		&row.AgentRole,
		&row.Level,
		&row.Ts,
		&row.Message,
		&row.Payload,
	}
}

func isRunEventSequenceCollision(err error) bool {
	var pgErr *pgconn.PgError
	return errors.As(err, &pgErr) &&
		pgErr.Code == "23505" &&
		pgErr.ConstraintName == "control_run_events_run_id_sequence_number_key"
}

func (s *PostgresStore) GetRunEvent(ctx context.Context, eventID string) (domain.RunEventRecord, bool, error) {
	if eventID == "" {
		return domain.RunEventRecord{}, false, nil
	}
	row, err := s.queries.GetRunEvent(ctx, eventID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return domain.RunEventRecord{}, false, nil
		}
		return domain.RunEventRecord{}, false, mapPgError(err)
	}
	return runEventFromRow(row), true, nil
}

func (s *PostgresStore) GetRunEventBySourceSequence(ctx context.Context, runID string, sourceSequence int64) (domain.RunEventRecord, bool, error) {
	if strings.TrimSpace(runID) == "" || sourceSequence <= 0 {
		return domain.RunEventRecord{}, false, nil
	}
	row := sqlc.ControlRunEvent{}
	err := s.pool.QueryRow(ctx, `
SELECT `+runEventColumns+`
FROM control_run_events e
WHERE e.run_id = $1 AND e.source_sequence = $2`, runID, sourceSequence).Scan(runEventRowDestinations(&row)...)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return domain.RunEventRecord{}, false, nil
		}
		return domain.RunEventRecord{}, false, mapPgError(err)
	}
	return runEventFromRow(row), true, nil
}

const listRunEventsSQL = `
SELECT ` + runEventColumns + `
FROM (
  SELECT * FROM control_run_events WHERE run_id = $1 ORDER BY sequence_number DESC LIMIT $2
) e
ORDER BY e.sequence_number`

const listRunEventsForUserSQL = `
SELECT ` + runEventColumns + `
FROM (
  SELECT e.*
  FROM control_run_events e
  JOIN control_runs r ON r.run_id = e.run_id
  WHERE e.run_id = $1 AND r.user_id = $2
  ORDER BY e.sequence_number DESC
  LIMIT $3
) e
ORDER BY e.sequence_number`

const listRunEventsAfterSQL = `
SELECT ` + runEventColumns + `
FROM control_run_events e
WHERE e.run_id = $1 AND e.sequence_number > $2
ORDER BY e.sequence_number
LIMIT $3`

const listRunEventsAfterForUserSQL = `
SELECT ` + runEventColumns + `
FROM control_run_events e
JOIN control_runs r ON r.run_id = e.run_id
WHERE e.run_id = $1 AND r.user_id = $2 AND e.sequence_number > $3
ORDER BY e.sequence_number
LIMIT $4`

// PruneRunEventDeltas deletes ephemeral token-delta events (the given event kinds) for runs that
// reached a TERMINAL status and completed before olderThan, up to limit rows per call. It NEVER
// touches an active run (completed_at IS NULL guards that even if a status were ever mislabeled),
// and only ever removes the listed delta kinds — structural, terminal, and token-usage events are
// preserved for the trace/observability. The durable answer already lives in control_thread_messages,
// so dropping the per-token deltas is lossless for the conversation. Batched (LIMIT) to keep the
// delete bounded and avoid long locks on a large table.
func (s *PostgresStore) PruneRunEventDeltas(ctx context.Context, olderThan time.Time, kinds []string, limit int) (int64, error) {
	if len(kinds) == 0 || limit <= 0 {
		return 0, nil
	}
	tag, err := s.pool.Exec(ctx, `
		DELETE FROM control_run_events
		WHERE event_id IN (
			SELECT e.event_id
			FROM control_run_events e
			JOIN control_runs r ON r.run_id = e.run_id
			WHERE r.status IN ('succeeded', 'failed', 'canceled')
			  AND r.completed_at IS NOT NULL
			  AND r.completed_at < $1
			  AND e.event_kind = ANY($2)
			LIMIT $3
		)`,
		timestamptz(olderThan), kinds, limit)
	if err != nil {
		return 0, mapPgError(err)
	}
	return tag.RowsAffected(), nil
}

func (s *PostgresStore) ListRunEvents(ctx context.Context, runID string, limit int) ([]domain.RunEventRecord, error) {
	resolvedLimit := limit32(limit, runRecordPageSize)
	rows, err := s.pool.Query(ctx, listRunEventsSQL, runID, resolvedLimit)
	if err != nil {
		return nil, err
	}
	return scanRunEventRows(rows, runEventListCapacity(resolvedLimit, true))
}

func (s *PostgresStore) ListRunEventsForUser(ctx context.Context, runID string, userID string, limit int) ([]domain.RunEventRecord, error) {
	resolvedLimit := limit32(limit, runRecordPageSize)
	rows, err := s.pool.Query(ctx, listRunEventsForUserSQL, runID, userID, resolvedLimit)
	if err != nil {
		return nil, err
	}
	events, err := scanRunEventRows(rows, runEventListCapacity(resolvedLimit, true))
	if err != nil {
		return nil, err
	}
	if len(events) == 0 {
		if _, err := s.GetRunForUser(ctx, runID, userID); err != nil {
			return nil, err
		}
	}
	return events, nil
}

func (s *PostgresStore) ListRunEventsAfter(ctx context.Context, runID string, afterSequence int64, limit int) ([]domain.RunEventRecord, error) {
	resolvedLimit := limit32(limit, runRecordPageSize)
	rows, err := s.pool.Query(ctx, listRunEventsAfterSQL, runID, afterSequence, resolvedLimit)
	if err != nil {
		return nil, err
	}
	return scanRunEventRows(rows, runEventListCapacity(resolvedLimit, afterSequence <= 0))
}

func (s *PostgresStore) ListRunEventsAfterForUser(ctx context.Context, runID string, userID string, afterSequence int64, limit int) ([]domain.RunEventRecord, error) {
	resolvedLimit := limit32(limit, runRecordPageSize)
	rows, err := s.pool.Query(ctx, listRunEventsAfterForUserSQL, runID, userID, afterSequence, resolvedLimit)
	if err != nil {
		return nil, err
	}
	events, err := scanRunEventRows(rows, runEventListCapacity(resolvedLimit, afterSequence <= 0))
	if err != nil {
		return nil, err
	}
	if len(events) == 0 {
		if _, err := s.GetRunForUser(ctx, runID, userID); err != nil {
			return nil, err
		}
	}
	return events, nil
}

func scanRunEventRows(rows pgx.Rows, capacity int) ([]domain.RunEventRecord, error) {
	events := make([]domain.RunEventRecord, 0, capacity)
	var row sqlc.ControlRunEvent
	_, err := pgx.ForEachRow(rows, runEventRowDestinations(&row), func() error {
		events = append(events, runEventFromRow(row))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return events, nil
}

func runEventListCapacity(limit int32, preallocate bool) int {
	if !preallocate || limit <= 0 {
		return 0
	}
	const maxPreallocatedRunEvents = 500
	if limit > maxPreallocatedRunEvents {
		return maxPreallocatedRunEvents
	}
	return int(limit)
}

func runEventFromRow(row sqlc.ControlRunEvent) domain.RunEventRecord {
	return domain.RunEventRecord{
		EventID:        row.EventID,
		Sequence:       row.SequenceNumber,
		SourceSequence: int8Value(row.SourceSequence),
		RunID:          row.RunID,
		ThreadID:       textValue(row.ThreadID),
		EventKind:      row.EventKind,
		EventType:      textValue(row.EventType),
		NodeName:       textValue(row.NodeName),
		TaskID:         textValue(row.TaskID),
		CheckpointID:   textValue(row.CheckpointID),
		ScopeID:        textValue(row.ScopeID),
		AgentRole:      textValue(row.AgentRole),
		Level:          textValue(row.Level),
		TS:             timeValue(row.Ts),
		Message:        textValue(row.Message),
		Payload:        jsonMap(row.Payload),
	}
}
