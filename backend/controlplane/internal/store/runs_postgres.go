package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

func (s *PostgresStore) CreateRun(ctx context.Context, input domain.CreateRunInput) (domain.RunRecord, error) {
	var run domain.RunRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		// Serialize run creation within a thread so a follow-on run cannot race a
		// Note-enabled predecessor and miss its privacy lineage. This is a narrow
		// row lock; unrelated threads continue creating runs concurrently.
		var lockedThreadID string
		if err := tx.QueryRow(ctx, `
SELECT thread_id
FROM control_threads
WHERE thread_id = $1
FOR UPDATE`, input.ThreadID).Scan(&lockedThreadID); err != nil {
			return err
		}
		var inheritedNotePrivacy bool
		if err := tx.QueryRow(ctx, `
SELECT EXISTS (
  SELECT 1
  FROM control_runs
  WHERE thread_id = $1
    AND (
      COALESCE(metadata, '{}'::jsonb) ? $2
      OR COALESCE(metadata->'selection_context', '{}'::jsonb) ? $3
    )
)`, input.ThreadID, domain.NotePrivacyLineageMetadataKey, domain.NoteAccessSelectionKey).Scan(&inheritedNotePrivacy); err != nil {
			return err
		}
		metadata := serverAuthoredNotePrivacyMetadata(input.Metadata, inheritedNotePrivacy)

		q := s.queries.WithTx(tx)
		now := domain.Now()
		workflowKind := input.WorkflowKind
		if workflowKind == "" {
			workflowKind = "deep_agents"
		}
		mode := input.Mode
		if mode == "" {
			mode = "durable"
		}
		row, err := q.CreateRun(ctx, sqlc.CreateRunParams{
			RunID:        domain.NewID("run"),
			ThreadID:     input.ThreadID,
			UserID:       input.UserID,
			Goal:         input.Goal,
			Status:       string(domain.RunStatusQueued),
			WorkflowKind: workflowKind,
			Mode:         nullableText(mode),
			CreatedAt:    timestamptz(now),
			UpdatedAt:    timestamptz(now),
			Metadata:     jsonBytes(metadata),
		})
		if err != nil {
			return err
		}
		run = runFromRow(row)
		if input.Internal {
			return nil
		}
		if err := q.SetThreadLatestRun(ctx, sqlc.SetThreadLatestRunParams{
			ThreadID:    input.ThreadID,
			LatestRunID: nullableText(row.RunID),
			UpdatedAt:   timestamptz(now),
		}); err != nil {
			return err
		}
		if err := q.RemoveThreadMessages(ctx, sqlc.RemoveThreadMessagesParams{
			RemovedAt:  timestamptz(now),
			ThreadID:   input.ThreadID,
			MessageIds: input.RemovedMessageIDs,
		}); err != nil {
			return err
		}
		return insertThreadMessages(ctx, q, newThreadMessages(input.ThreadID, row.RunID, input.Messages, now))
	})
	if err != nil {
		return domain.RunRecord{}, err
	}
	return run, nil
}

func (s *PostgresStore) FindRunByIdempotencyKey(ctx context.Context, threadID string, userID string, idempotencyKey string) (domain.RunRecord, bool, error) {
	row, err := s.queries.FindRunByIdempotencyKey(ctx, sqlc.FindRunByIdempotencyKeyParams{
		ThreadID:       threadID,
		UserID:         userID,
		IdempotencyKey: idempotencyKey,
	})
	if errors.Is(err, pgx.ErrNoRows) {
		return domain.RunRecord{}, false, nil
	}
	if err != nil {
		return domain.RunRecord{}, false, err
	}
	return runFromRow(row), true, nil
}

func (s *PostgresStore) MarkRunDispatched(ctx context.Context, runID string, dispatchedAt time.Time) (domain.RunRecord, error) {
	if dispatchedAt.IsZero() {
		dispatchedAt = domain.Now()
	}
	tag, err := s.pool.Exec(ctx, `
UPDATE control_runs
SET metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object('job_dispatched_at', $2::text),
    updated_at = $3
WHERE run_id = $1`,
		runID,
		dispatchedAt.UTC().Format(time.RFC3339Nano),
		domain.Now(),
	)
	if err != nil {
		return domain.RunRecord{}, mapPgError(err)
	}
	if tag.RowsAffected() == 0 {
		return domain.RunRecord{}, ErrNotFound
	}
	return s.GetRun(ctx, runID)
}

func (s *PostgresStore) GetRun(ctx context.Context, runID string) (domain.RunRecord, error) {
	row, err := s.queries.GetRun(ctx, runID)
	if err != nil {
		return domain.RunRecord{}, mapPgError(err)
	}
	return runFromRow(row), nil
}

func (s *PostgresStore) GetRunForUser(ctx context.Context, runID string, userID string) (domain.RunRecord, error) {
	row, err := s.queries.GetRunForUser(ctx, sqlc.GetRunForUserParams{
		RunID:  runID,
		UserID: userID,
	})
	if err != nil {
		return domain.RunRecord{}, mapPgError(err)
	}
	return runFromRow(row), nil
}

func (s *PostgresStore) ListRuns(ctx context.Context, input domain.RunListInput) ([]domain.RunRecord, error) {
	rows, err := s.queries.ListRuns(ctx, sqlc.ListRunsParams{
		UserID:     input.UserID,
		Status:     input.Status,
		Unfinished: input.Unfinished,
		Query:      input.Query,
		PageLimit:  limit32(input.Limit, threadPageSize),
		PageOffset: offset32(input.Offset),
	})
	if err != nil {
		return nil, err
	}
	runs := make([]domain.RunRecord, 0, len(rows))
	for _, row := range rows {
		runs = append(runs, runFromRow(row))
	}
	privateThreadIDs, err := s.notePrivacyThreadIDs(ctx, runs)
	if err != nil {
		return nil, err
	}
	for index := range runs {
		if _, private := privateThreadIDs[runs[index].ThreadID]; private {
			runs[index].ResponseText = ""
		}
	}
	return runs, nil
}

// SearchRunHistoryForUser powers episodic memory: it returns the user's own past
// succeeded runs matching an optional keyword (over goal, final response, and
// thread title), most recent first. Scoped to user_id at the DB level so it can
// never surface another user's history. ILIKE over one user's bounded history on
// the (user_id, status, updated_at) index — no full-text index required.
func (s *PostgresStore) SearchRunHistoryForUser(ctx context.Context, userID string, opts domain.RunHistorySearchOptions) ([]domain.RunHistoryHit, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return []domain.RunHistoryHit{}, nil
	}
	terms := runHistorySearchTerms(opts.Query)
	for index, term := range terms {
		terms[index] = escapeLike(term)
	}
	limit := min(limit32(opts.Limit, runHistoryPageSize), runHistoryPageSize)
	var since *time.Time
	if opts.Since != nil && !opts.Since.IsZero() {
		t := opts.Since.UTC()
		since = &t
	}
	// All-terms-match: every whitespace-separated query term must appear somewhere
	// in goal+response+title (case-insensitive). A natural multi-word query like
	// "ferret rna-seq interferon" matches even when the words are not contiguous.
	rows, err := s.pool.Query(ctx, `
SELECT r.run_id, r.thread_id, COALESCE(t.title, ''), r.goal,
       LEFT(COALESCE(r.response_text, ''), $5), r.completed_at
FROM control_runs r
LEFT JOIN control_threads t ON t.thread_id = r.thread_id
WHERE r.user_id = $1
  AND r.status = 'succeeded'
  -- Answers in a Note-bearing thread remain available in that source
  -- conversation, but must never be copied into another conversation through
  -- episodic memory. The correlated check also catches unmarked descendants
  -- written before lineage propagation or by an older rolling-upgrade replica.
  AND NOT EXISTS (
    SELECT 1
    FROM control_runs privacy_run
    WHERE privacy_run.thread_id = r.thread_id
      AND (
        COALESCE(privacy_run.metadata, '{}'::jsonb) ? $7
        OR COALESCE(privacy_run.metadata->'selection_context', '{}'::jsonb) ? $8
      )
  )
  -- This backs the agent's episodic-memory tool, so anything it returns the
  -- model may quote back at the user. Without this clause a deleted
  -- conversation could resurface in a later answer.
  --
  -- Hard delete removes these runs outright, so for anything deleted from now
  -- on the clause is redundant. It is here for the rows already soft-deleted
  -- before that shipped, which still carry their runs, and as a standing guard
  -- if any soft-delete path is ever reintroduced. IS NULL keeps runs whose
  -- thread row is genuinely absent (the LEFT JOIN case) visible.
  AND (t.thread_id IS NULL OR t.status <> 'deleted')
  AND (cardinality($2::text[]) = 0 OR NOT EXISTS (
        SELECT 1 FROM unnest($2::text[]) AS term
        WHERE (r.goal || ' ' || COALESCE(r.response_text, '') || ' ' || COALESCE(t.title, ''))
              NOT ILIKE '%' || term || '%'
      ))
  AND ($3::timestamptz IS NULL OR r.completed_at >= $3)
  AND ($4 = '' OR r.run_id <> $4)
ORDER BY r.completed_at DESC NULLS LAST, r.run_id ASC
LIMIT $6`, userID, terms, since, strings.TrimSpace(opts.ExcludeRunID), runHistorySnippetChars, limit,
		domain.NotePrivacyLineageMetadataKey, domain.NoteAccessSelectionKey)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	hits := []domain.RunHistoryHit{}
	for rows.Next() {
		var hit domain.RunHistoryHit
		var completedAt pgtype.Timestamptz
		if err := rows.Scan(&hit.RunID, &hit.ThreadID, &hit.Title, &hit.Goal, &hit.ResponseSnippet, &completedAt); err != nil {
			return nil, err
		}
		hit.CompletedAt = timePtr(completedAt)
		hits = append(hits, hit)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return hits, nil
}

func (s *PostgresStore) UpdateRunStatus(ctx context.Context, runID string, status domain.RunStatus, responseText string, errorText string) (domain.RunRecord, error) {
	row, err := s.queries.UpdateRunStatus(ctx, sqlc.UpdateRunStatusParams{
		RunID:     runID,
		Status:    string(status),
		Column3:   responseText,
		Column4:   errorText,
		UpdatedAt: timestamptz(domain.Now()),
	})
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			existing, getErr := s.GetRun(ctx, runID)
			if getErr != nil {
				return domain.RunRecord{}, getErr
			}
			if existing.Status.Finished() {
				return existing, nil
			}
		}
		return domain.RunRecord{}, mapPgError(err)
	}
	return runFromRow(row), nil
}

func (s *PostgresStore) CompleteRun(ctx context.Context, input domain.CompleteRunInput) (domain.RunRecord, error) {
	responseText := strings.TrimSpace(input.ResponseText)
	var run domain.RunRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		q := s.queries.WithTx(tx)
		row, err := q.LockRun(ctx, input.RunID)
		if err != nil {
			return err
		}
		run = runFromRow(row)
		succeeded := run.Status == domain.RunStatusSucceeded
		if run.Status.Finished() && !succeeded {
			return nil
		}
		if err := appendCompletedAssistantMessageTx(ctx, tx, run, responseText); err != nil {
			return err
		}
		if !succeeded {
			row, err = q.CompleteRun(ctx, sqlc.CompleteRunParams{
				RunID: run.RunID, ResponseText: nullableText(responseText), UpdatedAt: timestamptz(domain.Now()),
			})
		} else if strings.TrimSpace(run.ResponseText) == "" && responseText != "" {
			row, err = q.SetMissingRunResponse(ctx, sqlc.SetMissingRunResponseParams{
				RunID: run.RunID, ResponseText: nullableText(responseText), UpdatedAt: timestamptz(domain.Now()),
			})
		}
		if err != nil {
			return err
		}
		run = runFromRow(row)
		return nil
	})
	if err != nil {
		return domain.RunRecord{}, err
	}
	return run, nil
}

func appendCompletedAssistantMessageTx(ctx context.Context, tx pgx.Tx, run domain.RunRecord, responseText string) error {
	if responseText == "" || isInternalRunMetadata(run.Metadata) {
		return nil
	}
	var exists bool
	if err := tx.QueryRow(ctx, `
SELECT EXISTS(
  SELECT 1
  FROM control_thread_messages
  WHERE thread_id = $1
    AND run_id = $2
    AND lower(btrim(role)) = 'assistant'
    AND content = $3
)`, run.ThreadID, run.RunID, responseText).Scan(&exists); err != nil {
		return err
	}
	if exists {
		return nil
	}
	now := domain.Now()
	_, err := tx.Exec(ctx, `
INSERT INTO control_thread_messages (message_id, thread_id, role, content, created_at, metadata, run_id)
VALUES ($1, $2, 'assistant', $3, $4, '{}'::jsonb, $5)`,
		domain.NewID("msg"),
		run.ThreadID,
		responseText,
		now,
		run.RunID,
	)
	return mapPgError(err)
}

func runFromRow(row sqlc.ControlRun) domain.RunRecord {
	return domain.RunRecord{
		RunID:           row.RunID,
		ThreadID:        row.ThreadID,
		UserID:          row.UserID,
		Goal:            row.Goal,
		Status:          domain.RunStatus(row.Status),
		WorkflowKind:    row.WorkflowKind,
		Mode:            textValue(row.Mode),
		CurrentNode:     textValue(row.CurrentNode),
		ParentRunID:     textValue(row.ParentRunID),
		PlannerVersion:  textValue(row.PlannerVersion),
		AgentRole:       textValue(row.AgentRole),
		TraceGroupID:    textValue(row.TraceGroupID),
		CheckpointID:    textValue(row.CheckpointID),
		CheckpointState: jsonMap(row.CheckpointState),
		BudgetState:     jsonMap(row.BudgetState),
		ResponseText:    textValue(row.ResponseText),
		Error:           textValue(row.Error),
		CreatedAt:       timeValue(row.CreatedAt),
		UpdatedAt:       timeValue(row.UpdatedAt),
		StartedAt:       timePtr(row.StartedAt),
		CompletedAt:     timePtr(row.CompletedAt),
		Metadata:        jsonMap(row.Metadata),
	}
}
