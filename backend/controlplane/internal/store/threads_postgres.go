package store

import (
	"context"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

func (s *PostgresStore) CreateThread(ctx context.Context, input domain.CreateThreadInput) (domain.ThreadRecord, error) {
	var thread domain.ThreadRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		q := s.queries.WithTx(tx)
		now := domain.Now()
		row, err := q.CreateThread(ctx, sqlc.CreateThreadParams{
			ThreadID:     domain.NewID("thread"),
			UserID:       input.UserID,
			Title:        nullableText(input.Title),
			Status:       string(domain.ThreadStatusActive),
			CreatedAt:    timestamptz(now),
			UpdatedAt:    timestamptz(now),
			LatestRunID:  pgtype.Text{},
			CheckpointID: pgtype.Text{},
			Summary:      pgtype.Text{},
			Metadata:     jsonBytes(input.Metadata),
		})
		if err != nil {
			return err
		}
		thread = threadFromRow(row)
		return insertThreadMessages(ctx, q, newThreadMessages(row.ThreadID, "", input.InitialMessages, now))
	})
	if err != nil {
		return domain.ThreadRecord{}, err
	}
	return thread, nil
}

func (s *PostgresStore) GetThread(ctx context.Context, threadID string) (domain.ThreadRecord, error) {
	row, err := s.queries.GetThread(ctx, threadID)
	if err != nil {
		return domain.ThreadRecord{}, mapPgError(err)
	}
	return threadFromRow(row), nil
}

func (s *PostgresStore) GetThreadForUser(ctx context.Context, threadID string, userID string) (domain.ThreadRecord, error) {
	row, err := s.queries.GetThreadForUser(ctx, sqlc.GetThreadForUserParams{
		ThreadID: threadID,
		UserID:   userID,
	})
	if err != nil {
		return domain.ThreadRecord{}, mapPgError(err)
	}
	thread := threadFromRow(row)
	if !threadVisibleForUserRead(thread) {
		return domain.ThreadRecord{}, ErrNotFound
	}
	return thread, nil
}

func (s *PostgresStore) UpdateThreadForUser(ctx context.Context, input domain.UpdateThreadInput) (domain.ThreadRecord, error) {
	row, err := s.queries.UpdateThreadForUser(ctx, sqlc.UpdateThreadForUserParams{
		ThreadID:  input.ThreadID,
		UserID:    input.UserID,
		Title:     nullableText(normalizedThreadTitle(input.Title)),
		Metadata:  jsonBytes(input.Metadata),
		UpdatedAt: timestamptz(domain.Now()),
	})
	if err != nil {
		return domain.ThreadRecord{}, mapPgError(err)
	}
	return threadFromRow(row), nil
}

// HardDeleteThreadForUser permanently removes a conversation and everything
// derived from it. There is no undo.
//
// This exists because the product promised erasure and performed concealment:
// the old path ran `UPDATE control_threads SET status='deleted'`, so not one row
// was removed, the schema's ON DELETE CASCADE chains never fired, and the whole
// transcript stayed readable in control_threads.metadata.frontend_state.
//
// The cascades were already declared and correct — they were simply unreachable.
// Deleting the thread row now does most of the work:
//
//	control_threads
//	  └─ control_thread_messages
//	  └─ control_runs
//	       └─ run event sequences
//	       └─ control_run_events
//	       └─ run leases
//	       └─ control_artifacts
//	       └─ worker checkpoints (deepagents_checkpoint_threads)
//
// Two things the cascades cannot reach, and why they are handled explicitly:
//
//  1. control_run_token_usage and control_run_token_usage_finalized key on
//     run_id with NO foreign key, so they would survive as orphans. They are
//     deleted here by run id, collected before the parent row goes.
//  2. The files of the runs are not in Postgres. The rows go with the cascade,
//     the bytes do not. The runs and the addresses of their artifacts are
//     returned so that the caller can delete the files after the transaction
//     commits: a problem with the disk must not roll back a deletion that the
//     user has already been told is permanent.
//
// Deliberately NOT touched: control_resources. Uploaded files are independent of
// conversations by design (no thread FK) and have their own hard-delete path in
// PurgeResource. Deleting a conversation must never delete the user's data.
//
// deepagents_checkpoint_threads is keyed to control_runs with ON DELETE
// CASCADE, so deleting the thread reaches temporary worker checkpoints too.
// The worker also deletes them on terminal acknowledgement and bounds abandoned
// rows with retention GC; the FK is the final erasure and anti-resurrection
// boundary for an explicitly hard-deleted conversation.
func (s *PostgresStore) HardDeleteThreadForUser(ctx context.Context, threadID string, userID string) (domain.ErasedThread, error) {
	threadID = strings.TrimSpace(threadID)
	userID = strings.TrimSpace(userID)
	if threadID == "" || userID == "" {
		return domain.ErasedThread{}, ErrNotFound
	}

	var erased domain.ErasedThread
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		// Ownership is asserted here, before anything is removed, so a mismatched
		// user can never cause a partial delete.
		var owned string
		if err := tx.QueryRow(ctx,
			`SELECT thread_id FROM control_threads WHERE thread_id = $1 AND user_id = $2 FOR UPDATE`,
			threadID, userID,
		).Scan(&owned); err != nil {
			return err
		}

		// Collect before deleting: after the cascade these rows are gone.
		runRows, _ := tx.Query(ctx, `SELECT run_id FROM control_runs WHERE thread_id = $1`, threadID)
		runIDs, err := pgx.CollectRows(runRows, pgx.RowTo[string])
		if err != nil {
			return err
		}
		erased.RunIDs = runIDs
		blobRows, _ := tx.Query(ctx, `
SELECT btrim(storage_uri) FROM control_artifacts
WHERE (thread_id = $1 OR run_id = ANY($2)) AND btrim(storage_uri) <> ''`, threadID, runIDs)
		erased.ArtifactURIs, err = pgx.CollectRows(blobRows, pgx.RowTo[string])
		if err != nil {
			return err
		}

		// Tables with NO foreign key at all. Nothing in the catalog points at these,
		// so they cannot be discovered below — they must be listed. They key on
		// run_id and would simply be orphaned, invisibly.
		for _, table := range []string{"control_run_token_usage", "control_run_token_usage_finalized"} {
			// Fixed identifiers from a literal slice, never user input.
			if _, err := tx.Exec(ctx, `DELETE FROM `+table+` WHERE run_id = ANY($1::text[])`, runIDs); err != nil {
				return err
			}
		}

		// Tables that DO reference us but without ON DELETE CASCADE. These are worse
		// than orphans: a NO ACTION foreign key makes Postgres raise on the parent
		// delete, so the transaction aborts and the user's delete fails outright.
		//
		// Discovered from the catalog rather than hardcoded, because the set is not
		// knowable from the checked-in schema and differs per deployment. schema.sql
		// declares none of them; the local compose database has two
		// (control_run_specs, control_calphad_validation_events) while the real
		// application database has nine, including several control_ultra_admission_*
		// tables that reference threads by thread_id rather than runs by run_id. A
		// hardcoded list was wrong the moment it was written and would rot again.
		//
		// Identifiers come from pg_class/pg_attribute — the catalog, never user
		// input — and are quoted with quote_ident before interpolation.
		refRows, _ := tx.Query(ctx, `
SELECT quote_ident(src.relname), quote_ident(a.attname), tgt.relname
FROM pg_constraint c
JOIN pg_class src ON src.oid = c.conrelid
JOIN pg_class tgt ON tgt.oid = c.confrelid
JOIN unnest(c.conkey) AS k(attnum) ON true
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum
WHERE c.contype = 'f'
  AND tgt.relname IN ('control_runs', 'control_threads')
  -- Only NO ACTION ('a') and RESTRICT ('r') actually block the parent delete.
  -- CASCADE ('c') and SET NULL ('n') resolve themselves, and trying to DELETE
  -- from a SET NULL referencer would be actively wrong here: several of these
  -- tables are append-only ledgers whose triggers raise on DELETE, so a sweep
  -- that touched them would abort the whole transaction.
  AND c.confdeltype IN ('a', 'r')`)
		type dependent struct{ Table, Column, Parent string }
		dependents, err := pgx.CollectRows(refRows, pgx.RowToStructByPos[dependent])
		if err != nil {
			return err
		}
		for _, d := range dependents {
			parentIDs := runIDs
			if d.Parent == "control_threads" {
				parentIDs = []string{threadID}
			}
			if _, err := tx.Exec(ctx, `DELETE FROM `+d.Table+` WHERE `+d.Column+` = ANY($1::text[])`, parentIDs); err != nil {
				return err
			}
		}

		// The parent row last: everything above depends on it still existing.
		tag, err := tx.Exec(ctx, `DELETE FROM control_threads WHERE thread_id = $1 AND user_id = $2`, threadID, userID)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return ErrNotFound
		}
		return nil
	})
	if err != nil {
		return domain.ErasedThread{}, err
	}
	return erased, nil
}

func (s *PostgresStore) ApplyGeneratedThreadTitle(ctx context.Context, input domain.ApplyGeneratedThreadTitleInput) (domain.ThreadRecord, error) {
	var thread domain.ThreadRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		q := s.queries.WithTx(tx)
		row, err := q.LockThread(ctx, input.ThreadID)
		if err != nil {
			return err
		}
		thread = threadFromRow(row)
		title := normalizedThreadTitle(input.Title)
		if title == "" || !generatedThreadTitleEligible(thread) {
			return nil
		}
		now := domain.Now()
		row, err = q.SetThreadTitle(ctx, sqlc.SetThreadTitleParams{
			ThreadID:  input.ThreadID,
			Title:     nullableText(title),
			Metadata:  jsonBytes(generatedThreadTitleMetadata(thread.Metadata, input, thread.Title, now)),
			UpdatedAt: timestamptz(now),
		})
		if err != nil {
			return err
		}
		thread = threadFromRow(row)
		return nil
	})
	if err != nil {
		return domain.ThreadRecord{}, err
	}
	return thread, nil
}

func (s *PostgresStore) ListThreadsForUser(ctx context.Context, userID string, limit int, offset int, status string) (domain.ThreadListPage, error) {
	resolvedLimit := limit32(limit, threadPageSize)
	resolvedOffset := max(offset, 0)
	resolvedStatus := strings.TrimSpace(status)
	totalCount, err := s.queries.CountThreadsForUser(ctx, sqlc.CountThreadsForUserParams{
		UserID:  userID,
		Column2: resolvedStatus,
	})
	if err != nil {
		return domain.ThreadListPage{}, err
	}
	rows, err := s.queries.ListThreadsForUser(ctx, sqlc.ListThreadsForUserParams{
		UserID:  userID,
		Column2: resolvedStatus,
		Limit:   resolvedLimit,
		Offset:  int32(resolvedOffset),
	})
	if err != nil {
		return domain.ThreadListPage{}, err
	}
	threads := make([]domain.ThreadRecord, 0, len(rows))
	for _, row := range rows {
		threads = append(threads, threadFromRow(row))
	}
	return domain.ThreadListPage{
		Threads:    threads,
		TotalCount: int(totalCount),
		Limit:      int(resolvedLimit),
		Offset:     resolvedOffset,
	}, nil
}

func (s *PostgresStore) ListThreadMessages(ctx context.Context, threadID string) ([]domain.ThreadMessage, error) {
	rows, err := s.queries.ListThreadMessages(ctx, threadID)
	if err != nil {
		return nil, err
	}
	messages := make([]domain.ThreadMessage, 0, len(rows))
	for _, row := range rows {
		messages = append(messages, threadMessageFromRow(row))
	}
	return messages, nil
}

// ListThreadMessagePageForUser returns a "load earlier" page of a thread's messages. It currently
// loads the (small) message set and pages in Go; the limit+before-cursor contract is keyset-friendly
// so this can become a single keyset query if thread sizes ever warrant it, without changing callers.
func (s *PostgresStore) ListThreadMessagePageForUser(
	ctx context.Context,
	threadID string,
	userID string,
	beforeMessageID string,
	limit int,
) ([]domain.ThreadMessage, bool, error) {
	all, err := s.ListThreadMessagesForUser(ctx, threadID, userID)
	if err != nil {
		return nil, false, err
	}
	page, hasMore := pageThreadMessagesTail(all, beforeMessageID, limit)
	return page, hasMore, nil
}

func (s *PostgresStore) ListThreadMessagesForUser(ctx context.Context, threadID string, userID string) ([]domain.ThreadMessage, error) {
	if _, err := s.GetThreadForUser(ctx, threadID, userID); err != nil {
		return nil, err
	}
	rows, err := s.queries.ListThreadMessagesForUser(ctx, sqlc.ListThreadMessagesForUserParams{
		ThreadID: threadID,
		UserID:   userID,
	})
	if err != nil {
		return nil, err
	}
	messages := make([]domain.ThreadMessage, 0, len(rows))
	for _, row := range rows {
		messages = append(messages, threadMessageFromRow(row))
	}
	return messages, nil
}

func (s *PostgresStore) AppendThreadMessage(ctx context.Context, message domain.ThreadMessage) (domain.ThreadMessage, error) {
	if message.MessageID == "" {
		message.MessageID = domain.NewID("msg")
	}
	if message.CreatedAt.IsZero() {
		message.CreatedAt = domain.Now()
	}
	row, err := insertThreadMessage(ctx, s.queries, message)
	if err != nil {
		return domain.ThreadMessage{}, mapPgError(err)
	}
	return threadMessageFromRow(row), nil
}

func insertThreadMessage(ctx context.Context, q *sqlc.Queries, message domain.ThreadMessage) (sqlc.ControlThreadMessage, error) {
	return q.InsertThreadMessage(ctx, sqlc.InsertThreadMessageParams{
		MessageID: message.MessageID,
		ThreadID:  message.ThreadID,
		Role:      message.Role,
		Content:   message.Content,
		CreatedAt: timestamptz(message.CreatedAt),
		Metadata:  jsonBytes(message.Metadata),
		RunID:     nullableText(message.RunID),
	})
}

func insertThreadMessages(ctx context.Context, q *sqlc.Queries, messages []domain.ThreadMessage) error {
	for _, message := range messages {
		if _, err := insertThreadMessage(ctx, q, message); err != nil {
			return err
		}
	}
	return nil
}

func threadFromRow(row sqlc.ControlThread) domain.ThreadRecord {
	return domain.ThreadRecord{
		ThreadID:     row.ThreadID,
		UserID:       row.UserID,
		Title:        textValue(row.Title),
		Status:       domain.ThreadStatus(row.Status),
		CreatedAt:    timeValue(row.CreatedAt),
		UpdatedAt:    timeValue(row.UpdatedAt),
		LatestRunID:  textValue(row.LatestRunID),
		CheckpointID: textValue(row.CheckpointID),
		Summary:      textValue(row.Summary),
		Metadata:     jsonMap(row.Metadata),
	}
}

func threadMessageFromRow(row sqlc.ControlThreadMessage) domain.ThreadMessage {
	return domain.ThreadMessage{
		MessageID: row.MessageID,
		ThreadID:  row.ThreadID,
		Role:      row.Role,
		Content:   row.Content,
		CreatedAt: timeValue(row.CreatedAt),
		Metadata:  jsonMap(row.Metadata),
		RunID:     textValue(row.RunID),
		RemovedAt: timeValue(row.RemovedAt),
	}
}
