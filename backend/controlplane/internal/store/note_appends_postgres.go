package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
)

type storedNoteDirectAppendOperation struct {
	domain.NoteDirectAppendOperationRecord
	AppendStartByte int
	AppendSHA256    string
}

// o is an append that the owner of the note asked for.
const noteDirectAppendOperationColumns = `o.operation_id, o.note_id, (SELECT title FROM control_notes WHERE note_id = o.note_id), o.user_id,
  o.idempotency_key, o.request_digest, o.before_revision, o.after_revision, COALESCE(o.undo_revision, 0), o.appended_bytes,
  o.before_content_digest, o.after_content_digest, o.append_start_byte, o.append_sha256, o.created_at, o.undone_at`

func scanNoteDirectAppendOperation(row scanner) (storedNoteDirectAppendOperation, error) {
	var record storedNoteDirectAppendOperation
	if err := row.Scan(
		&record.OperationID, &record.NoteID, &record.NoteTitle, &record.UserID,
		&record.IdempotencyKey, &record.RequestDigest, &record.BeforeRevision,
		&record.AfterRevision, &record.UndoRevision, &record.AppendedBytes,
		&record.BeforeContentDigest, &record.AfterContentDigest,
		&record.AppendStartByte, &record.AppendSHA256, &record.CreatedAt,
		&record.UndoneAt,
	); err != nil {
		return storedNoteDirectAppendOperation{}, mapPgError(err)
	}
	return record, nil
}

func (record storedNoteDirectAppendOperation) public() domain.NoteDirectAppendOperationRecord {
	return record.NoteDirectAppendOperationRecord
}

func (s *PostgresStore) DirectAppendNoteForUser(ctx context.Context, input domain.DirectNoteAppendInput) (domain.NoteDirectAppendOperationRecord, bool, error) {
	if strings.TrimSpace(input.IdempotencyKey) == "" || input.RequestDigest == "" {
		return domain.NoteDirectAppendOperationRecord{}, false, ErrConflict
	}
	var operation domain.NoteDirectAppendOperationRecord
	appended := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		// Serialize one owner's retry key before any Note lock or mutation. Hash
		// collisions only over-serialize; the exact owner/key lookup remains the
		// authority and prevents a key from being rebound to another request.
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`, input.UserID, input.IdempotencyKey); err != nil {
			return err
		}
		existing, found, err := findNoteDirectAppendReplay(ctx, tx, input.UserID, input.IdempotencyKey, input.RequestDigest)
		if err != nil {
			return err
		}
		if found {
			operation = existing
			return nil
		}
		if input.OperationID == "" || input.NoteID == "" || input.ExpectedRevision <= 0 ||
			strings.TrimSpace(input.BodyMarkdown) == "" || len(input.BodyMarkdown) > maxNoteAppendBodyBytes {
			return ErrConflict
		}

		note, err := scanNote(tx.QueryRow(ctx,
			`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2 FOR UPDATE`,
			input.NoteID, input.UserID))
		if err != nil {
			return err
		}
		if note.Revision != input.ExpectedRevision {
			return ErrNoteRevisionConflict
		}
		suffix := noteAppendSuffix(note.BodyMarkdown, input.BodyMarkdown)
		if len(note.BodyMarkdown)+len(suffix) > maxStoredNoteBodyBytes {
			return ErrNoteAppendNotCommitted
		}
		startByte := len(note.BodyMarkdown)
		beforeDigest := note.ContentDigest
		note.BodyMarkdown += suffix
		note.ContentDigest = domain.ComputeNoteContentDigest(note.Title, note.BodyMarkdown)
		note, err = scanNote(tx.QueryRow(ctx, `
UPDATE control_notes SET body_markdown = $3, revision = revision + 1,
  content_digest = $4, updated_at = now(), content_updated_at = now()
WHERE note_id = $1 AND user_id = $2 AND revision = $5
RETURNING `+noteColumns, note.NoteID, input.UserID, note.BodyMarkdown,
			note.ContentDigest, input.ExpectedRevision))
		if errors.Is(err, ErrNotFound) {
			return ErrNoteRevisionConflict
		}
		if err != nil {
			return err
		}
		stored, err := scanNoteDirectAppendOperation(tx.QueryRow(ctx, `
INSERT INTO control_note_direct_append_operations AS o (
  operation_id, user_id, note_id, idempotency_key, request_digest,
  before_revision, after_revision, append_start_byte, appended_bytes,
  append_sha256, before_content_digest, after_content_digest, created_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, now())
RETURNING `+noteDirectAppendOperationColumns,
			input.OperationID, input.UserID, input.NoteID, input.IdempotencyKey,
			input.RequestDigest, input.ExpectedRevision, note.Revision, startByte,
			len(suffix), domain.NoteBodySHA256(suffix), beforeDigest,
			note.ContentDigest))
		if err != nil {
			return err
		}
		operation, appended = stored.public(), true
		return nil
	})
	if err != nil {
		return domain.NoteDirectAppendOperationRecord{}, false, err
	}
	return operation, appended, nil
}

// FindNoteDirectAppendReplayForUser resolves the permanent content-free receipt
// for a live exact append retry without consulting current revision/liveness or
// applying today's mutable append validation.
func (s *PostgresStore) FindNoteDirectAppendReplayForUser(ctx context.Context, userID string, idempotencyKey string, requestDigest string) (domain.NoteDirectAppendOperationRecord, bool, error) {
	return findNoteDirectAppendReplay(ctx, s.pool, userID, idempotencyKey, requestDigest)
}

func findNoteDirectAppendReplay(ctx context.Context, db sqlc.DBTX, userID string, idempotencyKey string, requestDigest string) (domain.NoteDirectAppendOperationRecord, bool, error) {
	existing, err := scanNoteDirectAppendOperation(db.QueryRow(ctx, `
SELECT `+noteDirectAppendOperationColumns+`
FROM control_note_direct_append_operations o
WHERE o.user_id = $1 AND o.idempotency_key = $2`, userID, idempotencyKey))
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return domain.NoteDirectAppendOperationRecord{}, false, nil
		}
		return domain.NoteDirectAppendOperationRecord{}, false, err
	}
	if existing.RequestDigest != requestDigest {
		return domain.NoteDirectAppendOperationRecord{}, true, ErrNoteAppendIdempotencyConflict
	}
	return existing.public(), true, nil
}

func (s *PostgresStore) UndoDirectNoteAppendForUser(ctx context.Context, input domain.UndoDirectNoteAppendInput) (domain.NoteDirectAppendOperationRecord, error) {
	var operation storedNoteDirectAppendOperation
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		operation, err = scanNoteDirectAppendOperation(tx.QueryRow(ctx, `
SELECT `+noteDirectAppendOperationColumns+`
FROM control_note_direct_append_operations o
WHERE o.operation_id = $1 AND o.user_id = $2
FOR UPDATE`, input.OperationID, input.UserID))
		if err != nil {
			return err
		}
		if operation.UndoneAt != nil {
			return nil
		}
		note, err := scanNote(tx.QueryRow(ctx,
			`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2 FOR UPDATE`,
			operation.NoteID, input.UserID))
		if err != nil {
			return err
		}
		endByte := operation.AppendStartByte + operation.AppendedBytes
		if note.Revision != operation.AfterRevision || operation.AppendStartByte < 0 ||
			operation.AppendedBytes <= 0 || endByte != len(note.BodyMarkdown) ||
			domain.NoteBodySHA256(note.BodyMarkdown[operation.AppendStartByte:endByte]) != operation.AppendSHA256 {
			return ErrNoteUndoConflict
		}
		note.BodyMarkdown = note.BodyMarkdown[:operation.AppendStartByte]
		note.ContentDigest = domain.ComputeNoteContentDigest(note.Title, note.BodyMarkdown)
		note, err = scanNote(tx.QueryRow(ctx, `
UPDATE control_notes SET body_markdown = $3, revision = revision + 1,
  content_digest = $4, updated_at = now(), content_updated_at = now()
WHERE note_id = $1 AND user_id = $2 AND revision = $5
RETURNING `+noteColumns, note.NoteID, input.UserID, note.BodyMarkdown,
			note.ContentDigest, operation.AfterRevision))
		if errors.Is(err, ErrNotFound) {
			return ErrNoteUndoConflict
		}
		if err != nil {
			return err
		}
		operation, err = scanNoteDirectAppendOperation(tx.QueryRow(ctx, `
UPDATE control_note_direct_append_operations AS o
SET undone_at = now(), undo_revision = $3
WHERE o.operation_id = $1 AND o.user_id = $2
RETURNING `+noteDirectAppendOperationColumns, input.OperationID, input.UserID, note.Revision))
		return err
	})
	if err != nil {
		return domain.NoteDirectAppendOperationRecord{}, err
	}
	return operation.public(), nil
}

func (s *PostgresStore) CreateNoteAppendProposal(ctx context.Context, input domain.CreateNoteAppendProposalInput) (domain.NoteAppendProposalRecord, error) {
	if strings.TrimSpace(input.IdempotencyKey) == "" || input.RequestDigest == "" ||
		strings.TrimSpace(input.BodyMarkdown) == "" || len(input.BodyMarkdown) > maxNoteAppendBodyBytes ||
		input.ExpectedRevision <= 0 || input.ReadTokenHash == "" {
		return domain.NoteAppendProposalRecord{}, ErrConflict
	}
	var proposal domain.NoteAppendProposalRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		found := false
		proposal, found, err = findExistingNoteProposal(ctx, tx, input)
		if err != nil || found {
			return err
		}

		var currentRevision int64
		err = tx.QueryRow(ctx, `
SELECT n.revision
FROM control_note_read_grants g
JOIN control_notes n ON n.note_id = g.note_id AND n.user_id = g.user_id
WHERE g.token_hash = $1 AND g.run_id = $2 AND g.user_id = $3
  AND g.note_id = $4 AND g.revision = $5 AND g.expires_at > now()
FOR UPDATE OF n`, input.ReadTokenHash, input.RunID, input.UserID,
			input.NoteID, input.ExpectedRevision).Scan(&currentRevision)
		if errors.Is(err, pgx.ErrNoRows) {
			return ErrNoteReadTokenInvalid
		}
		if err != nil {
			return err
		}
		if currentRevision != input.ExpectedRevision {
			return ErrNoteRevisionConflict
		}

		proposal, err = scanNoteAppendProposal(tx.QueryRow(ctx, `
INSERT INTO control_note_append_proposals AS p (
  proposal_id, run_id, user_id, note_id, base_revision, body_markdown,
  body_sha256, idempotency_key, request_digest, status, expires_at,
  created_at, updated_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'pending', $10, now(), now())
ON CONFLICT DO NOTHING
RETURNING `+noteAppendProposalColumns,
			input.ProposalID, input.RunID, input.UserID, input.NoteID,
			input.ExpectedRevision, input.BodyMarkdown, domain.NoteBodySHA256(input.BodyMarkdown),
			input.IdempotencyKey, input.RequestDigest, input.ExpiresAt))
		if !errors.Is(err, ErrNotFound) {
			return err
		}
		proposal, found, err = findExistingNoteProposal(ctx, tx, input)
		if err == nil && !found {
			return ErrConflict
		}
		return err
	})
	if err != nil {
		return domain.NoteAppendProposalRecord{}, err
	}
	return proposal, nil
}

func findExistingNoteProposal(ctx context.Context, tx pgx.Tx, input domain.CreateNoteAppendProposalInput) (domain.NoteAppendProposalRecord, bool, error) {
	existing, err := scanNoteAppendProposal(tx.QueryRow(ctx, `
SELECT `+noteAppendProposalColumns+`
FROM control_note_append_proposals p
WHERE p.run_id = $1 AND p.user_id = $2 AND p.idempotency_key = $3`,
		input.RunID, input.UserID, input.IdempotencyKey))
	if errors.Is(err, ErrNotFound) {
		existing, err = scanNoteAppendProposal(tx.QueryRow(ctx, `
SELECT `+noteAppendProposalColumns+`
FROM control_note_append_proposals p
WHERE p.run_id = $1 AND p.user_id = $2 AND p.note_id = $3
  AND p.base_revision = $4 AND p.body_sha256 = $5
  AND p.status IN ('pending', 'committed')`, input.RunID,
			input.UserID, input.NoteID, input.ExpectedRevision,
			domain.NoteBodySHA256(input.BodyMarkdown)))
	}
	if errors.Is(err, ErrNotFound) {
		return domain.NoteAppendProposalRecord{}, false, nil
	}
	if err != nil {
		return domain.NoteAppendProposalRecord{}, false, err
	}
	if existing.RequestDigest != input.RequestDigest {
		return domain.NoteAppendProposalRecord{}, true, ErrNoteAppendIdempotencyConflict
	}
	return existing, true, nil
}

func (s *PostgresStore) GetNoteAppendProposalForUser(ctx context.Context, proposalID string, userID string) (domain.NoteAppendProposalRecord, error) {
	if _, err := s.pool.Exec(ctx, `
UPDATE control_note_append_proposals SET status = 'expired', body_markdown = '', updated_at = now()
WHERE proposal_id = $1 AND user_id = $2 AND status = 'pending' AND expires_at <= now()`, proposalID, userID); err != nil {
		return domain.NoteAppendProposalRecord{}, mapPgError(err)
	}
	return scanNoteAppendProposal(s.pool.QueryRow(ctx, `
SELECT `+noteAppendProposalColumns+`
FROM control_note_append_proposals p
WHERE p.proposal_id = $1 AND p.user_id = $2`, proposalID, userID))
}

func (s *PostgresStore) ExpireNoteAppendProposals(ctx context.Context, now time.Time, limit int) (int, error) {
	_ = now // PostgreSQL time is authoritative for expiry decisions.
	if limit <= 0 || limit > 1000 {
		limit = 200
	}
	tag, err := s.pool.Exec(ctx, `
WITH expired AS (
  SELECT proposal_id
  FROM control_note_append_proposals
  WHERE status = 'pending' AND expires_at <= now()
  ORDER BY expires_at
  LIMIT $1
  FOR UPDATE SKIP LOCKED
)
UPDATE control_note_append_proposals p
SET status = 'expired', body_markdown = '', updated_at = now()
FROM expired
WHERE p.proposal_id = expired.proposal_id`, limit)
	if err != nil {
		return 0, mapPgError(err)
	}
	return int(tag.RowsAffected()), nil
}

// p is an append that a run proposes to the owner of the note.
const noteAppendProposalColumns = `p.proposal_id, p.run_id, p.note_id, (SELECT title FROM control_notes WHERE note_id = p.note_id), p.user_id,
  p.base_revision, p.body_markdown, p.body_sha256, p.committed_body_sha256, p.idempotency_key, p.request_digest, p.status,
  COALESCE(p.operation_id, ''), p.expires_at, p.created_at, p.updated_at`

// scanNoteAppendProposal reads noteAppendProposalColumns, and into others what the query returns after them.
func scanNoteAppendProposal(row scanner, others ...any) (domain.NoteAppendProposalRecord, error) {
	var record domain.NoteAppendProposalRecord
	if err := row.Scan(append([]any{
		&record.ProposalID, &record.RunID, &record.NoteID, &record.NoteTitle,
		&record.UserID, &record.BaseRevision, &record.BodyMarkdown,
		&record.BodySHA256, &record.CommittedBodySHA256, &record.IdempotencyKey,
		&record.RequestDigest, &record.Status, &record.OperationID,
		&record.ExpiresAt, &record.CreatedAt, &record.UpdatedAt,
	}, others...)...); err != nil {
		return domain.NoteAppendProposalRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) CommitNoteAppendProposalForUser(ctx context.Context, input domain.CommitNoteAppendProposalInput) (domain.NoteAppendOperationRecord, error) {
	var operation storedNoteAppendOperation
	expired := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		var active bool
		proposal, err := scanNoteAppendProposal(tx.QueryRow(ctx, `
SELECT `+noteAppendProposalColumns+`, p.expires_at > now()
FROM control_note_append_proposals p
WHERE p.proposal_id = $1 AND p.user_id = $2
FOR UPDATE`, input.ProposalID, input.UserID), &active)
		if err != nil {
			return err
		}
		if proposal.Status == domain.NoteAppendProposalStatusCommitted {
			if input.BodyMarkdown != nil && domain.NoteBodySHA256(*input.BodyMarkdown) != proposal.CommittedBodySHA256 {
				return ErrConflict
			}
			operation, err = scanNoteAppendOperation(tx.QueryRow(ctx, `
SELECT `+noteAppendOperationColumns+`
FROM control_note_append_operations o
WHERE o.operation_id = $1 AND o.user_id = $2`, proposal.OperationID, input.UserID))
			return err
		}
		if proposal.Status != domain.NoteAppendProposalStatusPending {
			return ErrNoteProposalExpired
		}
		if !active {
			expired = true
			_, err := tx.Exec(ctx, `UPDATE control_note_append_proposals SET status = 'expired', body_markdown = '', updated_at = now() WHERE proposal_id = $1`, proposal.ProposalID)
			return err
		}
		body := proposal.BodyMarkdown
		if input.BodyMarkdown != nil {
			body = *input.BodyMarkdown
		}
		if strings.TrimSpace(body) == "" || len(body) > maxNoteAppendBodyBytes {
			return ErrConflict
		}
		note, err := scanNote(tx.QueryRow(ctx,
			`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2 FOR UPDATE`,
			proposal.NoteID, input.UserID))
		if err != nil {
			return err
		}
		if note.Revision != proposal.BaseRevision {
			return ErrNoteRevisionConflict
		}
		suffix := noteAppendSuffix(note.BodyMarkdown, body)
		if len(note.BodyMarkdown)+len(suffix) > maxStoredNoteBodyBytes {
			return ErrConflict
		}
		startByte := len(note.BodyMarkdown)
		beforeDigest := note.ContentDigest
		note.BodyMarkdown += suffix
		note.ContentDigest = domain.ComputeNoteContentDigest(note.Title, note.BodyMarkdown)
		note, err = scanNote(tx.QueryRow(ctx, `
UPDATE control_notes SET body_markdown = $3, revision = revision + 1,
  content_digest = $4, updated_at = now(), content_updated_at = now()
WHERE note_id = $1 AND user_id = $2 AND revision = $5
RETURNING `+noteColumns, note.NoteID, input.UserID, note.BodyMarkdown,
			note.ContentDigest, proposal.BaseRevision))
		if errors.Is(err, ErrNotFound) {
			return ErrNoteRevisionConflict
		}
		if err != nil {
			return err
		}
		operation, err = scanNoteAppendOperation(tx.QueryRow(ctx, `
INSERT INTO control_note_append_operations AS o (
  operation_id, proposal_id, run_id, user_id, note_id, before_revision,
  after_revision, append_start_byte, appended_bytes, append_sha256,
  before_content_digest, after_content_digest, created_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, now())
RETURNING `+noteAppendOperationColumns,
			input.OperationID, proposal.ProposalID, proposal.RunID,
			input.UserID, proposal.NoteID, proposal.BaseRevision, note.Revision,
			startByte, len(suffix), domain.NoteBodySHA256(suffix), beforeDigest,
			note.ContentDigest))
		if err != nil {
			return err
		}
		_, err = tx.Exec(ctx, `
UPDATE control_note_append_proposals
SET status = 'committed', body_markdown = '', committed_body_sha256 = $2,
    operation_id = $3, updated_at = now()
WHERE proposal_id = $1`, proposal.ProposalID, domain.NoteBodySHA256(body), operation.OperationID)
		return err
	})
	if err != nil {
		return domain.NoteAppendOperationRecord{}, err
	}
	if expired {
		return domain.NoteAppendOperationRecord{}, ErrNoteProposalExpired
	}
	return operation.public(), nil
}

type storedNoteAppendOperation struct {
	domain.NoteAppendOperationRecord
	AppendStartByte int
	AppendSHA256    string
}

// o is an append that a run proposed and the owner of the note accepted.
const noteAppendOperationColumns = `o.operation_id, o.proposal_id, o.run_id, o.note_id, (SELECT title FROM control_notes WHERE note_id = o.note_id), o.user_id,
  o.before_revision, o.after_revision, COALESCE(o.undo_revision, 0), o.appended_bytes, o.before_content_digest, o.after_content_digest,
  o.append_start_byte, o.append_sha256, o.created_at, o.undone_at`

func scanNoteAppendOperation(row scanner) (storedNoteAppendOperation, error) {
	var record storedNoteAppendOperation
	if err := row.Scan(
		&record.OperationID, &record.ProposalID, &record.RunID, &record.NoteID,
		&record.NoteTitle, &record.UserID, &record.BeforeRevision,
		&record.AfterRevision, &record.UndoRevision, &record.AppendedBytes,
		&record.BeforeContentDigest, &record.AfterContentDigest,
		&record.AppendStartByte, &record.AppendSHA256, &record.CreatedAt,
		&record.UndoneAt,
	); err != nil {
		return storedNoteAppendOperation{}, mapPgError(err)
	}
	return record, nil
}

func (record storedNoteAppendOperation) public() domain.NoteAppendOperationRecord {
	return record.NoteAppendOperationRecord
}

func (s *PostgresStore) GetNoteAppendOperationForUser(ctx context.Context, operationID string, userID string) (domain.NoteAppendOperationRecord, error) {
	record, err := scanNoteAppendOperation(s.pool.QueryRow(ctx, `
SELECT `+noteAppendOperationColumns+`
FROM control_note_append_operations o
WHERE o.operation_id = $1 AND o.user_id = $2`, operationID, userID))
	return record.public(), err
}

func (s *PostgresStore) UndoNoteAppendOperationForUser(ctx context.Context, input domain.UndoNoteAppendOperationInput) (domain.NoteAppendOperationRecord, error) {
	var operation storedNoteAppendOperation
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		operation, err = scanNoteAppendOperation(tx.QueryRow(ctx, `
SELECT `+noteAppendOperationColumns+`
FROM control_note_append_operations o
WHERE o.operation_id = $1 AND o.user_id = $2
FOR UPDATE`, input.OperationID, input.UserID))
		if err != nil {
			return err
		}
		if operation.UndoneAt != nil {
			return nil
		}
		note, err := scanNote(tx.QueryRow(ctx,
			`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2 FOR UPDATE`,
			operation.NoteID, input.UserID))
		if err != nil {
			return err
		}
		endByte := operation.AppendStartByte + operation.AppendedBytes
		if note.Revision != operation.AfterRevision || operation.AppendStartByte < 0 ||
			operation.AppendedBytes <= 0 || endByte != len(note.BodyMarkdown) ||
			domain.NoteBodySHA256(note.BodyMarkdown[operation.AppendStartByte:endByte]) != operation.AppendSHA256 {
			return ErrNoteUndoConflict
		}
		note.BodyMarkdown = note.BodyMarkdown[:operation.AppendStartByte]
		note.ContentDigest = domain.ComputeNoteContentDigest(note.Title, note.BodyMarkdown)
		note, err = scanNote(tx.QueryRow(ctx, `
UPDATE control_notes SET body_markdown = $3, revision = revision + 1,
  content_digest = $4, updated_at = now(), content_updated_at = now()
WHERE note_id = $1 AND user_id = $2 AND revision = $5
RETURNING `+noteColumns, note.NoteID, input.UserID, note.BodyMarkdown,
			note.ContentDigest, operation.AfterRevision))
		if errors.Is(err, ErrNotFound) {
			return ErrNoteUndoConflict
		}
		if err != nil {
			return err
		}
		operation, err = scanNoteAppendOperation(tx.QueryRow(ctx, `
UPDATE control_note_append_operations AS o
SET undone_at = now(), undo_revision = $3
WHERE o.operation_id = $1 AND o.user_id = $2
RETURNING `+noteAppendOperationColumns, input.OperationID, input.UserID, note.Revision))
		return err
	})
	if err != nil {
		return domain.NoteAppendOperationRecord{}, err
	}
	return operation.public(), nil
}

func noteAppendSuffix(existing string, addition string) string {
	if existing == "" || strings.HasSuffix(existing, "\n\n") {
		return addition
	}
	if strings.HasSuffix(existing, "\n") {
		return "\n" + addition
	}
	return "\n\n" + addition
}
