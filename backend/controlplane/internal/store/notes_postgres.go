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

const (
	noteColumns             = `note_id, user_id, org_id, title, body_markdown, pinned, editor_mode, revision, content_digest, created_at, updated_at, COALESCE(content_updated_at, updated_at) AS content_updated_at`
	notesSnippetSourceLimit = "500"
	maxStoredNoteBodyBytes  = 2 << 20
	maxNoteAppendBodyBytes  = 32 << 10
	maxNoteSearchCalls      = 32
	maxNoteReadCalls        = 64
	maxNoteReadBytes        = 512 << 10
	maxNoteReadCallBytes    = 16 * 4 * 1024
	noteSearchQueryTimeout  = 2 * time.Second
)

func scanNote(row scanner) (domain.NoteRecord, error) {
	var record domain.NoteRecord
	var orgID *string
	if err := row.Scan(
		&record.NoteID, &record.UserID, &orgID, &record.Title,
		&record.BodyMarkdown, &record.Pinned, &record.EditorMode,
		&record.Revision, &record.ContentDigest, &record.CreatedAt,
		&record.UpdatedAt, &record.ContentUpdatedAt,
	); err != nil {
		return domain.NoteRecord{}, mapPgError(err)
	}
	if orgID != nil {
		record.OrgID = *orgID
	}
	ensureNoteIdentity(&record)
	return record, nil
}

func ensureNoteIdentity(record *domain.NoteRecord) {
	if record.Revision <= 0 {
		record.Revision = 1
	}
	if record.ContentDigest == "" {
		record.ContentDigest = domain.ComputeNoteContentDigest(record.Title, record.BodyMarkdown)
	}
	if record.ContentUpdatedAt.IsZero() {
		record.ContentUpdatedAt = record.UpdatedAt
		if record.ContentUpdatedAt.IsZero() {
			record.ContentUpdatedAt = record.CreatedAt
		}
	}
}

func (s *PostgresStore) CreateNote(ctx context.Context, record domain.NoteRecord) (domain.NoteRecord, error) {
	ensureNoteIdentity(&record)
	return scanNote(s.pool.QueryRow(ctx, `
INSERT INTO control_notes (
  note_id, user_id, org_id, title, body_markdown, pinned, editor_mode,
  revision, content_digest, created_at, updated_at, content_updated_at
)
VALUES ($1, $2, NULLIF($3, ''), $4, $5, $6, $7, $8, $9, $10, now(), now())
RETURNING `+noteColumns,
		record.NoteID, record.UserID, record.OrgID, record.Title,
		record.BodyMarkdown, record.Pinned, record.EditorMode,
		record.Revision, record.ContentDigest, record.CreatedAt,
	))
}

func (s *PostgresStore) CreateNoteForUserIdempotent(ctx context.Context, input domain.CreateNoteIdempotentInput) (domain.NoteRecord, bool, error) {
	record := input.Record
	if record.UserID == "" || record.NoteID == "" || strings.TrimSpace(input.IdempotencyKey) == "" || input.RequestDigest == "" {
		return domain.NoteRecord{}, false, ErrConflict
	}
	if record.EditorMode == "" {
		record.EditorMode = domain.NoteEditorModeMarkdown
	}
	ensureNoteIdentity(&record)
	created := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))`, record.UserID, input.IdempotencyKey); err != nil {
			return err
		}
		existing, found, err := findNoteCreateReplay(ctx, tx, record.UserID, input.IdempotencyKey, input.RequestDigest)
		if err != nil {
			return err
		}
		if found {
			record = existing
			return nil
		}
		record, err = scanNote(tx.QueryRow(ctx, `
INSERT INTO control_notes (
  note_id, user_id, org_id, title, body_markdown, pinned, editor_mode,
  revision, content_digest, created_at, updated_at, content_updated_at
)
VALUES ($1, $2, NULLIF($3, ''), $4, $5, $6, $7, $8, $9, $10, now(), now())
RETURNING `+noteColumns,
			record.NoteID, record.UserID, record.OrgID, record.Title,
			record.BodyMarkdown, record.Pinned, record.EditorMode,
			record.Revision, record.ContentDigest, record.CreatedAt,
		))
		if err != nil {
			return err
		}
		created = true
		_, err = tx.Exec(ctx, `
INSERT INTO control_note_create_receipts (
  user_id, idempotency_key, request_digest, note_id, created_at
)
VALUES ($1, $2, $3, $4, $5)`, record.UserID, input.IdempotencyKey,
			input.RequestDigest, record.NoteID, record.CreatedAt)
		return err
	})
	if err != nil {
		return domain.NoteRecord{}, false, err
	}
	return record, created, nil
}

// FindNoteCreateReplayForUser resolves only an existing owner-scoped receipt.
// It performs no validation-dependent create, allowing the HTTP layer to honor
// a historical exact replay before applying today's mutable write rules.
func (s *PostgresStore) FindNoteCreateReplayForUser(ctx context.Context, userID string, idempotencyKey string, requestDigest string) (domain.NoteRecord, bool, error) {
	return findNoteCreateReplay(ctx, s.pool, userID, idempotencyKey, requestDigest)
}

func findNoteCreateReplay(ctx context.Context, db sqlc.DBTX, userID string, idempotencyKey string, requestDigest string) (domain.NoteRecord, bool, error) {
	var existingDigest *string
	var existingNoteID *string
	err := db.QueryRow(ctx, `
SELECT request_digest, note_id
FROM control_note_create_receipts
WHERE user_id = $1 AND idempotency_key = $2`, userID, idempotencyKey).Scan(&existingDigest, &existingNoteID)
	if err != nil {
		mapped := mapPgError(err)
		if errors.Is(mapped, ErrNotFound) {
			return domain.NoteRecord{}, false, nil
		}
		return domain.NoteRecord{}, false, mapped
	}
	if existingNoteID == nil || *existingNoteID == "" {
		return domain.NoteRecord{}, true, ErrNoteCreateReplayDeleted
	}
	if existingDigest == nil {
		return domain.NoteRecord{}, true, ErrConflict
	}
	if *existingDigest != requestDigest {
		return domain.NoteRecord{}, true, ErrNoteCreateIdempotencyConflict
	}
	existing, err := scanNote(db.QueryRow(ctx,
		`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2`,
		*existingNoteID, userID,
	))
	if errors.Is(err, ErrNotFound) {
		return domain.NoteRecord{}, true, ErrNoteCreateReplayDeleted
	}
	if err != nil {
		return domain.NoteRecord{}, true, err
	}
	return existing, true, nil
}

func (s *PostgresStore) GetNoteForUser(ctx context.Context, noteID string, userID string) (domain.NoteRecord, error) {
	return scanNote(s.pool.QueryRow(ctx,
		`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2`,
		noteID, userID,
	))
}

func (s *PostgresStore) UpdateNoteForUser(ctx context.Context, noteID string, userID string, input domain.NoteUpdateInput) (domain.NoteRecord, error) {
	var record domain.NoteRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		record, err = scanNote(tx.QueryRow(ctx,
			`SELECT `+noteColumns+` FROM control_notes WHERE note_id = $1 AND user_id = $2 FOR UPDATE`,
			noteID, userID,
		))
		if err != nil {
			return err
		}
		if input.ExpectedRevision <= 0 || record.Revision != input.ExpectedRevision {
			return ErrNoteRevisionConflict
		}
		contentChanged := noteContentWillChange(record, input)
		applyNoteUpdate(&record, input)
		record.ContentDigest = domain.ComputeNoteContentDigest(record.Title, record.BodyMarkdown)
		record, err = scanNote(tx.QueryRow(ctx, `
UPDATE control_notes SET
  title = $3, body_markdown = $4, pinned = $5, editor_mode = $6,
  revision = revision + 1, content_digest = $7, updated_at = now(),
  content_updated_at = CASE WHEN $8 THEN now() ELSE COALESCE(content_updated_at, updated_at) END
WHERE note_id = $1 AND user_id = $2 AND revision = $9
RETURNING `+noteColumns,
			noteID, userID, record.Title, record.BodyMarkdown, record.Pinned,
			record.EditorMode, record.ContentDigest, contentChanged, input.ExpectedRevision,
		))
		if errors.Is(err, ErrNotFound) {
			return ErrNoteRevisionConflict
		}
		return err
	})
	if err != nil {
		return domain.NoteRecord{}, err
	}
	return record, nil
}

func applyNoteUpdate(record *domain.NoteRecord, input domain.NoteUpdateInput) {
	if input.Title != nil {
		record.Title = *input.Title
	}
	if input.BodyMarkdown != nil {
		record.BodyMarkdown = *input.BodyMarkdown
	}
	if input.Pinned != nil {
		record.Pinned = *input.Pinned
	}
	if input.EditorMode != nil {
		record.EditorMode = *input.EditorMode
	}
}

func noteContentWillChange(record domain.NoteRecord, input domain.NoteUpdateInput) bool {
	return (input.Title != nil && *input.Title != record.Title) ||
		(input.BodyMarkdown != nil && *input.BodyMarkdown != record.BodyMarkdown)
}

func (s *PostgresStore) DeleteNoteForUser(ctx context.Context, noteID string, userID string) error {
	tag, err := s.pool.Exec(ctx, `DELETE FROM control_notes WHERE note_id = $1 AND user_id = $2`, noteID, userID)
	if err != nil {
		return mapPgError(err)
	}
	if tag.RowsAffected() == 0 {
		return ErrNotFound
	}
	return nil
}

func (s *PostgresStore) ListNotesForUser(ctx context.Context, input domain.NoteListInput) (domain.NoteListPage, error) {
	limit := input.Limit
	if limit <= 0 || limit > 200 {
		limit = 100
	}
	offset := input.Offset
	if offset < 0 {
		offset = 0
	}
	page := domain.NoteListPage{Notes: []domain.NoteListItem{}}
	query := strings.TrimSpace(input.Query)
	if query == "" {
		orderBy := "pinned DESC, COALESCE(content_updated_at, updated_at) DESC, note_id ASC"
		if input.Sort == domain.NoteListSortRecent {
			orderBy = "COALESCE(content_updated_at, updated_at) DESC, note_id ASC"
		}
		if err := s.pool.QueryRow(ctx, `SELECT COUNT(*) FROM control_notes WHERE user_id = $1`, input.UserID).Scan(&page.TotalCount); err != nil {
			return domain.NoteListPage{}, mapPgError(err)
		}
		rows, err := s.pool.Query(ctx, `
SELECT note_id, title, left(body_markdown, `+notesSnippetSourceLimit+`), pinned, revision, updated_at,
       COALESCE(content_updated_at, updated_at)
FROM control_notes
WHERE user_id = $1
ORDER BY `+orderBy+`
LIMIT $2 OFFSET $3`, input.UserID, limit, offset)
		if err != nil {
			return domain.NoteListPage{}, mapPgError(err)
		}
		defer rows.Close()
		return collectNoteItems(rows, page)
	}
	pattern := "%" + escapeLike(query) + "%"
	if err := s.pool.QueryRow(ctx, `
SELECT COUNT(*) FROM control_notes
WHERE user_id = $1 AND (title ILIKE $2 ESCAPE '\' OR body_markdown ILIKE $2 ESCAPE '\')`, input.UserID, pattern).Scan(&page.TotalCount); err != nil {
		return domain.NoteListPage{}, mapPgError(err)
	}
	rows, err := s.pool.Query(ctx, `
SELECT note_id, title,
       substring(body_markdown from GREATEST(strpos(lower(body_markdown), lower($2)) - 120, 1) for `+notesSnippetSourceLimit+`),
       pinned, revision, updated_at, COALESCE(content_updated_at, updated_at)
FROM control_notes
WHERE user_id = $1 AND (title ILIKE $3 ESCAPE '\' OR body_markdown ILIKE $3 ESCAPE '\')
ORDER BY CASE WHEN lower(title) = lower($2) THEN 0 WHEN title ILIKE $3 ESCAPE '\' THEN 1 ELSE 2 END,
         COALESCE(content_updated_at, updated_at) DESC, note_id ASC
LIMIT $4 OFFSET $5`, input.UserID, query, pattern, limit, offset)
	if err != nil {
		return domain.NoteListPage{}, mapPgError(err)
	}
	defer rows.Close()
	return collectNoteItems(rows, page)
}

func collectNoteItems(rows interface {
	Next() bool
	Scan(...any) error
	Err() error
}, page domain.NoteListPage) (domain.NoteListPage, error) {
	for rows.Next() {
		var item domain.NoteListItem
		if err := rows.Scan(&item.NoteID, &item.Title, &item.Snippet, &item.Pinned, &item.Revision, &item.UpdatedAt, &item.ContentUpdatedAt); err != nil {
			return domain.NoteListPage{}, mapPgError(err)
		}
		page.Notes = append(page.Notes, item)
	}
	if err := rows.Err(); err != nil {
		return domain.NoteListPage{}, mapPgError(err)
	}
	return page, nil
}

func (s *PostgresStore) SearchNotesForUser(ctx context.Context, input domain.NoteSearchInput) (domain.NoteSearchPage, error) {
	queryContext, cancel := context.WithTimeout(ctx, noteSearchQueryTimeout)
	defer cancel()
	limit := input.Limit
	if limit <= 0 || limit > 21 {
		limit = 10
	}
	query := strings.TrimSpace(input.Query)
	sortMode := input.Sort
	if sortMode == "" {
		sortMode = domain.NoteSearchSortRelevance
	}
	if sortMode != domain.NoteSearchSortRelevance && sortMode != domain.NoteSearchSortRecent {
		return domain.NoteSearchPage{}, ErrConflict
	}
	if sortMode == domain.NoteSearchSortRelevance && query == "" {
		return domain.NoteSearchPage{Notes: []domain.NoteSearchHit{}}, nil
	}
	snapshotAt := input.SnapshotAt
	if snapshotAt.IsZero() {
		if err := s.pool.QueryRow(queryContext, `SELECT statement_timestamp()`).Scan(&snapshotAt); err != nil {
			return domain.NoteSearchPage{}, mapNoteSearchError(err)
		}
	}
	hasSnapshot := true
	hasAfter := input.After != nil
	after := domain.NoteSearchPageAnchor{}
	if hasAfter {
		after = *input.After
		if !hasSnapshot || after.NoteID == "" || after.ContentUpdatedAt.IsZero() ||
			input.SnapshotAt.IsZero() || after.ContentUpdatedAt.After(snapshotAt) || after.Rank < 0 || after.Rank > 2 ||
			(sortMode == domain.NoteSearchSortRecent && after.Rank != 0) {
			return domain.NoteSearchPage{}, ErrConflict
		}
	}

	var rows pgx.Rows
	var err error
	if sortMode == domain.NoteSearchSortRecent && query == "" {
		rows, err = s.pool.Query(queryContext, `
SELECT note_id, title, left(body_markdown, 500), pinned, revision,
       updated_at, COALESCE(content_updated_at, updated_at), 0 AS sort_rank
FROM control_notes
WHERE user_id = $1
  AND (NOT $2::boolean OR COALESCE(content_updated_at, updated_at) <= $3)
  AND (NOT $4::boolean OR COALESCE(content_updated_at, updated_at) < $5
       OR (COALESCE(content_updated_at, updated_at) = $5 AND note_id > $6))
ORDER BY COALESCE(content_updated_at, updated_at) DESC, note_id ASC
LIMIT $7`, input.UserID, hasSnapshot, snapshotAt,
			hasAfter, after.ContentUpdatedAt, after.NoteID, limit)
	} else if sortMode == domain.NoteSearchSortRecent {
		pattern := "%" + escapeLike(query) + "%"
		rows, err = s.pool.Query(queryContext, `
SELECT note_id, title,
       substring(body_markdown from GREATEST(strpos(lower(body_markdown), lower($2)) - 120, 1) for 500),
       pinned, revision, updated_at, COALESCE(content_updated_at, updated_at), 0 AS sort_rank
FROM control_notes
WHERE user_id = $1 AND (title ILIKE $3 ESCAPE '\' OR body_markdown ILIKE $3 ESCAPE '\')
  AND (NOT $4::boolean OR COALESCE(content_updated_at, updated_at) <= $5)
  AND (NOT $6::boolean OR COALESCE(content_updated_at, updated_at) < $7
       OR (COALESCE(content_updated_at, updated_at) = $7 AND note_id > $8))
ORDER BY COALESCE(content_updated_at, updated_at) DESC, note_id ASC
LIMIT $9`, input.UserID, query, pattern, hasSnapshot, snapshotAt,
			hasAfter, after.ContentUpdatedAt, after.NoteID, limit)
	} else {
		pattern := "%" + escapeLike(query) + "%"
		rows, err = s.pool.Query(queryContext, `
SELECT note_id, title, snippet, pinned, revision, updated_at,
       content_updated_at, sort_rank
FROM (
  SELECT note_id, title,
         substring(body_markdown from GREATEST(strpos(lower(body_markdown), lower($2)) - 120, 1) for 500) AS snippet,
         pinned, revision, updated_at,
         COALESCE(content_updated_at, updated_at) AS content_updated_at,
         CASE WHEN lower(title) = lower($2) THEN 0
              WHEN title ILIKE $3 ESCAPE '\' THEN 1 ELSE 2 END AS sort_rank
  FROM control_notes
  WHERE user_id = $1
    AND (title ILIKE $3 ESCAPE '\' OR body_markdown ILIKE $3 ESCAPE '\')
    AND (NOT $4::boolean OR COALESCE(content_updated_at, updated_at) <= $5)
) matched
WHERE NOT $6::boolean OR sort_rank > $7
   OR (sort_rank = $7 AND (content_updated_at < $8
       OR (content_updated_at = $8 AND note_id > $9)))
ORDER BY sort_rank, content_updated_at DESC, note_id ASC
LIMIT $10`, input.UserID, query, pattern, hasSnapshot, snapshotAt,
			hasAfter, after.Rank, after.ContentUpdatedAt, after.NoteID, limit)
	}
	if err != nil {
		return domain.NoteSearchPage{}, mapNoteSearchError(err)
	}
	defer rows.Close()
	hits := make([]domain.NoteSearchHit, 0, limit)
	for rows.Next() {
		var hit domain.NoteSearchHit
		if err := rows.Scan(&hit.NoteID, &hit.Title, &hit.Snippet, &hit.Pinned, &hit.Revision, &hit.UpdatedAt, &hit.ContentUpdatedAt, &hit.SortRank); err != nil {
			return domain.NoteSearchPage{}, mapNoteSearchError(err)
		}
		hits = append(hits, hit)
	}
	if err := rows.Err(); err != nil {
		return domain.NoteSearchPage{}, mapNoteSearchError(err)
	}
	return domain.NoteSearchPage{Notes: hits, SnapshotAt: snapshotAt}, nil
}

func mapNoteSearchError(err error) error {
	if errors.Is(err, context.DeadlineExceeded) {
		return ErrNoteSearchTimeout
	}
	return mapPgError(err)
}

func (s *PostgresStore) ConsumeNoteSearchBudget(ctx context.Context, runID string, userID string) error {
	tag, err := s.pool.Exec(ctx, `
INSERT INTO control_note_run_usage (run_id, user_id, search_calls, read_calls, read_bytes, updated_at)
VALUES ($1, $2, 1, 0, 0, now())
ON CONFLICT (run_id) DO UPDATE
SET search_calls = control_note_run_usage.search_calls + 1, updated_at = now()
WHERE control_note_run_usage.user_id = EXCLUDED.user_id
  AND control_note_run_usage.search_calls < $3`, runID, userID, maxNoteSearchCalls)
	if err != nil {
		return mapPgError(err)
	}
	if tag.RowsAffected() == 0 {
		return ErrNoteRetrievalBudget
	}
	return nil
}

func (s *PostgresStore) ConsumeNoteReadBudget(ctx context.Context, runID string, userID string, returnedBytes int) error {
	if returnedBytes < 0 || returnedBytes > maxNoteReadCallBytes {
		return ErrNoteRetrievalBudget
	}
	tag, err := s.pool.Exec(ctx, `
INSERT INTO control_note_run_usage (run_id, user_id, search_calls, read_calls, read_bytes, updated_at)
VALUES ($1, $2, 0, 1, $3, now())
ON CONFLICT (run_id) DO UPDATE
SET read_calls = control_note_run_usage.read_calls + 1,
    read_bytes = control_note_run_usage.read_bytes + EXCLUDED.read_bytes,
    updated_at = now()
WHERE control_note_run_usage.user_id = EXCLUDED.user_id
  AND control_note_run_usage.read_calls < $4
  AND control_note_run_usage.read_bytes + EXCLUDED.read_bytes <= $5`,
		runID, userID, returnedBytes, maxNoteReadCalls, maxNoteReadBytes)
	if err != nil {
		return mapPgError(err)
	}
	if tag.RowsAffected() == 0 {
		return ErrNoteRetrievalBudget
	}
	return nil
}

func (s *PostgresStore) CreateNoteReadGrant(ctx context.Context, grant domain.NoteReadGrantRecord) error {
	if _, err := s.pool.Exec(ctx, `DELETE FROM control_note_read_grants WHERE user_id = $1 AND expires_at <= now()`, grant.UserID); err != nil {
		return mapPgError(err)
	}
	tag, err := s.pool.Exec(ctx, `
INSERT INTO control_note_read_grants (token_hash, run_id, user_id, note_id, revision, expires_at, created_at)
SELECT $1, $2, $3, n.note_id, $5, $6, now()
FROM control_notes n
WHERE n.note_id = $4 AND n.user_id = $3 AND n.revision = $5
ON CONFLICT (token_hash) DO NOTHING`, grant.TokenHash, grant.RunID, grant.UserID,
		grant.NoteID, grant.Revision, grant.ExpiresAt)
	if err != nil {
		return mapPgError(err)
	}
	if tag.RowsAffected() == 0 {
		return ErrNoteRevisionConflict
	}
	return nil
}

func (s *PostgresStore) ExpireNoteReadGrants(ctx context.Context, now time.Time, limit int) (int, error) {
	_ = now // PostgreSQL time is authoritative for expiry decisions.
	if limit <= 0 || limit > 1000 {
		limit = 200
	}
	tag, err := s.pool.Exec(ctx, `
WITH expired AS (
  SELECT token_hash
  FROM control_note_read_grants
  WHERE expires_at <= now()
  ORDER BY expires_at
  LIMIT $1
  FOR UPDATE SKIP LOCKED
)
DELETE FROM control_note_read_grants g
USING expired
WHERE g.token_hash = expired.token_hash`, limit)
	if err != nil {
		return 0, mapPgError(err)
	}
	return int(tag.RowsAffected()), nil
}
