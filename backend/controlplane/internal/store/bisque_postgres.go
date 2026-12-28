package store

import (
	"context"
	"errors"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgtype"
)

func (s *PostgresStore) UpsertBisqueCredential(ctx context.Context, input domain.UpsertBisqueCredentialInput) (domain.BisqueCredentialRecord, error) {
	now := domain.Now()
	sessionID := strings.TrimSpace(input.SessionID)
	if sessionID == "" {
		sessionID = domain.NewID("bisque_session")
	}
	userID := strings.TrimSpace(input.UserID)
	if userID == "" {
		userID = "local-user"
	}
	orgID := strings.TrimSpace(input.OrgID)
	if orgID == "" {
		orgID = "local-org"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	lastVerifiedAt := pgtype.Timestamptz{}
	if !input.LastVerifiedAt.IsZero() {
		lastVerifiedAt = pgtype.Timestamptz{Time: input.LastVerifiedAt.UTC(), Valid: true}
	}
	row := s.pool.QueryRow(ctx, `
INSERT INTO control_bisque_credentials (
  session_id, user_id, org_id, root_url, username,
  password_ciphertext, password_nonce, password_key_id, password_algorithm,
  status, last_verified_at, created_at, updated_at, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
ON CONFLICT (user_id, org_id, root_url) DO UPDATE
SET username = EXCLUDED.username,
    password_ciphertext = EXCLUDED.password_ciphertext,
    password_nonce = EXCLUDED.password_nonce,
    password_key_id = EXCLUDED.password_key_id,
    password_algorithm = EXCLUDED.password_algorithm,
    status = EXCLUDED.status,
    last_verified_at = EXCLUDED.last_verified_at,
    updated_at = EXCLUDED.updated_at,
    metadata = EXCLUDED.metadata
RETURNING `+bisqueCredentialColumns,
		sessionID,
		userID,
		orgID,
		strings.TrimRight(strings.TrimSpace(input.RootURL), "/"),
		strings.TrimSpace(input.Username),
		strings.TrimSpace(input.PasswordCiphertext),
		strings.TrimSpace(input.PasswordNonce),
		strings.TrimSpace(input.PasswordKeyID),
		strings.TrimSpace(input.PasswordAlgorithm),
		status,
		lastVerifiedAt,
		now,
		now,
		jsonBytes(input.Metadata),
	)
	return scanBisqueCredential(row)
}

func (s *PostgresStore) GetBisqueCredentialBySessionID(ctx context.Context, sessionID string) (domain.BisqueCredentialRecord, bool, error) {
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	row := s.pool.QueryRow(ctx, `
SELECT `+bisqueCredentialColumns+`
FROM control_bisque_credentials
WHERE session_id = $1 AND status <> 'deleted'`,
		sessionID,
	)
	record, err := scanBisqueCredential(row)
	if errors.Is(err, ErrNotFound) {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	if err != nil {
		return domain.BisqueCredentialRecord{}, false, err
	}
	return record, true, nil
}

func (s *PostgresStore) DeleteBisqueCredentialBySessionID(ctx context.Context, sessionID string) error {
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return nil
	}
	_, err := s.pool.Exec(ctx, `
UPDATE control_bisque_credentials
SET status = 'deleted',
    updated_at = $2
WHERE session_id = $1`,
		sessionID,
		domain.Now(),
	)
	return err
}

// GetActiveBisqueCredentialForUser resolves a user's linked BisQue credential by
// account identity so linked detection no longer depends on the session cookie.
// Backed by the control_bisque_credentials_user_status_idx index.
func (s *PostgresStore) GetActiveBisqueCredentialForUser(ctx context.Context, userID string, orgID string) (domain.BisqueCredentialRecord, bool, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	orgID = strings.TrimSpace(orgID)
	row := s.pool.QueryRow(ctx, `
SELECT `+bisqueCredentialColumns+`
FROM control_bisque_credentials
WHERE user_id = $1 AND status = 'active'
  AND ($2 = '' OR COALESCE(org_id, '') = '' OR COALESCE(org_id, '') = $2)
ORDER BY updated_at DESC, session_id ASC
LIMIT 1`,
		userID,
		orgID,
	)
	record, err := scanBisqueCredential(row)
	if errors.Is(err, ErrNotFound) {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	if err != nil {
		return domain.BisqueCredentialRecord{}, false, err
	}
	return record, true, nil
}

const bisqueCredentialColumns = `session_id, user_id, COALESCE(org_id, ''), root_url, username,
  password_ciphertext, password_nonce, password_key_id, password_algorithm,
  status, last_verified_at, created_at, updated_at, metadata`

func scanBisqueCredential(row scanner) (domain.BisqueCredentialRecord, error) {
	var record domain.BisqueCredentialRecord
	var lastVerifiedAt pgtype.Timestamptz
	var metadata []byte
	if err := row.Scan(
		&record.SessionID,
		&record.UserID,
		&record.OrgID,
		&record.RootURL,
		&record.Username,
		&record.PasswordCiphertext,
		&record.PasswordNonce,
		&record.PasswordKeyID,
		&record.PasswordAlgorithm,
		&record.Status,
		&lastVerifiedAt,
		&record.CreatedAt,
		&record.UpdatedAt,
		&metadata,
	); err != nil {
		return domain.BisqueCredentialRecord{}, mapPgError(err)
	}
	if lastVerifiedAt.Valid {
		record.LastVerifiedAt = lastVerifiedAt.Time.UTC()
	}
	record.CreatedAt = record.CreatedAt.UTC()
	record.UpdatedAt = record.UpdatedAt.UTC()
	record.Metadata = jsonMap(metadata)
	return record, nil
}
