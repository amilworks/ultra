package store

import (
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *PostgresStore) CreateUser(ctx context.Context, input domain.CreateUserInput) (domain.UserAccount, error) {
	now := domain.Now()
	userID := strings.TrimSpace(input.UserID)
	if userID == "" {
		userID = domain.NewID("user")
	}
	role := strings.TrimSpace(input.Role)
	if role == "" {
		role = "researcher"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	row := s.pool.QueryRow(ctx, `
INSERT INTO control_users (user_id, email, display_name, role, status, org_id, created_at, updated_at, metadata)
VALUES ($1, NULLIF($2, ''), NULLIF($3, ''), $4, $5, NULLIF($6, ''), $7, $8, $9)
RETURNING `+userColumns,
		userID,
		normalizeEmail(input.Email),
		strings.TrimSpace(input.DisplayName),
		role,
		status,
		strings.TrimSpace(input.OrgID),
		now,
		now,
		jsonBytes(input.Metadata),
	)
	return scanUserAccount(row)
}

func (s *PostgresStore) CreateOrganization(ctx context.Context, input domain.CreateOrganizationInput) (domain.Organization, error) {
	now := domain.Now()
	orgID := normalizeOrgID(input.OrgID)
	if orgID == "" {
		orgID = domain.NewID("org")
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		name = orgID
	}
	row := s.pool.QueryRow(ctx, `
INSERT INTO control_organizations (org_id, name, status, created_at, updated_at, metadata)
VALUES ($1, $2, $3, $4, $5, $6)
RETURNING `+organizationColumns,
		orgID,
		name,
		status,
		now,
		now,
		jsonBytes(input.Metadata),
	)
	return scanOrganization(row)
}

func (s *PostgresStore) GetOrganization(ctx context.Context, orgID string) (domain.Organization, bool, error) {
	orgID = normalizeOrgID(orgID)
	if orgID == "" {
		return domain.Organization{}, false, nil
	}
	row := s.pool.QueryRow(ctx, `
SELECT `+organizationColumns+`
FROM control_organizations
WHERE org_id = $1`, orgID)
	org, err := scanOrganization(row)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return domain.Organization{}, false, nil
		}
		return domain.Organization{}, false, err
	}
	return org, true, nil
}

func (s *PostgresStore) ListOrganizations(ctx context.Context, limit int, query string) ([]domain.Organization, error) {
	return queryRecords(ctx, s.pool, scanOrganization, `
SELECT `+organizationColumns+`
FROM control_organizations
WHERE $1 = ''
   OR org_id ILIKE '%' || $1 || '%'
   OR name ILIKE '%' || $1 || '%'
   OR status ILIKE '%' || $1 || '%'
ORDER BY created_at DESC, org_id ASC
LIMIT $2`, escapeLike(strings.TrimSpace(query)), limit32(limit, accountPageSize))
}

func (s *PostgresStore) ListUsers(ctx context.Context, limit int, query string) ([]domain.UserAccount, error) {
	return queryRecords(ctx, s.pool, scanUserAccount, `
SELECT `+userColumns+`
FROM control_users
WHERE $1 = ''
   OR user_id ILIKE '%' || $1 || '%'
   OR COALESCE(email, '') ILIKE '%' || $1 || '%'
   OR COALESCE(display_name, '') ILIKE '%' || $1 || '%'
   OR role ILIKE '%' || $1 || '%'
   OR COALESCE(org_id, '') ILIKE '%' || $1 || '%'
ORDER BY created_at DESC, user_id ASC
LIMIT $2`, escapeLike(strings.TrimSpace(query)), limit32(limit, accountPageSize))
}

func (s *PostgresStore) GetUserByID(ctx context.Context, userID string) (domain.UserAccount, bool, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.UserAccount{}, false, nil
	}
	row := s.pool.QueryRow(ctx, `
SELECT `+userColumns+`
FROM control_users
WHERE user_id = $1`, userID)
	user, err := scanUserAccount(row)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return domain.UserAccount{}, false, nil
		}
		return domain.UserAccount{}, false, err
	}
	return user, true, nil
}

func (s *PostgresStore) GetUserByEmail(ctx context.Context, email string) (domain.UserAccount, bool, error) {
	email = normalizeEmail(email)
	if email == "" {
		return domain.UserAccount{}, false, nil
	}
	row := s.pool.QueryRow(ctx, `
SELECT `+userColumns+`
FROM control_users
WHERE lower(email) = $1`, email)
	user, err := scanUserAccount(row)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return domain.UserAccount{}, false, nil
		}
		return domain.UserAccount{}, false, err
	}
	return user, true, nil
}

func (s *PostgresStore) UpdateUserStatus(ctx context.Context, userID string, status string) (domain.UserAccount, error) {
	userID = strings.TrimSpace(userID)
	status = strings.TrimSpace(status)
	if status == "" {
		status = "disabled"
	}
	row := s.pool.QueryRow(ctx, `
UPDATE control_users
SET status = $2,
    updated_at = $3
WHERE user_id = $1
RETURNING `+userColumns,
		userID,
		status,
		domain.Now(),
	)
	return scanUserAccount(row)
}

func (s *PostgresStore) UpdateUserProfile(ctx context.Context, input domain.UpdateUserProfileInput) (domain.UserAccount, error) {
	userID := strings.TrimSpace(input.UserID)
	if userID == "" {
		return domain.UserAccount{}, ErrNotFound
	}
	profileJSON, err := json.Marshal(input.Profile)
	if err != nil {
		return domain.UserAccount{}, err
	}
	displayName := strings.TrimSpace(input.Profile.DisplayName)
	row := s.pool.QueryRow(ctx, `
UPDATE control_users
SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{profile}', $2::jsonb, true),
    display_name = CASE WHEN $3 <> '' THEN $3 ELSE display_name END,
    updated_at = $4
WHERE user_id = $1
RETURNING `+userColumns,
		userID,
		profileJSON,
		displayName,
		domain.Now(),
	)
	return scanUserAccount(row)
}

func scanOrganization(row scanner) (domain.Organization, error) {
	var org domain.Organization
	var metadata []byte
	if err := row.Scan(
		&org.OrgID,
		&org.Name,
		&org.Status,
		&org.CreatedAt,
		&org.UpdatedAt,
		&metadata,
	); err != nil {
		return domain.Organization{}, mapPgError(err)
	}
	org.CreatedAt = org.CreatedAt.UTC()
	org.UpdatedAt = org.UpdatedAt.UTC()
	org.Metadata = jsonMap(metadata)
	return org, nil
}

func scanUserAccount(row scanner) (domain.UserAccount, error) {
	var user domain.UserAccount
	var metadata []byte
	if err := row.Scan(
		&user.UserID,
		&user.Email,
		&user.DisplayName,
		&user.Role,
		&user.Status,
		&user.OrgID,
		&user.CreatedAt,
		&user.UpdatedAt,
		&metadata,
	); err != nil {
		return domain.UserAccount{}, mapPgError(err)
	}
	user.CreatedAt = user.CreatedAt.UTC()
	user.UpdatedAt = user.UpdatedAt.UTC()
	user.Metadata = jsonMap(metadata)
	return user, nil
}
