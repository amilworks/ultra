package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

func (s *PostgresStore) CreateResourceCollectionShareGrant(ctx context.Context, input domain.CreateResourceCollectionShareGrantInput) (domain.CreateResourceCollectionShareGrantResult, error) {
	grant, err := newCollectionGrant(input)
	if err != nil {
		return domain.CreateResourceCollectionShareGrantResult{}, err
	}
	var result domain.CreateResourceCollectionShareGrantResult
	err = s.inTx(ctx, func(tx pgx.Tx) error {
		collection, err := lockActiveCollectionTx(ctx, tx, input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
		if err != nil {
			return err
		}
		result.Grant, err = scanCollectionGrant(tx.QueryRow(ctx, `
SELECT `+collectionGrantColumns+`
FROM control_resource_collection_share_grants g
WHERE g.collection_id = $1 AND g.status = 'active' AND COALESCE(g.grantee_user_id, '') = $2 AND COALESCE(g.grantee_org_id, '') = $3
ORDER BY g.created_at, g.grant_id
LIMIT 1`, collection.CollectionID, grant.GranteeUserID, grant.GranteeOrgID))
		if errors.Is(err, ErrNotFound) {
			result.Grant, err = scanCollectionGrant(tx.QueryRow(ctx, `
INSERT INTO control_resource_collection_share_grants AS g (
  grant_id, collection_id, owner_user_id, owner_org_id, owner_role, grantee_user_id, grantee_org_id,
  role, status, created_by_user_id, created_at, updated_at, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
RETURNING `+collectionGrantColumns,
				grant.GrantID, collection.CollectionID, collection.OwnerUserID, nullableText(collection.OwnerOrgID), nullableText(collection.OwnerRole),
				nullableText(grant.GranteeUserID), nullableText(grant.GranteeOrgID), grant.Role, grant.Status, nullableText(grant.CreatedByUserID),
				timestamptz(grant.CreatedAt), timestamptz(grant.UpdatedAt), jsonBytes(grant.Metadata)))
		}
		if err != nil {
			return err
		}
		result.ResourceGrants, err = shareCollectionFilesTx(ctx, tx, `share.grant_id = @grant_id`, pgx.StrictNamedArgs{
			"grant_id": result.Grant.GrantID, "source": "resource_collection_share", "created_at": timestamptz(grant.CreatedAt),
			"collection_id": collection.CollectionID, "user_id": strings.TrimSpace(input.OwnerUserID), "org_id": strings.TrimSpace(input.OwnerOrgID),
		})
		if err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, shareEvents(
			"resource.shared", input.OwnerUserID, input.OwnerOrgID, grant.CreatedAt,
			&viaFolder{collection, "resource_collection_share"}, result.ResourceGrants...,
		))
	})
	if err != nil {
		return domain.CreateResourceCollectionShareGrantResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) CreateResourceShareGrant(ctx context.Context, input domain.CreateResourceShareGrantInput) (domain.ResourceShareGrantRecord, error) {
	grant, err := newResourceGrant(input)
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	sharedAt := grant.CreatedAt
	err = s.inTx(ctx, func(tx pgx.Tx) (err error) {
		grant, err = scanResourceGrant(tx.QueryRow(ctx, insertResourceGrantsSQL+`
SELECT @grant_id, r.resource_id, r.owner_user_id, r.owner_org_id, r.owner_role, @grantee_user_id::text, @grantee_org_id::text,
  @role, @status, @created_by_user_id::text, @created_at::timestamptz, @updated_at::timestamptz, @metadata::jsonb
FROM control_resources r
WHERE r.resource_id = @resource_id AND r.status = 'active' AND `+resourceOwnedSQL+onActiveGrantSQL+`
RETURNING `+resourceGrantColumns, pgx.StrictNamedArgs{
			"grant_id": grant.GrantID, "resource_id": grant.ResourceID,
			"user_id": strings.TrimSpace(input.OwnerUserID), "org_id": strings.TrimSpace(input.OwnerOrgID),
			"grantee_user_id": nullableText(grant.GranteeUserID), "grantee_org_id": nullableText(grant.GranteeOrgID),
			"role": grant.Role, "status": grant.Status, "created_by_user_id": nullableText(grant.CreatedByUserID),
			"created_at": timestamptz(grant.CreatedAt), "updated_at": timestamptz(grant.UpdatedAt), "metadata": jsonBytes(grant.Metadata),
		}))
		if err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, shareEvents("resource.shared", input.OwnerUserID, input.OwnerOrgID, sharedAt, nil, grant))
	})
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	return grant, nil
}

// ListResourceShareGrantsForResource returns one grant for each person, as onePerPerson picks it.
func (s *PostgresStore) ListResourceShareGrantsForResource(ctx context.Context, input domain.ListResourceShareGrantsInput) ([]domain.ResourceShareGrantRecord, error) {
	resourceID := strings.TrimSpace(input.ResourceID)
	var shareable bool
	if err := s.pool.QueryRow(ctx, `
SELECT EXISTS (
  SELECT 1 FROM control_resources r WHERE r.resource_id = @resource_id AND r.status = 'active' AND `+resourceOwnedSQL+`
)`, pgx.StrictNamedArgs{
		"resource_id": resourceID, "user_id": strings.TrimSpace(input.OwnerUserID), "org_id": strings.TrimSpace(input.OwnerOrgID),
	}).Scan(&shareable); err != nil {
		return nil, mapPgError(err)
	}
	if !shareable {
		return nil, ErrNotFound
	}
	return queryRecords(ctx, s.pool, scanResourceGrant, `
SELECT `+resourceGrantColumns+`
FROM (
  SELECT DISTINCT ON (COALESCE(g.grantee_user_id, ''), COALESCE(g.grantee_org_id, '')) g.*
  FROM control_resource_share_grants g
  WHERE g.resource_id = $1 AND ($2 = '' OR g.status = $2)
  ORDER BY COALESCE(g.grantee_user_id, ''), COALESCE(g.grantee_org_id, ''),
    g.status, g.revoked_at DESC, g.source_grant_id IS NOT NULL, g.created_at, g.grant_id
) g
ORDER BY g.created_at DESC, g.grant_id
LIMIT $3`, resourceID, strings.TrimSpace(input.Status), limit32(input.Limit, resourcePageSize))
}

// RevokeResourceShareGrant ends all of a person's access to a file, whether it comes from the file or from its folders.
func (s *PostgresStore) RevokeResourceShareGrant(ctx context.Context, input domain.RevokeResourceShareGrantInput) (domain.ResourceShareGrantRecord, error) {
	revokedAt := timeOr(input.RevokedAt, domain.Now())
	var grant domain.ResourceShareGrantRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		grant, err = scanResourceGrant(tx.QueryRow(ctx, `
SELECT `+resourceGrantColumns+`
FROM control_resource_share_grants g
JOIN control_resources r ON r.resource_id = g.resource_id
WHERE g.grant_id = @grant_id AND g.resource_id = @resource_id AND g.status = 'active' AND r.status = 'active' AND `+resourceOwnedSQL, pgx.StrictNamedArgs{
			"grant_id": strings.TrimSpace(input.GrantID), "resource_id": strings.TrimSpace(input.ResourceID),
			"user_id": strings.TrimSpace(input.OwnerUserID), "org_id": strings.TrimSpace(input.OwnerOrgID),
		}))
		if err != nil {
			return err
		}
		lost, err := revokeResourceGrantsTx(ctx, tx, `
    g.resource_id = @resource_id AND COALESCE(g.grantee_user_id, '') = @grantee_user_id AND COALESCE(g.grantee_org_id, '') = @grantee_org_id`, pgx.StrictNamedArgs{
			"revoked_at": timestamptz(revokedAt), "resource_id": grant.ResourceID, "grantee_user_id": grant.GranteeUserID, "grantee_org_id": grant.GranteeOrgID,
		})
		if err != nil {
			return err
		}
		if len(lost) == 0 {
			return ErrNotFound
		}
		grant.Status, grant.RevokedAt, grant.UpdatedAt = lost[0].Status, lost[0].RevokedAt, lost[0].UpdatedAt
		return createResourceEventsTx(ctx, tx, shareEvents("resource.share_revoked", input.OwnerUserID, input.OwnerOrgID, revokedAt, nil, grant))
	})
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	return grant, nil
}

// ListResourceCollectionShareGrantsForCollection returns the active and the revoked shares of a folder.
func (s *PostgresStore) ListResourceCollectionShareGrantsForCollection(ctx context.Context, collectionID string, ownerUserID string, ownerOrgID string) ([]domain.ResourceCollectionShareGrantRecord, error) {
	collectionID = strings.TrimSpace(collectionID)
	var owned bool
	if err := s.pool.QueryRow(ctx, `
SELECT EXISTS (SELECT 1 FROM control_resource_collections c WHERE c.collection_id = @collection_id AND `+collectionOwnedSQL+`)`, pgx.StrictNamedArgs{
		"collection_id": collectionID, "user_id": strings.TrimSpace(ownerUserID), "org_id": strings.TrimSpace(ownerOrgID),
	}).Scan(&owned); err != nil {
		return nil, mapPgError(err)
	}
	if !owned {
		return nil, ErrNotFound
	}
	return queryRecords(ctx, s.pool, scanCollectionGrant, `
SELECT `+collectionGrantColumns+`
FROM control_resource_collection_share_grants g
WHERE g.collection_id = $1
ORDER BY g.created_at DESC, g.grant_id`, collectionID)
}

// RevokeResourceCollectionShareGrant ends a person's access to a folder together with what its files have from it. They
// may have several shares of it: earlier releases add one each time that a folder is shared again.
func (s *PostgresStore) RevokeResourceCollectionShareGrant(ctx context.Context, collectionID string, grantID string, ownerUserID string, ownerOrgID string, revokedAt time.Time) (domain.ResourceCollectionShareGrantRecord, error) {
	grantID = strings.TrimSpace(grantID)
	revokedAt = timeOr(revokedAt, domain.Now())
	var share domain.ResourceCollectionShareGrantRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		collection, err := lockCollectionTx(ctx, tx, collectionID, ownerUserID, ownerOrgID)
		if err != nil {
			return err
		}
		ended, err := queryRecords(ctx, tx, scanCollectionGrant, `
UPDATE control_resource_collection_share_grants AS g
SET status = 'revoked', revoked_at = $3, updated_at = $3
FROM control_resource_collection_share_grants named
WHERE named.grant_id = $1 AND named.collection_id = $2 AND named.status = 'active'
  AND g.collection_id = $2 AND g.status = 'active'
  AND COALESCE(g.grantee_user_id, '') = COALESCE(named.grantee_user_id, '')
  AND COALESCE(g.grantee_org_id, '') = COALESCE(named.grantee_org_id, '')
RETURNING `+collectionGrantColumns, grantID, collection.CollectionID, timestamptz(revokedAt))
		if err != nil {
			return err
		}
		sources := make([]string, 0, len(ended))
		for _, grant := range ended {
			sources = append(sources, grant.GrantID)
			if grant.GrantID == grantID {
				share = grant
			}
		}
		if len(sources) == 0 {
			return ErrNotFound
		}
		lost, err := revokeResourceGrantsTx(ctx, tx, `g.source_grant_id = ANY(@sources)`, pgx.StrictNamedArgs{
			"revoked_at": timestamptz(revokedAt), "sources": sources,
		})
		if err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, shareEvents(
			"resource.share_revoked", ownerUserID, ownerOrgID, revokedAt, &viaFolder{collection, "resource_collection_share"}, lost...,
		))
	})
	if err != nil {
		return domain.ResourceCollectionShareGrantRecord{}, err
	}
	return share, nil
}
