package store

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

func (s *PostgresStore) CreateResourceCollection(ctx context.Context, input domain.CreateResourceCollectionInput) (domain.ResourceCollectionRecord, error) {
	collectionID := strings.TrimSpace(input.CollectionID)
	if collectionID == "" {
		collectionID = domain.NewID("collection")
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	collectionType := strings.ToLower(strings.TrimSpace(input.CollectionType))
	if collectionType == "" {
		collectionType = "collection"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		createdAt = domain.Now()
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = createdAt
	}
	parentID := strings.TrimSpace(input.ParentCollectionID)
	var collection domain.ResourceCollectionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		if parentID != "" {
			// The foreign key is content with any folder, also a deleted one: it keeps its row.
			var parentType string
			if err := tx.QueryRow(ctx, `
SELECT c.collection_type FROM control_resource_collections c
WHERE c.collection_id = @collection_id AND c.status = 'active' AND `+collectionOwnedSQL+`
FOR SHARE`, pgx.StrictNamedArgs{
				"collection_id": parentID, "user_id": ownerUserID, "org_id": strings.TrimSpace(input.OwnerOrgID),
			}).Scan(&parentType); err != nil {
				return err
			}
			if parentType != "folder" {
				return ErrParentNotFolder
			}
		}
		collection, err = scanCollection(tx.QueryRow(ctx, `
INSERT INTO control_resource_collections AS c (
  collection_id, owner_user_id, owner_org_id, owner_role, project_id, parent_collection_id,
  name, description, collection_type, status, created_at, updated_at, metadata
)
VALUES ($1, $2, NULLIF($3, ''), NULLIF($4, ''), NULLIF($5, ''), NULLIF($6, ''),
        $7, NULLIF($8, ''), $9, $10, $11, $12, $13)
RETURNING `+collectionColumns,
			collectionID,
			ownerUserID,
			strings.TrimSpace(input.OwnerOrgID),
			strings.TrimSpace(input.OwnerRole),
			strings.TrimSpace(input.ProjectID),
			parentID,
			strings.TrimSpace(input.Name),
			strings.TrimSpace(input.Description),
			collectionType,
			status,
			createdAt.UTC(),
			updatedAt.UTC(),
			jsonBytes(input.Metadata),
		))
		return err
	})
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	return collection, nil
}

func (s *PostgresStore) GetResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	return scanCollection(s.pool.QueryRow(ctx, `
SELECT `+collectionColumns+`
FROM control_resource_collections c
WHERE c.collection_id = @collection_id AND c.status = 'active' AND (`+collectionOwnedSQL+` OR `+collectionSharedSQL+`)`, pgx.StrictNamedArgs{
		"collection_id": strings.TrimSpace(collectionID),
		"user_id":       strings.TrimSpace(userID),
		"org_id":        strings.TrimSpace(orgID),
	}))
}

func (s *PostgresStore) RenameResourceCollectionForUser(ctx context.Context, input domain.RenameResourceCollectionInput) (domain.ResourceCollectionRecord, error) {
	name := strings.TrimSpace(input.Name)
	if name == "" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	var collection domain.ResourceCollectionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		collection, err = lockActiveCollectionTx(ctx, tx, input.CollectionID, input.UserID, input.OrgID)
		if err != nil || collection.Name == name {
			return err
		}
		change := domain.AppendResourceEventInput{
			EventType: "resource.collection_renamed", ActorUserID: input.UserID, ActorOrgID: input.OrgID,
			TS: timeOr(input.UpdatedAt, domain.Now()), Metadata: domain.JSONMap{"previous_name": collection.Name},
		}
		collection.Name = name
		collection, err = changeCollectionTx(ctx, tx, collection, change)
		return err
	})
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	return collection, nil
}

func (s *PostgresStore) ListResourceCollectionsForUser(ctx context.Context, input domain.ResourceCollectionListInput) (domain.ResourceCollectionListPage, error) {
	const from = `
FROM control_resource_collections c
WHERE c.status = @status AND (` + collectionOwnedSQL + ` OR (c.status = 'active' AND ` + collectionSharedSQL + `))
  AND (@type::text = '' OR c.collection_type = @type)
  AND (@project_id::text = '' OR c.project_id = @project_id)
  AND (@query::text = '' OR c.name ILIKE '%' || @query || '%' OR c.description ILIKE '%' || @query || '%' OR c.collection_id ILIKE '%' || @query || '%')`
	args := pgx.StrictNamedArgs{
		"user_id":    strings.TrimSpace(input.UserID),
		"org_id":     strings.TrimSpace(input.OrgID),
		"status":     textOr(input.Status, "active"),
		"type":       strings.ToLower(strings.TrimSpace(input.Type)),
		"project_id": strings.TrimSpace(input.ProjectID),
		"query":      escapeLike(strings.TrimSpace(input.Query)),
	}
	page := domain.ResourceCollectionListPage{Limit: int(limit32(input.Limit, resourcePageSize)), Offset: int(offset32(input.Offset))}
	if err := s.pool.QueryRow(ctx, `SELECT count(*)`+from, args).Scan(&page.TotalCount); err != nil {
		return domain.ResourceCollectionListPage{}, mapPgError(err)
	}
	args["limit"], args["offset"] = page.Limit, page.Offset
	var err error
	page.Collections, err = queryRecords(ctx, s.pool, scanCollection, `
SELECT `+collectionColumns+from+`
ORDER BY c.updated_at DESC, c.collection_id
LIMIT @limit OFFSET @offset`, args)
	if err != nil {
		return domain.ResourceCollectionListPage{}, err
	}
	return page, nil
}

func (s *PostgresStore) SoftDeleteResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string, deletedAt time.Time) (domain.ResourceCollectionRecord, error) {
	var collection domain.ResourceCollectionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		collection, err = lockCollectionTx(ctx, tx, collectionID, userID, orgID)
		if err != nil {
			return err
		}
		if collection.Status == "deleted" {
			return ErrNotFound
		}
		// Block deleting a folder that still has active subfolders: children keep
		// pointing at the deleted parent and become unreachable in nested browsing.
		var hasActiveChildren bool
		if err := tx.QueryRow(ctx, `
SELECT EXISTS (
  SELECT 1 FROM control_resource_collections WHERE parent_collection_id = $1 AND status = 'active'
)`, collection.CollectionID).Scan(&hasActiveChildren); err != nil {
			return err
		}
		if hasActiveChildren {
			return fmt.Errorf("%w: collection has active subfolders", ErrConflict)
		}
		collection.Status = "deleted"
		collection, err = changeCollectionTx(ctx, tx, collection, domain.AppendResourceEventInput{
			EventType: "resource.collection_deleted", ActorUserID: userID, ActorOrgID: orgID, TS: timeOr(deletedAt, domain.Now()),
		})
		return err
	})
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	return collection, nil
}

func (s *PostgresStore) RestoreResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string, restoredAt time.Time) (domain.ResourceCollectionRecord, error) {
	var collection domain.ResourceCollectionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		collection, err = lockCollectionTx(ctx, tx, collectionID, userID, orgID)
		if err != nil || collection.Status == "active" {
			return err
		}
		collection.Status = "active"
		collection, err = changeCollectionTx(ctx, tx, collection, domain.AppendResourceEventInput{
			EventType: "resource.collection_restored", ActorUserID: userID, ActorOrgID: orgID, TS: timeOr(restoredAt, domain.Now()),
		})
		return err
	})
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	return collection, nil
}

// lockCollectionTx returns a folder of the owner, whatever its status, and keeps it from changing until the
// transaction ends. Whoever changes the files, the shares or the status of a folder starts here, because each of these
// changes depends on the others.
func lockCollectionTx(ctx context.Context, tx pgx.Tx, collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	return scanCollection(tx.QueryRow(ctx, `
SELECT `+collectionColumns+`
FROM control_resource_collections c
WHERE c.collection_id = @collection_id AND `+collectionOwnedSQL+`
FOR UPDATE`, pgx.StrictNamedArgs{
		"collection_id": strings.TrimSpace(collectionID), "user_id": strings.TrimSpace(userID), "org_id": strings.TrimSpace(orgID),
	}))
}

func lockActiveCollectionTx(ctx context.Context, tx pgx.Tx, collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	collection, err := lockCollectionTx(ctx, tx, collectionID, userID, orgID)
	if err == nil && collection.Status != "active" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	return collection, err
}

// changeCollectionTx stores the new name and status of a folder, and tells the history of its files about the change.
func changeCollectionTx(ctx context.Context, tx pgx.Tx, collection domain.ResourceCollectionRecord, change domain.AppendResourceEventInput) (domain.ResourceCollectionRecord, error) {
	collection, err := scanCollection(tx.QueryRow(ctx, `
UPDATE control_resource_collections AS c
SET name = $2, status = $3, updated_at = $4
WHERE c.collection_id = $1
RETURNING `+collectionColumns, collection.CollectionID, collection.Name, collection.Status, timestamptz(change.TS)))
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	rows, _ := tx.Query(ctx, `
SELECT m.resource_id
FROM control_resource_collection_members m
JOIN control_resources r ON r.resource_id = m.resource_id
WHERE m.collection_id = $1 AND r.status = 'active'`, collection.CollectionID)
	files, err := pgx.CollectRows(rows, pgx.RowTo[string])
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	return collection, createResourceEventsTx(ctx, tx, folderEvents(change, collection, files))
}

// touchCollectionTx returns a folder as it is after a change of its files, and moves it up in the lists. A change at
// the zero time was none.
func touchCollectionTx(ctx context.Context, tx pgx.Tx, collectionID string, changedAt time.Time) (domain.ResourceCollectionRecord, error) {
	return scanCollection(tx.QueryRow(ctx, `
UPDATE control_resource_collections AS c
SET updated_at = COALESCE($2, c.updated_at)
WHERE c.collection_id = $1
RETURNING `+collectionColumns, collectionID, nullableTimestamptz(changedAt)))
}

func (s *PostgresStore) AddResourcesToCollection(ctx context.Context, input domain.AddResourcesToCollectionInput) (domain.AddResourcesToCollectionResult, error) {
	resourceIDs := uniqueTrimmedStrings(input.ResourceIDs)
	addedAt := timeOr(input.AddedAt, domain.Now())
	var result domain.AddResourcesToCollectionResult
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		collection, err := lockActiveCollectionTx(ctx, tx, input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
		if err != nil {
			return err
		}
		if err := requireOwnResourcesTx(ctx, tx, resourceIDs, input.OwnerUserID, input.OwnerOrgID, true); err != nil {
			return err
		}
		rows, _ := tx.Query(ctx, `
INSERT INTO control_resource_collection_members (collection_id, resource_id, position, added_by_user_id, added_at, metadata)
SELECT $1, asked.resource_id, last.position + row_number() OVER (ORDER BY asked.number), NULLIF($3, ''), $4, $5
FROM unnest($2::text[]) WITH ORDINALITY AS asked(resource_id, number),
  (SELECT COALESCE(max(position), -1) AS position FROM control_resource_collection_members WHERE collection_id = $1) last
WHERE NOT EXISTS (
  SELECT 1 FROM control_resource_collection_members m WHERE m.collection_id = $1 AND m.resource_id = asked.resource_id
)
RETURNING resource_id`, collection.CollectionID, resourceIDs, strings.TrimSpace(input.AddedByUserID), timestamptz(addedAt), jsonBytes(input.Metadata))
		added, err := pgx.CollectRows(rows, pgx.RowTo[string])
		if err != nil {
			return err
		}
		result.AddedCount = len(added)
		result.Memberships, err = queryRecords(ctx, tx, scanCollectionMember, `
SELECT `+collectionMemberColumns+`
FROM unnest($2::text[]) WITH ORDINALITY AS asked(resource_id, number)
JOIN control_resource_collection_members m ON m.collection_id = $1 AND m.resource_id = asked.resource_id
ORDER BY asked.number`, collection.CollectionID, resourceIDs)
		if err != nil {
			return err
		}
		result.InheritedShareGrants, err = shareCollectionFilesTx(ctx, tx, `m.resource_id = ANY(@added)`, pgx.StrictNamedArgs{
			"added": added, "source": "resource_collection_share_inherited", "created_at": timestamptz(addedAt),
			"collection_id": collection.CollectionID, "user_id": strings.TrimSpace(input.OwnerUserID), "org_id": strings.TrimSpace(input.OwnerOrgID),
		})
		if err != nil {
			return err
		}
		result.Collection, err = touchCollectionTx(ctx, tx, collection.CollectionID, addedAt)
		if err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, append(folderEvents(domain.AppendResourceEventInput{
			EventType: "resource.collection_added", ActorUserID: input.OwnerUserID, ActorOrgID: input.OwnerOrgID, TS: addedAt,
		}, collection, added), shareEvents(
			"resource.shared", input.OwnerUserID, input.OwnerOrgID, addedAt,
			&viaFolder{collection, "resource_collection_share_inherited"}, result.InheritedShareGrants...,
		)...))
	})
	if err != nil {
		return domain.AddResourcesToCollectionResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) RemoveResourcesFromCollection(ctx context.Context, input domain.RemoveResourcesFromCollectionInput) (domain.RemoveResourcesFromCollectionResult, error) {
	resourceIDs := uniqueTrimmedStrings(input.ResourceIDs)
	removedAt := timeOr(input.RemovedAt, domain.Now())
	var result domain.RemoveResourcesFromCollectionResult
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		collection, err := lockActiveCollectionTx(ctx, tx, input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
		if err != nil {
			return err
		}
		if err := requireOwnResourcesTx(ctx, tx, resourceIDs, input.OwnerUserID, input.OwnerOrgID, false); err != nil {
			return err
		}
		result.Memberships, err = queryRecords(ctx, tx, scanCollectionMember, `
WITH m AS (
  DELETE FROM control_resource_collection_members m
  WHERE m.collection_id = $1 AND m.resource_id = ANY($2)
  RETURNING m.*
)
SELECT `+collectionMemberColumns+`
FROM m
ORDER BY m.position, m.added_at, m.resource_id`, collection.CollectionID, resourceIDs)
		if err != nil {
			return err
		}
		result.RemovedCount = len(result.Memberships)
		lost, err := revokeResourceGrantsTx(ctx, tx, `
    g.resource_id = ANY(@resource_ids) AND g.source_grant_id IN (
      SELECT share.grant_id FROM control_resource_collection_share_grants share WHERE share.collection_id = @collection_id
    )`, pgx.StrictNamedArgs{
			"revoked_at": timestamptz(removedAt), "resource_ids": resourceIDs, "collection_id": collection.CollectionID,
		})
		if err != nil {
			return err
		}
		changedAt := removedAt
		if result.RemovedCount == 0 {
			changedAt = time.Time{}
		}
		result.Collection, err = touchCollectionTx(ctx, tx, collection.CollectionID, changedAt)
		if err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, append(folderEvents(domain.AppendResourceEventInput{
			EventType: "resource.collection_removed", ActorUserID: input.OwnerUserID, ActorOrgID: input.OwnerOrgID, TS: removedAt,
		}, collection, filesOf(result.Memberships)), shareEvents(
			"resource.share_revoked", input.OwnerUserID, input.OwnerOrgID, removedAt,
			&viaFolder{collection, "resource_collection_membership"}, lost...,
		)...))
	})
	if err != nil {
		return domain.RemoveResourcesFromCollectionResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) ListResourcesForCollectionForUser(ctx context.Context, input domain.ResourceCollectionResourceListInput) (domain.ResourceListPage, error) {
	collectionID := strings.TrimSpace(input.CollectionID)
	var readable bool
	if err := s.pool.QueryRow(ctx, `
SELECT EXISTS (
  SELECT 1 FROM control_resource_collections c
  WHERE c.collection_id = @collection_id AND c.status = 'active' AND (`+collectionOwnedSQL+` OR `+collectionSharedSQL+`)
)`, pgx.StrictNamedArgs{
		"collection_id": collectionID,
		"user_id":       strings.TrimSpace(input.UserID),
		"org_id":        strings.TrimSpace(input.OrgID),
	}).Scan(&readable); err != nil {
		return domain.ResourceListPage{}, mapPgError(err)
	}
	if !readable {
		return domain.ResourceListPage{}, ErrNotFound
	}
	return s.resourcePage(ctx, resourceList{
		from:    `control_resource_collection_members m JOIN control_resources r ON r.resource_id = m.resource_id`,
		parts:   []string{`m.collection_id = @collection_id AND (` + resourceOwnedSQL + ` OR ` + resourceSharedSQL + `)`},
		columns: `, m.position, m.added_at`,
		order:   `position, added_at, resource_id`,
		args:    pgx.StrictNamedArgs{"collection_id": collectionID},
	}, collectionResourceFilter(input))
}

// shareCollectionFilesTx gives everybody with whom a folder is shared a grant for those of its files that the condition
// picks, and returns these grants in the order of the folder. In the condition, share is a share of the folder and m one
// of its files.
func shareCollectionFilesTx(ctx context.Context, tx pgx.Tx, condition string, args pgx.StrictNamedArgs) ([]domain.ResourceShareGrantRecord, error) {
	return queryRecords(ctx, tx, scanResourceGrant, `
WITH g AS (`+insertResourceGrantsSQL+`
  SELECT 'resource_grant_' || replace(gen_random_uuid()::text, '-', ''), r.resource_id, r.owner_user_id, r.owner_org_id, r.owner_role,
    share.grantee_user_id, share.grantee_org_id, share.role, 'active', share.created_by_user_id, @created_at::timestamptz, @created_at,
    share.metadata || jsonb_build_object('collection_id', share.collection_id, '`+sourceGrantKey+`', share.grant_id, 'source', @source::text)
  FROM control_resource_collection_share_grants share
  JOIN control_resource_collection_members m ON m.collection_id = share.collection_id
  JOIN control_resources r ON r.resource_id = m.resource_id
  WHERE share.collection_id = @collection_id AND share.status = 'active' AND r.status = 'active' AND `+resourceOwnedSQL+`
    AND `+condition+`
  ORDER BY r.resource_id`+onActiveGrantSQL+`
  RETURNING g.*
)
SELECT `+resourceGrantColumns+`
FROM g
JOIN control_resource_collection_members m ON m.collection_id = @collection_id AND m.resource_id = g.resource_id
ORDER BY m.position, m.added_at, m.resource_id, g.source_grant_id`, args)
}

const (
	// c is a folder. Its count leaves out the files that are deleted.
	collectionColumns = `c.collection_id, c.owner_user_id, COALESCE(c.owner_org_id, ''), COALESCE(c.owner_role, ''),
  COALESCE(c.project_id, ''), COALESCE(c.parent_collection_id, ''), c.name, COALESCE(c.description, ''), c.collection_type, c.status, (
    SELECT count(*)
    FROM control_resource_collection_members m
    JOIN control_resources r ON r.resource_id = m.resource_id
    WHERE m.collection_id = c.collection_id AND r.status = 'active'
  ), c.created_at, c.updated_at, c.metadata`
	// m is a file in a folder.
	collectionMemberColumns = `m.collection_id, m.resource_id, m.position, COALESCE(m.added_by_user_id, ''), m.added_at, m.metadata`
	// g is a share of a folder, or the grant for a file.
	collectionGrantColumns = `g.grant_id, g.collection_id, ` + grantColumns
	resourceGrantColumns   = `g.grant_id, g.resource_id, ` + grantColumns
	grantColumns           = `g.owner_user_id, COALESCE(g.owner_org_id, ''), COALESCE(g.owner_role, ''),
  COALESCE(g.grantee_user_id, ''), COALESCE(g.grantee_org_id, ''), g.role, g.status, COALESCE(g.created_by_user_id, ''),
  g.created_at, g.updated_at, g.revoked_at, g.metadata`
)

func scanCollection(row scanner) (domain.ResourceCollectionRecord, error) {
	var collection domain.ResourceCollectionRecord
	var resourceCount int64
	var metadata []byte
	if err := row.Scan(
		&collection.CollectionID,
		&collection.OwnerUserID,
		&collection.OwnerOrgID,
		&collection.OwnerRole,
		&collection.ProjectID,
		&collection.ParentCollectionID,
		&collection.Name,
		&collection.Description,
		&collection.CollectionType,
		&collection.Status,
		&resourceCount,
		&collection.CreatedAt,
		&collection.UpdatedAt,
		&metadata,
	); err != nil {
		return domain.ResourceCollectionRecord{}, mapPgError(err)
	}
	collection.ResourceCount = int(resourceCount)
	collection.CreatedAt = collection.CreatedAt.UTC()
	collection.UpdatedAt = collection.UpdatedAt.UTC()
	collection.Metadata = jsonMap(metadata)
	return collection, nil
}

func scanCollectionMember(row scanner) (domain.ResourceCollectionMembershipRecord, error) {
	var member domain.ResourceCollectionMembershipRecord
	var metadata []byte
	if err := row.Scan(&member.CollectionID, &member.ResourceID, &member.Position, &member.AddedByUserID, &member.AddedAt, &metadata); err != nil {
		return domain.ResourceCollectionMembershipRecord{}, mapPgError(err)
	}
	member.AddedAt = member.AddedAt.UTC()
	member.Metadata = jsonMap(metadata)
	return member, nil
}

func scanCollectionGrant(row scanner) (domain.ResourceCollectionShareGrantRecord, error) {
	var grant domain.ResourceCollectionShareGrantRecord
	var revokedAt pgtype.Timestamptz
	var metadata []byte
	if err := row.Scan(
		&grant.GrantID,
		&grant.CollectionID,
		&grant.OwnerUserID,
		&grant.OwnerOrgID,
		&grant.OwnerRole,
		&grant.GranteeUserID,
		&grant.GranteeOrgID,
		&grant.Role,
		&grant.Status,
		&grant.CreatedByUserID,
		&grant.CreatedAt,
		&grant.UpdatedAt,
		&revokedAt,
		&metadata,
	); err != nil {
		return domain.ResourceCollectionShareGrantRecord{}, mapPgError(err)
	}
	grant.CreatedAt = grant.CreatedAt.UTC()
	grant.UpdatedAt = grant.UpdatedAt.UTC()
	grant.RevokedAt = timeValue(revokedAt)
	grant.Metadata = jsonMap(metadata)
	return grant, nil
}
