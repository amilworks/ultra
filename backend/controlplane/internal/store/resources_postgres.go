package store

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

// ErrOutcomeUnknown means that a change may have been made although the database did not confirm it.
var ErrOutcomeUnknown = errors.New("the database did not confirm the change")

const resourceScopeAdvisorySeed int64 = 0x554c53434f

// The columns that say which files count for a limit.
var resourceScopeColumns = map[string]string{"user": "owner_user_id", "org": "owner_org_id", "project": "project_id"}

// AdoptResource checks the limits, looks for a file with the same content, and enters the new one with its event, all
// in one transaction. The locks make files that finish together wait for each other, so that they neither pass a limit
// nor become duplicates. A repeat returns the file that was entered the first time.
func (s *PostgresStore) AdoptResource(ctx context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	defer tx.Rollback(ctx)
	if err := lockResourceScopesTx(ctx, tx, input.Resource.OwnerUserID, input.Limits); err != nil {
		return domain.AdoptResourceResult{}, err
	}
	result, err := s.adoptResourceTx(ctx, tx, input)
	if err != nil {
		return domain.AdoptResourceResult{}, mapPgError(err)
	}
	if err := commitTx(ctx, tx); err != nil {
		return domain.AdoptResourceResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) adoptResourceTx(ctx context.Context, tx pgx.Tx, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	queries := s.queries.WithTx(tx)
	resource := input.Resource
	row, err := queries.GetResourceForOwner(ctx, sqlc.GetResourceForOwnerParams{
		ResourceID: resource.ResourceID, OwnerUserID: resource.OwnerUserID, OwnerOrgID: nullableText(resource.OwnerOrgID),
	})
	if err == nil {
		existing := resourceFromRow(row)
		if !sameStoredFile(existing, resource) {
			return domain.AdoptResourceResult{}, ErrConflict
		}
		return domain.AdoptResourceResult{Resource: existing, Existing: true}, nil
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return domain.AdoptResourceResult{}, err
	}
	if input.DuplicateEvent != nil {
		row, err := queries.FindActiveResourceByShaForUser(ctx, sqlc.FindActiveResourceByShaForUserParams{
			OwnerUserID: resource.OwnerUserID, OwnerOrgID: nullableText(resource.OwnerOrgID),
			Sha256: nullableText(resource.SHA256), SizeBytes: resource.SizeBytes,
		})
		if err == nil {
			event := *input.DuplicateEvent
			event.ResourceID = row.ResourceID
			_, err = createResourceEvent(ctx, queries, event)
			return domain.AdoptResourceResult{Resource: resourceFromRow(row), Existing: true}, err
		}
		if !errors.Is(err, pgx.ErrNoRows) {
			return domain.AdoptResourceResult{}, err
		}
	}
	if err := checkResourceLimits(ctx, tx, input.Limits, resourceRequest(resource)); err != nil {
		return domain.AdoptResourceResult{}, err
	}
	record, err := s.upsertResourceTx(ctx, tx, resource)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	event := input.Event
	event.ResourceID = record.ResourceID
	_, err = createResourceEvent(ctx, queries, event)
	return domain.AdoptResourceResult{Resource: record}, err
}

// checkRoomToRestoreTx refuses a deleted file that no longer fits.
func (s *PostgresStore) checkRoomToRestoreTx(ctx context.Context, tx pgx.Tx, input domain.ResourceLifecycleMutationInput) error {
	deleted, err := s.queries.WithTx(tx).GetResourceForOwner(ctx, sqlc.GetResourceForOwnerParams{
		ResourceID:  strings.TrimSpace(input.ResourceID),
		OwnerUserID: strings.TrimSpace(input.OwnerUserID),
		OwnerOrgID:  nullableText(input.OwnerOrgID),
	})
	if err != nil {
		return mapPgError(err)
	}
	return checkResourceLimits(ctx, tx, input.Limits, domain.ResourceRequest{
		ProjectID: deleted.ProjectID.String, Resources: 1, Bytes: deleted.SizeBytes,
	})
}

// CheckResourceLimits refuses files that do not fit into one of the limits now.
func (s *PostgresStore) CheckResourceLimits(ctx context.Context, limits []domain.ResourceLimit, request domain.ResourceRequest) error {
	return checkResourceLimits(ctx, s.pool, limits, request)
}

// resourcesKeptSQL adds up the files of one owner, organization or project.
func resourcesKeptSQL(column string) string {
	return `
SELECT count(*), COALESCE(sum(size_bytes), 0)::bigint
FROM control_resources
WHERE status = 'active' AND ` + column + ` = $1`
}

func checkResourceLimits(ctx context.Context, db sqlc.DBTX, limits []domain.ResourceLimit, request domain.ResourceRequest) error {
	for _, limit := range limits {
		column, ok := resourceScopeColumns[limit.ScopeType]
		if !ok {
			return fmt.Errorf("unknown scope of a limit: %q", limit.ScopeType)
		}
		var resources int
		var bytes int64
		if err := db.QueryRow(ctx, resourcesKeptSQL(column), limit.ScopeID).Scan(&resources, &bytes); err != nil {
			return mapPgError(err)
		}
		if err := limit.Check(resources, bytes, request); err != nil {
			return err
		}
	}
	return nil
}

// lockResourceScopesTx lets one transaction at a time change how much an owner, an organization or a project keeps.
// Everyone takes these locks in the same order, and before the lock of a file.
func lockResourceScopesTx(ctx context.Context, tx pgx.Tx, ownerUserID string, limits []domain.ResourceLimit) error {
	scopes := []string{"user:" + ownerUserID}
	for _, limit := range limits {
		scopes = append(scopes, limit.ScopeType+":"+limit.ScopeID)
	}
	slices.Sort(scopes)
	for _, scope := range slices.Compact(scopes) {
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1, $2))`, scope, resourceScopeAdvisorySeed); err != nil {
			return err
		}
	}
	return nil
}

// commitTx tells a commit that failed from one whose answer got lost.
func commitTx(ctx context.Context, tx pgx.Tx) error {
	err := tx.Commit(ctx)
	if err == nil || errors.Is(err, pgx.ErrTxCommitRollback) {
		return err
	}
	return fmt.Errorf("%w: %w", ErrOutcomeUnknown, err)
}

// CloseIdleUploadSessions cancels those of the uploads that are open but saw no activity for the time idle. It
// returns the status of each upload it knows.
func (s *PostgresStore) CloseIdleUploadSessions(ctx context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error) {
	if _, err := s.pool.Exec(ctx, `
UPDATE control_upload_sessions
SET status = 'canceled', error = $3, updated_at = now()
WHERE session_id = ANY($1)
  AND status NOT IN ('completed', 'canceled')
  AND updated_at < now() - make_interval(secs => $2)`,
		sessionIDs, idle.Seconds(), idleUploadSessionError); err != nil {
		return nil, mapPgError(err)
	}
	rows, err := s.pool.Query(ctx, `
SELECT session_id, status FROM control_upload_sessions WHERE session_id = ANY($1)`, sessionIDs)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	statuses := make(map[string]string, len(sessionIDs))
	for rows.Next() {
		var sessionID, status string
		if err := rows.Scan(&sessionID, &status); err != nil {
			return nil, mapPgError(err)
		}
		statuses[sessionID] = status
	}
	return statuses, mapPgError(rows.Err())
}

// AbandonedFolders returns those of the folders that will not become a resource: their upload was cancelled, or it ended
// and nothing happened since for the time idle, and the catalog does not have them.
func (s *PostgresStore) AbandonedFolders(ctx context.Context, folderIDs []string, idle time.Duration) ([]string, error) {
	rows, err := s.pool.Query(ctx, `
SELECT folder.id
FROM unnest($1::text[]) AS folder(id)
CROSS JOIN LATERAL (
  SELECT session_id FROM control_upload_session_files WHERE resource_id = folder.id LIMIT 1
) AS file
JOIN control_upload_sessions AS upload USING (session_id)
WHERE (upload.status = 'canceled' OR upload.status = 'completed' AND upload.updated_at < now() - make_interval(secs => $2))
  AND NOT EXISTS (SELECT 1 FROM control_resources WHERE resource_id = folder.id)`, folderIDs, idle.Seconds())
	if err != nil {
		return nil, mapPgError(err)
	}
	abandoned, err := pgx.CollectRows(rows, pgx.RowTo[string])
	return abandoned, mapPgError(err)
}

// createResourceEventsTx writes the events of one change, however many files it touched. They have their ids and times.
func createResourceEventsTx(ctx context.Context, tx pgx.Tx, events []domain.AppendResourceEventInput) error {
	_, err := tx.CopyFrom(ctx, pgx.Identifier{"control_resource_events"},
		[]string{"event_id", "resource_id", "actor_user_id", "actor_org_id", "event_type", "ts", "metadata"},
		pgx.CopyFromSlice(len(events), func(index int) ([]any, error) {
			event := events[index]
			return []any{
				event.EventID, event.ResourceID, nullableText(event.ActorUserID), nullableText(event.ActorOrgID),
				event.EventType, timestamptz(event.TS), jsonBytes(event.Metadata),
			}, nil
		}))
	return mapPgError(err)
}

const resourceLifecycleAdvisorySeed int64 = 0x554c545241

func lockResourceLifecycleTx(ctx context.Context, tx pgx.Tx, resourceID string) error {
	_, err := tx.Exec(
		ctx,
		`SELECT pg_advisory_xact_lock(hashtextextended($1, $2))`,
		resourceID,
		resourceLifecycleAdvisorySeed,
	)
	return err
}

func (s *PostgresStore) UpsertResource(ctx context.Context, input domain.UpsertResourceInput) (domain.ResourceRecord, error) {
	var resource domain.ResourceRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		resource, err = s.upsertResourceTx(ctx, tx, input)
		return err
	})
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	return resource, nil
}

func (s *PostgresStore) upsertResourceTx(ctx context.Context, tx pgx.Tx, input domain.UpsertResourceInput) (domain.ResourceRecord, error) {
	resourceID := input.ResourceID
	if resourceID == "" {
		resourceID = domain.NewID("file")
	}
	if !domain.IsCanonicalResourceID(resourceID) {
		return domain.ResourceRecord{}, ErrConflict
	}
	if err := lockResourceLifecycleTx(ctx, tx, resourceID); err != nil {
		return domain.ResourceRecord{}, mapPgError(err)
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	sourceType := strings.TrimSpace(input.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	resourceKind := strings.TrimSpace(input.ResourceKind)
	if resourceKind == "" {
		resourceKind = "file"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	now := domain.Now()
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		createdAt = now
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = now
	}
	tags := normalizeResourceTags(input.Tags)
	metadata := mapOrEmpty(input.Metadata)
	if len(tags) == 0 {
		tags = resourceTagsFromMetadata(metadata)
	}
	metadata = resourceMetadataWithTags(metadata, tags)
	row, err := s.queries.WithTx(tx).UpsertResource(ctx, sqlc.UpsertResourceParams{
		ResourceID:         resourceID,
		OwnerUserID:        ownerUserID,
		OwnerOrgID:         nullableText(input.OwnerOrgID),
		OwnerRole:          nullableText(input.OwnerRole),
		OriginalName:       strings.TrimSpace(input.OriginalName),
		ContentType:        nullableText(input.ContentType),
		SizeBytes:          input.SizeBytes,
		Sha256:             nullableText(input.SHA256),
		StorageUri:         nullableText(input.StorageURI),
		StoragePath:        nullableText(input.StoragePath),
		SourceType:         sourceType,
		ResourceKind:       resourceKind,
		SourceUri:          nullableText(input.SourceURI),
		ProjectID:          nullableText(input.ProjectID),
		Status:             status,
		CreatedAt:          timestamptz(createdAt),
		UpdatedAt:          timestamptz(updatedAt),
		DeletedAt:          nullableTimestamptz(input.DeletedAt),
		RetentionExpiresAt: nullableTimestamptz(input.RetentionExpiresAt),
		Metadata:           jsonBytes(metadata),
	})
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return domain.ResourceRecord{}, ErrConflict
		}
		return domain.ResourceRecord{}, mapPgError(err)
	}
	resource := resourceFromRow(row)
	if err := upsertResourceSearchDocumentTx(ctx, tx, resource); err != nil {
		return domain.ResourceRecord{}, mapPgError(err)
	}
	return resource, nil
}

func (s *PostgresStore) GetResourceForUser(ctx context.Context, resourceID string, userID string, orgID string) (domain.ResourceRecord, error) {
	return scanResource(s.pool.QueryRow(ctx, `
SELECT `+resourceColumns+`
FROM control_resources r
WHERE r.resource_id = @resource_id AND r.status = 'active' AND (`+resourceOwnedSQL+` OR `+resourceSharedSQL+`)`, pgx.StrictNamedArgs{
		"resource_id": strings.TrimSpace(resourceID),
		"user_id":     strings.TrimSpace(userID),
		"org_id":      strings.TrimSpace(orgID),
	}))
}

func (s *PostgresStore) GetResourceForOwner(ctx context.Context, resourceID string, userID string, orgID string) (domain.ResourceRecord, error) {
	row, err := s.queries.GetResourceForOwner(ctx, sqlc.GetResourceForOwnerParams{
		ResourceID:  strings.TrimSpace(resourceID),
		OwnerUserID: strings.TrimSpace(userID),
		OwnerOrgID:  nullableText(orgID),
	})
	if err != nil {
		return domain.ResourceRecord{}, mapPgError(err)
	}
	return resourceFromRow(row), nil
}

func (s *PostgresStore) ListResourcesForUser(ctx context.Context, input domain.ResourceListInput) (domain.ResourceListPage, error) {
	return s.resourcePage(ctx, resourceList{
		from: `control_resources r`,
		// In two parts, because the own files and those of other people are found by different indexes.
		parts: []string{resourceOwnedSQL, `NOT ` + resourceOwnedSQL + ` AND ` + resourceSharedSQL},
		order: `created_at DESC, resource_id`,
	}, input)
}

// ListResources pages through the files of everybody by id, so that none is missed while others come and go.
func (s *PostgresStore) ListResources(ctx context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error) {
	rows, err := s.queries.ListResources(ctx, sqlc.ListResourcesParams{
		AfterResourceID: afterResourceID,
		PageLimit:       limit32(limit, resourceScanPageSize),
	})
	if err != nil {
		return nil, mapPgError(err)
	}
	resources := make([]domain.ResourceRecord, 0, len(rows))
	for _, row := range rows {
		resources = append(resources, resourceFromRow(row))
	}
	return resources, nil
}

// requireOwnResourcesTx refuses files that are not all there and all the owner's.
func requireOwnResourcesTx(ctx context.Context, tx pgx.Tx, resourceIDs []string, userID string, orgID string, onlyActive bool) error {
	var found int
	err := tx.QueryRow(ctx, `
SELECT count(*)
FROM control_resources r
WHERE r.resource_id = ANY(@resource_ids) AND `+resourceOwnedSQL+` AND (r.status = 'active' OR NOT @only_active)`, pgx.StrictNamedArgs{
		"resource_ids": resourceIDs, "user_id": strings.TrimSpace(userID), "org_id": strings.TrimSpace(orgID), "only_active": onlyActive,
	}).Scan(&found)
	if err == nil && found != len(resourceIDs) {
		return ErrNotFound
	}
	return err
}

func (s *PostgresStore) SoftDeleteResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	ts = ts.UTC()
	var result domain.ResourceLifecycleMutationResult
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		resourceID := strings.TrimSpace(input.ResourceID)
		if err := lockResourceLifecycleTx(ctx, tx, resourceID); err != nil {
			return err
		}
		queries := s.queries.WithTx(tx)
		row, err := queries.SoftDeleteResourceForUser(ctx, sqlc.SoftDeleteResourceForUserParams{
			ResourceID:         resourceID,
			OwnerUserID:        strings.TrimSpace(input.OwnerUserID),
			OwnerOrgID:         nullableText(input.OwnerOrgID),
			DeletedAt:          timestamptz(ts),
			RetentionExpiresAt: timestamptz(ts.Add(defaultResourceRetention)),
		})
		if err != nil {
			return err
		}
		result.Resource = resourceFromRow(row)
		result.Event, err = createResourceEvent(ctx, queries, lifecycleEvent(input, "resource.deleted", ts))
		return err
	})
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) RestoreResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	ts = ts.UTC()
	var result domain.ResourceLifecycleMutationResult
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		resourceID := strings.TrimSpace(input.ResourceID)
		if err := lockResourceScopesTx(ctx, tx, strings.TrimSpace(input.OwnerUserID), input.Limits); err != nil {
			return err
		}
		if err := lockResourceLifecycleTx(ctx, tx, resourceID); err != nil {
			return err
		}
		if err := s.checkRoomToRestoreTx(ctx, tx, input); err != nil {
			return err
		}
		queries := s.queries.WithTx(tx)
		row, err := queries.RestoreResourceForUser(ctx, sqlc.RestoreResourceForUserParams{
			ResourceID:  resourceID,
			OwnerUserID: strings.TrimSpace(input.OwnerUserID),
			OwnerOrgID:  nullableText(input.OwnerOrgID),
			UpdatedAt:   timestamptz(ts),
		})
		if err != nil {
			return err
		}
		result.Resource = resourceFromRow(row)
		result.Event, err = createResourceEvent(ctx, queries, lifecycleEvent(input, "resource.restored", ts))
		return err
	})
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	return result, nil
}

func (s *PostgresStore) ResourceStorageStats(ctx context.Context) (domain.ResourceStorageStats, error) {
	row, err := s.queries.ResourceStorageStats(ctx)
	if err != nil {
		return domain.ResourceStorageStats{}, err
	}
	return domain.ResourceStorageStats{
		TotalResources: int(row.TotalResources),
		TotalBytes:     row.TotalBytes,
	}, nil
}

func createResourceEvent(ctx context.Context, queries *sqlc.Queries, input domain.AppendResourceEventInput) (domain.ResourceEventRecord, error) {
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("resource_event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	row, err := queries.CreateResourceEvent(ctx, sqlc.CreateResourceEventParams{
		EventID:     eventID,
		ResourceID:  strings.TrimSpace(input.ResourceID),
		ActorUserID: nullableText(input.ActorUserID),
		ActorOrgID:  nullableText(input.ActorOrgID),
		EventType:   strings.TrimSpace(input.EventType),
		Ts:          timestamptz(ts),
		Metadata:    jsonBytes(input.Metadata),
	})
	if err != nil {
		return domain.ResourceEventRecord{}, mapPgError(err)
	}
	return resourceEventFromRow(row), nil
}

// g is a grant for a file. A person has one active grant per file and source: whoever shares again gets the one that is
// there.
const (
	insertResourceGrantsSQL = `
INSERT INTO control_resource_share_grants AS g (
  grant_id, resource_id, owner_user_id, owner_org_id, owner_role, grantee_user_id, grantee_org_id,
  role, status, created_by_user_id, created_at, updated_at, metadata
)`
	onActiveGrantSQL = `
ON CONFLICT (resource_id, COALESCE(grantee_user_id, ''), COALESCE(grantee_org_id, ''), COALESCE(source_grant_id, '')) WHERE status = 'active'
DO UPDATE SET status = g.status`
)

// revokeResourceGrantsTx ends the active grants for files that the condition picks. It returns one for each person who
// can no longer read a file, because all of their grants for it end: in the numbering, those that stay come first. Until
// the transaction ends, it holds every grant for these files. Of two that end at the same moment, the later one then
// knows that it is the last.
func revokeResourceGrantsTx(ctx context.Context, tx pgx.Tx, condition string, args pgx.StrictNamedArgs) ([]domain.ResourceShareGrantRecord, error) {
	return queryRecords(ctx, tx, scanResourceGrant, `
WITH held AS (
  SELECT g.grant_id, g.resource_id, g.grantee_user_id, g.grantee_org_id, (`+condition+`) IS TRUE AS ends
  FROM control_resource_share_grants g
  WHERE g.status = 'active' AND g.resource_id IN (
    SELECT g.resource_id FROM control_resource_share_grants g WHERE g.status = 'active' AND `+condition+`
  )
  ORDER BY g.resource_id, g.grant_id
  FOR UPDATE
), g AS (
  UPDATE control_resource_share_grants g
  SET status = 'revoked', revoked_at = @revoked_at, updated_at = @revoked_at
  FROM (
    SELECT grant_id, ends, row_number() OVER (
      PARTITION BY resource_id, COALESCE(grantee_user_id, ''), COALESCE(grantee_org_id, '') ORDER BY ends, grant_id
    ) AS number
    FROM held
  ) held
  WHERE held.grant_id = g.grant_id AND held.ends
  RETURNING g.*, held.number
)
SELECT `+resourceGrantColumns+`
FROM g
WHERE g.number = 1`, args)
}

func (s *PostgresStore) ListResourceEvents(ctx context.Context, resourceID string, limit int) ([]domain.ResourceEventRecord, error) {
	rows, err := s.queries.ListResourceEvents(ctx, sqlc.ListResourceEventsParams{
		ResourceID: strings.TrimSpace(resourceID),
		Limit:      limit32(limit, 200),
	})
	if err != nil {
		return nil, mapPgError(err)
	}
	events := make([]domain.ResourceEventRecord, 0, len(rows))
	for _, row := range rows {
		events = append(events, resourceEventFromRow(row))
	}
	return events, nil
}

func resourceFromRow(row sqlc.ControlResource) domain.ResourceRecord {
	resource := domain.ResourceRecord{
		ResourceID:         row.ResourceID,
		OriginalName:       row.OriginalName,
		ContentType:        textValue(row.ContentType),
		SizeBytes:          row.SizeBytes,
		SHA256:             textValue(row.Sha256),
		StorageURI:         textValue(row.StorageUri),
		StoragePath:        textValue(row.StoragePath),
		SourceType:         row.SourceType,
		ResourceKind:       row.ResourceKind,
		SourceURI:          textValue(row.SourceUri),
		ProjectID:          textValue(row.ProjectID),
		OwnerUserID:        row.OwnerUserID,
		OwnerOrgID:         textValue(row.OwnerOrgID),
		OwnerRole:          textValue(row.OwnerRole),
		Status:             row.Status,
		CreatedAt:          timeValue(row.CreatedAt),
		UpdatedAt:          timeValue(row.UpdatedAt),
		DeletedAt:          timeValue(row.DeletedAt),
		RetentionExpiresAt: timeValue(row.RetentionExpiresAt),
		Metadata:           jsonMap(row.Metadata),
	}
	return resourceWithNormalizedTags(resource)
}

func resourceEventFromRow(row sqlc.ControlResourceEvent) domain.ResourceEventRecord {
	return domain.ResourceEventRecord{
		EventID:     row.EventID,
		ResourceID:  row.ResourceID,
		ActorUserID: textValue(row.ActorUserID),
		ActorOrgID:  textValue(row.ActorOrgID),
		EventType:   row.EventType,
		TS:          timeValue(row.Ts),
		Metadata:    jsonMap(row.Metadata),
	}
}

func scanResourceGrant(row scanner) (domain.ResourceShareGrantRecord, error) {
	var grant domain.ResourceShareGrantRecord
	var revokedAt pgtype.Timestamptz
	var metadata []byte
	if err := row.Scan(
		&grant.GrantID,
		&grant.ResourceID,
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
		return domain.ResourceShareGrantRecord{}, mapPgError(err)
	}
	grant.CreatedAt = grant.CreatedAt.UTC()
	grant.UpdatedAt = grant.UpdatedAt.UTC()
	grant.RevokedAt = timeValue(revokedAt)
	grant.Metadata = jsonMap(metadata)
	return grant, nil
}
