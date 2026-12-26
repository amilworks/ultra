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
