package store

import (
	"context"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// UpdateResourceForUser changes the name and the metadata of a file for its owner. The history of the file gets to know
// it in the same transaction.
func (s *PostgresStore) UpdateResourceForUser(ctx context.Context, input domain.UpdateResourceInput) (domain.ResourceRecord, error) {
	var file domain.ResourceRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		file, err = scanResource(tx.QueryRow(ctx, `
SELECT `+resourceColumns+`
FROM control_resources r
WHERE r.resource_id = @resource_id AND r.status = 'active' AND `+resourceOwnedSQL+`
FOR UPDATE`, pgx.StrictNamedArgs{
			"resource_id": strings.TrimSpace(input.ResourceID),
			"user_id":     strings.TrimSpace(input.UserID),
			"org_id":      strings.TrimSpace(input.OrgID),
		}))
		if err != nil {
			return err
		}
		var events []domain.AppendResourceEventInput
		if file, events, err = updatedResource(file, input); err != nil || len(events) == 0 {
			return err
		}
		file, err = scanResource(tx.QueryRow(ctx, `
UPDATE control_resources AS r
SET original_name = $2, metadata = $3, updated_at = $4
WHERE r.resource_id = $1
RETURNING `+resourceColumns, file.ResourceID, file.OriginalName, jsonBytes(file.Metadata), timestamptz(file.UpdatedAt)))
		if err != nil {
			return err
		}
		if err := upsertResourceSearchDocumentTx(ctx, tx, file); err != nil {
			return err
		}
		return createResourceEventsTx(ctx, tx, events)
	})
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	return file, nil
}

func (s *MemoryStore) UpdateResourceForUser(_ context.Context, input domain.UpdateResourceInput) (domain.ResourceRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	file, ok := s.resources[strings.TrimSpace(input.ResourceID)]
	if !ok || !resourceVisibleToOwner(file, input.UserID, input.OrgID) || strings.TrimSpace(file.Status) != domain.ResourceStatusActive {
		return domain.ResourceRecord{}, ErrNotFound
	}
	file, events, err := updatedResource(file, input)
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	if err := s.createResourceEventsLocked(events); err != nil {
		return domain.ResourceRecord{}, err
	}
	s.resources[file.ResourceID] = file
	return file, nil
}

// updatedResource applies an update to a file and says what changed: one event for each calibration, for the metadata,
// and for the name. Without a change there is no event.
func updatedResource(file domain.ResourceRecord, input domain.UpdateResourceInput) (domain.ResourceRecord, []domain.AppendResourceEventInput, error) {
	if err := validateViewerCalibrationPrecondition(file, input); err != nil {
		return domain.ResourceRecord{}, nil, err
	}
	if err := validateScene3dCalibrationPrecondition(file, input); err != nil {
		return domain.ResourceRecord{}, nil, err
	}
	at := input.UpdatedAt.UTC()
	if at.IsZero() {
		at = domain.Now()
	}
	var events []domain.AppendResourceEventInput
	record := func(eventType string, data domain.JSONMap) {
		data["updated_at"] = at.Format(time.RFC3339Nano)
		events = append(events, domain.AppendResourceEventInput{
			EventID: domain.NewID("resource_event"), ResourceID: file.ResourceID,
			ActorUserID: input.UserID, ActorOrgID: input.OrgID, EventType: eventType, TS: at, Metadata: data,
		})
	}
	if input.SelectionExpectedRevisions != nil {
		record("resource.viewer_calibration_updated", domain.JSONMap{
			"source_sha256": file.SHA256, "calibration": input.Patch["ultra_viewer_calibration_v1"],
		})
	}
	if input.Scene3dExpectedRevision != nil {
		record("resource.scene3d_calibration_updated", domain.JSONMap{
			"source_sha256": file.SHA256, "calibration": input.Patch["ultra_scene3d_calibration_v1"],
		})
	}
	if len(input.Patch) > 0 {
		record("resource.metadata_updated", domain.JSONMap{
			"metadata_keys": slices.Sorted(maps.Keys(input.Patch)), "metadata_key_count": len(input.Patch), "source": input.Source,
		})
		file.Metadata = mergeResourceMetadata(file.Metadata, input.Patch)
		file.Tags = nil // they are read from the metadata
	}
	if name := strings.TrimSpace(input.OriginalName); name != "" && name != file.OriginalName {
		record("resource.renamed", domain.JSONMap{"previous_name": file.OriginalName, "name": name, "source": input.Source})
		file.OriginalName = name
	}
	if len(events) > 0 {
		file.UpdatedAt = at
	}
	return resourceWithNormalizedTags(file), events, nil
}
