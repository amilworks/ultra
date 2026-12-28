package store

import (
	"context"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

func upsertResourceSearchDocumentTx(ctx context.Context, tx pgx.Tx, resource domain.ResourceRecord) error {
	searchText := resourceSearchDocument(resource)
	updatedAt := resource.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = domain.Now()
	}
	resourceID := strings.TrimSpace(resource.ResourceID)
	_, err := tx.Exec(ctx, `
INSERT INTO control_resource_search_documents (
  resource_id, owner_user_id, owner_org_id, project_id, status, search_text, search_vector, updated_at
)
VALUES ($1, $2, NULLIF($3, ''), NULLIF($4, ''), $5, $6, to_tsvector('simple', $6), $7)
ON CONFLICT (resource_id) DO UPDATE SET
  owner_user_id = EXCLUDED.owner_user_id,
  owner_org_id = EXCLUDED.owner_org_id,
  project_id = EXCLUDED.project_id,
  status = EXCLUDED.status,
  search_text = EXCLUDED.search_text,
  search_vector = EXCLUDED.search_vector,
  updated_at = EXCLUDED.updated_at`,
		resourceID,
		strings.TrimSpace(resource.OwnerUserID),
		strings.TrimSpace(resource.OwnerOrgID),
		strings.TrimSpace(resource.ProjectID),
		strings.TrimSpace(resource.Status),
		searchText,
		timestamptz(updatedAt),
	)
	if err != nil {
		return err
	}
	batch := &pgx.Batch{}
	batch.Queue(`DELETE FROM control_resource_search_facts WHERE resource_id = $1`, resourceID)
	for _, fact := range resourceSearchFacts(resource) {
		var factNumber any
		if fact.Number != nil {
			factNumber = *fact.Number
		}
		batch.Queue(`
INSERT INTO control_resource_search_facts (
  resource_id, owner_user_id, owner_org_id, project_id, status, fact_key, fact_text, fact_number, fact_source, updated_at
)
VALUES ($1, $2, NULLIF($3, ''), NULLIF($4, ''), $5, $6, $7, $8, $9, $10)`,
			resourceID,
			strings.TrimSpace(resource.OwnerUserID),
			strings.TrimSpace(resource.OwnerOrgID),
			strings.TrimSpace(resource.ProjectID),
			strings.TrimSpace(resource.Status),
			fact.Key,
			fact.Text,
			factNumber,
			fact.Source,
			timestamptz(updatedAt),
		)
	}
	results := tx.SendBatch(ctx, batch)
	defer func() {
		_ = results.Close()
	}()
	for index := 0; index < batch.Len(); index++ {
		if _, err := results.Exec(); err != nil {
			return err
		}
	}
	return nil
}
