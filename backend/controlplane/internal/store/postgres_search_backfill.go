package store

import (
	"context"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func BackfillPostgresResourceSearchIndexes(ctx context.Context, pool *pgxpool.Pool) error {
	if pool == nil {
		return errors.New("postgres pool is required")
	}
	err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		resources, err := queryRecords(ctx, tx, scanResource, `
SELECT `+resourceColumns+`
FROM control_resources r
WHERE NOT EXISTS (
    SELECT 1 FROM control_resource_search_documents sd WHERE sd.resource_id = r.resource_id
  )
  OR NOT EXISTS (
    SELECT 1 FROM control_resource_search_facts sf WHERE sf.resource_id = r.resource_id
  )
ORDER BY r.created_at, r.resource_id`)
		if err != nil {
			return err
		}
		for _, resource := range resources {
			if err := upsertResourceSearchDocumentTx(ctx, tx, resource); err != nil {
				return fmt.Errorf("resource %s: %w", resource.ResourceID, err)
			}
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("backfill resource search indexes: %w", err)
	}
	return nil
}
