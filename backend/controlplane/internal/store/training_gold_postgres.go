package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

const trainingGoldSetSelectColumns = `gold_set_id, model_key, version, COALESCE(content_hash, ''), item_count,
       label_stats, strata_summary, COALESCE(split_manifest_uri, ''), provenance, status,
       created_at, created_by_user_id, frozen_at`

func (s *PostgresStore) CreateTrainingGoldSetDraft(ctx context.Context, input domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error) {
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingGoldSetRecord{}, errors.New("gold set model key is required")
	}
	goldSetID := strings.TrimSpace(input.GoldSetID)
	if goldSetID == "" {
		goldSetID = domain.NewID("gold_set")
	}
	createdByUserID := strings.TrimSpace(input.CreatedByUserID)
	if createdByUserID == "" {
		createdByUserID = "local-user"
	}

	var record domain.TrainingGoldSetRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		var modelExists bool
		if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM control_training_models WHERE model_key = $1)`, modelKey).Scan(&modelExists); err != nil {
			return err
		}
		if !modelExists {
			return ErrNotFound
		}
		var openExists bool
		if err := tx.QueryRow(ctx, `
SELECT EXISTS(
  SELECT 1 FROM control_training_gold_sets
  WHERE model_key = $1 AND status IN ('draft', 'freezing')
)`, modelKey).Scan(&openExists); err != nil {
			return err
		}
		if openExists {
			return ErrConflict
		}
		record, err = scanTrainingGoldSetRow(tx.QueryRow(ctx, `
INSERT INTO control_training_gold_sets (
  gold_set_id, model_key, version, content_hash, item_count, label_stats, strata_summary,
  split_manifest_uri, provenance, status, created_at, created_by_user_id, frozen_at
)
VALUES ($1, $2,
        (SELECT COALESCE(MAX(version), 0) + 1 FROM control_training_gold_sets WHERE model_key = $2),
        NULL, 0, '{}', '{}', NULL, '{}', 'draft', $3, $4, NULL)
RETURNING `+trainingGoldSetSelectColumns,
			goldSetID,
			modelKey,
			domain.Now(),
			createdByUserID,
		))
		return err
	})
	if err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	return record, nil
}

func (s *PostgresStore) GetTrainingGoldSet(ctx context.Context, goldSetID string) (domain.TrainingGoldSetRecord, error) {
	record, err := scanTrainingGoldSetRow(s.pool.QueryRow(ctx, `
SELECT `+trainingGoldSetSelectColumns+`
FROM control_training_gold_sets
WHERE gold_set_id = $1`, strings.TrimSpace(goldSetID)))
	if err != nil {
		return domain.TrainingGoldSetRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) GetCurrentTrainingGoldSet(ctx context.Context, modelKey string) (domain.TrainingGoldSetRecord, error) {
	record, err := scanTrainingGoldSetRow(s.pool.QueryRow(ctx, `
SELECT `+trainingGoldSetSelectColumns+`
FROM control_training_gold_sets
WHERE model_key = $1 AND status = 'frozen'
ORDER BY version DESC
LIMIT 1`, strings.TrimSpace(modelKey)))
	if err != nil {
		return domain.TrainingGoldSetRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) ListTrainingGoldSets(ctx context.Context, modelKey string, limit int) ([]domain.TrainingGoldSetRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT `+trainingGoldSetSelectColumns+`
FROM control_training_gold_sets
WHERE model_key = $1
ORDER BY version DESC
LIMIT $2`, strings.TrimSpace(modelKey), limit32(limit, 200))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingGoldSetRecord{}
	for rows.Next() {
		record, err := scanTrainingGoldSetRow(rows)
		if err != nil {
			return nil, mapPgError(err)
		}
		records = append(records, record)
	}
	if err := rows.Err(); err != nil {
		return nil, mapPgError(err)
	}
	return records, nil
}

func updateTrainingGoldSetStateTx(ctx context.Context, tx pgx.Tx, input domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error) {
	record, err := scanTrainingGoldSetRow(tx.QueryRow(ctx, `
SELECT `+trainingGoldSetSelectColumns+`
FROM control_training_gold_sets
WHERE gold_set_id = $1
FOR UPDATE`, strings.TrimSpace(input.GoldSetID)))
	if err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	if record.Status, err = nextTrainingGoldSetStatus(record.Status, input.Status); err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	if contentHash := strings.TrimSpace(input.ContentHash); contentHash != "" {
		record.ContentHash = contentHash
	}
	if input.ItemCount > 0 {
		record.ItemCount = input.ItemCount
	}
	if input.LabelStats != nil {
		record.LabelStats = input.LabelStats
	}
	if input.StrataSummary != nil {
		record.StrataSummary = input.StrataSummary
	}
	if input.Provenance != nil {
		record.Provenance = input.Provenance
	}
	if uri := strings.TrimSpace(input.SplitManifestURI); uri != "" {
		record.SplitManifestURI = uri
	}
	if record.Status == "frozen" && record.FrozenAt == nil {
		now := domain.Now()
		record.FrozenAt = &now
	}
	return scanTrainingGoldSetRow(tx.QueryRow(ctx, `
UPDATE control_training_gold_sets
SET content_hash = NULLIF($2, ''),
    item_count = $3,
    label_stats = $4,
    strata_summary = $5,
    split_manifest_uri = NULLIF($6, ''),
    provenance = $7,
    status = $8,
    frozen_at = $9
WHERE gold_set_id = $1
RETURNING `+trainingGoldSetSelectColumns,
		record.GoldSetID,
		record.ContentHash,
		record.ItemCount,
		jsonBytes(record.LabelStats),
		jsonBytes(record.StrataSummary),
		record.SplitManifestURI,
		jsonBytes(record.Provenance),
		record.Status,
		record.FrozenAt,
	))
}

func finishTrainingGoldFreezeTx(ctx context.Context, tx pgx.Tx, input domain.TrainingGoldFreezeResult) (domain.TrainingGoldSetRecord, error) {
	record, err := updateTrainingGoldSetStateTx(ctx, tx, input.State)
	if err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	for _, item := range input.Items {
		itemID := strings.TrimSpace(item.ItemID)
		if itemID == "" {
			return domain.TrainingGoldSetRecord{}, errors.New("gold item id is required")
		}
		if _, err := tx.Exec(ctx, `
INSERT INTO control_training_gold_items (
  gold_set_id, item_id, source_ref, slice, label_kind, content_sha256, phash,
  gt_label_sha256, gt_label_uri, width, height, metadata, footprint_geom, strata_tags
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)`,
			record.GoldSetID,
			itemID,
			jsonBytes(item.SourceRef),
			strings.TrimSpace(item.Slice),
			strings.TrimSpace(item.LabelKind),
			strings.TrimSpace(item.ContentSHA256),
			item.Phash,
			strings.TrimSpace(item.GTLabelSHA256),
			strings.TrimSpace(item.GTLabelURI),
			item.Width,
			item.Height,
			jsonBytes(item.Metadata),
			jsonBytesOrNil(item.FootprintGeom),
			jsonBytes(item.StrataTags),
		); err != nil {
			return domain.TrainingGoldSetRecord{}, err
		}
	}
	return record, nil
}

func (s *PostgresStore) ListTrainingGoldItems(ctx context.Context, goldSetID string, limit int, offset int) ([]domain.TrainingGoldItemRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT gold_set_id, item_id, source_ref, slice, label_kind, content_sha256, phash,
       gt_label_sha256, gt_label_uri, width, height, metadata, footprint_geom, strata_tags
FROM control_training_gold_items
WHERE gold_set_id = $1
ORDER BY item_id ASC
LIMIT $2 OFFSET $3`,
		strings.TrimSpace(goldSetID),
		limit32(limit, 500),
		int32(max(0, offset)),
	)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingGoldItemRecord{}
	for rows.Next() {
		record, err := scanTrainingGoldItemRow(rows)
		if err != nil {
			return nil, mapPgError(err)
		}
		records = append(records, record)
	}
	if err := rows.Err(); err != nil {
		return nil, mapPgError(err)
	}
	return records, nil
}

func scanTrainingGoldSetRow(row scanner) (domain.TrainingGoldSetRecord, error) {
	var record domain.TrainingGoldSetRecord
	var labelStats, strataSummary, provenance []byte
	var frozenAt *time.Time
	if err := row.Scan(
		&record.GoldSetID,
		&record.ModelKey,
		&record.Version,
		&record.ContentHash,
		&record.ItemCount,
		&labelStats,
		&strataSummary,
		&record.SplitManifestURI,
		&provenance,
		&record.Status,
		&record.CreatedAt,
		&record.CreatedByUserID,
		&frozenAt,
	); err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	record.LabelStats = jsonMap(labelStats)
	record.StrataSummary = jsonMap(strataSummary)
	record.Provenance = jsonMap(provenance)
	record.CreatedAt = record.CreatedAt.UTC()
	record.FrozenAt = utcTimePtr(frozenAt)
	return record, nil
}

func scanTrainingGoldItemRow(row scanner) (domain.TrainingGoldItemRecord, error) {
	var record domain.TrainingGoldItemRecord
	var sourceRef, metadata, footprintGeom, strataTags []byte
	if err := row.Scan(
		&record.GoldSetID,
		&record.ItemID,
		&sourceRef,
		&record.Slice,
		&record.LabelKind,
		&record.ContentSHA256,
		&record.Phash,
		&record.GTLabelSHA256,
		&record.GTLabelURI,
		&record.Width,
		&record.Height,
		&metadata,
		&footprintGeom,
		&strataTags,
	); err != nil {
		return domain.TrainingGoldItemRecord{}, err
	}
	record.SourceRef = jsonMap(sourceRef)
	record.Metadata = jsonMap(metadata)
	record.FootprintGeom = jsonMap(footprintGeom)
	record.StrataTags = jsonMap(strataTags)
	return record, nil
}
