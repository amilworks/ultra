package store

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

// GoldGate training reads (M0). Rows are written by the schema.sql seed today;
// the sync/benchmark/finetune workers take over the writes from M1.

func (s *PostgresStore) ListTrainingModels(ctx context.Context) ([]domain.TrainingModelRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT model_key, task_type, display_name, dataset_format, metric_schema, requires_phash,
       capabilities, executor, classes, leakage_defenses_extra, metadata, created_at
FROM control_training_models
ORDER BY model_key ASC`)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingModelRecord{}
	for rows.Next() {
		record, err := scanTrainingModelRow(rows)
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

func (s *PostgresStore) GetTrainingModel(ctx context.Context, modelKey string) (domain.TrainingModelRecord, error) {
	row := s.pool.QueryRow(ctx, `
SELECT model_key, task_type, display_name, dataset_format, metric_schema, requires_phash,
       capabilities, executor, classes, leakage_defenses_extra, metadata, created_at
FROM control_training_models
WHERE model_key = $1`, strings.TrimSpace(modelKey))
	record, err := scanTrainingModelRow(row)
	if err != nil {
		return domain.TrainingModelRecord{}, mapPgError(err)
	}
	return record, nil
}

// trainingModelStatusSelectColumns takes the time of the last retraining from
// the jobs: the newest one that ended well. A training with somebody's own
// reviews says nothing about the shared labels.
const trainingModelStatusSelectColumns = `model_key, COALESCE(dataset_name, ''), COALESCE(dataset_id, ''),
       COALESCE(model_health, ''), reviewed_images, unreviewed_images, class_counts,
       per_class_new_objects, unsupported_class_counts, last_sync_at,
       (SELECT max(job.completed_at) FROM control_training_jobs AS job
        WHERE job.model_key = control_training_model_status.model_key AND job.job_type = 'training.assemble'
          AND job.status = 'succeeded' AND NOT job.params ? 'review_pool_digest'),
       COALESCE(active_model_version, ''), retrain_gate, retrain_gate_reasons,
       retrain_gate_counts, retrain_gate_thresholds`

func (s *PostgresStore) GetTrainingModelStatus(ctx context.Context, modelKey string) (domain.TrainingModelStatusRecord, error) {
	record, err := scanTrainingModelStatusRow(s.pool.QueryRow(ctx, `
SELECT `+trainingModelStatusSelectColumns+`
FROM control_training_model_status
WHERE model_key = $1`, strings.TrimSpace(modelKey)))
	if err != nil {
		return domain.TrainingModelStatusRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) ListTrainingDomains(ctx context.Context, limit int, offset int) ([]domain.TrainingDomainRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT domain_id, name, COALESCE(description, ''), metadata, created_at, updated_at
FROM control_training_domains
ORDER BY domain_id ASC
LIMIT $1 OFFSET $2`, limit32(limit, 200), int32(max(0, offset)))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingDomainRecord{}
	for rows.Next() {
		var record domain.TrainingDomainRecord
		var metadata []byte
		if err := rows.Scan(&record.DomainID, &record.Name, &record.Description, &metadata, &record.CreatedAt, &record.UpdatedAt); err != nil {
			return nil, mapPgError(err)
		}
		record.Metadata = jsonMap(metadata)
		record.CreatedAt = record.CreatedAt.UTC()
		record.UpdatedAt = record.UpdatedAt.UTC()
		records = append(records, record)
	}
	if err := rows.Err(); err != nil {
		return nil, mapPgError(err)
	}
	return records, nil
}

// Unscoped by design at M0: only scope='shared' lineage rows exist until the
// fork route ships. The fork milestone MUST add ForUser tenant variants here
// before user-scoped lineages are ever written (see the go-nats skill's
// new-table checklist).
func (s *PostgresStore) ListTrainingLineages(ctx context.Context, domainID string, limit int, offset int) ([]domain.TrainingLineageRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT lineage_id, domain_id, model_key, scope, COALESCE(owner_user_id, ''),
       COALESCE(parent_lineage_id, ''), COALESCE(active_version_id, ''), metadata, created_at, updated_at
FROM control_training_lineages
WHERE domain_id = $1
ORDER BY lineage_id ASC
LIMIT $2 OFFSET $3`, strings.TrimSpace(domainID), limit32(limit, 200), int32(max(0, offset)))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingLineageRecord{}
	for rows.Next() {
		record, err := scanTrainingLineageRow(rows)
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

func (s *PostgresStore) ListTrainingRetrainRequests(ctx context.Context, modelKey string, limit int) ([]domain.TrainingRetrainRequestRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT `+trainingRetrainRequestSelectColumns+`
FROM control_training_retrain_requests
WHERE model_key = $1
ORDER BY created_at DESC
LIMIT $2`, strings.TrimSpace(modelKey), limit32(limit, 200))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingRetrainRequestRecord{}
	for rows.Next() {
		record, err := scanTrainingRetrainRequestRow(rows)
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

func scanTrainingModelRow(row scanner) (domain.TrainingModelRecord, error) {
	var record domain.TrainingModelRecord
	var capabilities, executor, classes, defenses, metadata []byte
	if err := row.Scan(
		&record.ModelKey,
		&record.TaskType,
		&record.DisplayName,
		&record.DatasetFormat,
		&record.MetricSchema,
		&record.RequiresPhash,
		&capabilities,
		&executor,
		&classes,
		&defenses,
		&metadata,
		&record.CreatedAt,
	); err != nil {
		return domain.TrainingModelRecord{}, err
	}
	record.Capabilities = jsonStringSlice(capabilities)
	record.Executor = jsonMap(executor)
	record.Classes = jsonMap(classes)
	record.LeakageDefensesExtra = jsonStringSlice(defenses)
	record.Metadata = jsonMap(metadata)
	record.CreatedAt = record.CreatedAt.UTC()
	return record, nil
}

func scanTrainingLineageRow(row pgx.Rows) (domain.TrainingLineageRecord, error) {
	var record domain.TrainingLineageRecord
	var metadata []byte
	if err := row.Scan(
		&record.LineageID,
		&record.DomainID,
		&record.ModelKey,
		&record.Scope,
		&record.OwnerUserID,
		&record.ParentLineageID,
		&record.ActiveVersionID,
		&metadata,
		&record.CreatedAt,
		&record.UpdatedAt,
	); err != nil {
		return domain.TrainingLineageRecord{}, err
	}
	record.Metadata = jsonMap(metadata)
	record.CreatedAt = record.CreatedAt.UTC()
	record.UpdatedAt = record.UpdatedAt.UTC()
	return record, nil
}

const trainingRetrainRequestSelectColumns = `request_id, model_key, COALESCE(training_job_id, ''), status, COALESCE(note, ''),
       COALESCE(error, ''), COALESCE(model_version, ''), gating_summary,
       COALESCE(benchmark_report_artifact_id, ''), COALESCE(requested_by_user_id, ''),
       created_at, started_at, finished_at`

func (s *PostgresStore) ListTrainingModelEvents(ctx context.Context, modelKey string, limit int) ([]domain.TrainingModelEvent, error) {
	rows, _ := s.pool.Query(ctx, `
SELECT created_at, 'added' AS kind, version_id, '' AS gold_set_content_hash, '' AS report_uri
FROM control_training_model_versions
WHERE model_key = $1
UNION ALL
SELECT e.created_at, e.event_type, e.version_id, '', ''
FROM control_training_model_version_events e
JOIN control_training_model_versions v USING (version_id)
WHERE v.model_key = $1 AND e.event_type = ANY($2)
UNION ALL
SELECT r.created_at, CASE WHEN r.guardrails_passed THEN 'benchmark_passed' ELSE 'benchmark_failed' END,
       v.version_id, r.gold_set_content_hash, r.report_uri
FROM control_training_benchmark_runs r
JOIN control_training_model_versions v ON v.version_id = r.model_version_id
WHERE v.model_key = $1
UNION ALL
SELECT COALESCE(completed_at, updated_at), job_type || '.failed', COALESCE(params->>'model_version_id', ''), '', ''
FROM control_training_jobs
WHERE model_key = $1 AND status = 'failed' AND NOT params ? 'review_pool_digest'
ORDER BY created_at DESC, kind, version_id
LIMIT $3`, modelKey, trainingVersionNews, limit32(limit, 200))
	events, err := pgx.CollectRows(rows, pgx.RowToStructByPos[domain.TrainingModelEvent])
	return events, mapPgError(err)
}

// ErrActiveVersionChanged refuses the outcome of a sync that was judged for a
// version that is no longer the active one.
var ErrActiveVersionChanged = Conflictf("the active version changed during the sync")

// upsertTrainingModelStatusTx stores the outcome of a dataset sync. Promotion
// and rollback own the active version, so it must still be the one in record.
func upsertTrainingModelStatusTx(ctx context.Context, tx pgx.Tx, record domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error) {
	stored, err := scanTrainingModelStatusRow(tx.QueryRow(ctx, `
INSERT INTO control_training_model_status (
  model_key, dataset_name, dataset_id, model_health, reviewed_images, unreviewed_images,
  class_counts, per_class_new_objects, unsupported_class_counts, last_sync_at,
  active_model_version, retrain_gate, retrain_gate_reasons,
  retrain_gate_counts, retrain_gate_thresholds
)
VALUES ($1, NULLIF($2, ''), NULLIF($3, ''), NULLIF($4, ''), $5, $6, $7, $8, $9, $10,
        NULLIF($11, ''), $12, $13, $14, $15)
ON CONFLICT (model_key) DO UPDATE
SET dataset_name = EXCLUDED.dataset_name,
    dataset_id = EXCLUDED.dataset_id,
    model_health = EXCLUDED.model_health,
    reviewed_images = EXCLUDED.reviewed_images,
    unreviewed_images = EXCLUDED.unreviewed_images,
    class_counts = EXCLUDED.class_counts,
    per_class_new_objects = EXCLUDED.per_class_new_objects,
    unsupported_class_counts = EXCLUDED.unsupported_class_counts,
    last_sync_at = EXCLUDED.last_sync_at,
    retrain_gate = EXCLUDED.retrain_gate,
    retrain_gate_reasons = EXCLUDED.retrain_gate_reasons,
    retrain_gate_counts = EXCLUDED.retrain_gate_counts,
    retrain_gate_thresholds = EXCLUDED.retrain_gate_thresholds
WHERE control_training_model_status.active_model_version IS NOT DISTINCT FROM EXCLUDED.active_model_version
RETURNING `+trainingModelStatusSelectColumns,
		record.ModelKey,
		strings.TrimSpace(record.DatasetName),
		strings.TrimSpace(record.DatasetID),
		strings.TrimSpace(record.ModelHealth),
		record.ReviewedImages,
		record.UnreviewedImages,
		jsonBytes(record.ClassCounts),
		jsonBytes(record.PerClassNewObjects),
		jsonBytes(record.UnsupportedClassCounts),
		record.LastSyncAt,
		strings.TrimSpace(record.ActiveModelVersion),
		record.RetrainGate,
		jsonStringsBytes(record.RetrainGateReasons),
		jsonBytes(record.RetrainGateCounts),
		jsonBytes(record.RetrainGateThresholds),
	))
	if errors.Is(err, pgx.ErrNoRows) {
		return domain.TrainingModelStatusRecord{}, ErrActiveVersionChanged
	}
	return stored, err
}

func (s *PostgresStore) ListTrainingGuardrailClauses(ctx context.Context, modelKey string) ([]domain.TrainingGuardrailClauseRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT model_key, clause_key, metric_path, comparator, value::float8, COALESCE(slice, ''),
       params, enabled, required
FROM control_training_guardrail_clauses
WHERE model_key = $1
ORDER BY clause_key ASC`, strings.TrimSpace(modelKey))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingGuardrailClauseRecord{}
	for rows.Next() {
		var record domain.TrainingGuardrailClauseRecord
		var params []byte
		if err := rows.Scan(
			&record.ModelKey,
			&record.ClauseKey,
			&record.MetricPath,
			&record.Comparator,
			&record.Value,
			&record.Slice,
			&params,
			&record.Enabled,
			&record.Required,
		); err != nil {
			return nil, mapPgError(err)
		}
		record.Params = jsonMap(params)
		records = append(records, record)
	}
	if err := rows.Err(); err != nil {
		return nil, mapPgError(err)
	}
	return records, nil
}

func (s *PostgresStore) GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error) {
	var record domain.TrainingGatePolicyRecord
	var perClass []byte
	if err := s.pool.QueryRow(ctx, `
SELECT model_key, min_reviewed, min_new_objects, min_per_class_objects, min_days
FROM control_training_gate_policies
WHERE model_key = $1`, strings.TrimSpace(modelKey)).Scan(
		&record.ModelKey,
		&record.MinReviewed,
		&record.MinNewObjects,
		&perClass,
		&record.MinDays,
	); err != nil {
		return domain.TrainingGatePolicyRecord{}, mapPgError(err)
	}
	record.MinPerClassObjects = jsonMap(perClass)
	return record, nil
}

func scanTrainingRetrainRequestRow(row scanner) (domain.TrainingRetrainRequestRecord, error) {
	var record domain.TrainingRetrainRequestRecord
	var gating []byte
	var started, finished *time.Time
	if err := row.Scan(
		&record.RequestID,
		&record.ModelKey,
		&record.TrainingJobID,
		&record.Status,
		&record.Note,
		&record.Error,
		&record.ModelVersion,
		&gating,
		&record.BenchmarkReportArtifactID,
		&record.RequestedByUserID,
		&record.CreatedAt,
		&started,
		&finished,
	); err != nil {
		return domain.TrainingRetrainRequestRecord{}, err
	}
	record.GatingSummary = jsonMap(gating)
	record.CreatedAt = record.CreatedAt.UTC()
	record.StartedAt = utcTimePtr(started)
	record.FinishedAt = utcTimePtr(finished)
	return record, nil
}

func scanTrainingModelStatusRow(row scanner) (domain.TrainingModelStatusRecord, error) {
	var record domain.TrainingModelStatusRecord
	var classCounts, perClassNew, unsupported, gateCounts, gateThresholds, gateReasons []byte
	var lastSync, lastRetrain *time.Time
	if err := row.Scan(
		&record.ModelKey,
		&record.DatasetName,
		&record.DatasetID,
		&record.ModelHealth,
		&record.ReviewedImages,
		&record.UnreviewedImages,
		&classCounts,
		&perClassNew,
		&unsupported,
		&lastSync,
		&lastRetrain,
		&record.ActiveModelVersion,
		&record.RetrainGate,
		&gateReasons,
		&gateCounts,
		&gateThresholds,
	); err != nil {
		return domain.TrainingModelStatusRecord{}, err
	}
	record.ClassCounts = jsonMap(classCounts)
	record.PerClassNewObjects = jsonMap(perClassNew)
	record.UnsupportedClassCounts = jsonMap(unsupported)
	record.RetrainGateCounts = jsonMap(gateCounts)
	record.RetrainGateThresholds = jsonMap(gateThresholds)
	record.RetrainGateReasons = jsonStringSlice(gateReasons)
	record.LastSyncAt = utcTimePtr(lastSync)
	record.LastRetrainAt = utcTimePtr(lastRetrain)
	return record, nil
}

func jsonBytesOrNil(value domain.JSONMap) []byte {
	if value == nil {
		return nil
	}
	return jsonBytes(value)
}

func jsonStringsBytes(values []string) []byte {
	if values == nil {
		values = []string{}
	}
	data, _ := json.Marshal(values)
	return data
}

func jsonStringSlice(raw []byte) []string {
	values := []string{}
	if len(raw) == 0 {
		return values
	}
	if err := json.Unmarshal(raw, &values); err != nil {
		return []string{}
	}
	return values
}

func utcTimePtr(value *time.Time) *time.Time {
	if value == nil {
		return nil
	}
	utc := value.UTC()
	return &utc
}
