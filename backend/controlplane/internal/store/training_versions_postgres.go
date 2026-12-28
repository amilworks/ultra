package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
)

func (s *PostgresStore) ListTrainingModelVersions(ctx context.Context, lineageID string, limit int, offset int) ([]domain.TrainingModelVersionRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT version_id, lineage_id, model_key, status, is_frozen, COALESCE(weights_uri, ''),
       COALESCE(source_job_id, ''), COALESCE(artifact_run_id, ''), metrics, metadata,
       activated_at, created_at, updated_at
FROM control_training_model_versions
WHERE lineage_id = $1
ORDER BY created_at DESC, version_id DESC
LIMIT $2 OFFSET $3`, strings.TrimSpace(lineageID), limit32(limit, 200), int32(max(0, offset)))
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingModelVersionRecord{}
	for rows.Next() {
		record, err := scanTrainingModelVersionRow(rows)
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

func (s *PostgresStore) GetTrainingModelVersion(ctx context.Context, versionID string) (domain.TrainingModelVersionRecord, error) {
	row := s.pool.QueryRow(ctx, `
SELECT version_id, lineage_id, model_key, status, is_frozen, COALESCE(weights_uri, ''),
       COALESCE(source_job_id, ''), COALESCE(artifact_run_id, ''), metrics, metadata,
       activated_at, created_at, updated_at
FROM control_training_model_versions
WHERE version_id = $1`, strings.TrimSpace(versionID))
	record, err := scanTrainingModelVersionRow(row)
	if err != nil {
		return domain.TrainingModelVersionRecord{}, mapPgError(err)
	}
	return record, nil
}

func scanTrainingModelVersionRow(row scanner) (domain.TrainingModelVersionRecord, error) {
	var record domain.TrainingModelVersionRecord
	var metrics, metadata []byte
	var activated *time.Time
	if err := row.Scan(
		&record.VersionID,
		&record.LineageID,
		&record.ModelKey,
		&record.Status,
		&record.IsFrozen,
		&record.WeightsURI,
		&record.SourceJobID,
		&record.ArtifactRunID,
		&metrics,
		&metadata,
		&activated,
		&record.CreatedAt,
		&record.UpdatedAt,
	); err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	record.Metrics = jsonMap(metrics)
	record.Metadata = jsonMap(metadata)
	record.ActivatedAt = utcTimePtr(activated)
	record.CreatedAt = record.CreatedAt.UTC()
	record.UpdatedAt = record.UpdatedAt.UTC()
	return record, nil
}

func (s *PostgresStore) CreateTrainingModelVersion(ctx context.Context, input domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	lineageID := strings.TrimSpace(input.LineageID)
	modelKey := strings.TrimSpace(input.ModelKey)
	if lineageID == "" {
		return domain.TrainingModelVersionRecord{}, errors.New("model version lineage id is required")
	}
	if modelKey == "" {
		return domain.TrainingModelVersionRecord{}, errors.New("model version model key is required")
	}
	status := strings.ToLower(strings.TrimSpace(input.Status))
	if status == "" {
		status = "candidate"
	}
	if !validTrainingModelVersionStatus(status) {
		return domain.TrainingModelVersionRecord{}, errors.New("invalid training model version status")
	}
	versionID := strings.TrimSpace(input.VersionID)
	if versionID == "" {
		versionID = domain.NewID("version")
	}

	var record domain.TrainingModelVersionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		var refsExist bool
		if err := tx.QueryRow(ctx, `
SELECT EXISTS(SELECT 1 FROM control_training_lineages WHERE lineage_id = $1)
   AND EXISTS(SELECT 1 FROM control_training_models WHERE model_key = $2)`,
			lineageID, modelKey).Scan(&refsExist); err != nil {
			return err
		}
		if !refsExist {
			return ErrNotFound
		}
		record, err = scanTrainingModelVersionRow(tx.QueryRow(ctx, `
INSERT INTO control_training_model_versions (
  version_id, lineage_id, model_key, status, is_frozen, weights_uri, source_job_id,
  artifact_run_id, metrics, metadata, activated_at, created_at, updated_at
)
VALUES ($1, $2, $3, $4, false, NULLIF($5, ''), NULLIF($6, ''), NULL, $7, $8, NULL, $9, $9)
RETURNING version_id, lineage_id, model_key, status, is_frozen, COALESCE(weights_uri, ''),
          COALESCE(source_job_id, ''), COALESCE(artifact_run_id, ''), metrics, metadata,
          activated_at, created_at, updated_at`,
			versionID,
			lineageID,
			modelKey,
			status,
			strings.TrimSpace(input.WeightsURI),
			strings.TrimSpace(input.SourceJobID),
			jsonBytes(input.Metrics),
			jsonBytes(input.Metadata),
			domain.Now(),
		))
		return err
	})
	if err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	return record, nil
}

func (s *PostgresStore) AppendTrainingModelVersionEvent(ctx context.Context, input domain.AppendTrainingModelVersionEventInput) (domain.TrainingModelVersionEventRecord, error) {
	versionID := strings.TrimSpace(input.VersionID)
	if versionID == "" {
		return domain.TrainingModelVersionEventRecord{}, errors.New("version event version id is required")
	}
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("version_event")
	}
	record, err := scanTrainingModelVersionEventRow(s.pool.QueryRow(ctx, `
INSERT INTO control_training_model_version_events (
  event_id, version_id, event_type, actor_user_id, from_status, to_status,
  benchmark_run_id, gold_set_content_hash, reason, created_at
)
VALUES ($1, $2, $3, $4, NULLIF($5, ''), NULLIF($6, ''), NULLIF($7, ''), NULLIF($8, ''), NULLIF($9, ''), $10)
RETURNING event_id, version_id, event_type, actor_user_id, COALESCE(from_status, ''),
          COALESCE(to_status, ''), COALESCE(benchmark_run_id, ''),
          COALESCE(gold_set_content_hash, ''), COALESCE(reason, ''), created_at`,
		eventID,
		versionID,
		strings.TrimSpace(input.EventType),
		strings.TrimSpace(input.ActorUserID),
		strings.TrimSpace(input.FromStatus),
		strings.TrimSpace(input.ToStatus),
		strings.TrimSpace(input.BenchmarkRunID),
		strings.TrimSpace(input.GoldSetContentHash),
		strings.TrimSpace(input.Reason),
		domain.Now(),
	))
	if err != nil {
		return domain.TrainingModelVersionEventRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) ListTrainingModelVersionEvents(ctx context.Context, versionID string, limit int) ([]domain.TrainingModelVersionEventRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT event_id, version_id, event_type, actor_user_id, COALESCE(from_status, ''),
       COALESCE(to_status, ''), COALESCE(benchmark_run_id, ''),
       COALESCE(gold_set_content_hash, ''), COALESCE(reason, ''), created_at
FROM control_training_model_version_events
WHERE version_id = $1
ORDER BY created_at DESC, event_id DESC
LIMIT $2`,
		strings.TrimSpace(versionID),
		limit32(limit, 200),
	)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingModelVersionEventRecord{}
	for rows.Next() {
		record, err := scanTrainingModelVersionEventRow(rows)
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

func storeTrainingBenchmarkTx(ctx context.Context, tx pgx.Tx, input domain.TrainingBenchmarkResult) (domain.TrainingBenchmarkVerdict, error) {
	version, err := lockTrainingVersionTx(ctx, tx, input.Run.ModelVersionID)
	if err != nil {
		return domain.TrainingBenchmarkVerdict{}, err
	}
	run, verdict := input.Run, newTrainingBenchmarkVerdict(input)
	if _, err := tx.Exec(ctx, `
UPDATE control_training_model_versions
SET metrics = $2, metadata = metadata || jsonb_build_object('guardrails', $3::jsonb)
WHERE version_id = $1`, version.VersionID, jsonBytes(input.VersionMetrics), jsonBytes(input.Guardrails)); err != nil {
		return domain.TrainingBenchmarkVerdict{}, err
	}
	_, err = tx.Exec(ctx, `
INSERT INTO control_training_benchmark_runs (
  run_id, model_version_id, gold_set_id, gold_set_content_hash, metric_schema,
  kernel_version, metrics, guardrails_passed, guardrails_reasons, report_uri, created_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)`,
		verdict.RunID,
		version.VersionID,
		run.GoldSetID,
		run.GoldSetContentHash,
		strings.TrimSpace(run.MetricSchema),
		strings.TrimSpace(run.KernelVersion),
		jsonBytes(run.Metrics),
		run.GuardrailsPassed,
		jsonStringsBytes(run.GuardrailsReasons),
		strings.TrimSpace(run.ReportURI),
		domain.Now(),
	)
	return verdict, err
}

func (s *PostgresStore) GetLatestTrainingBenchmarkRun(ctx context.Context, modelVersionID string, goldSetContentHash string) (domain.TrainingBenchmarkRunRecord, error) {
	record, err := scanTrainingBenchmarkRunRow(s.pool.QueryRow(ctx, `
SELECT run_id, model_version_id, gold_set_id, gold_set_content_hash, metric_schema,
       kernel_version, metrics, guardrails_passed, guardrails_reasons, report_uri, created_at
FROM control_training_benchmark_runs
WHERE model_version_id = $1
  AND ($2::text = '' OR gold_set_content_hash = $2)
ORDER BY created_at DESC, run_id DESC
LIMIT 1`,
		strings.TrimSpace(modelVersionID),
		strings.TrimSpace(goldSetContentHash),
	))
	if err != nil {
		return domain.TrainingBenchmarkRunRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) InsertTrainingCanaryObservation(ctx context.Context, input domain.InsertTrainingCanaryObservationInput) (domain.TrainingCanaryObservationRecord, error) {
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation model key is required")
	}
	canaryVersionID := strings.TrimSpace(input.CanaryVersionID)
	if canaryVersionID == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation canary version id is required")
	}
	runID := strings.TrimSpace(input.RunID)
	if runID == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation run id is required")
	}
	observationID := strings.TrimSpace(input.ObservationID)
	if observationID == "" {
		observationID = domain.NewID("canary_observation")
	}
	record, err := scanTrainingCanaryObservationRow(s.pool.QueryRow(ctx, `
INSERT INTO control_training_canary_observations (
  observation_id, model_key, canary_version_id, active_version_id, run_id,
  canary_metrics, active_metrics, created_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
RETURNING observation_id, COALESCE(model_key, ''), canary_version_id, active_version_id,
          run_id, canary_metrics, active_metrics, created_at`,
		observationID,
		modelKey,
		canaryVersionID,
		strings.TrimSpace(input.ActiveVersionID),
		runID,
		jsonBytes(input.CanaryMetrics),
		jsonBytesOrNil(input.ActiveMetrics),
		domain.Now(),
	))
	if err != nil {
		return domain.TrainingCanaryObservationRecord{}, mapPgError(err)
	}
	return record, nil
}

func (s *PostgresStore) ListTrainingCanaryObservations(ctx context.Context, modelKey string, canaryVersionID string, limit int) ([]domain.TrainingCanaryObservationRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT observation_id, COALESCE(model_key, ''), canary_version_id, active_version_id,
       run_id, canary_metrics, active_metrics, created_at
FROM control_training_canary_observations
WHERE ($1::text = '' OR model_key = $1)
  AND ($2::text = '' OR canary_version_id = $2)
ORDER BY created_at DESC, observation_id DESC
LIMIT $3`,
		strings.TrimSpace(modelKey),
		strings.TrimSpace(canaryVersionID),
		limit32(limit, 200),
	)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingCanaryObservationRecord{}
	for rows.Next() {
		record, err := scanTrainingCanaryObservationRow(rows)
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

func (s *PostgresStore) CountTrainingTrialRuns(ctx context.Context, versionID string) (int, error) {
	return countTrainingTrialRuns(ctx, s.pool, strings.TrimSpace(versionID))
}

// countTrainingTrialRuns counts the runs that finished on a version in its live
// trial. A run that a worker reports twice is still one run.
func countTrainingTrialRuns(ctx context.Context, db sqlc.DBTX, versionID string) (runs int, err error) {
	err = db.QueryRow(ctx, `
SELECT count(DISTINCT run_id) FROM control_training_canary_observations WHERE canary_version_id = $1`, versionID).Scan(&runs)
	return runs, mapPgError(err)
}

func scanTrainingModelVersionEventRow(row scanner) (domain.TrainingModelVersionEventRecord, error) {
	var record domain.TrainingModelVersionEventRecord
	if err := row.Scan(
		&record.EventID,
		&record.VersionID,
		&record.EventType,
		&record.ActorUserID,
		&record.FromStatus,
		&record.ToStatus,
		&record.BenchmarkRunID,
		&record.GoldSetContentHash,
		&record.Reason,
		&record.CreatedAt,
	); err != nil {
		return domain.TrainingModelVersionEventRecord{}, err
	}
	record.CreatedAt = record.CreatedAt.UTC()
	return record, nil
}

func scanTrainingBenchmarkRunRow(row scanner) (domain.TrainingBenchmarkRunRecord, error) {
	var record domain.TrainingBenchmarkRunRecord
	var metrics, reasons []byte
	if err := row.Scan(
		&record.RunID,
		&record.ModelVersionID,
		&record.GoldSetID,
		&record.GoldSetContentHash,
		&record.MetricSchema,
		&record.KernelVersion,
		&metrics,
		&record.GuardrailsPassed,
		&reasons,
		&record.ReportURI,
		&record.CreatedAt,
	); err != nil {
		return domain.TrainingBenchmarkRunRecord{}, err
	}
	record.Metrics = jsonMap(metrics)
	record.GuardrailsReasons = jsonStringSlice(reasons)
	record.CreatedAt = record.CreatedAt.UTC()
	return record, nil
}

func scanTrainingCanaryObservationRow(row scanner) (domain.TrainingCanaryObservationRecord, error) {
	var record domain.TrainingCanaryObservationRecord
	var canaryMetrics, activeMetrics []byte
	if err := row.Scan(
		&record.ObservationID,
		&record.ModelKey,
		&record.CanaryVersionID,
		&record.ActiveVersionID,
		&record.RunID,
		&canaryMetrics,
		&activeMetrics,
		&record.CreatedAt,
	); err != nil {
		return domain.TrainingCanaryObservationRecord{}, err
	}
	record.CanaryMetrics = jsonMap(canaryMetrics)
	record.ActiveMetrics = jsonMap(activeMetrics)
	record.CreatedAt = record.CreatedAt.UTC()
	return record, nil
}
