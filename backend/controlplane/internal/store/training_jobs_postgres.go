package store

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

// ---------------------------------------------------------------------------
// GoldGate training writes (M1): jobs with their leases and events; gold sets,
// versions, benchmark runs, and guardrail clause reads feed the freeze + gate
// milestones.
// ---------------------------------------------------------------------------

const trainingJobSelectColumns = `job_id, model_key, job_type, status, COALESCE(gpu_pool, ''), params,
       progress_completed, progress_total, COALESCE(error, ''), owner_user_id,
       COALESCE(owner_org_id, ''), COALESCE(created_by_user_id, ''), created_at, updated_at,
       started_at, completed_at, output_summary, metadata`

func (s *PostgresStore) CreateTrainingJob(ctx context.Context, input domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error) {
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingJobRecord{}, errors.New("training job model key is required")
	}
	jobType := strings.ToLower(strings.TrimSpace(input.JobType))
	if jobType == "" {
		return domain.TrainingJobRecord{}, errors.New("training job type is required")
	}
	jobID := strings.TrimSpace(input.JobID)
	if jobID == "" {
		jobID = domain.NewID("training_job")
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	createdByUserID := strings.TrimSpace(input.CreatedByUserID)
	if createdByUserID == "" {
		createdByUserID = ownerUserID
	}
	now := domain.Now()
	var job domain.TrainingJobRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		var modelExists bool
		if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM control_training_models WHERE model_key = $1)`, modelKey).Scan(&modelExists); err != nil {
			return err
		}
		if !modelExists {
			return ErrNotFound
		}

		if input.Params["review_pool_digest"] != nil {
			if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1,0))`, "review-jobs:"+modelKey+":"+ownerUserID); err != nil {
				return err
			}
			var busy bool
			if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM control_training_jobs WHERE model_key=$1 AND owner_user_id=$2 AND params ? 'review_pool_digest' AND (COALESCE(params->>'purpose','')='review_score')=$3 AND status IN ('queued','running'))`, modelKey, ownerUserID, input.Params["purpose"] == "review_score").Scan(&busy); err != nil {
				return err
			}
			if busy {
				return errReviewJobBusy
			}
		}
		if jobType == "training.gold_freeze" {
			// The set is being frozen for as long as the job is open.
			goldSetID, _ := input.Params["gold_set_id"].(string)
			if _, err := updateTrainingGoldSetStateTx(ctx, tx, domain.UpdateTrainingGoldSetStateInput{GoldSetID: goldSetID, Status: "freezing"}); err != nil {
				return err
			}
		}
		job, err = scanTrainingJobRow(tx.QueryRow(ctx, `
INSERT INTO control_training_jobs (
  job_id, model_key, job_type, status, gpu_pool, params, progress_completed, progress_total,
  error, owner_user_id, owner_org_id, created_by_user_id, created_at, updated_at,
  started_at, completed_at, output_summary, metadata
)
VALUES ($1, $2, $3, 'queued', NULLIF($4, ''), $5, 0, 0, NULL, $6, NULLIF($7, ''),
        NULLIF($8, ''), $9, $9, NULL, NULL, '{}', $10)
RETURNING `+trainingJobSelectColumns,
			jobID,
			modelKey,
			jobType,
			strings.TrimSpace(input.GPUPool),
			jsonBytes(input.Params),
			ownerUserID,
			strings.TrimSpace(input.OwnerOrgID),
			createdByUserID,
			now,
			jsonBytes(input.Metadata),
		))
		if err != nil {
			return err
		}

		if _, err := appendTrainingJobEventTx(ctx, tx, domain.AppendTrainingJobEventInput{
			JobID:       job.JobID,
			EventType:   "training.job.created",
			ActorUserID: createdByUserID,
			ActorOrgID:  job.OwnerOrgID,
			TS:          job.CreatedAt,
			Message:     "Training job queued.",
			Metadata: domain.JSONMap{
				"model_key": job.ModelKey,
				"job_type":  job.JobType,
			},
		}); err != nil {
			return err
		}
		request := input.RetrainRequest
		if request == nil {
			return nil
		}
		_, err = tx.Exec(ctx, `
INSERT INTO control_training_retrain_requests (
  request_id, model_key, training_job_id, status, note, gating_summary,
  requested_by_user_id, created_at
)
VALUES ($1, $2, $3, 'queued', NULLIF($4, ''), $5, $6, $7)`,
			domain.NewID("retrain_request"),
			job.ModelKey,
			job.JobID,
			strings.TrimSpace(request.Note),
			jsonBytes(request.GatingSummary),
			createdByUserID,
			now,
		)
		return err
	})
	if err != nil {
		return domain.TrainingJobRecord{}, err
	}
	return job, nil
}

func (s *PostgresStore) GetTrainingJob(ctx context.Context, jobID string) (domain.TrainingJobRecord, error) {
	job, err := scanTrainingJobRow(s.pool.QueryRow(ctx, `
SELECT `+trainingJobSelectColumns+`
FROM control_training_jobs
WHERE job_id = $1`, strings.TrimSpace(jobID)))
	if err != nil {
		return domain.TrainingJobRecord{}, mapPgError(err)
	}
	return job, nil
}

// StoreTrainingResult stores the result of a job once and returns the answer to
// it. A worker sends its result until it gets an answer, so the job keeps the
// answer as a receipt: whoever sends a result again gets that one, and nothing
// changes. That also holds after the job is over, or for the next worker of a
// job whose first worker died after its result had arrived.
func (s *PostgresStore) StoreTrainingResult(ctx context.Context, input domain.StoreTrainingResultInput) (json.RawMessage, error) {
	var receipt []byte
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		job, err := lockTrainingJobTx(ctx, tx, input.JobID)
		if err != nil {
			return err
		}
		if err := tx.QueryRow(ctx, `SELECT result_receipt FROM control_training_jobs WHERE job_id = $1`, job.JobID).Scan(&receipt); err != nil || receipt != nil {
			return err
		}
		held, err := trainingJobLeases.read(ctx, tx, job.JobID, time.Time{})
		if err != nil {
			return err
		}
		if err := checkTrainingJobHeld(job, held, input.LeaseToken); err != nil {
			return err
		}
		var stored any
		switch {
		case input.Benchmark != nil:
			stored, err = storeTrainingBenchmarkTx(ctx, tx, *input.Benchmark)
		case input.GoldFreeze != nil:
			stored, err = finishTrainingGoldFreezeTx(ctx, tx, *input.GoldFreeze)
		case input.ModelStatus != nil:
			stored, err = upsertTrainingModelStatusTx(ctx, tx, *input.ModelStatus)
		}
		if err != nil {
			return err
		}
		answer, err := json.Marshal(stored)
		if err != nil {
			return err
		}
		return tx.QueryRow(ctx, `
UPDATE control_training_jobs SET result_receipt = $2
WHERE job_id = $1
RETURNING result_receipt`, job.JobID, answer).Scan(&receipt)
	})
	if err != nil {
		return nil, err
	}
	return receipt, nil
}

func (s *PostgresStore) ListTrainingJobs(ctx context.Context, modelKey string, status string, limit int) ([]domain.TrainingJobRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT `+trainingJobSelectColumns+`
FROM control_training_jobs
WHERE ($1::text = '' OR model_key = $1)
  AND ($2::text = '' OR status = $2)
ORDER BY created_at DESC, job_id ASC
LIMIT $3`,
		strings.TrimSpace(modelKey),
		strings.ToLower(strings.TrimSpace(status)),
		limit32(limit, 200),
	)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingJobRecord{}
	for rows.Next() {
		record, err := scanTrainingJobRow(rows)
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

// lockTrainingJobTx reads a job. Until the transaction ends nobody else changes
// the job, takes or renews its lease, or writes its next event.
func lockTrainingJobTx(ctx context.Context, tx pgx.Tx, jobID string) (domain.TrainingJobRecord, error) {
	return scanTrainingJobRow(tx.QueryRow(ctx, `
SELECT `+trainingJobSelectColumns+`
FROM control_training_jobs
WHERE job_id = $1
FOR UPDATE`, strings.TrimSpace(jobID)))
}

func (s *PostgresStore) UpdateTrainingJobStatus(ctx context.Context, input domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error) {
	status := strings.ToLower(strings.TrimSpace(input.Status))
	if !validTrainingJobStatus(status) {
		return domain.TrainingJobRecord{}, ErrInvalidTrainingJobStatus
	}
	input.Status = status
	var job domain.TrainingJobRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		if job, err = lockTrainingJobTx(ctx, tx, input.JobID); err != nil {
			return err
		}
		held, err := trainingJobLeases.read(ctx, tx, job.JobID, time.Time{})
		if err != nil {
			return err
		}
		repeated, err := checkTrainingJobUpdate(job, held, input)
		if err != nil || repeated {
			return err
		}
		job, err = setTrainingJobStatusTx(ctx, tx, job, input, domain.Now())
		return err
	})
	if err != nil {
		return domain.TrainingJobRecord{}, err
	}
	return job, nil
}

// setTrainingJobStatusTx stores a status that the caller has checked, with
// everything that follows from it.
func setTrainingJobStatusTx(ctx context.Context, tx pgx.Tx, existing domain.TrainingJobRecord, input domain.UpdateTrainingJobStatusInput, now time.Time) (domain.TrainingJobRecord, error) {
	status := input.Status
	if err := applyTrainingResultTx(ctx, tx, existing, &input, now); err != nil {
		return domain.TrainingJobRecord{}, err
	}
	progressCompleted := clampTrainingJobProgress(input.ProgressCompleted, input.ProgressTotal)
	progressTotal := input.ProgressTotal
	if progressTotal <= 0 {
		progressTotal = existing.ProgressTotal
	}
	if progressTotal < progressCompleted {
		progressTotal = progressCompleted
	}
	startedAt := existing.StartedAt
	if status == "running" && startedAt.IsZero() {
		startedAt = now
	}
	completedAt := existing.CompletedAt
	if trainingJobStatusIsTerminal(status) {
		completedAt = now
	} else {
		completedAt = time.Time{}
	}
	outputSummary := existing.OutputSummary
	if input.OutputSummary != nil {
		outputSummary = input.OutputSummary
	}
	return scanTrainingJobRow(tx.QueryRow(ctx, `
UPDATE control_training_jobs
SET status = $2,
    progress_completed = $3,
    progress_total = $4,
    error = NULLIF($5, ''),
    updated_at = $6,
    started_at = $7,
    completed_at = $8,
    output_summary = $9
WHERE job_id = $1
RETURNING `+trainingJobSelectColumns,
		existing.JobID,
		status,
		progressCompleted,
		progressTotal,
		strings.TrimSpace(input.Error),
		now,
		nullableTimestamptz(startedAt),
		nullableTimestamptz(completedAt),
		jsonBytes(outputSummary),
	))
}

func (s *PostgresStore) AppendTrainingJobEvent(ctx context.Context, input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error) {
	var event domain.TrainingJobEventRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		job, err := lockTrainingJobTx(ctx, tx, input.JobID)
		if err != nil {
			return err
		}
		held, err := trainingJobLeases.read(ctx, tx, job.JobID, time.Time{})
		if err != nil {
			return err
		}
		if err := checkTrainingLease(held, input.LeaseToken); err != nil {
			return err
		}
		event, err = appendTrainingJobEventTx(ctx, tx, input)
		return err
	})
	if err != nil {
		return domain.TrainingJobEventRecord{}, err
	}
	return event, nil
}

// ListTrainingJobEvents returns the events of a job, the newest first.
func (s *PostgresStore) ListTrainingJobEvents(ctx context.Context, jobID string, limit int) ([]domain.TrainingJobEventRecord, error) {
	rows, err := s.pool.Query(ctx, `
SELECT event_id, job_id, sequence, event_type, COALESCE(actor_user_id, ''),
       COALESCE(actor_org_id, ''), ts, COALESCE(message, ''), metadata
FROM control_training_job_events
WHERE job_id = $1
ORDER BY sequence DESC
LIMIT $2`,
		strings.TrimSpace(jobID),
		limit32(limit, 200),
	)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	records := []domain.TrainingJobEventRecord{}
	for rows.Next() {
		record, err := scanTrainingJobEventRow(rows)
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

// appendTrainingJobEventTx gives the event the next number of its job. The
// caller has locked the job, so that no other event gets the same one.
func appendTrainingJobEventTx(ctx context.Context, tx pgx.Tx, input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error) {
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("training_job_event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	return scanTrainingJobEventRow(tx.QueryRow(ctx, `
INSERT INTO control_training_job_events (
  event_id, job_id, sequence, event_type, actor_user_id, actor_org_id, ts, message, metadata
)
VALUES (
  $1, $2, (SELECT COALESCE(MAX(sequence), 0) + 1 FROM control_training_job_events WHERE job_id = $2),
  $3, NULLIF($4, ''), NULLIF($5, ''), $6, NULLIF($7, ''), $8
)
RETURNING event_id, job_id, sequence, event_type, COALESCE(actor_user_id, ''),
          COALESCE(actor_org_id, ''), ts, COALESCE(message, ''), metadata`,
		eventID,
		strings.TrimSpace(input.JobID),
		strings.TrimSpace(input.EventType),
		strings.TrimSpace(input.ActorUserID),
		strings.TrimSpace(input.ActorOrgID),
		ts.UTC(),
		strings.TrimSpace(input.Message),
		jsonBytes(input.Metadata),
	))
}

func scanTrainingJobRow(row scanner) (domain.TrainingJobRecord, error) {
	var job domain.TrainingJobRecord
	var startedAt, completedAt pgtype.Timestamptz
	var params, outputSummary, metadata []byte
	if err := row.Scan(
		&job.JobID,
		&job.ModelKey,
		&job.JobType,
		&job.Status,
		&job.GPUPool,
		&params,
		&job.ProgressCompleted,
		&job.ProgressTotal,
		&job.Error,
		&job.OwnerUserID,
		&job.OwnerOrgID,
		&job.CreatedByUserID,
		&job.CreatedAt,
		&job.UpdatedAt,
		&startedAt,
		&completedAt,
		&outputSummary,
		&metadata,
	); err != nil {
		return domain.TrainingJobRecord{}, err
	}
	job.Params = jsonMap(params)
	job.OutputSummary = jsonMap(outputSummary)
	job.Metadata = jsonMap(metadata)
	job.CreatedAt = job.CreatedAt.UTC()
	job.UpdatedAt = job.UpdatedAt.UTC()
	job.StartedAt = timeValue(startedAt)
	job.CompletedAt = timeValue(completedAt)
	return job, nil
}

func scanTrainingJobEventRow(row scanner) (domain.TrainingJobEventRecord, error) {
	var event domain.TrainingJobEventRecord
	var metadata []byte
	if err := row.Scan(
		&event.EventID,
		&event.JobID,
		&event.Sequence,
		&event.EventType,
		&event.ActorUserID,
		&event.ActorOrgID,
		&event.TS,
		&event.Message,
		&metadata,
	); err != nil {
		return domain.TrainingJobEventRecord{}, err
	}
	event.TS = event.TS.UTC()
	event.Metadata = jsonMap(metadata)
	return event, nil
}
