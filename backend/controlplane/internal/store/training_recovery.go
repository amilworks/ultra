package store

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

const (
	// trainingRecoveryWait is how long an open job may be without a worker. It
	// is longer than the ten minutes for which a worker goes on trying to take
	// a job, and gives a worker that was cut off time to come back.
	trainingRecoveryWait = 15 * time.Minute
	// A job that was started this often or is this old fails instead.
	trainingJobMaxStarts = 3
	trainingJobMaxAge    = 7 * 24 * time.Hour
)

// planTrainingRecovery decides what happens to an open job. It is left alone as
// long as a worker holds it or may still take it. Then it goes back to the queue,
// or fails after too many starts.
func planTrainingRecovery(job domain.TrainingJobRecord, lease domain.TrainingJobLeaseRecord, starts int, input domain.RecoverTrainingJobInput, now time.Time) (update domain.UpdateTrainingJobStatusInput, event domain.AppendTrainingJobEventInput, due bool) {
	freeSince := job.UpdatedAt
	if lease.LeaseExpiresAt.After(freeSince) {
		freeSince = lease.LeaseExpiresAt
	}
	if now.Sub(freeSince) < trainingRecoveryWait {
		return update, event, false
	}
	switch {
	case starts >= trainingJobMaxStarts:
		update.Error = fmt.Sprintf("This job was started %d times and stopped each time before it was finished.", starts)
	case now.Sub(job.CreatedAt) >= trainingJobMaxAge:
		update.Error = "No worker finished this job within 7 days."
	case job.Status == "queued" && input.JobsWaiting:
		return update, event, false
	}

	event = domain.AppendTrainingJobEventInput{JobID: job.JobID, TS: now, Metadata: domain.JSONMap{}}
	if lease.LeaseToken != "" {
		event.Metadata["lease_worker_id"] = lease.WorkerID
		event.Metadata["lease_expires_at"] = lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano)
	}
	if update.Error != "" {
		update.Status = "failed"
		event.EventType, event.Message = "training.job.failed", update.Error
		return update, event, true
	}
	update.Status = "queued"
	event.EventType, event.Message = "training.job.requeued", "The job did not reach a worker. It is queued again."
	if job.Status == "running" {
		event.Message = "The worker stopped before the job was finished. The job is queued again."
	}
	event.Metadata["dispatch_id"] = input.DispatchID
	return update, event, true
}

// RecoverTrainingJob puts an open job that has lost its worker back in the
// queue, or fails it. It reports false for a job that needs nothing.
func (s *PostgresStore) RecoverTrainingJob(ctx context.Context, input domain.RecoverTrainingJobInput) (domain.TrainingJobRecord, bool, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	defer func() { _ = tx.Rollback(ctx) }()

	// Whoever has locked the job looks after it: its worker or another control
	// plane, whose decision this one then finds in the row.
	job, err := scanTrainingJobRow(tx.QueryRow(ctx, `
SELECT `+trainingJobSelectColumns+`
FROM control_training_jobs
WHERE job_id = $1 AND status IN ('queued', 'running')
FOR UPDATE SKIP LOCKED`, strings.TrimSpace(input.JobID)))
	if errors.Is(err, pgx.ErrNoRows) {
		return domain.TrainingJobRecord{}, false, nil
	}
	if err != nil {
		return domain.TrainingJobRecord{}, false, mapPgError(err)
	}
	lease, err := trainingJobLeaseTx(ctx, tx, job.JobID)
	if err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	var starts int
	if err := tx.QueryRow(ctx, `
SELECT count(*)
FROM control_training_job_events
WHERE job_id = $1 AND event_type = 'training.job.leased'`, job.JobID).Scan(&starts); err != nil {
		return domain.TrainingJobRecord{}, false, mapPgError(err)
	}
	now, err := trainingLeaseNowTx(ctx, tx, input.Now)
	if err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	update, event, due := planTrainingRecovery(job, lease, starts, input, now)
	if !due {
		return domain.TrainingJobRecord{}, false, nil
	}
	if job, err = setTrainingJobStatusTx(ctx, tx, job, update, now); err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	if _, err := tx.Exec(ctx, `DELETE FROM control_training_job_leases WHERE job_id = $1`, job.JobID); err != nil {
		return domain.TrainingJobRecord{}, false, mapPgError(err)
	}
	if _, err := appendTrainingJobEventRow(ctx, tx, event); err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	if err := tx.Commit(ctx); err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	return job, true, nil
}

// RecoverTrainingJob is the in-memory twin of the PostgreSQL method.
func (s *MemoryStore) RecoverTrainingJob(_ context.Context, input domain.RecoverTrainingJobInput) (domain.TrainingJobRecord, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok || trainingJobStatusIsTerminal(job.Status) {
		return domain.TrainingJobRecord{}, false, nil
	}
	starts := 0
	for _, event := range s.training.jobEvents[job.JobID] {
		if event.EventType == "training.job.leased" {
			starts++
		}
	}
	now := leaseNow(input.Now)
	update, event, due := planTrainingRecovery(job, s.training.jobLeases[job.JobID], starts, input, now)
	if !due {
		return domain.TrainingJobRecord{}, false, nil
	}
	job, err := s.setTrainingJobStatusLocked(job, update, now)
	if err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	delete(s.training.jobLeases, job.JobID)
	if _, err := s.appendTrainingJobEventLocked(event); err != nil {
		return domain.TrainingJobRecord{}, false, err
	}
	return job, true, nil
}
