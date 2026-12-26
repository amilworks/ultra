package httpapi

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type TrainingRecoveryStore interface {
	ListTrainingJobs(ctx context.Context, modelKey string, status string, limit int) ([]domain.TrainingJobRecord, error)
	RecoverTrainingJob(ctx context.Context, input domain.RecoverTrainingJobInput) (domain.TrainingJobRecord, bool, error)
}

var (
	_ TrainingRecoveryStore = (*store.PostgresStore)(nil)
	_ TrainingRecoveryStore = (*store.MemoryStore)(nil)
)

// RecoverTrainingJobs sends the training jobs again that have lost their message
// or their worker, oldest first, and gives up those that were tried too often.
// Several control planes may do this at the same time.
func RecoverTrainingJobs(ctx context.Context, jobs TrainingRecoveryStore, queue eventbus.TrainingJobQueue, uploadRoot string, limit int) error {
	// Without a deadline NATS can keep a caller waiting for good.
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()

	var open []domain.TrainingJobRecord
	for _, status := range []string{"running", "queued"} {
		listed, err := jobs.ListTrainingJobs(ctx, "", status, limit)
		if err != nil {
			return err
		}
		slices.Reverse(listed)
		open = append(open, listed...)
	}
	if len(open) == 0 {
		return nil
	}
	waiting, err := queue.TrainingJobsWaiting(ctx)
	if err != nil {
		return fmt.Errorf("training queue: %w", err)
	}

	var failures []error
	for _, listed := range open {
		dispatchID := domain.NewID("training_dispatch")
		job, changed, err := jobs.RecoverTrainingJob(ctx, domain.RecoverTrainingJobInput{
			JobID: listed.JobID, DispatchID: dispatchID, JobsWaiting: waiting,
		})
		if changed && trainingJobTerminal(job.Status) {
			slog.WarnContext(ctx, "training job given up", "job_id", job.JobID, "job_type", job.JobType, "error", job.Error)
			ServerDeps{UploadRoot: uploadRoot}.removeSnapshotOfEndedJob(job)
		} else if changed {
			slog.InfoContext(ctx, "training job queued again", "job_id", job.JobID, "job_type", job.JobType, "dispatch_id", dispatchID)
			// If this fails, the job is still queued and a later pass sends it again.
			err = queue.PublishTrainingJob(ctx, trainingJobMessage(job, dispatchID))
		}
		if err != nil {
			failures = append(failures, fmt.Errorf("training job %s: %w", listed.JobID, err))
		}
	}
	return errors.Join(failures...)
}
