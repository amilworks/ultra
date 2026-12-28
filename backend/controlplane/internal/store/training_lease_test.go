package store

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/jackc/pgx/v5/pgxpool"
)

type trainingJobStore interface {
	CreateTrainingJob(context.Context, domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	GetTrainingJob(context.Context, string) (domain.TrainingJobRecord, error)
	StoreTrainingResult(context.Context, domain.StoreTrainingResultInput) (json.RawMessage, error)
	UpdateTrainingJobStatus(context.Context, domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error)
	AcquireTrainingJobLease(context.Context, domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error)
	RenewTrainingJobLease(context.Context, domain.RenewTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, error)
	ReleaseTrainingJobLease(context.Context, domain.ReleaseTrainingJobLeaseInput) error
	RecoverTrainingJob(context.Context, domain.RecoverTrainingJobInput) (domain.TrainingJobRecord, bool, error)
	AppendTrainingJobEvent(context.Context, domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error)
	ListTrainingJobEvents(context.Context, string, int) ([]domain.TrainingJobEventRecord, error)
	ListTrainingRetrainRequests(context.Context, string, int) ([]domain.TrainingRetrainRequestRecord, error)
}

// onBothStores runs a test against the in-memory and the PostgreSQL store.
func onBothStores(t *testing.T, test func(t *testing.T, s trainingJobStore)) {
	t.Run("memory", func(t *testing.T) { test(t, NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) { test(t, NewPostgresStore(trainingTestPool(t))) })
}

func trainingTestPool(t *testing.T) *pgxpool.Pool {
	t.Helper()
	pool := testdb.Pool(t)
	if err := ApplyPostgresSchema(context.Background(), pool); err != nil {
		t.Fatal(err)
	}
	return pool
}

// newTrainingJob is a job that somebody asked for.
func newTrainingJob(t *testing.T, s trainingJobStore) domain.TrainingJobRecord {
	t.Helper()
	job, err := s.CreateTrainingJob(context.Background(), domain.CreateTrainingJobInput{
		ModelKey: TrainingSeedModelKey, JobType: "training.assemble", CreatedByUserID: "amil",
		RetrainRequest: &domain.TrainingRetrainRequestInput{Note: " gate opened ", GatingSummary: domain.JSONMap{"reviewed": float64(64)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return job
}

func leaseTrainingJob(t *testing.T, s trainingJobStore, jobID, workerID string, now time.Time) domain.TrainingJobLeaseRecord {
	t.Helper()
	lease, _, err := s.AcquireTrainingJobLease(context.Background(), domain.AcquireTrainingJobLeaseInput{JobID: jobID, WorkerID: workerID, TTL: time.Minute, Now: now})
	if err != nil {
		t.Fatalf("lease for %s: %v", workerID, err)
	}
	return lease
}

func TestOnlyTheLeaseHolderReportsAboutATrainingJob(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		ctx := context.Background()
		job := newTrainingJob(t, s)
		report := func(token, status string) error {
			_, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: token, Status: status, Error: "from " + token})
			return err
		}
		event := func(token string) error {
			_, err := s.AppendTrainingJobEvent(ctx, domain.AppendTrainingJobEventInput{JobID: job.JobID, LeaseToken: token, EventType: "training.progress"})
			return err
		}
		result := func(token string) error {
			_, err := s.StoreTrainingResult(ctx, domain.StoreTrainingResultInput{JobID: job.JobID, LeaseToken: token, Benchmark: &domain.TrainingBenchmarkResult{
				Run: domain.TrainingBenchmarkRunInput{ModelVersionID: TrainingSeedVersionID},
			}})
			return err
		}
		refused := func(who, token string, statuses ...string) {
			t.Helper()
			for _, status := range statuses {
				if err := report(token, status); !errors.Is(err, ErrConflict) {
					t.Fatalf("status %q from %s: %v, want a conflict", status, who, err)
				}
			}
			if err := result(token); !errors.Is(err, ErrConflict) {
				t.Fatalf("result from %s: %v, want a conflict", who, err)
			}
		}

		// A worker that does not know the model says so before it takes the job.
		if err := event(""); err != nil {
			t.Fatalf("event of a job that nobody has taken: %v", err)
		}
		refused("nobody", "", "running", "succeeded", "canceled")
		refused("a worker whose lease was taken away", "made-up", "running", "failed", "succeeded")

		start := domain.Now().Add(-time.Hour)
		first := leaseTrainingJob(t, s, job.JobID, "first", start)
		second := leaseTrainingJob(t, s, job.JobID, "second", start.Add(2*time.Minute))
		for who, token := range map[string]string{"nobody": "", "a stranger": "made-up", "the first worker": first.LeaseToken} {
			refused(who, token, "running", "failed", "succeeded")
			if err := event(token); !errors.Is(err, ErrConflict) {
				t.Fatalf("event from %s: %v, want a conflict", who, err)
			}
		}
		// The second lease has run out as well, but nobody took the job since.
		if err := errors.Join(event(second.LeaseToken), report(second.LeaseToken, "failed")); err != nil {
			t.Fatalf("the holder was refused: %v", err)
		}
		refused("the last holder of a finished job", second.LeaseToken, "running", "succeeded")
		if err := report("", "failed"); err != nil {
			t.Fatalf("a repeated report was refused: %v", err)
		}
		stored, err := s.GetTrainingJob(ctx, job.JobID)
		if err != nil || stored.Status != "failed" || stored.Error != "from "+second.LeaseToken {
			t.Fatalf("job = %s %q (err %v), want the holder's report", stored.Status, stored.Error, err)
		}
	})
}

// retrainRequest is the request for a job.
func retrainRequest(t *testing.T, s trainingJobStore, jobID string) domain.TrainingRetrainRequestRecord {
	t.Helper()
	requests, err := s.ListTrainingRetrainRequests(context.Background(), TrainingSeedModelKey, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, request := range requests {
		if request.TrainingJobID == jobID {
			return request
		}
	}
	t.Fatalf("no retrain request is listed for job %s", jobID)
	return domain.TrainingRetrainRequestRecord{}
}

func TestARetrainRequestIsStoredWithItsJob(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		got := retrainRequest(t, s, job.JobID)
		if got.RequestID == "" || got.ModelKey != job.ModelKey || got.Status != "queued" || got.Note != "gate opened" ||
			got.GatingSummary["reviewed"] != float64(64) || got.RequestedByUserID != "amil" || !got.CreatedAt.Equal(job.CreatedAt) {
			t.Fatalf("the request of %+v is %+v", job, got)
		}
	})
}

// PostgreSQL takes no zero byte in a text, so this request cannot be stored.
func TestPostgresStoresATrainingJobOnlyWithItsRequest(t *testing.T) {
	ctx, s, jobID := context.Background(), NewPostgresStore(trainingTestPool(t)), domain.NewID("training_job")
	if _, err := s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{
		JobID: jobID, ModelKey: TrainingSeedModelKey, JobType: "training.assemble", RetrainRequest: &domain.TrainingRetrainRequestInput{Note: "\x00"},
	}); err == nil {
		t.Fatal("the request was stored")
	}
	if job, err := s.GetTrainingJob(ctx, jobID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("job without its request = %+v (err %v), want none", job, err)
	}
}

func TestARetrainRequestEndsWithItsJob(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		for jobStatus, want := range map[string]string{"succeeded": "completed", "failed": "failed", "canceled": "failed"} {
			job, other := newTrainingJob(t, s), newTrainingJob(t, s)
			lease := leaseTrainingJob(t, s, job.JobID, "trainer", time.Time{})
			for _, status := range []string{"running", jobStatus} {
				if got := retrainRequest(t, s, job.JobID); got.Status != "queued" || got.FinishedAt != nil {
					t.Fatalf("the request of an open job is %+v", got)
				}
				if _, err := s.UpdateTrainingJobStatus(context.Background(), domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: status, Error: "message of " + status}); err != nil {
					t.Fatal(err)
				}
			}
			if got := retrainRequest(t, s, job.JobID); got.Status != want || got.Error != "message of "+jobStatus || got.FinishedAt == nil {
				t.Errorf("the request of a %s job is %+v, want it %s", jobStatus, got, want)
			}
			if got := retrainRequest(t, s, other.JobID); got.Status != "queued" || got.FinishedAt != nil {
				t.Errorf("the request of another job changed: %+v", got)
			}
		}
	})
}
