package store

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgxpool"
)

type trainingJobStore interface {
	CreateTrainingJob(context.Context, domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	GetTrainingJob(context.Context, string) (domain.TrainingJobRecord, error)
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
	dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL is not set")
	}
	pool, err := pgxpool.New(context.Background(), dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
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

func TestOnlyTheLeaseHolderUpdatesATrainingJob(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		ctx := context.Background()
		job := newTrainingJob(t, s)
		report := func(token, status string) error {
			_, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: token, Status: status, Error: "from " + token})
			return err
		}
		start := domain.Now().Add(-time.Hour)
		first := leaseTrainingJob(t, s, job.JobID, "first", start)
		second := leaseTrainingJob(t, s, job.JobID, "second", start.Add(2*time.Minute))
		for _, token := range []string{"", "made-up", first.LeaseToken} {
			for _, status := range []string{"running", "failed", "succeeded"} {
				if err := report(token, status); !errors.Is(err, ErrConflict) {
					t.Fatalf("report %q with token %q: %v, want a conflict", status, token, err)
				}
			}
		}
		// The second lease has run out as well, but nobody took the job since.
		if err := report(second.LeaseToken, "failed"); err != nil {
			t.Fatalf("the holder was refused: %v", err)
		}
		if err := report(second.LeaseToken, "succeeded"); !errors.Is(err, ErrConflict) {
			t.Fatalf("a finished job changed: %v", err)
		}
		if err := report("", "failed"); err != nil {
			t.Fatalf("a repeated report was refused: %v", err)
		}
		stored, err := s.GetTrainingJob(ctx, job.JobID)
		if err != nil || stored.Status != "failed" || stored.Error != "from "+second.LeaseToken {
			t.Fatalf("job = %s %q (err %v), want the holder's report", stored.Status, stored.Error, err)
		}
	})
}

// A trainer stops its work only on a conflict. For it a lease that was taken
// away is the same as one that somebody else got.
func TestRenewingALostTrainingLeaseIsAConflict(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		ctx := context.Background()
		job := newTrainingJob(t, s)
		for _, token := range []string{"", "made-up"} {
			if _, err := s.RenewTrainingJobLease(ctx, domain.RenewTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: token}); !errors.Is(err, ErrConflict) {
				t.Fatalf("renewal of a lease nobody gave out (token %q): %v, want a conflict", token, err)
			}
		}
		lease := leaseTrainingJob(t, s, job.JobID, "trainer", domain.Now())
		if err := s.ReleaseTrainingJobLease(ctx, domain.ReleaseTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lease.LeaseToken}); err != nil {
			t.Fatal(err)
		}
		if _, err := s.RenewTrainingJobLease(ctx, domain.RenewTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lease.LeaseToken}); !errors.Is(err, ErrConflict) {
			t.Fatalf("renewal of a lease that is gone: %v, want a conflict", err)
		}
		if _, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: "succeeded"}); !errors.Is(err, ErrConflict) {
			t.Fatalf("report with a lease that is gone: %v, want a conflict", err)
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
			for _, status := range []string{"running", jobStatus} {
				if got := retrainRequest(t, s, job.JobID); got.Status != "queued" || got.FinishedAt != nil {
					t.Fatalf("the request of an open job is %+v", got)
				}
				if _, err := s.UpdateTrainingJobStatus(context.Background(), domain.UpdateTrainingJobStatusInput{JobID: job.JobID, Status: status, Error: "message of " + status}); err != nil {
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

// Control planes on hosts whose clocks differ share the leases.
func TestPostgresTrainingLeasesUseTheClockOfTheDatabase(t *testing.T) {
	ctx := context.Background()
	pool := trainingTestPool(t)
	// This database is a day ahead of the host: its connections find another
	// clock_timestamp() before the built-in one.
	schema := domain.NewID("clock")
	if _, err := pool.Exec(ctx, `
CREATE SCHEMA `+schema+`;
CREATE FUNCTION `+schema+`.clock_timestamp() RETURNS timestamptz LANGUAGE sql AS $$SELECT pg_catalog.clock_timestamp() + interval '1 day'$$`); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := pool.Exec(ctx, `DROP SCHEMA `+schema+` CASCADE`); err != nil {
			t.Error(err)
		}
	})
	config := pool.Config()
	config.ConnConfig.RuntimeParams["search_path"] = schema + ", pg_catalog, public"
	ahead, err := pgxpool.NewWithConfig(ctx, config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ahead.Close)
	s := NewPostgresStore(ahead)

	job := newTrainingJob(t, s)
	lease := leaseTrainingJob(t, s, job.JobID, "trainer", time.Time{})
	renewed, err := s.RenewTrainingJobLease(ctx, domain.RenewTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, TTL: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	for step, expires := range map[string]time.Time{"acquired": lease.LeaseExpiresAt, "renewed": renewed.LeaseExpiresAt} {
		if left := time.Until(expires); left < 23*time.Hour {
			t.Errorf("the %s lease expires in %s, measured with the host's clock", step, left)
		}
	}
	// For this database a lease that starts now on the host ended a day ago.
	old := newTrainingJob(t, s)
	leaseTrainingJob(t, s, old.JobID, "trainer", domain.Now())
	if _, changed := recoverTrainingJobAt(t, s, old.JobID, "again", time.Time{}); !changed {
		t.Error("the recovery measured the lease with the host's clock")
	}
}
