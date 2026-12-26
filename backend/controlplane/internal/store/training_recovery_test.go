package store

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// recoverTrainingJobAt runs the recovery of one job as if it were the given time.
func recoverTrainingJobAt(t *testing.T, s trainingJobStore, jobID, dispatchID string, now time.Time) (domain.TrainingJobRecord, bool) {
	t.Helper()
	job, changed, err := s.RecoverTrainingJob(context.Background(), domain.RecoverTrainingJobInput{JobID: jobID, DispatchID: dispatchID, Now: now})
	if err != nil {
		t.Fatal(err)
	}
	return job, changed
}

func lastTrainingJobEvent(t *testing.T, s trainingJobStore, jobID string) domain.TrainingJobEventRecord {
	t.Helper()
	events, err := s.ListTrainingJobEvents(context.Background(), jobID, 0)
	if err != nil || len(events) == 0 {
		t.Fatalf("events = %v (err %v)", events, err)
	}
	return events[len(events)-1]
}

func TestAQueuedTrainingJobIsSentAgain(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		due := job.UpdatedAt
		for _, dispatchID := range []string{"second", "third"} {
			due = due.Add(15 * time.Minute)
			if _, changed := recoverTrainingJobAt(t, s, job.JobID, dispatchID, due.Add(-time.Second)); changed {
				t.Fatalf("the %s message was sent too early", dispatchID)
			}
			again, changed := recoverTrainingJobAt(t, s, job.JobID, dispatchID, due)
			if !changed || again.JobID != job.JobID || again.Status != "queued" {
				t.Fatalf("changed %t, job %+v, want it queued again", changed, again)
			}
			if event := lastTrainingJobEvent(t, s, job.JobID); event.EventType != "training.job.requeued" || event.Metadata["dispatch_id"] != dispatchID {
				t.Fatalf("last event = %+v, want the %s message", event, dispatchID)
			}
		}
	})
}

func TestAQueuedTrainingJobWaitsForItsTurn(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		full := func(now time.Time) (domain.TrainingJobRecord, bool) {
			t.Helper()
			job, changed, err := s.RecoverTrainingJob(context.Background(), domain.RecoverTrainingJobInput{JobID: job.JobID, DispatchID: "second", JobsWaiting: true, Now: now})
			if err != nil {
				t.Fatal(err)
			}
			return job, changed
		}
		if again, changed := full(job.UpdatedAt.Add(6 * 24 * time.Hour)); changed {
			t.Fatalf("a job was sent twice while the queue was full: %+v", again)
		}
		// A job that lost its worker has had its turn.
		lost := leaseTrainingJob(t, s, job.JobID, "dead", job.UpdatedAt)
		if again, changed := full(lost.LeaseExpiresAt.Add(15 * time.Minute)); !changed || again.Status != "queued" {
			t.Fatalf("changed %t, job %+v, want it queued again", changed, again)
		}
		if given, changed := full(job.CreatedAt.Add(7 * 24 * time.Hour)); !changed || given.Status != "failed" {
			t.Fatalf("changed %t, job %+v, want it failed", changed, given)
		}
	})
}

func TestATrainingJobOfADeadWorkerIsQueuedAgain(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		ctx := context.Background()
		job := newTrainingJob(t, s)
		lost := leaseTrainingJob(t, s, job.JobID, "cut-off", job.UpdatedAt)
		if _, changed := recoverTrainingJobAt(t, s, job.JobID, "early", lost.LeaseExpiresAt.Add(15*time.Minute-time.Second)); changed {
			t.Fatal("the worker had no time to come back")
		}
		due := lost.LeaseExpiresAt.Add(15 * time.Minute)
		if again, changed := recoverTrainingJobAt(t, s, job.JobID, "second", due); !changed || again.Status != "queued" {
			t.Fatalf("changed %t, job %+v, want it queued again", changed, again)
		}
		event := lastTrainingJobEvent(t, s, job.JobID)
		if event.EventType != "training.job.requeued" || event.Metadata["dispatch_id"] != "second" || event.Metadata["lease_worker_id"] != "cut-off" {
			t.Fatalf("last event = %+v, want the lost worker and the new message", event)
		}
		// The first worker was only cut off. The job is no longer its own.
		if _, err := s.RenewTrainingJobLease(ctx, domain.RenewTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lost.LeaseToken, Now: due}); !errors.Is(err, ErrConflict) {
			t.Fatalf("renewal by the lost worker: %v, want a conflict", err)
		}
		if _, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lost.LeaseToken, Status: "succeeded"}); !errors.Is(err, ErrConflict) {
			t.Fatalf("report of the lost worker: %v, want a conflict", err)
		}
		leaseTrainingJob(t, s, job.JobID, "next", due)
	})
}

func TestATrainingJobKeepsItsWorker(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		lease := leaseTrainingJob(t, s, job.JobID, "trainer", job.UpdatedAt)
		// The lease ran out while the control plane was away, then the worker renewed it.
		back := lease.LeaseExpiresAt.Add(time.Hour)
		if _, err := s.RenewTrainingJobLease(context.Background(), domain.RenewTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, TTL: time.Hour, Now: back}); err != nil {
			t.Fatal(err)
		}
		for _, later := range []time.Duration{0, 59 * time.Minute, 74 * time.Minute} {
			if again, changed := recoverTrainingJobAt(t, s, job.JobID, "never", back.Add(later)); changed {
				t.Fatalf("the job was taken from its worker after %s: %+v", later, again)
			}
		}
	})
}

func TestATrainingJobThatWasGivenBackIsQueuedAgain(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		lease := leaseTrainingJob(t, s, job.JobID, "trainer", job.UpdatedAt)
		if err := s.ReleaseTrainingJobLease(context.Background(), domain.ReleaseTrainingJobLeaseInput{JobID: job.JobID, LeaseToken: lease.LeaseToken}); err != nil {
			t.Fatal(err)
		}
		if _, changed := recoverTrainingJobAt(t, s, job.JobID, "early", job.UpdatedAt.Add(15*time.Minute-time.Second)); changed {
			t.Fatal("NATS had no time to deliver the message again")
		}
		if again, changed := recoverTrainingJobAt(t, s, job.JobID, "second", job.UpdatedAt.Add(15*time.Minute)); !changed || again.Status != "queued" {
			t.Fatalf("changed %t, job %+v, want it queued again", changed, again)
		}
	})
}

func TestAFinishedTrainingJobIsNotRecovered(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		ctx := context.Background()
		for _, status := range []string{"succeeded", "failed", "canceled"} {
			job := newTrainingJob(t, s)
			lease := leaseTrainingJob(t, s, job.JobID, "trainer", job.UpdatedAt)
			finished, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: status})
			if err != nil {
				t.Fatal(err)
			}
			if again, changed := recoverTrainingJobAt(t, s, job.JobID, "never", job.UpdatedAt.Add(30*24*time.Hour)); changed {
				t.Errorf("a %s job was recovered: %+v", status, again)
			}
			if stored, err := s.GetTrainingJob(ctx, job.JobID); err != nil || !reflect.DeepEqual(stored, finished) {
				t.Errorf("a %s job changed to %+v (err %v)", status, stored, err)
			}
		}
		if _, changed := recoverTrainingJobAt(t, s, "no-such-job", "never", time.Time{}); changed {
			t.Error("a job that does not exist was recovered")
		}
	})
}

func TestATrainingJobFailsAfterThreeStarts(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		job := newTrainingJob(t, s)
		request := newRetrainRequest(t, s, job.JobID)
		now := job.UpdatedAt
		for start, want := range []string{"queued", "queued", "failed"} {
			now = leaseTrainingJob(t, s, job.JobID, "crashes", now).LeaseExpiresAt.Add(15 * time.Minute)
			after, changed := recoverTrainingJobAt(t, s, job.JobID, "message", now)
			if !changed || after.Status != want {
				t.Fatalf("after start %d: changed %t, job %+v, want it %s", start+1, changed, after, want)
			}
		}
		const reason = "This job was started 3 times and stopped each time before it was finished."
		if after, err := s.GetTrainingJob(context.Background(), job.JobID); err != nil || after.Error != reason || after.CompletedAt.IsZero() {
			t.Errorf("job = %+v (err %v), want the reason for the user", after, err)
		}
		if event := lastTrainingJobEvent(t, s, job.JobID); event.EventType != "training.job.failed" || event.Message != reason || event.Metadata["dispatch_id"] != nil {
			t.Errorf("last event = %+v, want the failure", event)
		}
		if got := retrainRequest(t, s, request); got.Status != "failed" || got.Error != reason {
			t.Errorf("retrain request = %+v, want it closed with the job", got)
		}
	})
}

func TestATrainingJobWithoutAnyWorkerFailsAfterAWeek(t *testing.T) {
	onBothStores(t, func(t *testing.T, s trainingJobStore) {
		// A review job blocks the next one of its owner as long as it is open.
		review := domain.CreateTrainingJobInput{
			ModelKey: TrainingSeedModelKey, JobType: "training.sync", OwnerUserID: domain.NewID("owner"),
			Params: domain.JSONMap{"review_pool_digest": "digest", "purpose": "review_score"},
		}
		job, err := s.CreateTrainingJob(context.Background(), review)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := s.CreateTrainingJob(context.Background(), review); !errors.Is(err, ErrConflict) {
			t.Fatalf("second review job: %v, want a conflict", err)
		}
		week := job.CreatedAt.Add(7 * 24 * time.Hour)
		if again, changed := recoverTrainingJobAt(t, s, job.JobID, "last", week.Add(-time.Hour)); !changed || again.Status != "queued" {
			t.Fatalf("changed %t, job %+v, want it queued again", changed, again)
		}
		given, changed := recoverTrainingJobAt(t, s, job.JobID, "never", week)
		if !changed || given.Status != "failed" || given.Error != "No worker finished this job within 7 days." {
			t.Fatalf("changed %t, job %+v, want it failed", changed, given)
		}
		if _, err := s.CreateTrainingJob(context.Background(), review); err != nil {
			t.Fatalf("a job that was given up still blocks the next one: %v", err)
		}
	})
}

func TestTwoControlPlanesRecoverATrainingJobOnce(t *testing.T) {
	recoverAtOnce := func(t *testing.T, stores []trainingJobStore) {
		for round := range 10 {
			job := newTrainingJob(t, stores[0])
			due := job.UpdatedAt.Add(15 * time.Minute)
			if round%2 == 1 {
				due = leaseTrainingJob(t, stores[0], job.JobID, "dead", job.UpdatedAt).LeaseExpiresAt.Add(15 * time.Minute)
			}
			var recovered atomic.Int32
			var start, done sync.WaitGroup
			start.Add(1)
			for _, s := range append(stores, stores...) {
				done.Go(func() {
					start.Wait()
					if _, changed, err := s.RecoverTrainingJob(context.Background(), domain.RecoverTrainingJobInput{JobID: job.JobID, DispatchID: "message", Now: due}); err != nil {
						t.Error(err)
					} else if changed {
						recovered.Add(1)
					}
				})
			}
			start.Done()
			done.Wait()
			if recovered.Load() != 1 {
				t.Fatalf("round %d: the job was sent %d times, want once", round, recovered.Load())
			}
		}
	}
	t.Run("memory", func(t *testing.T) {
		s := NewMemoryStore()
		recoverAtOnce(t, []trainingJobStore{s, s})
	})
	t.Run("postgres", func(t *testing.T) {
		recoverAtOnce(t, []trainingJobStore{NewPostgresStore(trainingTestPool(t)), NewPostgresStore(trainingTestPool(t))})
	})
}
