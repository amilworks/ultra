package store

import (
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// leasedWork is a run or a training job, as far as its lease goes.
type leasedWork struct {
	id      string
	take    func(id, worker string, now time.Time) (domain.Lease, error)
	renew   func(id, token string, now time.Time) (domain.Lease, error)
	release func(id, token string) error
	// state is the status, and when the work was started and changed last.
	state  func() (status string, started, updated time.Time)
	finish func(token string)
}

// Leases last a minute in these cases.
const contractLeaseTTL = time.Minute

func leasedRun(c contract) leasedWork {
	run := c.newRun(c.newThread(domain.NewID("user")))
	return leasedWork{
		id: run.RunID,
		take: func(id, worker string, now time.Time) (domain.Lease, error) {
			record, err := c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{RunID: id, WorkerID: worker, TTL: contractLeaseTTL, Now: now})
			return record.Lease, err
		},
		renew: func(id, token string, now time.Time) (domain.Lease, error) {
			record, err := c.store.RenewRunLease(c.Context(), domain.RenewRunLeaseInput{RunID: id, LeaseToken: token, TTL: contractLeaseTTL, Now: now})
			return record.Lease, err
		},
		release: func(id, token string) error {
			return c.store.ReleaseRunLease(c.Context(), domain.ReleaseRunLeaseInput{RunID: id, LeaseToken: token})
		},
		state: func() (string, time.Time, time.Time) {
			stored, err := c.store.GetRun(c.Context(), run.RunID)
			c.must(err)
			if stored.StartedAt == nil {
				return string(stored.Status), time.Time{}, stored.UpdatedAt
			}
			return string(stored.Status), *stored.StartedAt, stored.UpdatedAt
		},
		finish: func(string) {
			_, err := c.store.UpdateRunStatus(c.Context(), run.RunID, domain.RunStatusSucceeded, "", "")
			c.must(err)
		},
	}
}

func leasedTrainingJob(c contract) leasedWork {
	job := newTrainingJob(c.T, c.store)
	return leasedWork{
		id: job.JobID,
		take: func(id, worker string, now time.Time) (domain.Lease, error) {
			record, _, err := c.store.AcquireTrainingJobLease(c.Context(), domain.AcquireTrainingJobLeaseInput{JobID: id, WorkerID: worker, TTL: contractLeaseTTL, Now: now})
			return record.Lease, err
		},
		renew: func(id, token string, now time.Time) (domain.Lease, error) {
			record, err := c.store.RenewTrainingJobLease(c.Context(), domain.RenewTrainingJobLeaseInput{JobID: id, LeaseToken: token, TTL: contractLeaseTTL, Now: now})
			return record.Lease, err
		},
		release: func(id, token string) error {
			return c.store.ReleaseTrainingJobLease(c.Context(), domain.ReleaseTrainingJobLeaseInput{JobID: id, LeaseToken: token})
		},
		state: func() (string, time.Time, time.Time) {
			stored, err := c.store.GetTrainingJob(c.Context(), job.JobID)
			c.must(err)
			return stored.Status, stored.StartedAt, stored.UpdatedAt
		},
		finish: func(token string) {
			_, err := c.store.UpdateTrainingJobStatus(c.Context(), domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: token, Status: "succeeded"})
			c.must(err)
		},
	}
}

var leaseContract = slices.Concat(leaseCases("run", leasedRun), leaseCases("training job", leasedTrainingJob), []contractCase{
	{"reading the lease on a run tells whether it has run out", func(c contract) {
		work := leasedRun(c)
		if lease, found, err := c.store.GetRunLease(c.Context(), work.id); err != nil || found {
			c.Fatalf("lease that nobody took = %+v, %v, %v", lease, found, err)
		}
		taken, err := work.take(work.id, "worker-a", time.Time{})
		c.must(err)
		now := domain.Now().Truncate(time.Microsecond)
		for age, live := range map[time.Duration]bool{0: true, 2 * contractLeaseTTL: false} {
			_, err := work.renew(work.id, taken.LeaseToken, now.Add(-age))
			c.must(err)
			lease, found, err := c.store.GetRunLease(c.Context(), work.id)
			c.must(err)
			if !found || lease.RunID != work.id || lease.WorkerID != "worker-a" || lease.LeaseToken != taken.LeaseToken ||
				!lease.UpdatedAt.Equal(now.Add(-age)) || !lease.LeaseExpiresAt.Equal(now.Add(contractLeaseTTL-age)) || lease.Live() != live {
				c.Fatalf("lease renewed %s ago = %+v, %v", age, lease, found)
			}
		}
		_, _, err = c.store.GetRunLease(c.Context(), "unknown")
		c.refuses(err, ErrNotFound)
	}},

	{"the start of a training job is one of its events", func(c contract) {
		job := newTrainingJob(c.T, c.store)
		lease, leased, err := c.store.AcquireTrainingJobLease(c.Context(), domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "worker-a"})
		c.must(err)
		if leased.JobID != job.JobID || leased.Status != "running" || leased.StartedAt.IsZero() {
			c.Fatalf("leased job = %+v", leased)
		}
		events, err := c.store.ListTrainingJobEvents(c.Context(), job.JobID, 1)
		c.must(err)
		if len(events) != 1 || events[0].EventType != "training.job.leased" || events[0].Metadata["worker_id"] != "worker-a" ||
			events[0].Metadata["lease_expires_at"] != lease.LeaseExpiresAt.Format(time.RFC3339Nano) {
			c.Fatalf("events = %+v", events)
		}
	}},
})

func leaseCases(kind string, newWork func(contract) leasedWork) []contractCase {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	return []contractCase{
		{"a lease keeps a " + kind + " from other workers until it runs out", func(c contract) {
			work := newWork(c)
			first, err := work.take(work.id, " worker-a ", now)
			c.must(err)
			if first.LeaseToken == "" || first.WorkerID != "worker-a" || !first.LeaseExpiresAt.Equal(now.Add(contractLeaseTTL)) || !first.Live() {
				c.Fatalf("lease = %+v", first)
			}
			if status, started, updated := work.state(); status != "running" || !started.Equal(now) || !updated.Equal(now) {
				c.Fatalf("%s since %s, changed %s", status, started, updated)
			}
			_, err = work.take(work.id, "worker-b", now.Add(contractLeaseTTL-time.Second))
			c.refuses(err, ErrConflict)

			later := now.Add(contractLeaseTTL)
			second, err := work.take(work.id, "worker-b", later)
			c.must(err)
			if second.WorkerID != "worker-b" || second.LeaseToken == first.LeaseToken || !second.LeaseExpiresAt.Equal(later.Add(contractLeaseTTL)) {
				c.Fatalf("second lease = %+v", second)
			}
			if !second.CreatedAt.Equal(now) || !second.UpdatedAt.Equal(later) {
				c.Fatalf("first taken at %s and changed at %s, want %s and %s", second.CreatedAt, second.UpdatedAt, now, later)
			}
			if status, started, updated := work.state(); status != "running" || !started.Equal(now) || !updated.Equal(later) {
				c.Fatalf("%s since %s, changed %s", status, started, updated)
			}
			_, err = work.renew(work.id, first.LeaseToken, later)
			c.refuses(err, errLeaseLost)
			c.refuses(work.release(work.id, first.LeaseToken), errLeaseLost)
		}},

		{"only its token renews and releases the lease of a " + kind, func(c contract) {
			work := newWork(c)
			lease, err := work.take(work.id, "worker-a", now)
			c.must(err)
			for _, token := range []string{"", "wrong-token"} {
				_, err = work.renew(work.id, token, now)
				c.refuses(err, errLeaseLost)
				c.refuses(work.release(work.id, token), errLeaseLost)
			}
			// Nobody took the work while the control plane was away: the worker goes on.
			later := now.Add(time.Hour)
			renewed, err := work.renew(work.id, " "+lease.LeaseToken+" ", later)
			c.must(err)
			if renewed.WorkerID != "worker-a" || renewed.LeaseToken != lease.LeaseToken || !renewed.LeaseExpiresAt.Equal(later.Add(contractLeaseTTL)) ||
				!renewed.CreatedAt.Equal(now) || !renewed.UpdatedAt.Equal(later) || !renewed.Live() {
				c.Fatalf("renewed lease = %+v", renewed)
			}
			if status, started, updated := work.state(); status != "running" || !started.Equal(now) || !updated.Equal(later) {
				c.Fatalf("%s since %s, changed %s", status, started, updated)
			}
			// An answer can get lost, so a worker may release its lease twice.
			c.must(work.release(work.id, lease.LeaseToken))
			c.must(work.release(work.id, lease.LeaseToken))
			for _, token := range []string{"", lease.LeaseToken} {
				_, err = work.renew(work.id, token, later)
				c.refuses(err, errLeaseLost)
			}
			_, err = work.take(work.id, "worker-b", later)
			c.must(err)
		}},

		{"nobody takes a " + kind + " that is over", func(c contract) {
			work := newWork(c)
			lease, err := work.take(work.id, "worker-a", now)
			c.must(err)
			work.finish(lease.LeaseToken)
			_, err = work.take(work.id, "worker-b", now.Add(time.Hour))
			c.refuses(err, ErrConflict)
			_, err = work.renew(work.id, lease.LeaseToken, now)
			c.refuses(err, ErrConflict)
			c.must(work.release(work.id, lease.LeaseToken))
			if status, _, _ := work.state(); status != "succeeded" {
				c.Fatalf("status = %s", status)
			}
		}},

		{"there is no lease on an unknown " + kind, func(c contract) {
			work := newWork(c)
			_, err := work.take("unknown", "worker-a", now)
			c.refuses(err, ErrNotFound)
			_, err = work.renew("unknown", "token", now)
			c.refuses(err, ErrNotFound)
			c.refuses(work.release("unknown", "token"), ErrNotFound)
		}},

		{"one of many workers gets a " + kind, func(c contract) {
			work := newWork(c)
			var workers sync.WaitGroup
			var taken atomic.Int32
			for range 10 {
				workers.Go(func() {
					if _, err := work.take(work.id, "worker", time.Time{}); err == nil {
						taken.Add(1)
					} else if !errors.Is(err, ErrConflict) {
						c.Error(err)
					}
				})
			}
			workers.Wait()
			if taken.Load() != 1 {
				c.Fatalf("%d workers have it", taken.Load())
			}
		}},
	}
}
