package store

import (
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// Control planes on hosts whose clocks differ share the leases.
func TestPostgresLeasesUseTheClockOfTheDatabase(t *testing.T) {
	// This database is a day ahead of the host.
	c := contract{T: t, store: newPostgresTestStoreWith(t, `
CREATE FUNCTION clock_timestamp() RETURNS timestamptz LANGUAGE sql AS $$SELECT pg_catalog.clock_timestamp() + interval '1 day'$$`)}
	run, job := leasedRun(c), leasedTrainingJob(c)
	for kind, work := range map[string]leasedWork{"run": run, "training job": job} {
		taken, err := work.take(work.id, "worker", time.Time{})
		c.must(err)
		renewed, err := work.renew(work.id, taken.LeaseToken, time.Time{})
		c.must(err)
		for step, lease := range map[string]domain.Lease{"taken": taken, "renewed": renewed} {
			if left := time.Until(lease.LeaseExpiresAt); left < 23*time.Hour {
				t.Errorf("the lease on a %s that was %s ends in %s, by the clock of the host", kind, step, left)
			}
		}
		// For this database a lease that starts now on the host ended a day ago.
		_, err = work.renew(work.id, taken.LeaseToken, domain.Now())
		c.must(err)
	}
	if lease, found, err := c.store.GetRunLease(t.Context(), run.id); err != nil || !found || lease.Live() {
		t.Errorf("lease = %+v (found %v, err %v), want one that has run out", lease, found, err)
	}
	if _, changed := recoverTrainingJobAt(t, c.store, job.id, "again", time.Time{}); !changed {
		t.Error("the recovery of training jobs went by the clock of the host")
	}
}
