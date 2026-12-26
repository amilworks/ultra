package store

import (
	"context"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Control planes on hosts whose clocks differ share the leases.
func TestPostgresLeasesUseTheClockOfTheDatabase(t *testing.T) {
	ctx := context.Background()
	pool := testdb.Pool(t)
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

	c := contract{T: t, store: NewPostgresStore(ahead)}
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
	if lease, found, err := c.store.GetRunLease(ctx, run.id); err != nil || !found || lease.Live() {
		t.Errorf("lease = %+v (found %v, err %v), want one that has run out", lease, found, err)
	}
	if _, changed := recoverTrainingJobAt(t, c.store, job.id, "again", time.Time{}); !changed {
		t.Error("the recovery of training jobs went by the clock of the host")
	}
}
