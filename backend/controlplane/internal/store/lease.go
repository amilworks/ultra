package store

import (
	"context"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

// The leases of runs and of training jobs follow the same rules, in both stores.
// The token alone says who has a lease. A worker that was cut off while its lease
// ran out keeps the work, which may be hours of computation, as long as nobody
// else has taken it.

var errLeaseLost = Conflictf("the lease is no longer held")

// checkLease is the rule for everything that only the holder of a lease may do.
// To a worker, a lease that was taken away is the same as one that somebody else
// has got: the conflict on which it stops.
func checkLease(held domain.Lease, token string) error {
	if held.LeaseToken == "" || held.LeaseToken != strings.TrimSpace(token) {
		return errLeaseLost
	}
	return nil
}

// takeLease gives work to a worker, unless it is over or another one has it.
func takeLease(held domain.Lease, over bool, workerID string, tokenPrefix string, ttl time.Duration) (domain.Lease, error) {
	if over || held.Live() {
		return domain.Lease{}, ErrConflict
	}
	if held.CreatedAt.IsZero() {
		held.CreatedAt = held.ReadAt
	}
	held.WorkerID, held.LeaseToken = strings.TrimSpace(workerID), domain.NewID(tokenPrefix)
	return extendLease(held, ttl), nil
}

// renewLease gives the holder of a lease more time, also after it has run out,
// but not after the work is over.
func renewLease(held domain.Lease, over bool, token string, ttl time.Duration) (domain.Lease, error) {
	if over {
		return domain.Lease{}, ErrConflict
	}
	if err := checkLease(held, token); err != nil {
		return domain.Lease{}, err
	}
	return extendLease(held, ttl), nil
}

func extendLease(lease domain.Lease, ttl time.Duration) domain.Lease {
	if ttl <= 0 {
		ttl = time.Minute
	}
	lease.LeaseExpiresAt, lease.UpdatedAt = lease.ReadAt.Add(ttl), lease.ReadAt
	return lease
}

// checkLeaseRelease lets a worker give back its lease. One that nobody has was
// given back before.
func checkLeaseRelease(held domain.Lease, token string) error {
	if held.LeaseToken == "" {
		return nil
	}
	return checkLease(held, token)
}

// leaseTables are the tables with one kind of work and with its leases.
type leaseTables struct {
	work, leases, key string
	tokenPrefix       string
}

var (
	runLeases         = leaseTables{work: "control_runs", leases: "control_run_leases", key: "run_id", tokenPrefix: "lease"}
	trainingJobLeases = leaseTables{work: "control_training_jobs", leases: "control_training_job_leases", key: "job_id", tokenPrefix: "training_lease"}
)

// read returns the lease on a piece of work. Without one, only ReadAt is set.
// Several control planes write and compare leases, so the time is that of the
// database, unless the caller names one.
func (t leaseTables) read(ctx context.Context, db sqlc.DBTX, id string, now time.Time) (domain.Lease, error) {
	var (
		readAt                    time.Time
		workerID, token           pgtype.Text
		expires, created, updated pgtype.Timestamptz
	)
	err := db.QueryRow(ctx, `
SELECT COALESCE($2::timestamptz, clock_timestamp()), worker_id, lease_token, lease_expires_at, lease.created_at, lease.updated_at
FROM `+t.work+` LEFT JOIN `+t.leases+` lease USING (`+t.key+`)
WHERE `+t.key+` = $1`,
		id, pgtype.Timestamptz{Time: now, Valid: !now.IsZero()},
	).Scan(&readAt, &workerID, &token, &expires, &created, &updated)
	return domain.Lease{
		WorkerID: workerID.String, LeaseToken: token.String, LeaseExpiresAt: expires.Time.UTC(),
		CreatedAt: created.Time.UTC(), UpdatedAt: updated.Time.UTC(), ReadAt: readAt.UTC(),
	}, mapPgError(err)
}

// lock keeps everybody else from changing the work and its lease until the
// transaction ends. It returns the lease and whether the work is over.
func (t leaseTables) lock(ctx context.Context, tx pgx.Tx, id string, now time.Time) (held domain.Lease, over bool, err error) {
	var status string
	if err := tx.QueryRow(ctx, `SELECT status FROM `+t.work+` WHERE `+t.key+` = $1 FOR UPDATE`, id).Scan(&status); err != nil {
		return domain.Lease{}, false, mapPgError(err)
	}
	// A second statement: the first one does not see a lease that was written
	// while it waited for the lock.
	held, err = t.read(ctx, tx, id, now)
	// Runs and training jobs end in the same states.
	return held, isTerminalRunStatus(domain.RunStatus(status)), err
}

func (t leaseTables) write(ctx context.Context, tx pgx.Tx, id string, lease domain.Lease) error {
	_, err := tx.Exec(ctx, `
INSERT INTO `+t.leases+` (`+t.key+`, worker_id, lease_token, lease_expires_at, created_at, updated_at)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (`+t.key+`) DO UPDATE
SET worker_id = EXCLUDED.worker_id,
    lease_token = EXCLUDED.lease_token,
    lease_expires_at = EXCLUDED.lease_expires_at,
    updated_at = EXCLUDED.updated_at`,
		id, lease.WorkerID, lease.LeaseToken, lease.LeaseExpiresAt, lease.CreatedAt, lease.UpdatedAt)
	return mapPgError(err)
}

func (t leaseTables) remove(ctx context.Context, tx pgx.Tx, id string) error {
	_, err := tx.Exec(ctx, `DELETE FROM `+t.leases+` WHERE `+t.key+` = $1`, id)
	return mapPgError(err)
}

// take gives the work to a worker and marks it as running.
func (t leaseTables) take(ctx context.Context, tx pgx.Tx, id string, workerID string, ttl time.Duration, now time.Time) (domain.Lease, error) {
	held, over, err := t.lock(ctx, tx, id, now)
	if err != nil {
		return domain.Lease{}, err
	}
	lease, err := takeLease(held, over, workerID, t.tokenPrefix, ttl)
	if err != nil {
		return domain.Lease{}, err
	}
	if err := t.write(ctx, tx, id, lease); err != nil {
		return domain.Lease{}, err
	}
	_, err = tx.Exec(ctx, `
UPDATE `+t.work+`
SET status = 'running', updated_at = $2, started_at = COALESCE(started_at, $2)
WHERE `+t.key+` = $1`, id, lease.UpdatedAt)
	return lease, mapPgError(err)
}

func (t leaseTables) renew(ctx context.Context, tx pgx.Tx, id string, token string, ttl time.Duration, now time.Time) (domain.Lease, error) {
	held, over, err := t.lock(ctx, tx, id, now)
	if err != nil {
		return domain.Lease{}, err
	}
	lease, err := renewLease(held, over, token, ttl)
	if err != nil {
		return domain.Lease{}, err
	}
	if err := t.write(ctx, tx, id, lease); err != nil {
		return domain.Lease{}, err
	}
	_, err = tx.Exec(ctx, `UPDATE `+t.work+` SET updated_at = $2 WHERE `+t.key+` = $1`, id, lease.UpdatedAt)
	return lease, mapPgError(err)
}

func (t leaseTables) release(ctx context.Context, tx pgx.Tx, id string, token string) error {
	held, _, err := t.lock(ctx, tx, id, time.Time{})
	if err != nil {
		return err
	}
	if err := checkLeaseRelease(held, token); err != nil {
		return err
	}
	return t.remove(ctx, tx, id)
}

func (s *PostgresStore) GetRunLease(ctx context.Context, runID string) (domain.RunLeaseRecord, bool, error) {
	lease, err := runLeases.read(ctx, s.pool, runID, time.Time{})
	if err != nil || lease.LeaseToken == "" {
		return domain.RunLeaseRecord{}, false, err
	}
	return domain.RunLeaseRecord{RunID: runID, Lease: lease}, true, nil
}

func (s *PostgresStore) AcquireRunLease(ctx context.Context, input domain.AcquireRunLeaseInput) (domain.RunLeaseRecord, error) {
	record := domain.RunLeaseRecord{RunID: input.RunID}
	err := pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) (err error) {
		record.Lease, err = runLeases.take(ctx, tx, input.RunID, input.WorkerID, input.TTL, input.Now)
		return err
	})
	if err != nil {
		return domain.RunLeaseRecord{}, err
	}
	return record, nil
}

func (s *PostgresStore) RenewRunLease(ctx context.Context, input domain.RenewRunLeaseInput) (domain.RunLeaseRecord, error) {
	record := domain.RunLeaseRecord{RunID: input.RunID}
	err := pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) (err error) {
		record.Lease, err = runLeases.renew(ctx, tx, input.RunID, input.LeaseToken, input.TTL, input.Now)
		return err
	})
	if err != nil {
		return domain.RunLeaseRecord{}, err
	}
	return record, nil
}

func (s *PostgresStore) ReleaseRunLease(ctx context.Context, input domain.ReleaseRunLeaseInput) error {
	return pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		return runLeases.release(ctx, tx, input.RunID, input.LeaseToken)
	})
}

// ClearRunLease takes a run away from its worker and returns the lease it had.
func (s *PostgresStore) ClearRunLease(ctx context.Context, runID string) (domain.RunLeaseRecord, bool, error) {
	record := domain.RunLeaseRecord{RunID: runID}
	err := pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) (err error) {
		if record.Lease, _, err = runLeases.lock(ctx, tx, runID, time.Time{}); err != nil {
			return err
		}
		return runLeases.remove(ctx, tx, runID)
	})
	if err != nil || record.LeaseToken == "" {
		return domain.RunLeaseRecord{}, false, err
	}
	return record, true, nil
}

func (s *PostgresStore) AcquireTrainingJobLease(ctx context.Context, input domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error) {
	record, job := domain.TrainingJobLeaseRecord{JobID: strings.TrimSpace(input.JobID)}, domain.TrainingJobRecord{}
	err := pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) (err error) {
		if record.Lease, err = trainingJobLeases.take(ctx, tx, record.JobID, input.WorkerID, input.TTL, input.Now); err != nil {
			return err
		}
		if _, err = appendTrainingJobEventTx(ctx, tx, trainingJobLeasedEvent(record)); err != nil {
			return err
		}
		job, err = lockTrainingJobTx(ctx, tx, record.JobID)
		return err
	})
	if err != nil {
		return domain.TrainingJobLeaseRecord{}, domain.TrainingJobRecord{}, err
	}
	return record, job, nil
}

func (s *PostgresStore) RenewTrainingJobLease(ctx context.Context, input domain.RenewTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, error) {
	record := domain.TrainingJobLeaseRecord{JobID: strings.TrimSpace(input.JobID)}
	err := pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) (err error) {
		record.Lease, err = trainingJobLeases.renew(ctx, tx, record.JobID, input.LeaseToken, input.TTL, input.Now)
		return err
	})
	if err != nil {
		return domain.TrainingJobLeaseRecord{}, err
	}
	return record, nil
}

func (s *PostgresStore) ReleaseTrainingJobLease(ctx context.Context, input domain.ReleaseTrainingJobLeaseInput) error {
	return pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		return trainingJobLeases.release(ctx, tx, strings.TrimSpace(input.JobID), input.LeaseToken)
	})
}

func trainingJobLeasedEvent(lease domain.TrainingJobLeaseRecord) domain.AppendTrainingJobEventInput {
	return domain.AppendTrainingJobEventInput{
		JobID:     lease.JobID,
		EventType: "training.job.leased",
		TS:        lease.UpdatedAt,
		Message:   "Training job leased.",
		Metadata: domain.JSONMap{
			"worker_id":        lease.WorkerID,
			"lease_expires_at": lease.LeaseExpiresAt.Format(time.RFC3339Nano),
		},
	}
}

// memoryLeases are the leases on one kind of work.
type memoryLeases map[string]domain.Lease

func (m memoryLeases) read(id string, now time.Time) domain.Lease {
	if now.IsZero() {
		now = domain.Now()
	}
	lease := m[id]
	lease.ReadAt = now.UTC()
	return lease
}

func (s *MemoryStore) GetRunLease(_ context.Context, runID string) (domain.RunLeaseRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if _, ok := s.runs[runID]; !ok {
		return domain.RunLeaseRecord{}, false, ErrNotFound
	}
	if _, ok := s.leases[runID]; !ok {
		return domain.RunLeaseRecord{}, false, nil
	}
	return domain.RunLeaseRecord{RunID: runID, Lease: s.leases.read(runID, time.Time{})}, true, nil
}

func (s *MemoryStore) AcquireRunLease(_ context.Context, input domain.AcquireRunLeaseInput) (domain.RunLeaseRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	run, ok := s.runs[input.RunID]
	if !ok {
		return domain.RunLeaseRecord{}, ErrNotFound
	}
	lease, err := takeLease(s.leases.read(run.RunID, input.Now), isTerminalRunStatus(run.Status), input.WorkerID, runLeases.tokenPrefix, input.TTL)
	if err != nil {
		return domain.RunLeaseRecord{}, err
	}
	s.leases[run.RunID] = lease
	run.Status, run.UpdatedAt = domain.RunStatusRunning, lease.UpdatedAt
	if run.StartedAt == nil {
		run.StartedAt = &lease.UpdatedAt
	}
	s.runs[run.RunID] = run
	return domain.RunLeaseRecord{RunID: run.RunID, Lease: lease}, nil
}

func (s *MemoryStore) RenewRunLease(_ context.Context, input domain.RenewRunLeaseInput) (domain.RunLeaseRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	run, ok := s.runs[input.RunID]
	if !ok {
		return domain.RunLeaseRecord{}, ErrNotFound
	}
	lease, err := renewLease(s.leases.read(run.RunID, input.Now), isTerminalRunStatus(run.Status), input.LeaseToken, input.TTL)
	if err != nil {
		return domain.RunLeaseRecord{}, err
	}
	s.leases[run.RunID] = lease
	run.UpdatedAt = lease.UpdatedAt
	s.runs[run.RunID] = run
	return domain.RunLeaseRecord{RunID: run.RunID, Lease: lease}, nil
}

func (s *MemoryStore) ReleaseRunLease(_ context.Context, input domain.ReleaseRunLeaseInput) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.runs[input.RunID]; !ok {
		return ErrNotFound
	}
	if err := checkLeaseRelease(s.leases[input.RunID], input.LeaseToken); err != nil {
		return err
	}
	delete(s.leases, input.RunID)
	return nil
}

func (s *MemoryStore) ClearRunLease(_ context.Context, runID string) (domain.RunLeaseRecord, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.runs[runID]; !ok {
		return domain.RunLeaseRecord{}, false, ErrNotFound
	}
	lease, ok := s.leases[runID]
	if !ok {
		return domain.RunLeaseRecord{}, false, nil
	}
	delete(s.leases, runID)
	return domain.RunLeaseRecord{RunID: runID, Lease: lease}, true, nil
}

func (s *MemoryStore) AcquireTrainingJobLease(_ context.Context, input domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok {
		return domain.TrainingJobLeaseRecord{}, domain.TrainingJobRecord{}, ErrNotFound
	}
	lease, err := takeLease(s.training.jobLeases.read(job.JobID, input.Now), trainingJobStatusIsTerminal(job.Status), input.WorkerID, trainingJobLeases.tokenPrefix, input.TTL)
	if err != nil {
		return domain.TrainingJobLeaseRecord{}, domain.TrainingJobRecord{}, err
	}
	s.training.jobLeases[job.JobID] = lease
	job.Status, job.UpdatedAt = "running", lease.UpdatedAt
	if job.StartedAt.IsZero() {
		job.StartedAt = lease.UpdatedAt
	}
	s.training.jobs[job.JobID] = job
	record := domain.TrainingJobLeaseRecord{JobID: job.JobID, Lease: lease}
	if _, err := s.appendTrainingJobEventLocked(trainingJobLeasedEvent(record)); err != nil {
		return domain.TrainingJobLeaseRecord{}, domain.TrainingJobRecord{}, err
	}
	return record, cloneTrainingJob(job), nil
}

func (s *MemoryStore) RenewTrainingJobLease(_ context.Context, input domain.RenewTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok {
		return domain.TrainingJobLeaseRecord{}, ErrNotFound
	}
	lease, err := renewLease(s.training.jobLeases.read(job.JobID, input.Now), trainingJobStatusIsTerminal(job.Status), input.LeaseToken, input.TTL)
	if err != nil {
		return domain.TrainingJobLeaseRecord{}, err
	}
	s.training.jobLeases[job.JobID] = lease
	job.UpdatedAt = lease.UpdatedAt
	s.training.jobs[job.JobID] = job
	return domain.TrainingJobLeaseRecord{JobID: job.JobID, Lease: lease}, nil
}

func (s *MemoryStore) ReleaseTrainingJobLease(_ context.Context, input domain.ReleaseTrainingJobLeaseInput) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	jobID := strings.TrimSpace(input.JobID)
	if _, ok := s.training.jobs[jobID]; !ok {
		return ErrNotFound
	}
	if err := checkLeaseRelease(s.training.jobLeases[jobID], input.LeaseToken); err != nil {
		return err
	}
	delete(s.training.jobLeases, jobID)
	return nil
}
