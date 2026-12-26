package domain

import "time"

// Lease gives a run or a training job to one worker for a while.
type Lease struct {
	WorkerID       string    `json:"worker_id"`
	LeaseToken     string    `json:"lease_token"`
	LeaseExpiresAt time.Time `json:"lease_expires_at"`
	CreatedAt      time.Time `json:"created_at"`
	UpdatedAt      time.Time `json:"updated_at"`
	// ReadAt is when the store read the lease, by the clock that it writes leases
	// with. The clock of a control plane may differ from it.
	ReadAt time.Time `json:"-"`
}

// Live reports whether the lease had time left when it was read.
func (l Lease) Live() bool {
	return l.LeaseExpiresAt.After(l.ReadAt)
}

type RunLeaseRecord struct {
	RunID string `json:"run_id"`
	Lease
}

type TrainingJobLeaseRecord struct {
	JobID string `json:"job_id"`
	Lease
}
