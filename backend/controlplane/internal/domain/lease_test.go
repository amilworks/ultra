package domain

import (
	"encoding/json"
	"testing"
	"time"
)

func TestLeasesKeepTheirJSON(t *testing.T) {
	t.Parallel()
	at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	lease := Lease{WorkerID: "worker", LeaseToken: "token", LeaseExpiresAt: at.Add(time.Minute), CreatedAt: at, UpdatedAt: at, ReadAt: at}
	const fields = `"worker_id":"worker","lease_token":"token","lease_expires_at":"2026-06-01T12:01:00Z","created_at":"2026-06-01T12:00:00Z","updated_at":"2026-06-01T12:00:00Z"}`
	for want, record := range map[string]any{
		`{"run_id":"run",` + fields: RunLeaseRecord{RunID: "run", Lease: lease},
		`{"job_id":"job",` + fields: TrainingJobLeaseRecord{JobID: "job", Lease: lease},
	} {
		if got, err := json.Marshal(record); err != nil || string(got) != want {
			t.Errorf("%T = %s (err %v), want %s", record, got, err, want)
		}
	}
}
