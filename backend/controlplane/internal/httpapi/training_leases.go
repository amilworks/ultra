package httpapi

import (
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/go-chi/chi/v5"
)

// --- Worker endpoints (the Python training worker's HTTP contract) ----------

// trainingLeaseHeader carries the token of the lease under which a worker
// reports.
const trainingLeaseHeader = "X-Ultra-Training-Lease"

func (deps ServerDeps) handleAcquireTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	// ttl_seconds is float64: the Python worker serializes its float settings
	// as "3600.0", which encoding/json refuses to unmarshal into an int (the
	// 400 wedged the whole training queue on first live contact).
	var request struct {
		WorkerID   string  `json:"worker_id"`
		TTLSeconds float64 `json:"ttl_seconds"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	lease, job, err := deps.Store.AcquireTrainingJobLease(r.Context(), domain.AcquireTrainingJobLeaseInput{
		JobID: jobID, WorkerID: strings.TrimSpace(request.WorkerID), TTL: trainingLeaseTTL(request.TTLSeconds),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	// Flat lease fields at the top level - the worker's contract - with the
	// job nested for context.
	writeJSON(w, http.StatusOK, map[string]any{
		"job_id":           lease.JobID,
		"worker_id":        lease.WorkerID,
		"lease_token":      lease.LeaseToken,
		"lease_expires_at": lease.LeaseExpiresAt,
		"job":              job,
	})
}

func (deps ServerDeps) handleRenewTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		LeaseToken string  `json:"lease_token"`
		TTLSeconds float64 `json:"ttl_seconds"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	lease, err := deps.Store.RenewTrainingJobLease(r.Context(), domain.RenewTrainingJobLeaseInput{
		JobID: jobID, LeaseToken: strings.TrimSpace(request.LeaseToken), TTL: trainingLeaseTTL(request.TTLSeconds),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, lease)
}

func (deps ServerDeps) handleReleaseTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		LeaseToken string `json:"lease_token"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if err := deps.Store.ReleaseTrainingJobLease(r.Context(), domain.ReleaseTrainingJobLeaseInput{
		JobID: jobID, LeaseToken: strings.TrimSpace(request.LeaseToken),
	}); err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "released"})
}

func trainingLeaseTTL(seconds float64) time.Duration {
	if seconds <= 0 {
		// Training runs are HOURS long; the OS-thread keepalive renews at TTL/3.
		return 30 * time.Minute
	}
	return time.Duration(seconds * float64(time.Second))
}
