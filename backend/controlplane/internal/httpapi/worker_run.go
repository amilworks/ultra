package httpapi

import (
	"crypto/subtle"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/go-chi/chi/v5"
)

// runForWorkerOrUser loads a run for a worker, or for the user it belongs to. When there is
// none, it answers the request.
func (deps ServerDeps) runForWorkerOrUser(w http.ResponseWriter, r *http.Request, runID string) (domain.RunRecord, bool) {
	by := callerFromRequest(r)
	var run domain.RunRecord
	var err error
	if by.worker {
		run, err = deps.Store.GetRun(r.Context(), runID)
	} else {
		run, err = deps.Store.GetRunForUser(r.Context(), runID, by.UserID)
	}
	if err != nil {
		writeStoreError(w, err)
		return domain.RunRecord{}, false
	}
	return run, true
}

// leasedRun returns the run that a worker is at work on, or answers the request. The request has to show the lease of
// the run, so that a worker that lost it no longer acts for the run. A route with a run in its path is for that one.
func (deps ServerDeps) leasedRun(w http.ResponseWriter, r *http.Request) (domain.RunRecord, bool) {
	runID := strings.TrimSpace(r.Header.Get("X-Ultra-Run-Id"))
	workerID := strings.TrimSpace(r.Header.Get("X-Ultra-Worker-Id"))
	token := strings.TrimSpace(r.Header.Get("X-Ultra-Run-Lease-Token"))
	run, err := deps.Store.GetRun(r.Context(), runID)
	inPath := firstNonEmpty(chi.URLParam(r, "run_id"), runID)
	if err == nil && run.Status == domain.RunStatusRunning && inPath == runID && workerID != "" && token != "" {
		lease, found, err := deps.Store.GetRunLease(r.Context(), run.RunID)
		if err == nil && found && lease.Live() && lease.WorkerID == workerID &&
			subtle.ConstantTimeCompare([]byte(token), []byte(lease.LeaseToken)) == 1 {
			return run, true
		}
	}
	writeError(w, http.StatusUnauthorized, errors.New("active run lease required"))
	return domain.RunRecord{}, false
}

// handleGetRunJob gives a worker the whole job of the run that it holds. A chat that is too long for the queue reaches
// it only here.
func (deps ServerDeps) handleGetRunJob(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	run, ok := deps.leasedRun(w, r)
	if !ok {
		return
	}
	job, err := deps.Runs.RunJob(r.Context(), run)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

// runPrincipal returns the person that a run works for, as the server recorded it when the run was created.
func runPrincipal(run domain.RunRecord) (requestPrincipal, bool) {
	recorded, _ := jsonObject(run.Metadata["principal"])
	role, _ := safeMetadataString(recorded["role"], 128)
	if role == "" {
		role, _ = safeMetadataString(run.Metadata["principal_role"], 128)
	}
	principal := requestPrincipal{UserID: strings.TrimSpace(run.UserID), OrgID: trustedRunOrgID(run), Role: role}
	return principal, principal.UserID != "" && principal.OrgID != "" && principal.Role != ""
}

type runLeaseRequest struct {
	WorkerID        string  `json:"worker_id"`
	LeaseToken      string  `json:"lease_token"`
	TTLSeconds      float64 `json:"ttl_seconds"`
	LeaseTTLSeconds float64 `json:"lease_ttl_seconds"`
}

type workerHeartbeatRequest struct {
	WorkerID        string         `json:"worker_id"`
	WorkerKind      string         `json:"worker_kind"`
	Status          string         `json:"status"`
	CurrentRunID    string         `json:"current_run_id"`
	Hostname        string         `json:"hostname"`
	Version         string         `json:"version"`
	StartedAt       string         `json:"started_at"`
	LastHeartbeatAt string         `json:"last_heartbeat_at"`
	Metadata        domain.JSONMap `json:"metadata"`
}

func (deps ServerDeps) handleWorkerHeartbeat(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req workerHeartbeatRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		writeError(w, http.StatusBadRequest, errors.New("worker_id is required"))
		return
	}
	startedAt, err := parseOptionalTime(req.StartedAt)
	if err != nil {
		writeError(w, http.StatusBadRequest, fmt.Errorf("invalid started_at: %w", err))
		return
	}
	lastHeartbeatAt, err := parseOptionalTime(req.LastHeartbeatAt)
	if err != nil {
		writeError(w, http.StatusBadRequest, fmt.Errorf("invalid last_heartbeat_at: %w", err))
		return
	}
	worker, err := deps.Store.UpsertWorkerHeartbeat(r.Context(), domain.UpsertWorkerHeartbeatInput{
		WorkerID:        workerID,
		WorkerKind:      req.WorkerKind,
		Status:          req.Status,
		CurrentRunID:    req.CurrentRunID,
		Hostname:        req.Hostname,
		Version:         req.Version,
		StartedAt:       startedAt,
		LastHeartbeatAt: lastHeartbeatAt,
		Metadata:        domain.JSONMap(req.Metadata),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, worker)
}

func (deps ServerDeps) handleAcquireRunLease(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req runLeaseRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.WorkerID) == "" {
		writeError(w, http.StatusBadRequest, errors.New("worker_id is required"))
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	lease, err := deps.Runs.AcquireRunLease(r.Context(), runcontrol.AcquireRunLeaseRequest{
		RunID:    runID,
		WorkerID: req.WorkerID,
		TTL:      leaseTTL(req),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, lease)
}

func (deps ServerDeps) handleRenewRunLease(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req runLeaseRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.LeaseToken) == "" {
		writeError(w, http.StatusBadRequest, errors.New("lease_token is required"))
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	lease, err := deps.Runs.RenewRunLease(r.Context(), runcontrol.RenewRunLeaseRequest{
		RunID:      runID,
		LeaseToken: req.LeaseToken,
		TTL:        leaseTTL(req),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, lease)
}

func (deps ServerDeps) handleReleaseRunLease(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req runLeaseRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.LeaseToken) == "" {
		writeError(w, http.StatusBadRequest, errors.New("lease_token is required"))
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	if err := deps.Runs.ReleaseRunLease(r.Context(), runcontrol.ReleaseRunLeaseRequest{
		RunID:      runID,
		LeaseToken: req.LeaseToken,
	}); err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"released": true})
}

func leaseTTL(req runLeaseRequest) time.Duration {
	seconds := req.TTLSeconds
	if seconds <= 0 {
		seconds = req.LeaseTTLSeconds
	}
	if seconds <= 0 {
		return time.Minute
	}
	return time.Duration(seconds * float64(time.Second))
}
