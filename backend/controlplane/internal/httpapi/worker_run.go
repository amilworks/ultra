package httpapi

import (
	"crypto/subtle"
	"errors"
	"net/http"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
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
	recorded, _ := jsonMapValue(run.Metadata["principal"])
	role, _ := safeMetadataString(recorded["role"], 128)
	if role == "" {
		role, _ = safeMetadataString(run.Metadata["principal_role"], 128)
	}
	principal := requestPrincipal{UserID: strings.TrimSpace(run.UserID), OrgID: trustedRunOrgID(run), Role: role}
	return principal, principal.UserID != "" && principal.OrgID != "" && principal.Role != ""
}
