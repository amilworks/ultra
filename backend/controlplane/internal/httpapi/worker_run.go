package httpapi

import (
	"crypto/subtle"
	"errors"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// leasedRun returns the run that a worker is at work on, or answers the request. The request has to show the lease of
// the run, so that a worker that lost it no longer acts for the run.
func (deps ServerDeps) leasedRun(w http.ResponseWriter, r *http.Request) (domain.RunRecord, bool) {
	if !isWorkerScopedEndpoint(r) {
		writeError(w, http.StatusUnauthorized, errors.New("worker credential is not authorized for this endpoint"))
		return domain.RunRecord{}, false
	}
	workerID := strings.TrimSpace(r.Header.Get("X-Ultra-Worker-Id"))
	token := strings.TrimSpace(r.Header.Get("X-Ultra-Run-Lease-Token"))
	run, err := deps.Store.GetRun(r.Context(), strings.TrimSpace(r.Header.Get("X-Ultra-Run-Id")))
	if err == nil && run.Status == domain.RunStatusRunning && workerID != "" && token != "" {
		lease, found, err := deps.Store.GetRunLease(r.Context(), run.RunID)
		if err == nil && found && lease.LeaseExpiresAt.After(domain.Now()) && lease.WorkerID == workerID &&
			subtle.ConstantTimeCompare([]byte(token), []byte(lease.LeaseToken)) == 1 {
			return run, true
		}
	}
	writeError(w, http.StatusUnauthorized, errors.New("active run lease required"))
	return domain.RunRecord{}, false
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
