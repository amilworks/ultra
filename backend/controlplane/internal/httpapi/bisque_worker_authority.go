package httpapi

import (
	"errors"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type bisqueRequestAuthority struct {
	Worker      bool
	Run         domain.RunRecord
	Principal   requestPrincipal
	SessionID   string
	Credentials BisqueCredentials
}

// authorizeBisqueRequest leaves direct authenticated user actions on their
// existing principal boundary, but turns every worker call into a run-bound
// capability check. External HTTP cannot be part of the PostgreSQL lease
// transaction, so handlers must call this immediately before preflight and
// create a durable operation receipt before invoking BisQue.
func (deps ServerDeps) authorizeBisqueRequest(
	w http.ResponseWriter,
	r *http.Request,
	requiredIntents ...domain.RemoteMutationIntent,
) (bisqueRequestAuthority, bool) {
	switch deps.workerRequestAuth(r) {
	case workerAuthAbsent:
		principal := deps.principalFromRequest(r, "")
		return bisqueRequestAuthority{
			Principal:   principal,
			Credentials: deps.directBisqueCredentialsFromRequest(r.Context(), r, principal),
		}, true
	case workerAuthInvalid:
		writeError(w, http.StatusUnauthorized, errors.New("invalid worker token"))
		return bisqueRequestAuthority{}, false
	}

	run, ok := deps.leasedRun(w, r)
	if !ok {
		return bisqueRequestAuthority{}, false
	}
	principal, ok := runPrincipal(run)
	if !ok {
		writeError(w, http.StatusUnauthorized, errors.New("trusted run principal required"))
		return bisqueRequestAuthority{}, false
	}
	for _, required := range requiredIntents {
		if !domain.HasRemoteMutationIntent(run.Metadata, required) {
			writeError(w, http.StatusForbidden, errors.New("run is not authorized for this remote mutation"))
			return bisqueRequestAuthority{}, false
		}
	}

	sessionID := strings.TrimSpace(r.Header.Get("X-Ultra-Bisque-Session-Id"))
	if sessionID == "" && deps.BisqueCredentials != nil {
		resolvedID, _, ok := deps.BisqueCredentials.ResolveLinkedSessionForUser(r.Context(), principal.UserID, principal.OrgID)
		if ok {
			sessionID = resolvedID
		}
	}
	if deps.BisqueCredentials == nil || !bisqueSessionMatchesRunBinding(run, sessionID, deps.bisqueRootURL()) {
		writeError(w, http.StatusUnauthorized, errors.New("run-bound BisQue account required"))
		return bisqueRequestAuthority{}, false
	}
	ownerUserID, ownerOrgID, known, err := deps.BisqueCredentials.OwnerPrincipal(r.Context(), sessionID)
	if err != nil || !known || ownerUserID != principal.UserID || ownerOrgID != principal.OrgID {
		writeError(w, http.StatusUnauthorized, errors.New("run-bound BisQue account required"))
		return bisqueRequestAuthority{}, false
	}
	credentials, found, err := deps.BisqueCredentials.GetWithContext(r.Context(), sessionID)
	if err != nil || !found || strings.TrimSpace(credentials.Username) == "" || strings.TrimSpace(credentials.Password) == "" {
		writeError(w, http.StatusUnauthorized, errors.New("run-bound BisQue account required"))
		return bisqueRequestAuthority{}, false
	}
	return bisqueRequestAuthority{
		Worker:      true,
		Run:         run,
		Principal:   principal,
		SessionID:   sessionID,
		Credentials: credentials,
	}, true
}

func workerRunAllowsBisqueResourceRecord(run domain.RunRecord, resource resourceRecord) bool {
	return workerRunAllowsBisqueResourceBinding(run, resource.FileID, resource.Metadata)
}

func workerRunAllowsBisqueResourceBinding(run domain.RunRecord, id string, metadata domain.JSONMap) bool {
	resourceID := strings.TrimSpace(id)
	if resourceID == "" {
		return false
	}
	for _, selected := range metadataStringValues(run.Metadata["file_ids"]) {
		if strings.TrimSpace(selected) == resourceID {
			return true
		}
	}
	sourceRunID, _ := safeMetadataString(metadata["source_run_id"], 512)
	sourceAuthority, _ := safeMetadataString(metadata["source_authority"], 128)
	return sourceAuthority == "trusted_worker_run" && sourceRunID == run.RunID
}

func workerRunAllowsBisqueArtifact(run domain.RunRecord, artifact domain.ArtifactRecord) bool {
	if strings.TrimSpace(artifact.ArtifactID) == "" {
		return false
	}
	if artifact.RunID == run.RunID {
		return true
	}
	for _, descriptor := range metadataJSONMaps(run.Metadata["resource_descriptors"]) {
		artifactID, _ := safeMetadataString(descriptor["artifact_id"], 512)
		if artifactID == artifact.ArtifactID {
			return true
		}
	}
	return false
}

func metadataStringValues(value any) []string {
	values := []string{}
	switch typed := value.(type) {
	case []string:
		values = append(values, typed...)
	case []any:
		for _, item := range typed {
			if text, ok := item.(string); ok {
				values = append(values, text)
			}
		}
	}
	return values
}

func metadataJSONMaps(value any) []domain.JSONMap {
	values := []domain.JSONMap{}
	switch typed := value.(type) {
	case []domain.JSONMap:
		for _, item := range typed {
			values = append(values, item)
		}
	case []any:
		for _, item := range typed {
			if mapped, ok := jsonMapValue(item); ok {
				values = append(values, mapped)
			}
		}
	}
	return values
}
