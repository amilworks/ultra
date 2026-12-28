package httpapi

import (
	"errors"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/go-chi/chi/v5"
)

type createResourceShareGrantRequest struct {
	GranteeUserID string         `json:"grantee_user_id"`
	GranteeOrgID  string         `json:"grantee_org_id"`
	Public        bool           `json:"public"`
	Role          string         `json:"role"`
	Metadata      domain.JSONMap `json:"metadata"`
}

func (request createResourceShareGrantRequest) grant() resources.Grant {
	return resources.Grant{
		UserID: request.GranteeUserID, OrgID: request.GranteeOrgID, Public: request.Public,
		Role: request.Role, Metadata: request.Metadata,
	}
}

type createResourceShareGrantsRequest struct {
	ResourceIDs []string `json:"resource_ids"`
	createResourceShareGrantRequest
}

type resourceShareGrantResponse struct {
	Grant domain.ResourceShareGrantRecord `json:"grant"`
}

type resourceShareGrantsCreateResponse struct {
	Count  int                               `json:"count"`
	Grants []domain.ResourceShareGrantRecord `json:"grants"`
}

type resourceCollectionShareGrantsCreateResponse struct {
	Count      int                               `json:"count"`
	Collection domain.ResourceCollectionRecord   `json:"collection"`
	Grants     []domain.ResourceShareGrantRecord `json:"grants"`
}

type resourceShareGrantsResponse struct {
	ResourceID string                            `json:"resource_id"`
	Count      int                               `json:"count"`
	Grants     []domain.ResourceShareGrantRecord `json:"grants"`
}

// handleListResourceCollectionShareGrants: owner-only view of a folder's
// collection-level grants — the "People with access" list for folders.
func (deps ServerDeps) handleListResourceCollectionShareGrants(w http.ResponseWriter, r *http.Request) {
	principal := principalFromRequest(r)
	collectionID := strings.TrimSpace(chi.URLParam(r, "collection_id"))
	if collectionID == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection id is required"))
		return
	}
	grants, err := deps.Store.ListResourceCollectionShareGrantsForCollection(r.Context(), collectionID, principal.UserID, principal.OrgID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"grants": grants})
}

func (deps ServerDeps) handleRevokeResourceCollectionShareGrant(w http.ResponseWriter, r *http.Request) {
	owner := resources.Owner(principalFromRequest(r))
	grant, err := deps.resources.RevokeFolder(r.Context(), owner, chi.URLParam(r, "collection_id"), chi.URLParam(r, "grant_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"grant": grant})
}

func (deps ServerDeps) handleCreateResourceCollectionShareGrants(w http.ResponseWriter, r *http.Request) {
	var request createResourceShareGrantRequest
	if !decodeJSON(w, r, &request) {
		return
	}
	owner := resources.Owner(principalFromRequest(r))
	folder, grants, err := deps.resources.ShareFolder(r.Context(), owner, chi.URLParam(r, "collection_id"), request.grant())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, resourceCollectionShareGrantsCreateResponse{
		Count: len(grants), Collection: folder, Grants: grants,
	})
}

// handleDownloadResourceCollection streams a zip of a collection's member
// resources. Best-effort per member: an unreadable member is skipped and
// counted in a trailing manifest entry rather than aborting a long stream
// (write errors to the client DO abort). Bundle resources (directory trees)
// are walked into the archive under their resource name; only regular files
// are copied, so symlinks can never pull bytes from outside the upload root.
// Direct members only — child folders are separate collections.
// shareTarget is one pickable grantee: a same-org person or the org itself.
type shareTarget struct {
	Kind          string `json:"kind"`
	GranteeUserID string `json:"grantee_user_id,omitempty"`
	GranteeOrgID  string `json:"grantee_org_id,omitempty"`
	Label         string `json:"label"`
	Detail        string `json:"detail,omitempty"`
}

// handleListShareTargets resolves who a user can share with: people in their
// own organization (never a deployment-wide directory) plus the organization
// itself as a single "everyone" target. This is what makes sharing reliable —
// grantees are picked from real principals instead of typed as free text,
// which silently matched nobody (principal ids are synthetic, not emails).
func (deps ServerDeps) handleListShareTargets(w http.ResponseWriter, r *http.Request) {
	principal := principalFromRequest(r)
	principalOrg := strings.TrimSpace(principal.OrgID)
	query := strings.TrimSpace(r.URL.Query().Get("q"))
	records, err := deps.Store.ListUsers(r.Context(), 500, query)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	targets := []shareTarget{}
	if principalOrg != "" && (query == "" || strings.Contains(strings.ToLower("everyone organization "+principalOrg), strings.ToLower(query))) {
		targets = append(targets, shareTarget{
			Kind:         "org",
			GranteeOrgID: principalOrg,
			Label:        "Everyone in your organization",
			Detail:       principalOrg,
		})
	}
	const maxPeople = 20
	people := 0
	for _, record := range records {
		if people >= maxPeople {
			break
		}
		if record.UserID == principal.UserID {
			continue
		}
		if principalOrg == "" || strings.TrimSpace(record.OrgID) != principalOrg {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(record.Status), "rejected") {
			continue
		}
		label := strings.TrimSpace(record.DisplayName)
		if label == "" {
			label = strings.TrimSpace(record.Email)
		}
		if label == "" {
			label = record.UserID
		}
		targets = append(targets, shareTarget{
			Kind:          "user",
			GranteeUserID: record.UserID,
			Label:         label,
			Detail:        strings.TrimSpace(record.Email),
		})
		people++
	}
	writeJSON(w, http.StatusOK, map[string]any{"targets": targets})
}

func (deps ServerDeps) handleCreateResourceShareGrant(w http.ResponseWriter, r *http.Request) {
	var request createResourceShareGrantRequest
	if !decodeJSON(w, r, &request) {
		return
	}
	owner := resources.Owner(principalFromRequest(r))
	grants, err := deps.resources.Share(r.Context(), owner, []string{chi.URLParam(r, "file_id")}, request.grant())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, resourceShareGrantResponse{Grant: grants[0]})
}

func (deps ServerDeps) handleCreateResourceShareGrants(w http.ResponseWriter, r *http.Request) {
	var request createResourceShareGrantsRequest
	if !decodeJSON(w, r, &request) {
		return
	}
	owner := resources.Owner(principalFromRequest(r))
	grants, err := deps.resources.Share(r.Context(), owner, request.ResourceIDs, request.grant())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, resourceShareGrantsCreateResponse{Count: len(grants), Grants: grants})
}

func (deps ServerDeps) handleListResourceShareGrants(w http.ResponseWriter, r *http.Request) {
	fileID := strings.TrimSpace(chi.URLParam(r, "file_id"))
	if fileID == "" {
		writeError(w, http.StatusBadRequest, errors.New("resource id is required"))
		return
	}
	principal := principalFromRequest(r)
	grants, err := deps.Store.ListResourceShareGrantsForResource(r.Context(), domain.ListResourceShareGrantsInput{
		ResourceID:  fileID,
		OwnerUserID: principal.UserID,
		OwnerOrgID:  principal.OrgID,
		Status:      strings.TrimSpace(r.URL.Query().Get("status")),
		Limit:       clampLimit(parseLimit(r, 200), 1000),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceShareGrantsResponse{ResourceID: fileID, Count: len(grants), Grants: grants})
}

func (deps ServerDeps) handleRevokeResourceShareGrant(w http.ResponseWriter, r *http.Request) {
	owner := resources.Owner(principalFromRequest(r))
	grant, err := deps.resources.Revoke(r.Context(), owner, chi.URLParam(r, "file_id"), chi.URLParam(r, "grant_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceShareGrantResponse{Grant: grant})
}
