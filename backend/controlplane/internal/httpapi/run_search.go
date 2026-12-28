package httpapi

import (
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type episodicSearchRequest struct {
	Query     string `json:"query"`
	SinceDays int    `json:"since_days,omitempty"`
	Limit     int    `json:"limit,omitempty"`
}

type episodicSearchResponse struct {
	Hits []domain.RunHistoryHit `json:"hits"`
}

// runResourceHit is one resource surfaced to a Deep Agents run. It is a
// model-safe projection of domain.ResourceRecord: it deliberately omits host
// filesystem paths (StorageURI/StoragePath) so the agent only ever sees the
// resource id, name, and metadata — never where the file lives on disk.
type runResourceHit struct {
	ResourceID   string         `json:"resource_id"`
	OriginalName string         `json:"original_name"`
	ContentType  string         `json:"content_type,omitempty"`
	ResourceKind string         `json:"resource_kind,omitempty"`
	SourceType   string         `json:"source_type,omitempty"`
	SizeBytes    int64          `json:"size_bytes,omitempty"`
	SHA256       string         `json:"sha256,omitempty"`
	ProjectID    string         `json:"project_id,omitempty"`
	Status       string         `json:"status,omitempty"`
	Tags         []string       `json:"tags,omitempty"`
	Metadata     domain.JSONMap `json:"metadata,omitempty"`
	TreeIdentity domain.JSONMap `json:"tree_identity,omitempty"`
	SensorFormat domain.JSONMap `json:"sensor_format,omitempty"`
	CreatedAt    *time.Time     `json:"created_at,omitempty"`
	// LensURL opens this exact resource in the in-app Lens viewer. The agent
	// copies it verbatim as the link of the file name; it is never a
	// filesystem locator and the worker must not resolve it as one.
	LensURL string `json:"lens_url,omitempty"`
}

func runResourceHitFromRecord(resource domain.ResourceRecord, publicURL string) runResourceHit {
	hit := runResourceHit{
		ResourceID:   resource.ResourceID,
		OriginalName: resource.OriginalName,
		ContentType:  resource.ContentType,
		ResourceKind: resource.ResourceKind,
		SourceType:   resource.SourceType,
		SizeBytes:    resource.SizeBytes,
		SHA256:       resource.SHA256,
		ProjectID:    resource.ProjectID,
		Status:       resource.Status,
		Tags:         resource.Tags,
		Metadata:     projectRunResourceMetadata(resource.Metadata),
		TreeIdentity: projectCatalogTreeIdentity(resource),
		SensorFormat: projectCatalogSensorFormat(resource),
		LensURL:      lensURLForResource(publicURL, resource.ResourceID),
	}
	if !resource.CreatedAt.IsZero() {
		created := resource.CreatedAt
		hit.CreatedAt = &created
	}
	return hit
}

type runResourceSearchRequest struct {
	Query  string   `json:"query"`
	Kind   string   `json:"kind,omitempty"`
	Source string   `json:"source,omitempty"`
	Tags   []string `json:"tags,omitempty"`
	Limit  int      `json:"limit,omitempty"`
}

type runResourceSearchResponse struct {
	Resources  []runResourceHit `json:"resources"`
	TotalCount int              `json:"total_count"`
}

type runResourceResolveRequest struct {
	ResourceIDs []string `json:"resource_ids"`
}

type runResourceResolveResponse struct {
	Resources []runResourceHit `json:"resources"`
	Missing   []string         `json:"missing"`
}

// handleEpisodicSearch powers episodic memory: the Deep Agents worker (run-anchored
// worker token) asks for the run owner's own past conversations. The owner is
// resolved server-side from the run, so one user can never read another's history.
func (deps ServerDeps) handleEpisodicSearch(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := strings.TrimSpace(chi.URLParam(r, "run_id"))
	run, resolved := deps.runForWorkerOrUser(w, r, runID)
	if !resolved {
		return
	}
	var req episodicSearchRequest
	if !decodeOptionalJSON(w, r, &req) { // no body: a search by recency only
		return
	}
	opts := domain.RunHistorySearchOptions{
		Query:        strings.TrimSpace(req.Query),
		Limit:        req.Limit,
		ExcludeRunID: run.RunID,
	}
	if req.SinceDays > 0 {
		since := domain.Now().AddDate(0, 0, -req.SinceDays)
		opts.Since = &since
	}
	hits, err := deps.Store.SearchRunHistoryForUser(r.Context(), run.UserID, opts)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if hits == nil {
		hits = []domain.RunHistoryHit{}
	}
	writeJSON(w, http.StatusOK, episodicSearchResponse{Hits: hits})
}

// handleRunResourceSearch lets a Deep Agents run discover the run owner's
// Resources library so the agent can pull a prior dataset/image into its
// workspace and analyze it. The run OWNER is resolved server-side from the run
// (run-anchored worker token) and is the access boundary: the agent sees exactly
// the owner's READABLE catalog — the owner's own resources PLUS any shared with
// them or their org via active share grants, the SAME set the owner sees in
// their Resources page — and never another user's PRIVATE (un-shared) resources.
// The agent acts as the owner, so this is the owner's own access, not a
// cross-tenant escalation. The org from the trusted worker header only narrows
// within that readable set; it can never widen access across owners.
func (deps ServerDeps) handleRunResourceSearch(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := strings.TrimSpace(chi.URLParam(r, "run_id"))
	run, resolved := deps.runForWorkerOrUser(w, r, runID)
	if !resolved {
		return
	}
	var req runResourceSearchRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 50
	}
	page, err := deps.Store.ListResourcesForUser(r.Context(), domain.ResourceListInput{
		UserID: run.UserID,
		OrgID:  trustedRunOrgID(run),
		Query:  strings.TrimSpace(req.Query),
		Kind:   strings.ToLower(strings.TrimSpace(req.Kind)),
		Source: strings.ToLower(strings.TrimSpace(req.Source)),
		Tags:   req.Tags,
		Status: "active",
		Limit:  clampLimit(limit, 200),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	hits := make([]runResourceHit, 0, len(page.Resources))
	for _, resource := range page.Resources {
		hits = append(hits, runResourceHitFromRecord(resource, deps.PublicURL))
	}
	writeJSON(w, http.StatusOK, runResourceSearchResponse{Resources: hits, TotalCount: page.TotalCount})
}

// handleRunResourceResolve verifies that each requested resource id is READABLE
// by the run owner (defense-in-depth before the worker copies a file into the
// sandbox) and returns its model-safe metadata. Readability is enforced via
// GetResourceForUser against the run-derived user id — the owner's own resources
// plus any shared with them — so the worker only ever stages files the owner can
// access. Ids the owner cannot read come back in "missing", never as an error
// that would leak existence.
func (deps ServerDeps) handleRunResourceResolve(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := strings.TrimSpace(chi.URLParam(r, "run_id"))
	run, resolved := deps.runForWorkerOrUser(w, r, runID)
	if !resolved {
		return
	}
	var req runResourceResolveRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	orgID := trustedRunOrgID(run)
	resources := []runResourceHit{}
	missing := []string{}
	seen := map[string]bool{}
	for _, raw := range req.ResourceIDs {
		id := strings.TrimSpace(raw)
		if id == "" || seen[id] {
			continue
		}
		seen[id] = true
		resource, err := deps.Store.GetResourceForUser(r.Context(), id, run.UserID, orgID)
		if errors.Is(err, store.ErrNotFound) {
			missing = append(missing, id)
			continue
		}
		if err != nil {
			writeStoreError(w, err)
			return
		}
		resources = append(resources, runResourceHitFromRecord(resource, deps.PublicURL))
	}
	writeJSON(w, http.StatusOK, runResourceResolveResponse{Resources: resources, Missing: missing})
}
