package httpapi

import (
	"context"
	"errors"
	"fmt"
	"mime"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type resourceRecord struct {
	FileID               string                      `json:"file_id"`
	OriginalName         string                      `json:"original_name"`
	ContentType          string                      `json:"content_type,omitempty"`
	SizeBytes            int64                       `json:"size_bytes"`
	SHA256               string                      `json:"sha256"`
	CreatedAt            string                      `json:"created_at"`
	Status               string                      `json:"status"`
	SourceType           string                      `json:"source_type"`
	ResourceKind         string                      `json:"resource_kind"`
	SourceURI            string                      `json:"source_uri,omitempty"`
	ProjectID            string                      `json:"project_id,omitempty"`
	HasThumbnail         bool                        `json:"has_thumbnail"`
	ThumbnailURL         string                      `json:"thumbnail_url,omitempty"`
	ThumbnailInteraction string                      `json:"thumbnail_interaction,omitempty"`
	PreviewURL           string                      `json:"preview_url,omitempty"`
	CacheReady           bool                        `json:"cache_ready"`
	StagedLocally        bool                        `json:"staged_locally"`
	Principal            principalRecord             `json:"principal,omitempty"`
	Tags                 []string                    `json:"tags,omitempty"`
	Metadata             domain.JSONMap              `json:"metadata,omitempty"`
	ShareSummary         domain.ResourceShareSummary `json:"share_summary,omitempty"`
}

type principalRecord struct {
	UserID string `json:"user_id,omitempty"`
	OrgID  string `json:"org_id,omitempty"`
	Role   string `json:"role,omitempty"`
}

type resourcesResponse struct {
	Count     int              `json:"count"`
	Resources []resourceRecord `json:"resources"`
}

type resourceResponse struct {
	Resource resourceRecord `json:"resource"`
}

type bulkLifecycleResourcesRequest struct {
	ResourceIDs []string `json:"resource_ids"`
}

type bulkLifecycleResourcesResponse struct {
	Count     int                          `json:"count"`
	Resources []resourceRecord             `json:"resources"`
	Events    []domain.ResourceEventRecord `json:"events"`
}

func parseResourceLifecycleStatus(r *http.Request) (string, error) {
	status := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("status")))
	switch status {
	case "", "active":
		return "active", nil
	case "deleted":
		return "deleted", nil
	default:
		return "", errors.New("status must be active or deleted")
	}
}

func (deps ServerDeps) handleListResources(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	status, err := parseResourceLifecycleStatus(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	descriptors, err := parseResourceDescriptorFilters(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	metadataFilters, err := parseResourceMetadataFilters(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	createdAfter, createdBefore, err := parseResourceCreatedRange(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	principal := principalFromRequest(r)
	page, err := deps.Store.ListResourcesForUser(r.Context(), domain.ResourceListInput{
		UserID:          principal.UserID,
		OrgID:           principal.OrgID,
		Query:           strings.TrimSpace(r.URL.Query().Get("q")),
		Kind:            strings.ToLower(strings.TrimSpace(r.URL.Query().Get("kind"))),
		Source:          strings.ToLower(strings.TrimSpace(r.URL.Query().Get("source"))),
		ProjectID:       strings.TrimSpace(r.URL.Query().Get("project_id")),
		Sharing:         strings.ToLower(strings.TrimSpace(r.URL.Query().Get("sharing"))),
		Tags:            parseResourceTagFilters(r),
		Descriptors:     descriptors,
		MetadataFilters: metadataFilters,
		CreatedAfter:    createdAfter,
		CreatedBefore:   createdBefore,
		Status:          status,
		Offset:          parseOffset(r),
		Limit:           clampLimit(parseLimit(r, 200), 1000),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	records := make([]resourceRecord, 0, len(page.Resources))
	for _, resource := range page.Resources {
		records = append(records, deps.resourceRecordFromCatalog(root, resource))
	}
	writeJSON(w, http.StatusOK, resourcesResponse{Count: page.TotalCount, Resources: records})
}

func parseResourceTagFilters(r *http.Request) []string {
	values := append([]string(nil), r.URL.Query()["tag"]...)
	for _, value := range r.URL.Query()["tags"] {
		for _, part := range strings.Split(value, ",") {
			values = append(values, part)
		}
	}
	return uniqueTrimmedStringValues(values)
}

func parseResourceDescriptorFilters(r *http.Request) ([]string, error) {
	values := append([]string(nil), r.URL.Query()["descriptor"]...)
	for _, value := range r.URL.Query()["descriptors"] {
		for _, part := range strings.Split(value, ",") {
			values = append(values, part)
		}
	}
	descriptors := uniqueTrimmedStringValues(values)
	if len(descriptors) > store.MaxSearchPredicates {
		return nil, fmt.Errorf("a search can have at most %d descriptors", store.MaxSearchPredicates)
	}
	return descriptors, nil
}

func parseResourceMetadataFilters(r *http.Request) ([]domain.ResourceMetadataFilter, error) {
	values := append([]string(nil), r.URL.Query()["metadata_filter"]...)
	if len(values) == 0 {
		return nil, nil
	}
	if len(values) > store.MaxSearchPredicates {
		return nil, fmt.Errorf("a search can have at most %d metadata filters", store.MaxSearchPredicates)
	}
	filters := make([]domain.ResourceMetadataFilter, 0, len(values))
	for _, raw := range values {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		parts := strings.SplitN(raw, ":", 3)
		if len(parts) != 3 {
			return nil, fmt.Errorf("metadata_filter %q must use path:op:value", raw)
		}
		path := strings.TrimSpace(parts[0])
		operator := strings.ToLower(strings.TrimSpace(parts[1]))
		value := strings.TrimSpace(parts[2])
		if err := validateResourceMetadataFilter(path, operator, value); err != nil {
			return nil, err
		}
		filters = append(filters, domain.ResourceMetadataFilter{
			Path:     path,
			Operator: operator,
			Value:    value,
		})
	}
	return filters, nil
}

func parseResourceCreatedRange(r *http.Request) (time.Time, time.Time, error) {
	createdAfter, err := parseResourceCreatedBound(r.URL.Query().Get("created_after"), false)
	if err != nil {
		return time.Time{}, time.Time{}, err
	}
	createdBefore, err := parseResourceCreatedBound(r.URL.Query().Get("created_before"), true)
	if err != nil {
		return time.Time{}, time.Time{}, err
	}
	return createdAfter, createdBefore, nil
}

func parseResourceCreatedBound(value string, endOfDay bool) (time.Time, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return time.Time{}, nil
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if ts, err := time.Parse(layout, value); err == nil {
			return ts.UTC(), nil
		}
	}
	ts, err := time.Parse("2006-01-02", value)
	if err != nil {
		return time.Time{}, fmt.Errorf("created date %q must be RFC3339 or YYYY-MM-DD", value)
	}
	if endOfDay {
		ts = ts.AddDate(0, 0, 1).Add(-time.Nanosecond)
	}
	return ts.UTC(), nil
}

func validateResourceMetadataFilter(path string, operator string, value string) error {
	if path == "" {
		return errors.New("metadata_filter path is required")
	}
	for _, part := range strings.Split(path, ".") {
		if strings.TrimSpace(part) == "" {
			return fmt.Errorf("metadata_filter path %q is invalid", path)
		}
	}
	switch operator {
	case "eq", "contains", "exists":
	case "lt", "lte", "gt", "gte":
		if _, err := strconv.ParseFloat(value, 64); err != nil {
			return fmt.Errorf("metadata_filter %s requires a numeric value", operator)
		}
	default:
		return fmt.Errorf("metadata_filter operator %q is unsupported", operator)
	}
	if operator != "exists" && value == "" {
		return errors.New("metadata_filter value is required")
	}
	return nil
}

func resourceOwnedByPrincipal(resource domain.ResourceRecord, principal requestPrincipal) bool {
	if strings.TrimSpace(resource.OwnerUserID) != strings.TrimSpace(principal.UserID) {
		return false
	}
	ownerOrg := strings.TrimSpace(resource.OwnerOrgID)
	return ownerOrg == "" || ownerOrg == strings.TrimSpace(principal.OrgID)
}

func (deps ServerDeps) handleGetResource(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	record, _, err := deps.findUploadResourceForRequest(r.Context(), root, principalFromRequest(r), chi.URLParam(r, "file_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceResponse{Resource: record})
}

func (deps ServerDeps) handleDownloadResource(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	principal := principalFromRequest(r)
	resource, err := deps.Store.GetResourceForUser(r.Context(), chi.URLParam(r, "file_id"), principal.UserID, principal.OrgID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	path, err := resolveCatalogResourcePath(root, resource)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	file, info, err := openLibraryFile(path)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	defer file.Close()
	name := firstNonEmpty(strings.TrimSpace(resource.OriginalName), resource.ResourceID)
	w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	serveFile(w, r, file, info, name, resource.ContentType)
}

func (deps ServerDeps) handleDeleteResource(w http.ResponseWriter, r *http.Request) {
	fileID := chi.URLParam(r, "file_id")
	if _, ok := deps.setFileStatus(w, r, []string{fileID}, domain.ResourceStatusDeleted, ""); ok {
		writeJSON(w, http.StatusOK, map[string]any{"deleted": true, "soft_deleted": true, "file_id": fileID})
	}
}

func (deps ServerDeps) handleRestoreResource(w http.ResponseWriter, r *http.Request) {
	if change, ok := deps.setFileStatus(w, r, []string{chi.URLParam(r, "file_id")}, domain.ResourceStatusActive, ""); ok {
		writeJSON(w, http.StatusOK, resourceResponse{Resource: change.Resources[0]})
	}
}

// fileStatusTimeout bounds one request that deletes or restores files. What it has done by then stays, and the caller
// is asked to repeat it.
const fileStatusTimeout = 30 * time.Second

func (deps ServerDeps) handleBulkDeleteResources(w http.ResponseWriter, r *http.Request) {
	var request bulkLifecycleResourcesRequest
	if !decodeJSON(w, r, &request) {
		return
	}
	if change, ok := deps.setFileStatus(w, r, request.ResourceIDs, domain.ResourceStatusDeleted, "resources_bulk_delete"); ok {
		writeJSON(w, http.StatusOK, change)
	}
}

func (deps ServerDeps) handleBulkRestoreResources(w http.ResponseWriter, r *http.Request) {
	var request bulkLifecycleResourcesRequest
	if !decodeJSON(w, r, &request) {
		return
	}
	if change, ok := deps.setFileStatus(w, r, request.ResourceIDs, domain.ResourceStatusActive, "resources_bulk_restore"); ok {
		writeJSON(w, http.StatusOK, change)
	}
}

// setFileStatus deletes files of the caller or restores them, or answers why it cannot.
func (deps ServerDeps) setFileStatus(w http.ResponseWriter, r *http.Request, fileIDs []string, status, source string) (bulkLifecycleResourcesResponse, bool) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return bulkLifecycleResourcesResponse{}, false
	}
	ctx, cancel := context.WithTimeout(r.Context(), fileStatusTimeout)
	defer cancel()
	change, err := deps.resources.SetStatus(ctx, resources.Owner(principalFromRequest(r)), fileIDs, status, source)
	if errors.Is(err, context.DeadlineExceeded) {
		err = resources.ErrBusy
	}
	if err != nil {
		writeStoreError(w, err)
		return bulkLifecycleResourcesResponse{}, false
	}
	records := make([]resourceRecord, 0, len(change.Resources))
	for _, file := range change.Resources {
		records = append(records, deps.resourceRecordFromCatalog(root, file))
	}
	return bulkLifecycleResourcesResponse{Count: len(records), Resources: records, Events: change.Events}, true
}

func resourceNeedsPreview(resource domain.ResourceRecord) bool {
	contentType := strings.ToLower(strings.TrimSpace(resource.ContentType))
	if strings.HasPrefix(contentType, "image/") {
		return true
	}
	kind := strings.ToLower(strings.TrimSpace(resource.ResourceKind))
	if kind == "image" {
		return true
	}
	name := strings.ToLower(strings.TrimSpace(resource.OriginalName))
	return strings.HasSuffix(name, ".png") ||
		strings.HasSuffix(name, ".jpg") ||
		strings.HasSuffix(name, ".jpeg") ||
		strings.HasSuffix(name, ".gif") ||
		strings.HasSuffix(name, ".tif") ||
		strings.HasSuffix(name, ".tiff")
}

func validatePreviewSource(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	if _, _, err := openUploadImage(file, 0); err != nil {
		return fmt.Errorf("image preview source could not be decoded: %w", err)
	}
	return nil
}

func resourceKindForContent(originalName string, contentType string) string {
	kind, _ := uploadContent(originalName, contentType)
	return kind
}
