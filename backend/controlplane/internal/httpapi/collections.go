package httpapi

import (
	"errors"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type createResourceCollectionRequest struct {
	Name               string         `json:"name"`
	Description        string         `json:"description"`
	CollectionType     string         `json:"collection_type"`
	ProjectID          string         `json:"project_id"`
	ParentCollectionID string         `json:"parent_collection_id"`
	Metadata           domain.JSONMap `json:"metadata"`
}

type patchResourceCollectionRequest struct {
	Name string `json:"name"`
}

type resourceCollectionResponse struct {
	Collection domain.ResourceCollectionRecord `json:"collection"`
}

type resourceCollectionsResponse struct {
	Count       int                               `json:"count"`
	Collections []domain.ResourceCollectionRecord `json:"collections"`
}

type addResourcesToCollectionRequest struct {
	ResourceIDs []string       `json:"resource_ids"`
	Metadata    domain.JSONMap `json:"metadata"`
}

type addResourcesToCollectionResponse struct {
	Collection  domain.ResourceCollectionRecord             `json:"collection"`
	AddedCount  int                                         `json:"added_count"`
	Memberships []domain.ResourceCollectionMembershipRecord `json:"memberships"`
}

type removeResourcesFromCollectionResponse struct {
	Collection   domain.ResourceCollectionRecord             `json:"collection"`
	RemovedCount int                                         `json:"removed_count"`
	Memberships  []domain.ResourceCollectionMembershipRecord `json:"memberships"`
}

func (deps ServerDeps) handleCreateResourceCollection(w http.ResponseWriter, r *http.Request) {
	var req createResourceCollectionRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection name is required"))
		return
	}
	collectionType, err := normalizeResourceCollectionType(req.CollectionType)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	principal := principalFromRequest(r)
	now := domain.Now()
	collection, err := deps.Store.CreateResourceCollection(r.Context(), domain.CreateResourceCollectionInput{
		OwnerUserID:        principal.UserID,
		OwnerOrgID:         principal.OrgID,
		OwnerRole:          principal.Role,
		ProjectID:          strings.TrimSpace(req.ProjectID),
		ParentCollectionID: strings.TrimSpace(req.ParentCollectionID),
		Name:               name,
		Description:        strings.TrimSpace(req.Description),
		CollectionType:     collectionType,
		Status:             "active",
		CreatedAt:          now,
		UpdatedAt:          now,
		Metadata:           mapOrEmptyJSON(req.Metadata),
	})
	switch {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, errors.New("parent collection not found"))
	case errors.Is(err, store.ErrParentNotFolder):
		writeError(w, http.StatusBadRequest, err)
	case err != nil:
		writeStoreError(w, err)
	default:
		writeJSON(w, http.StatusCreated, resourceCollectionResponse{Collection: collection})
	}
}

func (deps ServerDeps) handleListResourceCollections(w http.ResponseWriter, r *http.Request) {
	status, err := parseResourceLifecycleStatus(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	principal := principalFromRequest(r)
	page, err := deps.Store.ListResourceCollectionsForUser(r.Context(), domain.ResourceCollectionListInput{
		UserID:    principal.UserID,
		OrgID:     principal.OrgID,
		Query:     strings.TrimSpace(r.URL.Query().Get("q")),
		Type:      strings.ToLower(strings.TrimSpace(r.URL.Query().Get("collection_type"))),
		ProjectID: strings.TrimSpace(r.URL.Query().Get("project_id")),
		Status:    status,
		Limit:     clampLimit(parseLimit(r, 200), 1000),
		Offset:    parseOffset(r),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceCollectionsResponse{Count: page.TotalCount, Collections: page.Collections})
}

func (deps ServerDeps) handlePatchResourceCollection(w http.ResponseWriter, r *http.Request) {
	var req patchResourceCollectionRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection name is required"))
		return
	}
	collectionID := strings.TrimSpace(chi.URLParam(r, "collection_id"))
	if collectionID == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection id is required"))
		return
	}
	principal := principalFromRequest(r)
	collection, err := deps.Store.RenameResourceCollectionForUser(r.Context(), domain.RenameResourceCollectionInput{
		CollectionID: collectionID,
		UserID:       principal.UserID,
		OrgID:        principal.OrgID,
		Name:         name,
		UpdatedAt:    domain.Now(),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceCollectionResponse{Collection: collection})
}

func (deps ServerDeps) handleDeleteResourceCollection(w http.ResponseWriter, r *http.Request) {
	principal := principalFromRequest(r)
	collectionID := strings.TrimSpace(chi.URLParam(r, "collection_id"))
	if collectionID == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection id is required"))
		return
	}
	collection, err := deps.Store.SoftDeleteResourceCollectionForUser(r.Context(), collectionID, principal.UserID, principal.OrgID, domain.Now())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceCollectionResponse{Collection: collection})
}

func (deps ServerDeps) handleRestoreResourceCollection(w http.ResponseWriter, r *http.Request) {
	principal := principalFromRequest(r)
	collectionID := strings.TrimSpace(chi.URLParam(r, "collection_id"))
	if collectionID == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection id is required"))
		return
	}
	collection, err := deps.Store.RestoreResourceCollectionForUser(r.Context(), collectionID, principal.UserID, principal.OrgID, domain.Now())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceCollectionResponse{Collection: collection})
}

func (deps ServerDeps) handleAddResourcesToCollection(w http.ResponseWriter, r *http.Request) {
	var req addResourcesToCollectionRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	resourceIDs := uniqueTrimmedStringValues(req.ResourceIDs)
	if len(resourceIDs) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("resource_ids must include at least one resource"))
		return
	}
	principal := principalFromRequest(r)
	result, err := deps.Store.AddResourcesToCollection(r.Context(), domain.AddResourcesToCollectionInput{
		CollectionID:  chi.URLParam(r, "collection_id"),
		OwnerUserID:   principal.UserID,
		OwnerOrgID:    principal.OrgID,
		ResourceIDs:   resourceIDs,
		AddedByUserID: principal.UserID,
		AddedAt:       domain.Now(),
		Metadata:      mapOrEmptyJSON(req.Metadata),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, addResourcesToCollectionResponse{
		Collection:  result.Collection,
		AddedCount:  result.AddedCount,
		Memberships: result.Memberships,
	})
}

func (deps ServerDeps) handleRemoveResourceFromCollection(w http.ResponseWriter, r *http.Request) {
	collectionID := strings.TrimSpace(chi.URLParam(r, "collection_id"))
	resourceID := strings.TrimSpace(chi.URLParam(r, "file_id"))
	if collectionID == "" || resourceID == "" {
		writeError(w, http.StatusBadRequest, errors.New("collection id and resource id are required"))
		return
	}
	principal := principalFromRequest(r)
	result, err := deps.Store.RemoveResourcesFromCollection(r.Context(), domain.RemoveResourcesFromCollectionInput{
		CollectionID: collectionID,
		OwnerUserID:  principal.UserID,
		OwnerOrgID:   principal.OrgID,
		ResourceIDs:  []string{resourceID},
		RemovedAt:    domain.Now(),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, removeResourcesFromCollectionResponse{
		Collection:   result.Collection,
		RemovedCount: result.RemovedCount,
		Memberships:  result.Memberships,
	})
}

func (deps ServerDeps) handleListResourceCollectionResources(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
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
	page, err := deps.Store.ListResourcesForCollectionForUser(r.Context(), domain.ResourceCollectionResourceListInput{
		CollectionID:    chi.URLParam(r, "collection_id"),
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
		Limit:           clampLimit(parseLimit(r, 200), 1000),
		Offset:          parseOffset(r),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	records := make([]resourceRecord, 0, len(page.Resources))
	for _, resource := range page.Resources {
		records = append(records, deps.resourceRecordFromCatalog(root, resource))
	}
	writeJSON(w, http.StatusOK, resourcesResponse{Count: page.TotalCount, Resources: records})
}

func normalizeResourceCollectionType(value string) (string, error) {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "" {
		value = "collection"
	}
	switch value {
	case "collection", "folder", "dataset":
		return value, nil
	default:
		return "", errors.New("collection_type must be collection, folder, or dataset")
	}
}
