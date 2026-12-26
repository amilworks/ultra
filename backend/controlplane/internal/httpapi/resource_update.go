package httpapi

import (
	"errors"
	"net/http"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/scene3d"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type patchResourceRequest struct {
	OriginalName string         `json:"original_name"`
	Metadata     domain.JSONMap `json:"metadata"`
}

// handlePatchResource changes the name and the metadata of a file. Two entries of the metadata, the calibrations of the
// viewers, are checked against the file before.
func (deps ServerDeps) handlePatchResource(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	var req patchResourceRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if len(req.Metadata) == 0 && strings.TrimSpace(req.OriginalName) == "" {
		writeError(w, http.StatusBadRequest, errors.New("resource name or metadata patch is required"))
		return
	}
	principal := principalFromRequest(r)
	resource, err := deps.Store.GetResourceForUser(r.Context(), chi.URLParam(r, "file_id"), principal.UserID, principal.OrgID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if !resourceOwnedByPrincipal(resource, principal) {
		writeStoreError(w, store.ErrNotFound)
		return
	}
	update := domain.UpdateResourceInput{
		ResourceID: resource.ResourceID, UserID: principal.UserID, OrgID: principal.OrgID,
		OriginalName: req.OriginalName, Patch: req.Metadata, Source: "resource_patch", UpdatedAt: domain.Now(),
	}
	if !deps.checkViewerCalibration(w, r, root, resource, &update) || !deps.checkScene3dCalibration(w, root, resource, &update) {
		return
	}
	updated, err := deps.Store.UpdateResourceForUser(r.Context(), update)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resourceResponse{Resource: deps.resourceRecordFromCatalog(root, updated)})
}

// checkViewerCalibration completes an update that calibrates the mask of an image, or answers why it cannot be done.
func (deps ServerDeps) checkViewerCalibration(w http.ResponseWriter, r *http.Request, root string, resource domain.ResourceRecord, update *domain.UpdateResourceInput) bool {
	const key = "ultra_viewer_calibration_v1"
	calibration, ok := update.Patch[key]
	if !ok {
		return true
	}
	path, err := resolveCatalogResourcePath(root, resource)
	if err != nil {
		writeStoreError(w, err)
		return false
	}
	info, timeCount, channelCount, _, err := deps.sourceImageServiceViewerInfo(r.Context(), path)
	if err != nil {
		writeImageSourceAuthorityError(w, r, err)
		return false
	}
	sanitizeScalarMaskCapability(info, deps.resourceRecordFromCatalog(root, resource))
	if _, capable := jsonObject(info["scalar_mask_capability"]); !capable {
		writeError(w, http.StatusUnprocessableEntity, errors.New("mask calibration is unsupported for this source"))
		return false
	}
	checked, revisions, err := validateViewerCalibrationMetadata(calibration, resource.SHA256, timeCount, channelCount, capabilityDtype(info))
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return false
	}
	update.Patch[key] = checked
	update.ExpectedSourceSHA256 = resource.SHA256
	update.SelectionExpectedRevisions = revisions
	return true
}

// checkScene3dCalibration completes an update that sets the scale and the axes of a scene, or answers why it cannot be done.
func (deps ServerDeps) checkScene3dCalibration(w http.ResponseWriter, root string, resource domain.ResourceRecord, update *domain.UpdateResourceInput) bool {
	const key = "ultra_scene3d_calibration_v1"
	calibration, ok := update.Patch[key]
	if !ok {
		return true
	}
	path, err := resolveCatalogResourcePath(root, resource)
	if err != nil {
		writeStoreError(w, err)
		return false
	}
	record := deps.resourceRecordFromCatalog(root, resource)
	if info, isScene := scene3d.Peek(record.OriginalName, path); !isScene || !scene3dCanDerive(record, info) {
		writeError(w, http.StatusUnprocessableEntity, errors.New("3D scene calibration is unsupported for this source"))
		return false
	}
	checked, revision, err := validateScene3dCalibrationMetadata(calibration, resource.SHA256)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return false
	}
	update.Patch[key] = checked
	update.ExpectedSourceSHA256 = resource.SHA256
	update.Scene3dExpectedRevision = &revision
	return true
}
