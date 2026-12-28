package httpapi

import (
	"errors"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/go-chi/chi/v5"
)

type runArtifactsResponse struct {
	RunID     string                  `json:"run_id"`
	Count     int                     `json:"count"`
	Artifacts []domain.ArtifactRecord `json:"artifacts"`
}

type artifactResponse struct {
	Artifact domain.ArtifactRecord `json:"artifact"`
}

func (deps ServerDeps) handleListRunArtifacts(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	principal := principalFromRequest(r)
	artifacts, err := deps.Store.ListRunArtifactsForUser(r.Context(), runID, principal.UserID, clampLimit(parseLimit(r, 500), 1000))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, runArtifactsResponse{RunID: runID, Count: len(artifacts), Artifacts: artifacts})
}

func (deps ServerDeps) handleGetArtifact(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	artifact, err := deps.Store.GetArtifactForUser(r.Context(), chi.URLParam(r, "artifact_id"), principal.UserID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, artifactResponse{Artifact: artifact})
}

func (deps ServerDeps) handleDownloadRunArtifactByPath(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	if strings.TrimSpace(deps.ArtifactRoot) == "" {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "artifact root is not configured"})
		return
	}
	runID := chi.URLParam(r, "run_id")
	principal := principalFromRequest(r)
	path := strings.TrimSpace(r.URL.Query().Get("path"))
	if path == "" {
		writeError(w, http.StatusBadRequest, errors.New("path query parameter is required"))
		return
	}
	artifacts, err := deps.Store.ListRunArtifactsForUser(r.Context(), runID, principal.UserID, 5000)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	for _, artifact := range artifacts {
		if artifactPathMatches(artifact, path) {
			deps.serveArtifactRecord(w, r, artifact)
			return
		}
	}
	writeError(w, http.StatusNotFound, errors.New("artifact path was not found for run"))
}

func (deps ServerDeps) handleDownloadArtifact(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	if strings.TrimSpace(deps.ArtifactRoot) == "" {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "artifact root is not configured"})
		return
	}
	principal := principalFromRequest(r)
	artifact, err := deps.Store.GetArtifactForUser(r.Context(), chi.URLParam(r, "artifact_id"), principal.UserID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	deps.serveArtifactRecord(w, r, artifact)
}

func artifactPathMatches(artifact domain.ArtifactRecord, raw string) bool {
	clean := strings.TrimSpace(raw)
	if clean == "" {
		return false
	}
	candidates := []string{
		artifact.ArtifactID,
		artifact.Path,
		artifact.SourcePath,
		artifact.PreviewPath,
		fileStoragePath(artifact.StorageURI),
	}
	for _, candidate := range candidates {
		candidate = strings.TrimSpace(candidate)
		if candidate == "" {
			continue
		}
		if candidate == clean || filepath.Clean(candidate) == filepath.Clean(clean) {
			return true
		}
	}
	return false
}
