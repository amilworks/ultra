package httpapi

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type resourceReconcileIssue struct {
	IssueType   string `json:"issue_type"`
	Severity    string `json:"severity"`
	ResourceID  string `json:"resource_id,omitempty"`
	Path        string `json:"path,omitempty"`
	Message     string `json:"message"`
	ExpectedSHA string `json:"expected_sha,omitempty"`
	ActualSHA   string `json:"actual_sha,omitempty"`
}

type resourceReconcileResponse struct {
	CheckedAt  string                   `json:"checked_at"`
	IssueCount int                      `json:"issue_count"`
	Summary    map[string]int           `json:"summary"`
	Issues     []resourceReconcileIssue `json:"issues"`
}

func (deps ServerDeps) handleAdminReconcileResources(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	const pageSize = 1000
	var resources []domain.ResourceRecord
	for after := ""; ; after = resources[len(resources)-1].ResourceID {
		page, err := deps.Store.ListResources(r.Context(), after, pageSize)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		resources = append(resources, page...)
		if len(page) < pageSize {
			break
		}
	}
	uploads, err := listUploadResourceEntriesWithDeps(deps, root)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	catalogByID := make(map[string]domain.ResourceRecord, len(resources))
	for _, resource := range resources {
		catalogByID[resource.ResourceID] = resource
	}
	uploadByID := make(map[string]uploadResourceEntry, len(uploads))
	for _, upload := range uploads {
		uploadByID[upload.FileID] = upload
	}
	issues := []resourceReconcileIssue{}
	addIssue := func(issue resourceReconcileIssue) {
		if issue.Severity == "" {
			issue.Severity = "warning"
		}
		issues = append(issues, issue)
	}
	for _, upload := range uploads {
		if _, ok := catalogByID[upload.FileID]; !ok {
			addIssue(resourceReconcileIssue{
				IssueType:  "missing_catalog_row",
				Severity:   "warning",
				ResourceID: upload.FileID,
				Path:       filepath.Base(upload.Path),
				Message:    "upload blob exists on NFS without a catalog row",
			})
		}
		if _, err := os.Stat(uploadMetadataPath(root, upload.FileID)); err != nil && errors.Is(err, os.ErrNotExist) {
			addIssue(resourceReconcileIssue{
				IssueType:  "missing_sidecar",
				Severity:   "warning",
				ResourceID: upload.FileID,
				Path:       filepath.Base(upload.Path),
				Message:    "upload blob is missing its legacy sidecar metadata",
			})
		}
	}
	for _, resource := range resources {
		if strings.TrimSpace(resource.Status) != "active" {
			continue
		}
		path, err := resolveCatalogResourcePath(root, resource)
		if err != nil {
			addIssue(resourceReconcileIssue{
				IssueType:  "missing_blob",
				Severity:   "error",
				ResourceID: resource.ResourceID,
				Path:       resource.StoragePath,
				Message:    "catalog row does not resolve to a blob under the upload root",
			})
			continue
		}
		info, err := os.Stat(path)
		if err != nil {
			addIssue(resourceReconcileIssue{
				IssueType:  "missing_blob",
				Severity:   "error",
				ResourceID: resource.ResourceID,
				Path:       filepath.Base(path),
				Message:    "catalog row points to a missing blob",
			})
			continue
		}
		// The checksum of a folder is that of the manifest that lists its files.
		hashedPath := path
		if info.IsDir() {
			hashedPath = filepath.Join(path, filepath.FromSlash(treeManifestPath))
		}
		if strings.TrimSpace(resource.SHA256) != "" {
			actualSHA := ""
			if upload, ok := uploadByID[resource.ResourceID]; ok && filepath.Clean(upload.Path) == filepath.Clean(path) {
				actualSHA = upload.SHA256
			}
			if actualSHA == "" {
				actualSHA, err = sha256File(hashedPath)
			}
			if err != nil {
				addIssue(resourceReconcileIssue{
					IssueType:  "checksum_unreadable",
					Severity:   "error",
					ResourceID: resource.ResourceID,
					Path:       filepath.Base(path),
					Message:    "blob could not be hashed",
				})
			} else if !strings.EqualFold(strings.TrimSpace(resource.SHA256), actualSHA) {
				addIssue(resourceReconcileIssue{
					IssueType:   "checksum_drift",
					Severity:    "error",
					ResourceID:  resource.ResourceID,
					Path:        filepath.Base(path),
					Message:     "blob checksum differs from catalog checksum",
					ExpectedSHA: resource.SHA256,
					ActualSHA:   actualSHA,
				})
			}
		}
		if !info.IsDir() && resourceNeedsPreview(resource) {
			if err := validatePreviewSource(path); err != nil {
				addIssue(resourceReconcileIssue{
					IssueType:  "failed_preview",
					Severity:   "warning",
					ResourceID: resource.ResourceID,
					Path:       filepath.Base(path),
					Message:    err.Error(),
				})
			}
		}
	}
	summary := make(map[string]int)
	for _, issue := range issues {
		summary[issue.IssueType]++
	}
	writeJSON(w, http.StatusOK, resourceReconcileResponse{
		CheckedAt:  domain.Now().Format(time.RFC3339Nano),
		IssueCount: len(issues),
		Summary:    summary,
		Issues:     issues,
	})
}
