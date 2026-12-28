package resources

import (
	"fmt"
	"net/url"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

const (
	// BundlesDir holds the folders that are one resource each, such as an OME-Zarr image: bundles/<id>/<name>.
	BundlesDir = "bundles"
	// TreeManifestPath is where such a folder lists its files, with their sizes and digests.
	TreeManifestPath = ".ultra/tree-manifest.json"
)

// SourcePath resolves only storage owned by the configured
// upload root. A configured external locator is authoritative data that this
// process cannot prove it deleted, so retention must preserve the catalog
// tombstone instead of purging the row and allowing stale publishers to run.
func SourcePath(root string, resource domain.ResourceRecord) (string, error) {
	storageURI := strings.TrimSpace(resource.StorageURI)
	if storageURI != "" {
		parsed, err := url.Parse(storageURI)
		if err != nil || parsed.Scheme != "file" || parsed.Host != "" || parsed.Path == "" {
			return "", fmt.Errorf("resource storage URI is not managed by the upload root")
		}
		if relative, ok := relativePath(root, parsed.Path); ok {
			return relative, nil
		}
		return "", fmt.Errorf("resource storage URI is outside the upload root")
	}
	storagePath := strings.TrimSpace(resource.StoragePath)
	if storagePath == "" {
		return "", fmt.Errorf("resource has no managed source locator")
	}
	var candidate string
	if filepath.IsAbs(storagePath) {
		candidate = filepath.Clean(storagePath)
	} else {
		clean := filepath.Clean(storagePath)
		if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return "", fmt.Errorf("resource storage path escapes the upload root")
		}
		candidate = filepath.Join(root, clean)
	}
	if relative, ok := relativePath(root, candidate); ok {
		return relative, nil
	}
	return "", fmt.Errorf("resource storage path is outside the upload root")
}

// relativePath is path as seen from root, if it lies below it.
func relativePath(root string, path string) (string, bool) {
	relative, err := filepath.Rel(filepath.Clean(root), filepath.Clean(path))
	return relative, err == nil && relative != "." && filepath.IsLocal(relative)
}

// PathIsUnderRoot reports whether candidate is root or lies below it.
func PathIsUnderRoot(root string, candidate string) bool {
	rel, err := filepath.Rel(root, candidate)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

// SafePathToken turns an identifier into a single path component: letters, digits, dots, dashes and underscores.
func SafePathToken(value string) string {
	var builder strings.Builder
	for _, char := range strings.TrimSpace(value) {
		switch {
		case unicode.IsLetter(char), unicode.IsDigit(char), char == '.', char == '_', char == '-':
			builder.WriteRune(char)
		default:
			builder.WriteRune('_')
		}
	}
	return strings.Trim(builder.String(), ".")
}
