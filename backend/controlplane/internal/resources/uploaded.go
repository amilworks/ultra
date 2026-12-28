package resources

import (
	"context"
	"os"
	"path/filepath"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// UploadIsStored reports whether all files of a completed upload are in their place. If so, there is no need to send them
// again. A folder counts also while it waits to become a resource.
func (s *Service) UploadIsStored(ctx context.Context, sessionID string) (bool, error) {
	files, err := s.store.ListUploadedFiles(ctx, sessionID)
	if err != nil || len(files) == 0 {
		return false, err
	}
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return false, err
	}
	defer root.Close()
	for _, file := range files {
		deleted := file.ResourceStatus != "" && file.ResourceStatus != domain.ResourceStatusActive
		if deleted || !s.stored(root, file) {
			return false, nil
		}
	}
	return true, nil
}

// damagedFiles returns those files of an upload that the catalog has, but whose content is missing or cut off: the names
// of the folders with their pieces, and the resources they became.
func (s *Service) damagedFiles(ctx context.Context, sessionID string) (map[string]string, error) {
	files, err := s.store.ListUploadedFiles(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	damaged := map[string]string{}
	for _, file := range files {
		if file.Status == "completed" && file.ResourceStatus == domain.ResourceStatusActive && !s.stored(root, file) {
			damaged[SafePathToken(file.FileToken)] = file.ResourceID
		}
	}
	return damaged, nil
}

// stored reports whether the content of a completed file is where it belongs, with all of its bytes.
func (s *Service) stored(root *os.Root, file domain.UploadedFile) bool {
	if file.Status != "completed" || !domain.IsCanonicalResourceID(file.ResourceID) {
		return false
	}
	folder := filepath.Join(BundlesDir, file.ResourceID)
	place, err := SourcePath(s.root, domain.ResourceRecord{StorageURI: file.StorageURI, StoragePath: file.StoragePath})
	if err != nil || PathIsUnderRoot(folder, place) { // the file belongs to a folder that is one resource, or becomes one
		if !filepath.IsLocal(file.RelativePath) {
			return false
		}
		place = filepath.Join(folder, file.RelativePath)
	}
	size, found := SizeOnDisk(root, place)
	// The manifest of a folder is written anew by the server.
	return found && (size == file.SizeBytes || strings.HasSuffix(place, "/"+TreeManifestPath))
}

// SizeOnDisk returns the size of a regular file below root, and whether there is one.
func SizeOnDisk(root *os.Root, place string) (int64, bool) {
	info, err := root.Lstat(place)
	if err != nil || !info.Mode().IsRegular() {
		return 0, false
	}
	return info.Size(), true
}
