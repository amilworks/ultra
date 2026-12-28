package resources

import (
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// TreeManifestPath is where a folder that is one resource lists its files, with their sizes and digests.
const TreeManifestPath = ".ultra/tree-manifest.json"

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

// StorageURI is how the catalog names a file on disk.
func StorageURI(path string) string {
	return (&url.URL{Scheme: "file", Path: filepath.Clean(path)}).String()
}

// SafeFilename keeps of a name what is safe on disk and in an address: ASCII letters, digits, dots, dashes and
// underscores. The name never begins or ends with a dot.
func SafeFilename(value string) string {
	name := filepath.Base(strings.TrimSpace(value))
	if name == "." || name == "/" || name == "" {
		name = "upload.bin"
	}
	var builder strings.Builder
	for _, char := range name {
		switch {
		case char >= 'a' && char <= 'z':
			builder.WriteRune(char)
		case char >= 'A' && char <= 'Z':
			builder.WriteRune(char)
		case char >= '0' && char <= '9':
			builder.WriteRune(char)
		case char == '.' || char == '_' || char == '-':
			builder.WriteRune(char)
		default:
			builder.WriteRune('_')
		}
	}
	cleaned := strings.Trim(builder.String(), ".")
	if cleaned == "" {
		return "upload.bin"
	}
	return cleaned
}

// SafeID reports whether an ID can be used as a path component. It is deliberately
// stricter than the catalog: filepath's special "." and ".." components must never
// be accepted as literal IDs.
func SafeID(resourceID string) bool {
	return domain.IsCanonicalResourceID(resourceID) &&
		resourceID != "." &&
		resourceID != ".." &&
		filepath.Clean(resourceID) == resourceID &&
		filepath.Base(resourceID) == resourceID
}

func resourceBundleRelativeRoot(resourceID string) (string, error) {
	if !SafeID(resourceID) {
		return "", errors.New("unsafe resource bundle id")
	}
	bundleRoot := filepath.Join(BundlesDir, resourceID)
	if filepath.Dir(bundleRoot) != BundlesDir || filepath.Base(bundleRoot) != resourceID {
		return "", errors.New("resource bundle target is not an exact bundle child")
	}
	return bundleRoot, nil
}

func resourceStagingRelativeRoot(resourceID string) (string, error) {
	if !SafeID(resourceID) {
		return "", errors.New("unsafe resource staging id")
	}
	return filepath.Join(resourceStagingDir, resourceID), nil
}

func cleanRelativePath(path string) (string, error) {
	if path == "" || filepath.IsAbs(path) {
		return "", errors.New("path must be relative to the upload root")
	}
	clean := filepath.Clean(path)
	if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", errors.New("path escapes the upload root")
	}
	return clean, nil
}

func RelativePath(root, path string) (string, bool) {
	if !PathIsUnderRoot(root, path) {
		return "", false
	}
	rel, err := filepath.Rel(filepath.Clean(root), filepath.Clean(path))
	if err != nil {
		return "", false
	}
	rel, err = cleanRelativePath(rel)
	return rel, err == nil
}

// ValidateSourcePath rejects symlinked path components before a source
// is treated as storage owned by the upload root. Missing sources are allowed
// for idempotent retry after a prior cleanup removed bytes but failed before
// the catalog tombstone committed.
func ValidateSourcePath(root *os.Root, relative string, allowMissing bool) error {
	if relative == "" {
		return errors.New("resource has no managed source locator")
	}
	clean, err := cleanRelativePath(relative)
	if err != nil {
		return err
	}
	current := ""
	parts := strings.Split(clean, string(filepath.Separator))
	for index, part := range parts {
		current = filepath.Join(current, part)
		info, statErr := root.Lstat(current)
		if statErr != nil {
			if allowMissing && errors.Is(statErr, os.ErrNotExist) {
				return nil
			}
			return statErr
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("resource source component %q is a symlink", current)
		}
		if index < len(parts)-1 && !info.IsDir() {
			return fmt.Errorf("resource source component %q is not a directory", current)
		}
	}
	return nil
}

func SyncDirectory(root *os.Root) error {
	directory, err := root.Open(".")
	if err != nil {
		return err
	}
	defer directory.Close()
	return directory.Sync()
}

func syncRootChildDirectory(root *os.Root, name string) error {
	directory, err := root.Open(name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	defer directory.Close()
	return directory.Sync()
}
