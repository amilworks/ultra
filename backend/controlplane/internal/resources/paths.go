package resources

import (
	"net/url"
	"path/filepath"
	"strings"
	"unicode"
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
