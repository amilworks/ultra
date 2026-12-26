package resources

import (
	"net/url"
	"path/filepath"
	"strings"
	"unicode"
)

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
