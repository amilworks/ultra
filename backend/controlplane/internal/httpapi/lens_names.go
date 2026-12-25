package httpapi

import (
	"regexp"
	"strings"
)

// lensForeignPath is the beginning of a path on any system.
var lensForeignPath = regexp.MustCompile(`(?i)^(/|~/|\\\\|[A-Z]:[/\\]|file:)`)

// lensForeignName is the name that a file gives a picture or a channel. Some programs write the whole
// path of the file they read. Its folders are nobody's business, so only the last part of it is kept.
func lensForeignName(name string) string {
	name = strings.TrimSpace(name)
	if lensForeignPath.MatchString(name) {
		name = name[strings.LastIndexAny(name, `/\`)+1:]
	}
	return name
}
