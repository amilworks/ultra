package httpapi

import (
	"regexp"
	"strings"
)

var (
	// lensForeignPath is the beginning of a path on any system.
	lensForeignPath = regexp.MustCompile(`(?i)^(/|~/|\\\\|[A-Z]:[/\\]|file:)`)
	// lensCountedName only counts, as ":0:2" and "ch 2" do. Larger numbers are wavelengths.
	lensCountedName = regexp.MustCompile(`^(band|image|ch|c)?[ :_#-]*([01]?\d?\d([ :_#-]+|$))*$`)
	// lensTableName is that of a look-up table, which several stains may have in common.
	lensTableName = regexp.MustCompile(`^(red|green|blue|cyan|magenta|yellow|grays?|grey|white)(--|$)`)
)

// lensForeignName is the name that a file gives a picture or a channel. Some programs write the whole
// path of the file they read. Its folders are nobody's business, so only the last part of it is kept.
func lensForeignName(name string) string {
	name = strings.TrimSpace(name)
	if lensForeignPath.MatchString(name) {
		name = name[strings.LastIndexAny(name, `/\`)+1:]
	}
	return name
}

// areRedGreenAndBlue reports whether nothing in the names of three channels speaks against a colour picture:
// they only count, or are those of its colours, or all three have the same one, which is no colour. The rule
// is that of are_red_green_and_blue in engine/crates/lens-core/src/names.rs.
func areRedGreenAndBlue(names [3]string) bool {
	haveOneName := names[0] == names[1] && names[1] == names[2]
	for i, part := range []string{"red", "green", "blue"} {
		name := strings.TrimSuffix(strings.ToLower(names[i]), "channel")
		name = strings.TrimSpace(strings.TrimPrefix(name, "channel"))
		isShared := haveOneName && !lensTableName.MatchString(name)
		if !isShared && name != part && name != part[:1] && !lensCountedName.MatchString(name) {
			return false
		}
	}
	return true
}
