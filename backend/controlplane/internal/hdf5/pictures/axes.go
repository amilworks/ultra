package pictures

import (
	"regexp"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// smallestEdge is how many pixels a picture has at least along each side. Tables of a few numbers have
	// fewer.
	smallestEdge = 8
	// smallestFlat and longestFlat are for arrays with two axes, which are more often tables. Those have few
	// columns, or are much longer than wide.
	smallestFlat, longestFlat = 64, 8
	// mostChannels is how long a last axis may be to stand for channels.
	mostChannels = 4
)

// none stands for an axis that an array does not have.
const none = -1

// axesOf says which axis of an array is t, c, z, y and x.
func axesOf(shape []int64, marks marks) (axes [5]int, isPicture bool) {
	if marks.axes != nil {
		return *marks.axes, true
	}
	flat, volume, colors := [5]int{none, none, none, 0, 1}, [5]int{none, none, 0, 1, 2}, [5]int{none, 2, none, 0, 1}
	last := shape[len(shape)-1]
	switch {
	case len(shape) == 2:
		axes = flat
		short, long := min(shape[0], shape[1]), max(shape[0], shape[1])
		if !marks.isImage && (short < smallestFlat || long > longestFlat*short) {
			return axes, false
		}
	case len(shape) == 3 && marks.interlace != nil && shape[marks.interlace[1]] <= mostChannels:
		axes = *marks.interlace
	case len(shape) == 3 && (last == 3 || last == 4) && shape[0] > last && shape[1] > last:
		axes = colors
	case len(shape) == 3:
		axes = volume
	case len(shape) == 5 || last > mostChannels:
		return axes, false // The first axis may be time, or something else. Nobody knows.
	default:
		axes = [5]int{none, 3, 0, 1, 2}
	}
	return axes, marks.isImage || shape[axes[3]] >= smallestEdge && shape[axes[4]] >= smallestEdge
}

// namedAxes does the same by the names of the axes. It is nil if one of them has none that is known, or if
// there is no plane.
func namedAxes(names []string) *[5]int {
	axes := [5]int{none, none, none, none, none}
	for i, name := range names {
		var axis int
		switch strings.ToLower(strings.TrimSpace(name)) {
		case "t", "time":
			axis = 0
		case "c", "channel", "channels":
			axis = 1
		case "z":
			axis = 2
		case "y":
			axis = 3
		case "x":
			axis = 4
		default:
			return nil
		}
		if axes[axis] != none {
			return nil
		}
		axes[axis] = i
	}
	if axes[3] == none || axes[4] == none {
		return nil
	}
	return &axes
}

func isWhole(number samples.Number) bool {
	return number != samples.Float32 && number != samples.Float64
}

// isNameOfLabels reports whether an array has a name that is usual for labels, such as FeatureIds or
// "cell mask". The older viewer looks for the same words, but also inside others: for that one, lipids and
// everything that is unmasked are labels.
func isNameOfLabels(name string) bool {
	return slices.ContainsFunc(wordsIn.FindAllString(name, -1), func(word string) bool {
		word = strings.ToLower(word)
		return word == "ids" || slices.ContainsFunc([]string{
			"featureids", "grainids", "cellids", "phaseids", "regionids", "parentids", "phaseid", "phases",
			"label", "labels", "mask", "masks", "segmentation",
		}, func(usual string) bool { return strings.HasSuffix(word, usual) })
	})
}

// wordsIn finds the words of a name. A capital letter after a small one begins the next.
var wordsIn = regexp.MustCompile(`\p{Lu}+[\p{Ll}\p{Lo}]*|[\p{Ll}\p{Lo}]+`)
