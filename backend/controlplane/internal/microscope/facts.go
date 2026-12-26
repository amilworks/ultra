package microscope

import (
	"math"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// micrometres returns the distances between samples along x, y and z, or nil if none of them is known.
func micrometres(steps [3]float64) *tiff.Spacing {
	spacing, _ := tiff.NewSpacing(steps, [3]string{"um", "um", "um"})
	return spacing
}

// seconds returns the time between two time points, or nil if it is not known.
func seconds(step float64) *tiff.Interval {
	if step > 0 && !math.IsInf(step, 1) {
		return &tiff.Interval{Step: step, Unit: "second"}
	}
	return nil
}

// maxName is how many bytes a name keeps. Nobody reads more. Without an end, a small file could give a
// long one to thousands of pictures, each of which has a copy.
const maxName = 1000

// shortened returns the part of a name that is kept.
func shortened(name string) string {
	if len(name) <= maxName {
		return name
	}
	end := maxName
	for !utf8.RuneStart(name[end]) {
		end--
	}
	return strings.Clone(name[:end])
}

// readNumber reads a number from a description. If it is none, nobody knows it, which is 0.
func readNumber(text string) float64 {
	number, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
	if err != nil || math.IsNaN(number) {
		return 0
	}
	return number
}
