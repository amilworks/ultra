package tiff

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// FinestPrint is how far the dots of a print are apart at least, in micrometres. That is 2540 of them
// in an inch.
const FinestPrint = 10

// isPrint reports whether something may have been printed with so many dots in an inch, or drawn for a
// screen.
func isPrint(dots float64) bool { return dots >= 72 && dots <= 25400/FinestPrint }

// isCommon reports whether programs, screens and scanners often have so many dots in an inch. Those for a
// centimetre may be rounded, as 28.35 is. A whole number such as 28 may have been measured.
func isCommon(dots float64) bool {
	common := [...]float64{72, 96, 100, 120, 150, 180, 200, 240, 300, 350, 360, 400, 600, 720, 1200, 2400}
	return slices.ContainsFunc(common[:], func(usual float64) bool { return math.Abs(dots-usual) <= usual/1000 })
}

// isMeasured reports whether samples lie so close together, in micrometres, that it can only be a
// microscope that says so. Mostly the resolution of a page is about paper, and made up.
func isMeasured(x, y float64) bool { return max(x, y) < FinestPrint }

// addDistances adds how far the samples of a picture lie apart, if only the tags of its first page say
// so.
func (parser *parser) addDistances(picture *Picture, stack *stack, directory directory) error {
	_, hasScale := directory.find(tagMapScale)
	_, hasTransform := directory.find(tagMapTransform)
	if hasScale || hasTransform {
		// A metre on a map is one on the ground only for some of the ways to draw a map.
		picture.note(NoteDistances)
		return nil
	}
	if stack.ignoresTags {
		return nil
	}
	x, y, err := parser.resolution(directory)
	if isFirst := stack.pages[0] == 0; isFirst && err == nil {
		// The other pages of a slide may say it too, but mean the slide.
		var step float64
		if step, err = parser.aperioStep(directory, picture.Size[4], picture.Size[3]); step > 0 {
			x, y = step, step
		}
	}
	if err == nil && isMeasured(x, y) {
		picture.Spacing, _ = NewSpacing([3]float64{x, y}, [3]string{"um", "um"})
	}
	return err
}

// What a page may give its resolution for, by the number in the standard. A page that does not say it
// has a 0 here.
const (
	perNothing    = 1
	perInch       = 2
	perCentimetre = 3
)

// micrometres is how long the units are for which a page may give its resolution.
var micrometres = map[int64]float64{perInch: 25400, perCentimetre: 10000}

func (tags *tagReader) resolutionUnit() int64 { return tags.number(tagResolutionUnit, 0) }

// resolution returns how many micrometres lie between samples by the tags of a page. If it does not say
// so, these are 0, infinite or no numbers.
func (parser *parser) resolution(directory directory) (x, y float64, _ error) {
	tags := tagReader{parser: parser, directory: directory}
	unit := micrometres[tags.resolutionUnit()]
	return unit / tags.fraction(tagXResolution), unit / tags.fraction(tagYResolution), tags.err
}

// slideSizes finds the sizes in the description of a slide: of the scan, of the part that the page shows,
// and of the tiles.
var slideSizes = regexp.MustCompile(`\d+x\d+`)

// aperioStep returns how many micrometres lie between the samples of a slide from a scanner of Aperio,
// or 0. Its description looks like this:
//
//	46000x32914 [42673,5576 2220x2967] (240x240) JPEG/RGB Q=30|AppMag = 20|MPP = 0.4990|Left = 25.7
//
// The error is errMetadata if the page has another size than that.
func (parser *parser) aperioStep(directory directory, width, height int64) (float64, error) {
	for _, description := range directory.descriptions() {
		text, err := parser.bytes(description.at, min(description.count, maxLines))
		if err != nil {
			return 0, err
		}
		about, _, _ := strings.Cut(string(text), "|")
		// "46000x32914 -> 1024x732" is an overview, and what follows is still about the slide.
		if !strings.HasPrefix(about, "Aperio") || strings.Contains(about, " -> ") {
			continue
		}
		sizes := slideSizes.FindAllString(about, -1)
		if sizes != nil && !slices.Contains(sizes, fmt.Sprintf("%dx%d", width, height)) {
			return 0, errMetadata // Somebody made the page smaller or larger.
		}
		_, rest, _ := strings.Cut(string(text), "|MPP = ")
		number, _, _ := strings.Cut(rest, "|")
		// Some computers write a comma in place of the point.
		step, _ := strconv.ParseFloat(strings.Replace(strings.Trim(number, "\x00 "), ",", ".", 1), 64)
		return step, nil
	}
	return 0, nil
}
