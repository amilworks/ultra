package tiff

import (
	"bytes"
	"cmp"
	"errors"
	"math"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// imageJFacts are the lines of a description by ImageJ, such as "slices=20".
type imageJFacts map[string]string

// count returns a number of things. Without a line there is one.
func (facts imageJFacts) count(name string) int64 {
	text, ok := facts[name]
	if !ok {
		return 1
	}
	count, _ := strconv.ParseInt(text, 10, 64)
	return count
}

func (facts imageJFacts) number(name string) float64 {
	number, _ := strconv.ParseFloat(facts[name], 64)
	return number
}

// maxLines is much more than ImageJ writes. Other programs add lines of their own behind those
// that matter.
const maxLines = 64 << 10

// readImageJ puts the stack together that ImageJ describes. It returns nil if the text is
// something else.
func (parser *parser) readImageJ(description entry, pages []page) ([]*stack, error) {
	text, err := parser.bytes(description.at, min(description.count, maxLines))
	if err != nil || !bytes.HasPrefix(text, []byte("ImageJ=")) {
		return nil, err
	}
	facts := imageJFacts{}
	for line := range strings.Lines(readable(bytes.TrimRight(text, "\x00"))) {
		name, value, _ := strings.Cut(strings.TrimSpace(line), "=")
		// Letters that are not in ASCII are written like \u00B5.
		if letters, err := strconv.Unquote(`"` + value + `"`); err == nil {
			value = letters
		}
		facts[name] = value
	}
	made, err := parser.imageJStack(facts, pages)
	if err != nil {
		return nil, err
	}
	if err := parser.imageJDepth(made, facts, pages[0].directory); err != nil {
		return nil, err
	}
	if err := parser.imageJSpacing(made, facts, pages[0].directory); err != nil {
		return nil, err
	}
	made.interval = interval(facts.number("finterval"), cmp.Or(facts["tunit"], "sec"))
	if made.scale, err = facts.scale(pages[0].layout.number); err != nil {
		made.note(noteScale)
	}
	return []*stack{made}, parser.imageJDisplay(made, facts, &pages[0])
}

// maxUnit is how many bytes the name of a unit may have. It stands behind every number.
const maxUnit = 32

// scale returns what a sample stands for. ImageJ calls it the calibration, and also uses it for
// numbers of 16 bits with a sign: it stores them without one, and 32768 stands for 0.
func (facts imageJFacts) scale(number samples.Number) (*Scale, error) {
	scale := Scale{Slope: 1, Unit: strings.TrimSpace(facts["vunit"])}
	if scale.Unit == "Gray Value" || len(scale.Unit) > maxUnit {
		scale.Unit = "" // The first is what ImageJ writes if nobody has named a unit.
	}
	_, hasNumbers := facts["c0"]
	switch function := facts["cf"]; {
	case function == "" || function == "20": // There is none.
	case function != "0" || facts["zeroclip"] == "true":
		return nil, errMetadata // It is a curve, or a line that ends at 0.
	case hasNumbers:
		scale.Slope, scale.Intercept = facts.number("c1"), facts.number("c0")
		if number == samples.Int16 {
			// The line counts from the lowest number.
			scale.Intercept += 32768 * scale.Slope
		}
		if scale.Slope == 0 || !isFinite(scale.Slope) || !isFinite(scale.Intercept) {
			return nil, errMetadata
		}
	}
	if scale == (Scale{Slope: 1}) {
		return nil, nil
	}
	return &scale, nil
}

func (parser *parser) imageJStack(facts imageJFacts, pages []page) (*stack, error) {
	images, order := facts.count("images"), strings.ToUpper(cmp.Or(facts["order"], "czt"))
	size := [3]int64{facts.count("frames"), facts.count("channels"), facts.count("slices")}
	made, err := parser.imageJPlanes(pages, images, size, order)
	if errors.Is(err, errMetadata) && size[1] > 1 && size[1] == pages[0].layout.perPixel {
		// Some programs count the samples of a pixel as channels, and some of them as images too.
		if images == size[0]*size[1]*size[2] {
			images /= size[1]
		}
		size[1] = 1
		return parser.imageJPlanes(pages, images, size, order)
	}
	return made, err
}

// imageJPlanes makes a stack if the file has as many planes as ImageJ counts.
func (parser *parser) imageJPlanes(pages []page, images int64, size [3]int64, order string) (*stack, error) {
	planes, _ := product(size[:]...)
	if planes == 1 {
		planes, size[2] = images, images
	}
	// If the other planes have no pages, both ways to count them have to agree.
	if planes < 1 || (len(pages) == 1 && planes != images) {
		return nil, errMetadata
	}
	stride, ok := strides(order, size)
	if !ok {
		return nil, errMetadata
	}
	return parser.series(pages, planes, size, stride)
}

// maxTogether is how many channels ImageJ can merge into one picture.
const maxTogether = 7

// imageJDepth turns channels into slices where nobody can have meant channels. The Python library
// tifffile calls the planes of an array channels if it is not told what they are, and ImageJ leaves it at
// that. But then there are more than anybody looks at together, they have a distance, and nobody has
// given one of them a colour, a name or a range of its own.
func (parser *parser) imageJDepth(stack *stack, facts imageJFacts, at int64) error {
	size, stride, channels := &stack.size, &stack.planes.stride, stack.size[1]
	if channels <= maxTogether || channels != facts.count("images") || size[0]*size[2] != 1 ||
		!isPositive(math.Abs(facts.number("spacing"))) || (facts["mode"] != "" && facts["mode"] != "grayscale") {
		return nil
	}
	parts, err := parser.imageJParts(at, channels)
	if err != nil || parts.haveNames || len(parts.palettes) > 0 {
		return err
	}
	if parts.ranges.count > 0 {
		// ImageJ writes a range for each channel in any case. So they only say something if they differ.
		ranges, err := parser.bytes(parts.ranges.at, 8*parts.ranges.count)
		if err != nil || !bytes.Equal(ranges[16:], ranges[:len(ranges)-16]) {
			return err
		}
	}
	size[1], size[2] = 1, channels
	stride[1], stride[2] = stride[2], stride[1]
	stack.note(NoteDepth)
	return nil
}

// imageJSpacing reads the size of a pixel from the resolution of the page. That is where ImageJ
// puts it, in samples for each of the units that the description names.
func (parser *parser) imageJSpacing(stack *stack, facts imageJFacts, at int64) error {
	directory, err := parser.directory(at)
	if err != nil {
		return err
	}
	tags := tagReader{parser: parser, directory: directory}
	x, y, per := tags.fraction(tagXResolution), tags.fraction(tagYResolution), tags.resolutionUnit()
	usual := cmp.Or(facts["unit"], pixelUnits[0])
	units := [3]string{usual, cmp.Or(facts["yunit"], usual), cmp.Or(facts["zunit"], usual)}
	z := math.Abs(facts.number("spacing")) // Below zero the slices were taken from the top to the bottom.
	if _, isSaid := facts["spacing"]; !isSaid && stack.size[2] > 1 {
		z = 1 // ImageJ leaves the line out if it would say this, and reads a file without it so.
	}
	switch length := unit(lengthUnits, usual); {
	case length == "" && per != perNothing:
		x, y = 0, 0 // It is the size on paper, which another program has added.
	case isOfPage(length, per, x, y):
		// How far the slices lie apart is in this unit then too, but nobody has measured it.
		x, y = 0, 0
		if unit(lengthUnits, units[2]) == length {
			z = 0
		}
		stack.note(NoteDistances)
	case length != "inch" && per == perInch && isPrint(max(x, y)):
		// ImageJ does not write this. The program that did may have left the number, or given that of a
		// print.
		x, y = 0, 0
		stack.note(NoteDistances)
	}
	spacing, isWhole := NewSpacing([3]float64{1 / x, 1 / y, z}, units)
	if !isWhole {
		stack.note(NoteDistances)
	}
	if spacing != nil {
		for axis := range 2 {
			spacing.goByTag(axis, per)
		}
	}
	stack.spacing = spacing
	return tags.err
}

// isOfPage reports whether a description only repeats how large a page would be printed, or shown on a
// screen. ImageJ takes the inch and the centimetre from any picture that says how many dots it has in one.
// In centimetres people measure as well, so there it has to be a number of dots that is common in an inch.
func isOfPage(length string, per int64, x, y float64) bool {
	switch length {
	case "inch":
		inch := cmp.Or(micrometres[per], micrometres[perInch])
		return !isMeasured(inch/x, inch/y)
	case "centimeter":
		return per == perCentimetre && isCommon(2.54*x) && isCommon(2.54*y)
	}
	return false
}

// goByTag corrects a distance if the page gives its resolution for another unit than the description
// names. ImageJ says it in both places if it is an inch or a centimetre. A program that saves the file
// again may turn one into the other, and leaves the description.
func (spacing *Spacing) goByTag(axis int, per int64) {
	switch unit := spacing.Unit[axis]; {
	case per == perInch && unit == "centimeter":
		spacing.Step[axis] *= 2.54
	case per == perCentimetre && unit == "inch":
		spacing.Step[axis] /= 2.54
	case per == perCentimetre && unit == "micrometer":
		spacing.Step[axis] *= 10000 // ImageJ reads it like this.
	}
}
