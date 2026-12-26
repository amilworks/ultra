package pictures

import (
	"cmp"
	"encoding/json"
	"slices"
	"strings"
	"unicode"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// marks are what the attributes of an array say.
//
// The library can give each axis a name, in the attribute DIMENSION_LABELS. Programs for biology have marks
// of their own:
//
//	axistags                             the names of the axes and their steps, as JSON: ilastik and vigra
//	axis_units                           the units of these steps, as JSON: ilastik
//	display_mode                         random-colortable or binary-mask for labels: ilastik
//	element_size_um                      the steps along z, y and x in micrometres: Fiji, PlantSeg …
//
// Those of "HDF5 Image and Palette", version 1.2, are:
//
//	CLASS                                IMAGE
//	IMAGE_SUBCLASS                       IMAGE_TRUECOLOR, IMAGE_INDEXED …
//	INTERLACE_MODE                       INTERLACE_PIXEL, INTERLACE_LINE or INTERLACE_PLANE
//	DISPLAY_ORIGIN                       the corner of the first sample: UL, LL, UR or LR, for upper left …
//	PALETTE                              a reference to an array with the colours for each number
type marks struct {
	isImage bool
	// interlace says which axis is t, c, z, y and x if there are three, or is nil.
	interlace *[5]int
	// isTurned means that the first sample does not belong into the upper left corner.
	isTurned bool
	// palette has three bytes for each of 256 numbers, or is nil.
	palette []byte
	// unit is what the numbers are measured in, or empty. This one is no part of the specification.
	unit string
	// axes says which axis is t, c, z, y and x if the file names all of them, or is nil.
	axes     *[5]int
	spacing  *tiff.Spacing
	interval *tiff.Interval
	isLabels bool
}

const (
	maxUnit = 128
	// maxTags is more than the longest description of five axes has.
	maxTags = 1 << 16
)

// readMarks reads the marks of an array with so many axes.
func readMarks(node *hdf5.Node, rank int) (marks, error) {
	values, err := node.Attributes()
	if err != nil {
		return marks{}, err
	}
	texts := map[string]string{}
	var palette *hdf5.Object
	var found marks
	for _, value := range values {
		switch {
		case value.Name == "PALETTE":
			if palette, err = value.Object(); skipped(err) != nil {
				return marks{}, err
			}
			continue
		case value.Name == "DIMENSION_LABELS":
			names, err := value.Texts()
			if skipped(err) != nil {
				return marks{}, err
			}
			if found.axes == nil && len(names) == rank {
				found.axes = namedAxes(names)
			}
			continue
		case value.Name == "element_size_um" && value.Count == 3:
			if steps := value.Numbers(); steps != nil {
				slices.Reverse(steps)
				found.spacing, _ = tiff.NewSpacing([3]float64(steps), [3]string{"um", "um", "um"})
			}
			continue
		case value.Count != 1:
			continue // It may be a long list, and none of the others that matter are.
		}
		text, err := value.Texts()
		if skipped(err) != nil {
			return marks{}, err
		}
		if len(text) == 0 {
			continue
		}
		texts[value.Name] = text[0]
		if isNameOfUnit(value.Name) && found.unit == "" {
			found.unit = plainUnit(text[0])
		}
	}
	found.readTags(texts["axistags"], texts["axis_units"], rank)
	found.isLabels = texts["display_mode"] == "random-colortable" || texts["display_mode"] == "binary-mask"
	if texts["CLASS"] != "IMAGE" {
		return found, nil
	}
	found.isImage = true
	origin := texts["DISPLAY_ORIGIN"]
	found.isTurned = origin != "" && origin != "UL"
	switch texts["INTERLACE_MODE"] {
	case "INTERLACE_PIXEL":
		found.interlace = &[5]int{none, 2, none, 0, 1}
	case "INTERLACE_LINE":
		found.interlace = &[5]int{none, 1, none, 0, 2}
	case "INTERLACE_PLANE":
		found.interlace = &[5]int{none, 0, none, 1, 2}
	}
	if palette != nil && texts["IMAGE_SUBCLASS"] == "IMAGE_INDEXED" {
		found.palette, err = readPalette(palette)
	}
	return found, err
}

// readTags reads the names and steps of the axes as vigra writes them. If they are for an array of another
// shape, or one of the axes has no name, they mean nothing.
func (marks *marks) readTags(text, inUnits string, rank int) {
	var tags struct {
		Axes []struct {
			Key        string
			Resolution float64
		}
	}
	var units map[string]string
	if len(text) > maxTags || json.Unmarshal([]byte(text), &tags) != nil || len(tags.Axes) != rank {
		return
	}
	if len(inUnits) > maxTags || json.Unmarshal([]byte(inUnits), &units) != nil {
		units = nil
	}
	names := make([]string, rank)
	for i, tag := range tags.Axes {
		names[i] = tag.Key
	}
	axes := namedAxes(names)
	if axes == nil {
		return
	}
	marks.axes = axes
	var steps [3]float64
	var unitOf [3]string
	for i, axis := range axes {
		switch {
		case axis == none:
		case i == 0:
			marks.interval = tiff.NewInterval(tags.Axes[axis].Resolution, units[names[axis]])
		case i > 1:
			// Without a unit the steps still say how they compare.
			steps[4-i], unitOf[4-i] = tags.Axes[axis].Resolution, cmp.Or(units[names[axis]], "pixel")
		}
	}
	if marks.spacing == nil {
		marks.spacing, _ = tiff.NewSpacing(steps, unitOf)
	}
}

// readPalette reads a list of up to 256 colours. If it is anything else, the numbers are shown as they are.
func readPalette(object *hdf5.Object) ([]byte, error) {
	dataset, err := object.Dataset()
	if err != nil {
		return nil, skipped(err)
	}
	if shape := dataset.Shape; len(shape) != 2 || shape[0] > 256 || shape[1] != 3 {
		return nil, nil
	}
	value, err := object.Value()
	if err != nil {
		return nil, skipped(err)
	}
	colors := make([]byte, 3*256) // A number without a colour is black.
	for i, number := range value.Numbers() {
		if number < 0 || number > 255 {
			return nil, nil
		}
		colors[i] = byte(number)
	}
	return colors, nil
}

func isNameOfUnit(name string) bool {
	switch normalized(name) {
	case "unit", "units", "unitname", "unitsname":
		return true
	}
	return false
}

// plainUnit leaves out what is no unit that could stand behind a number. The result is a copy, see shortened.
func plainUnit(text string) string {
	text = strings.TrimSpace(text)
	if len(text) > maxUnit || strings.ContainsFunc(text, unicode.IsControl) {
		return ""
	}
	return strings.Clone(text)
}

// normalized is a name without what programs write differently: "Cell Data" is "CellData".
func normalized(name string) string {
	return strings.Map(func(letter rune) rune {
		if unicode.IsLetter(letter) || unicode.IsDigit(letter) {
			return unicode.ToLower(letter)
		}
		return -1
	}, name)
}
