package tiff

import (
	"fmt"
	"math"
	"testing"
)

func TestUnitsAreKnownByAllTheirNames(t *testing.T) {
	for name, want := range map[string]string{
		"\u00b5m": "micrometer", "\u03bcm": "micrometer", "um": "micrometer", "micron": "micrometer",
		"Microns": "micrometer", " \u00b5m ": "micrometer", "MICROMETRES": "micrometer",
		"nm": "nanometer", "\u00c5": "angstrom", "mm": "millimeter", "inch": "inch", "Inch": "inch",
		"Mm": "", "MM": "", "pixel": "", "": "",
	} {
		is(t, name, unit(lengthUnits, name), want)
	}
	for name, want := range map[string]string{
		"s": "second", "Sec": "", "Seconds": "second", "ms": "millisecond", "min": "minute", "h": "hour", "M": "",
	} {
		is(t, name, unit(timeUnits, name), want)
	}
}

func TestEveryUnitOfLengthHasALength(t *testing.T) {
	for name, standard := range lengthUnits {
		is(t, name, unit(lengthUnits, name), standard)
		if Picometres(standard) <= 0 {
			t.Errorf("nobody knows how long a %s is", standard)
		}
	}
	is(t, "the nanometres in a micrometre", Picometres("micrometer")/Picometres("nanometer"), 1000.0)
	is(t, "the length of nothing", Picometres(""), 0.0)
}

func TestDistancesHaveUnitsOrAreProportions(t *testing.T) {
	in := func(x, y, z string) [3]string { return [3]string{x, y, z} }
	for name, test := range map[string]struct {
		steps   [3]float64
		units   [3]string
		want    *Spacing
		isWhole bool
	}{
		"lengths": {[3]float64{250, 0.5, 2}, in("nm", "Microns", "\u00b5m"),
			&Spacing{[3]float64{250, 0.5, 2}, in("nanometer", "micrometer", "micrometer")}, true},
		"a length along z only": {[3]float64{1, 1, 2}, in("voxel", "voxel", "um"),
			&Spacing{[3]float64{0, 0, 2}, in("", "", "micrometer")}, true},
		"pixels":                    {[3]float64{1, 1, 4}, in("pixel", "Pixels", "voxel"), &Spacing{Step: [3]float64{1, 1, 4}}, true},
		"pixels, and nothing for x": {[3]float64{0, 1, 4}, in("", "pixel", "pixel"), &Spacing{Step: [3]float64{1, 1, 4}}, true},
		"cubes":                     {[3]float64{1, 1, 1}, in("voxel", "voxel", "voxel"), nil, true},
		"nothing":                   {[3]float64{}, in("", "", ""), nil, true},
		"another unit":              {[3]float64{1, 1, 2}, in("furlong", "furlong", "furlong"), nil, false},
		"another unit along z": {[3]float64{1, 1, 2}, in("um", "um", "furlong"),
			&Spacing{[3]float64{1, 1, 0}, in("micrometer", "micrometer", "")}, false},
		"no length that there is": {[3]float64{1, 1e300, 1e-300}, in("um", "um", "um"),
			&Spacing{[3]float64{1, 0, 0}, in("micrometer", "", "")}, true},
	} {
		spacing, isWhole := NewSpacing(test.steps, test.units)
		is(t, name, spacing, test.want)
		is(t, name+": whether that is all", isWhole, test.isWhole)
	}
}

// From steps between these limits everything can be computed that somebody wants to know.
func TestNumbersThatCanBeSteps(t *testing.T) {
	for number, want := range map[float64]bool{
		1: true, 1e-15: true, 1e15: true, 0.99e-15: false, 1.01e15: false, 0: false, -1: false,
		math.Inf(1): false, math.NaN(): false, math.SmallestNonzeroFloat64: false, math.MaxFloat64: false,
	} {
		is(t, fmt.Sprintf("that %g can be a step", number), IsStep(number), want)
	}
}
