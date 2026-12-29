package tiff

import (
	"math"
	"slices"
	"strings"
)

// lengthUnits are units of length as OME-Zarr spells them, by the names in descriptions.
var lengthUnits = map[string]string{
	"pm": "picometer", "picometer": "picometer", "picometre": "picometer",
	"\u00c5": "angstrom", "\u212b": "angstrom", "angstrom": "angstrom", "\u00e5ngstr\u00f6m": "angstrom",
	"nm": "nanometer", "nanometer": "nanometer", "nanometre": "nanometer",
	"nanometers": "nanometer", "nanometres": "nanometer",
	// The letter in front of the m comes as the micro sign, as the Greek letter and as u.
	"\u00b5m": "micrometer", "\u03bcm": "micrometer", "um": "micrometer",
	"micron": "micrometer", "microns": "micrometer",
	"micrometer": "micrometer", "micrometre": "micrometer",
	"micrometers": "micrometer", "micrometres": "micrometer",
	"mm": "millimeter", "millimeter": "millimeter", "millimetre": "millimeter",
	"millimeters": "millimeter", "millimetres": "millimeter",
	"cm": "centimeter", "centimeter": "centimeter", "centimetre": "centimeter",
	"m": "meter", "meter": "meter", "metre": "meter", "meters": "meter", "metres": "meter",
	"km": "kilometer", "kilometer": "kilometer", "kilometre": "kilometer",
	"in": "inch", "inch": "inch", "inches": "inch",
	"ft": "foot", "foot": "foot", "feet": "foot",
	"mi": "mile", "mile": "mile", "miles": "mile",
}

// picometres are the lengths of the units. In the smallest one all of them are whole numbers, so
// that a thousand nanometres are exactly a micrometre.
var picometres = map[string]float64{
	"picometer": 1, "angstrom": 1e2, "nanometer": 1e3, "micrometer": 1e6, "millimeter": 1e9,
	"centimeter": 1e10, "meter": 1e12, "kilometer": 1e15,
	"inch": 2.54e10, "foot": 3.048e11, "mile": 1.609344e15,
}

// Picometres is how long a unit is that OME-Zarr spells like this. It is 0 if the name is none.
func Picometres(unit string) float64 { return picometres[unit] }

// timeUnits are the same for time.
var timeUnits = map[string]string{
	"ns": "nanosecond", "nanosecond": "nanosecond", "nanoseconds": "nanosecond",
	"\u00b5s": "microsecond", "\u03bcs": "microsecond", "us": "microsecond", "usec": "microsecond",
	"microsecond": "microsecond", "microseconds": "microsecond",
	"ms": "millisecond", "msec": "millisecond", "millisecond": "millisecond",
	"milliseconds": "millisecond",
	"s":            "second", "sec": "second", "second": "second", "seconds": "second",
	"min": "minute", "minute": "minute", "minutes": "minute",
	"h": "hour", "hour": "hour", "hours": "hour",
	"d": "day", "day": "day", "days": "day",
}

// unit finds the standard name of a unit, or returns "" for a unit that is not known. Words may
// have capitals. Short names may not: Mm is not mm.
func unit(names map[string]string, name string) string {
	name = strings.TrimSpace(name)
	if standard, ok := names[name]; ok {
		return standard
	}
	if len(name) > 3 {
		return names[strings.ToLower(name)]
	}
	return ""
}

// pixelUnits are the names that programs have for the distance between two samples. It is no length.
var pixelUnits = []string{"pixel", "pixels", "voxel", "voxels", "px"}

// NewSpacing puts distances along x, y and z together, with units by any of their names. Those that
// cannot be one or have no known unit are left out, and spacing is nil if none is left. isWhole is
// false if a distance was left out because nobody knows its unit.
func NewSpacing(steps [3]float64, units [3]string) (spacing *Spacing, isWhole bool) {
	var lengths, proportions Spacing
	isWhole = true
	for axis, step := range steps {
		proportions.Step[axis] = 1
		if !IsStep(step) {
			continue
		}
		if unit := unit(lengthUnits, units[axis]); unit != "" {
			lengths.Step[axis], lengths.Unit[axis] = step, unit
		} else if slices.Contains(pixelUnits, strings.ToLower(strings.TrimSpace(units[axis]))) {
			proportions.Step[axis] = step
		} else {
			isWhole = false
		}
	}
	if lengths != (Spacing{}) {
		return &lengths, isWhole
	}
	// If the planes lie four pixels apart, the picture is four times as deep, however large it is.
	if step := proportions.Step; step[0] != step[1] || step[1] != step[2] {
		return &proportions, isWhole
	}
	return nil, isWhole
}

// NewInterval returns the time between two time points, with a unit by any of its names. It is nil if the
// number cannot be one, or if nobody knows the unit.
func NewInterval(step float64, name string) *Interval {
	if unit := unit(timeUnits, name); unit != "" && IsStep(step) {
		return &Interval{Step: step, Unit: unit}
	}
	return nil
}

// IsStep reports whether a number can be how far samples or time points lie apart, in any unit. The limits are
// far from everything that anybody measures, and nothing that is computed from a few steps between them is too
// large for a number.
func IsStep(number float64) bool { return number >= 1e-15 && number <= 1e15 }

func isFinite(number float64) bool { return !math.IsNaN(number) && !math.IsInf(number, 0) }
